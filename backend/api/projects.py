"""Роуты проектов диалога: CRUD, разбор, подготовка, анализ, рендер, реплики и take'и."""

import asyncio
import logging
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import (
    audio_pipeline,
    config,
    emotions,
    project_analysis,
    reference_resolver,
    timeline,
)
from ..audio_pipeline import QaSettings, RenderSettings, SpeakerSettings
from ..db.store import UNSET, get_projects_store
from ..dialogue_parser import Replica
from ..job_queue import (
    PRIORITY_BACKGROUND,
    PRIORITY_RENDER,
    JobPayload,
)
from ..llm import analyzer as llm_analyzer
from ..llm import integration as llm_integration
from ..llm import scheduler as llm_scheduler
from ..llm import schemas as llm_schemas
from ..pronunciation import get_store as get_pronunciation_store
from ..text_normalization import PronunciationRule
from ..text_normalization.pronunciation import compile_rule
from ..voices_store import Voice
from . import deps
from .common import MIME_BY_FORMAT
from .schemas import (
    ProjectAnalyzeRequest,
    ProjectCreateRequest,
    ProjectParseRequest,
    ProjectRenderRequest,
    ProjectUpdateRequest,
    ReplicaUpdateRequest,
    ShortUtteranceRequest,
    _qa_mode,
)

logger = logging.getLogger("tts.api.projects")
router = APIRouter()


# --- проекты ------------------------------------------------------------------
def _project_or_404(project_id: str) -> dict:
    project = get_projects_store().get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    return project


def _short_settings(
    raw: ShortUtteranceRequest | None,
) -> audio_pipeline.ShortUtteranceSettings | None:
    """Настройки коротких реплик из запроса: `None` — политика приложения.

    Ошибка разбора (неизвестная стратегия) — это 400, а не молчаливый откат:
    опечатка в стратегии не должна выглядеть как «слой не сработал».
    """
    if raw is None:
        return None
    try:
        return raw.to_settings()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolved_render_settings(
    project: dict, payload: ProjectRenderRequest
) -> tuple[RenderSettings, dict]:
    """Настройки сборки: сохранённые в проекте плюс то, что пришло в запросе.

    Возвращается и то, что нужно запомнить: повторный запуск без тела запроса
    должен собирать файл так же, как предыдущий, а не «по дефолтам».
    """
    saved = project.get("render_settings") or {}

    def pick(name: str, default):
        value = getattr(payload, name, None)
        return saved.get(name, default) if value is None else value

    pause_ms = int(pick("pause_ms", config.DEFAULT_PAUSE_MS))
    pause_ms = min(max(pause_ms, config.PAUSE_MS_RANGE[0]), config.PAUSE_MS_RANGE[1])
    cross_fade = float(pick("cross_fade_duration", config.DEFAULT_CROSS_FADE_DURATION))
    cross_fade = min(max(cross_fade, config.CROSS_FADE_RANGE[0]), config.CROSS_FADE_RANGE[1])
    output_format = str(pick("output_format", config.DEFAULT_OUTPUT_FORMAT))
    if output_format not in MIME_BY_FORMAT:
        output_format = config.DEFAULT_OUTPUT_FORMAT
    strategy = str(pick("chunk_strategy", config.CHUNK_STRATEGY_DEFAULT))
    if strategy not in (config.CHUNK_STRATEGY_SHORT, config.CHUNK_STRATEGY_PARAGRAPH):
        strategy = config.CHUNK_STRATEGY_DEFAULT
    auto_accent = bool(pick("auto_accent", True))
    # В сохранённых настройках проекта режим может лежать булевым: проекты,
    # собранные до появления Smart, хранят `true`/`false`.
    qa = _qa_mode(pick("qa", config.QA_MODE_OFF), fallback=config.QA_MODE_OFF)

    short_saved = saved.get("short_utterance")
    short_settings = _short_settings(payload.short_utterance) or (
        audio_pipeline.ShortUtteranceSettings.from_dict(short_saved) if short_saved else None
    )
    # Прогрев: пришедшее значение важнее сохранённого, сохранённое — дефолта.
    warmup = payload.warmup_short_replicas
    if warmup is None:
        warmup = saved.get("warmup_short_replicas")
    settings = RenderSettings(
        pause_ms=pause_ms,
        cross_fade_duration=cross_fade,
        auto_accent=auto_accent,
        output_format=output_format,
        qa=QaSettings.for_mode(qa),
        short_utterance=short_settings,
        warmup=None if warmup is None else bool(warmup),
        # Только из запроса: сохранённое имя не подставляется — повторный рендер
        # без тела должен писать файл как раньше, а не переиспользовать имя
        # прошлого запуска (иначе второй файл молча стал бы «-2»).
        output_name=str(payload.output_name or ""),
    )
    remembered = {
        "pause_ms": pause_ms,
        "cross_fade_duration": cross_fade,
        "auto_accent": auto_accent,
        "output_format": output_format,
        "chunk_strategy": strategy,
        "qa": qa,
        # Настройка коротких реплик — часть сборки проекта: повторный запуск без
        # тела запроса должен звучать так же.
        "short_utterance": None if short_settings is None else short_settings.to_dict(),
        # Прогрев запоминается вместе с остальными настройками сборки.
        "warmup_short_replicas": warmup,
    }
    return settings, remembered


def _project_speakers(project: dict) -> dict[str, SpeakerSettings]:
    """Настройки синтеза по спикерам проекта.

    Значения ручек живут в overrides спикера (в первой фазе их заполняет разбор
    текста из маркеров), а голос — в отдельном поле: без него синтез невозможен,
    и его отсутствие должно быть ошибкой запроса, а не тихим дефолтом.
    """
    speakers: dict[str, SpeakerSettings] = {}
    for item in project["speakers"]:
        data = dict(item.get("overrides") or {})
        data["voice_id"] = item.get("voice_id") or ""
        speakers[item["key"]] = SpeakerSettings.from_dict(data)
    return speakers


def _replica_or_404(project: dict, index: int) -> dict:
    """Реплика проекта по её индексу (позиции в диалоге)."""
    for replica in project["replicas"]:
        if int(replica["index"]) == index:
            return replica
    raise HTTPException(status_code=404, detail="Реплика не найдена")


def _prosody_metadata(replica: dict) -> dict:
    """Метаданные просодии реплики для пайплайна (UPDATE 3 §11–§13, §56).

    Читаются из строки проекта как есть: это диагностика, а не решение, и
    пересчитывать её в момент рендера значило бы показывать в trace не то, что
    видел пользователь. Одно место на первую сборку и перегенерацию — иначе
    варианты одной реплики различались бы не звучанием, а набором полей.
    """
    return {
        "prosody_profile": replica["prosody_profile"],
        "prosody_confidence": replica["prosody_confidence"],
        "prosody_intensity": replica["prosody_intensity"],
        "prosody_pace": replica["prosody_pace"],
        "dialogue_act": replica["dialogue_act"],
        "context_dependency": replica["context_dependency"],
    }


def _resolved_voice(voice_id: str, voices: dict) -> Voice | None:
    """Голос по идентификатору с кэшем на один ответ.

    `voices.json` читается целиком на каждый `get`, поэтому в ответе про проект
    с десятками реплик голос берётся один раз: кэш живёт внутри сборки ответа.
    Хранилище берётся из пайплайна: это тот же голос, которым читается кусок, и
    второй путь к нему разошёлся бы с тем, что уходит в модель.
    """
    if not voice_id:
        return None
    if voice_id not in voices:
        voices[voice_id] = audio_pipeline.get_store().get(voice_id)
    return voices[voice_id]


def _speaker_layer(speaker: dict | None, voice_id: str) -> SpeakerSettings:
    """Слой спикера — только его собственные правки.

    Значения, досчитанные из дефолтов движка, в слой не попадают: иначе слот при
    каждом сохранении перекрывал бы собой пресет голоса, и «настроил голос один
    раз» перестало бы работать в новом диалоге.
    """
    return SpeakerSettings.from_dict(
        {**((speaker or {}).get("overrides") or {}), "voice_id": voice_id}
    )


def _replica_settings(replica: dict, speaker: dict | None, voices: dict) -> dict:
    """Параметры реплики с источником каждого значения.

    Резолв тот же, что и у синтеза (`audio_pipeline.settings_view`), поэтому
    «наследуется от голоса» в карточке и «что ушло в модель» не могут разойтись.
    """
    voice_id = str(replica.get("voice_id") or (speaker or {}).get("voice_id") or "")
    voice = _resolved_voice(voice_id, voices)
    if voice is None:
        return {}
    return audio_pipeline.settings_view(
        voice, _speaker_layer(speaker, voice_id), replica.get("overrides") or {}
    )


def _speakers_payload(project: dict, voices: dict) -> list[dict]:
    """Спикеры проекта с источником каждого значения — для панели слотов.

    Правки слота идут слоем спикера, а не реплики: в этой панели они и есть
    выбор пользователя, и помечать их «правкой реплики» значило бы обещать сброс
    не туда, куда он вернёт значение.
    """
    result: list[dict] = []
    for speaker in project["speakers"]:
        voice = _resolved_voice(str(speaker.get("voice_id") or ""), voices)
        settings = (
            {}
            if voice is None
            else audio_pipeline.settings_view(voice, _speaker_layer(speaker, voice.id))
        )
        result.append(
            {
                **speaker,
                "settings": settings,
                # Что произойдёт для каждой эмоции у этого голоса: есть ли
                # подходящий референс и случится ли откат (§11, §37). Считается на
                # спикера, а не на реплику: у одного голоса набор один и тот же.
                "emotions": _emotion_catalog(voice),
                "reference_profiles": (
                    [] if voice is None else [item.to_dict() for item in voice.reference_profiles()]
                ),
            }
        )
    return result


def _emotion_source(project: dict) -> str:
    """Откуда взялась распознанная эмоция: LLM, эвристика или ничего.

    Интерфейс обязан показывать это рядом с «Авто»: «Авто → Вопрос» от 8B-модели и
    «Авто → Вопрос» от знака вопроса — разные степени доверия, и выдавать одно за
    другое нельзя.
    """
    status = str(project.get("llm_analysis_status") or llm_analyzer.STATUS_DISABLED)
    if status in (llm_analyzer.STATUS_READY, llm_analyzer.STATUS_NEEDS_REVIEW):
        return "llm"
    if status == llm_analyzer.STATUS_DISABLED:
        return "heuristic"
    return "none"


def _emotion_catalog(voice: Voice | None) -> list[dict]:
    """Эмоции голоса: что доступно, какой профиль возьмётся и где будет откат."""
    if voice is None:
        return [
            {
                "value": value,
                "title": emotions.EMOTION_TITLES[value],
                "available": False,
                "fallback_used": False,
                "profile_id": "",
                "error": "голос не назначен",
            }
            for value in emotions.SELECTABLE_EMOTIONS
        ]
    catalog = []
    for value in emotions.SELECTABLE_EMOTIONS:
        request = emotions.EMOTION_NEUTRAL if value == emotions.EMOTION_AUTO else value
        status = reference_resolver.reference_status(voice, voice.engine, request)
        # AUTO — не эмоция, а способ её выбрать: интерфейсу важно знать, что
        # автоматика не оставит реплику без референса.
        catalog.append(
            {
                "value": value,
                "title": emotions.EMOTION_TITLES[value],
                "available": bool(status.get("available")) or value == emotions.EMOTION_AUTO,
                "fallback_used": bool(status.get("reference_fallback_used")),
                "profile_id": str(status.get("reference_profile_id") or ""),
                "resolved_emotion": str(status.get("resolved_emotion") or ""),
                "error": str(status.get("error") or ""),
                # Может ли это значение быть **записанным** профилем (§10).
                # Интерфейсу нужно отделить 11 интонаций, под которые есть фразы
                # записи, от семантических SURPRISE/FEAR: выбрать их руками можно
                # (старый проект), но записать под них профиль нечем (§17).
                "profile": emotions.is_profile_key(value),
            }
        )
    return catalog


def _takes_payload(project_id: str, index: int, replica: dict) -> list[dict]:
    """Варианты реплики: то же, что в базе, плюс ссылка на прослушивание.

    Ссылка ведёт на файл варианта, а не на готовый трек: варианты сравнивают
    между собой, и в рендере звучит только один из них. Признак `active` нужен
    интерфейсу, чтобы отметить текущее звучание — по нему же видно, что выбор
    варианта ничего не синтезирует заново.
    """
    active = replica.get("selected_take_id")
    return [
        {
            **take,
            "active": take["id"] == active,
            "audio_url": (f"/api/projects/{project_id}/replicas/{index}/takes/{take['id']}/audio"),
        }
        for take in replica.get("takes") or []
    ]


def _replica_payload(project: dict, index: int, voices: dict | None = None) -> dict:
    """Карточка реплики для редактора: правки, голос, движок и варианты.

    Отдельно от сырой строки базы: интерфейсу нужно то, что в базе не хранится, —
    движок эффективного голоса, голос спикера (к чему вернёт сброс) и источники
    значений параметров, по которым видно, что унаследовано, а что перекрыто.
    Эту же форму отдаёт таймлайн: инспектор сегмента — карточка реплики, и второй
    сборки её полей быть не должно.
    """
    replica = _replica_or_404(project, index)
    speaker = next(
        (item for item in project["speakers"] if item["key"] == replica["speaker"]), None
    )
    return {
        **replica,
        "inherited_voice_id": speaker["voice_id"] if speaker else "",
        "engine": audio_pipeline.voice_engine(replica["voice_id"]),
        "settings": _replica_settings(replica, speaker, {} if voices is None else voices),
        "takes": _takes_payload(project["id"], index, replica),
        # Эмоция: распознанная, выбранная руками и действующая. `effective`
        # приходит из строки реплики (единое правило `override → detected →
        # NEUTRAL`), а подпись нужна интерфейсу на русском.
        "emotion": {
            "detected": replica["emotion_detected"],
            "confidence": replica["emotion_confidence"],
            "override": replica["emotion_override"],
            "effective": replica["emotion_effective"],
            "effective_title": emotions.EMOTION_TITLES.get(
                replica["emotion_effective"], replica["emotion_effective"]
            ),
            "source": _emotion_source(project),
            "dialogue_act": replica["dialogue_act"],
            "context_dependency": replica["context_dependency"],
        },
        # Просодия (UPDATE 3 §13, §36, §59): что предложила модель, что действует и
        # что реально ушло в движок. `effective` считает строка реплики (единое
        # правило `override → рекомендация → эмоция`), поэтому карточка не
        # досчитывает маршрут сама, а показывает тот же ответ, что получит резолвер.
        "prosody": {
            "profile": replica["prosody_profile"],
            "profile_title": emotions.emotion_title(replica["prosody_profile"]),
            "intensity": replica["prosody_intensity"],
            "pace": replica["prosody_pace"],
            "confidence": replica["prosody_confidence"],
            # `override` — не второе поле, а то же `emotion_override`: ручной выбор
            # пользователя один и задаёт и эмоцию, и интонацию. Дублируется он здесь
            # потому, что дропдаун читает блок просодии целиком, и брать выбранное
            # значение из соседнего блока значило бы держать один факт в двух местах
            # сборки ответа.
            "override": replica["emotion_override"],
            "effective": replica["prosody_effective"],
            "effective_title": emotions.emotion_title(replica["prosody_effective"]),
            "source": _emotion_source(project),
            "dialogue_act": replica["dialogue_act"],
            "context_dependency": replica["context_dependency"],
        },
        # Что реально ушло в движок последним синтезом этой реплики.
        "reference": {
            "profile_id": replica["reference_profile_id"],
            "profile_key": replica["reference_profile_key"],
            "emotion": replica["reference_emotion"],
            "fallback_used": replica["reference_fallback_used"],
            "fallback_reason": replica["reference_fallback_reason"],
        },
    }


def _project_payload(project: dict) -> dict:
    """Проект целиком, но реплики — в форме карточек редактора."""
    voices: dict = {}
    return {
        **project,
        "speakers": _speakers_payload(project, voices),
        "replicas": [
            _replica_payload(project, int(replica["index"]), voices)
            for replica in project["replicas"]
        ],
    }


def _replica_render_settings(project: dict) -> RenderSettings:
    """Настройки сборки, сохранённые в проекте, — без правок из запроса.

    Пересинтез одной реплики должен звучать так же, как её соседи в последнем
    рендере, поэтому берутся именно сохранённые настройки, а не дефолты.
    """
    settings, _ = _resolved_render_settings(project, ProjectRenderRequest())
    return settings


def _timeline_payload(project: dict) -> dict:
    """Таймлайн проекта: границы реплик по реальным длительностям активных take'ов.

    Ничего не синтезирует и не меняет: длительности уже лежат в базе вместе с
    take'ами, а границы считаются на каждый запрос (`backend/timeline.py`). Так
    замена take пересчитывает хвост сама собой — хранить start/end в базе значило
    бы держать вторую правду, которая разойдётся с собранным файлом.

    Настройки берутся сохранённые в проекте (`_replica_render_settings`): ровно
    те, которыми будет собран файл, а не дефолты. Сегменты — карточки реплик в
    той же форме, что у `GET /api/projects/{id}`: инспектор таймлайна переиспользует
    карточку реплики, а не собирает её заново.
    """
    voices: dict = {}
    render = _replica_render_settings(project)
    timings = timeline.replica_timings(
        project["replicas"],
        render,
        speakers=timeline.speaker_pause_overrides(project["speakers"]),
    )
    return {
        "project_id": project["id"],
        **timeline.timeline_view(
            [
                {
                    "key": speaker["key"],
                    "label": speaker.get("label") or speaker["key"],
                    "voice_id": speaker.get("voice_id") or "",
                    "voice_name": _voice_name(speaker.get("voice_id"), voices),
                }
                for speaker in project["speakers"]
            ],
            lambda index: _replica_payload(project, index, voices),
            timings,
            render,
            timeline.timeline_duration(timings),
        ),
    }


def _voice_name(voice_id: str | None, voices: dict) -> str:
    """Имя голоса для дорожки спикера; пустой голос — пустая подпись.

    Через `_resolved_voice` (то же хранилище, что у движка и настроек реплики):
    читать `voices.json` своим способом означало бы, что «не выбран» на таймлайне
    выглядит по-разному при разных путях к голосу.
    """
    voice = _resolved_voice(str(voice_id or ""), voices)
    return voice.name if voice is not None else ""


@router.post("/api/projects", status_code=201)
async def create_project(payload: ProjectCreateRequest) -> dict:
    try:
        project = get_projects_store().create_project(
            name=payload.name,
            source_text=payload.source_text,
            mode=payload.mode,
            render_settings=payload.render_settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _project_payload(project)


@router.get("/api/projects")
async def list_projects() -> dict:
    return {"projects": get_projects_store().list_projects()}


@router.get("/api/projects/{project_id}")
async def get_project(project_id: str) -> dict:
    return _project_payload(_project_or_404(project_id))


@router.patch("/api/projects/{project_id}")
async def update_project(project_id: str, payload: ProjectUpdateRequest) -> dict:
    """Частично обновляет проект: спикеры и настройки — одним запросом."""
    fields = payload.model_dump(exclude_unset=True, exclude={"speakers"})
    speakers = (
        None
        if payload.speakers is None
        else {key: item.model_dump() for key, item in payload.speakers.items()}
    )
    try:
        project = get_projects_store().update_project(project_id, speakers=speakers, **fields)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Проект не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _project_payload(project)


@router.get("/api/projects/{project_id}/timeline")
async def project_timeline(project_id: str) -> dict:
    """Таймлайн проекта: где какая реплика звучит, по реальным длительностям take'ов.

    Только чтение: ни синтеза, ни записи. Границы считаются при каждом запросе,
    поэтому замена take (или выбор другого take) сразу пересчитывает хвост — в
    ответе видно и новые границы, и новый активный take каждого сегмента.
    """
    return _timeline_payload(_project_or_404(project_id))


@router.delete("/api/projects/{project_id}")
async def delete_project(project_id: str) -> dict:
    if not get_projects_store().delete_project(project_id):
        raise HTTPException(status_code=404, detail="Проект не найден")
    return {"deleted": project_id}


@router.post("/api/projects/{project_id}/parse")
async def parse_project(project_id: str, payload: ProjectParseRequest | None = None) -> dict:
    """Разбирает исходный текст проекта в реплики и сохраняет их."""
    strategy = payload.chunk_strategy if payload else None
    try:
        project = get_projects_store().parse_project(project_id, strategy)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Проект не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _project_payload(project)


def _not_ready_detail(status: str, error: str | None) -> str:
    """Объяснение, почему синтез запрещён: состояние и что с этим делать.

    409 без причины («нельзя, и всё») заставлял бы гадать, чего не хватает.
    Причина устаревания лежит в `analysis_error` и называется здесь дословно.
    """
    reason = {
        config.PROJECT_ANALYSIS_RAW: "текст ещё не подготовлен",
        config.PROJECT_ANALYSIS_ANALYZING: "анализ идёт",
        config.PROJECT_ANALYSIS_NEEDS_REVIEW: "найдены слова, требующие подтверждения",
        config.PROJECT_ANALYSIS_ERROR: "анализ не удался",
    }.get(status, status)
    detail = f"Проект не подготовлен к синтезу: {reason}."
    if error:
        detail += f" Причина: {error}."
    if status == config.PROJECT_ANALYSIS_NEEDS_REVIEW:
        detail += " Подтвердите или отклоните найденные слова в панели предложений."
    elif status != config.PROJECT_ANALYSIS_ANALYZING:
        detail += " Запустите анализ диалога."
    return detail


def _rules_for_project(project_id: str):
    """Правила словаря произношения для проекта — единственная точка слияния.

    Правила берутся **целиком, включая выключенные**: применение само пропускает
    выключенные (`compile_rules`), а вот проверке «слово уже покрыто» они нужны —
    это память об отклонённом предложении. Без них отклонённое слово возвращалось
    бы в панель предложений на каждом анализе.

    Словарь уровня проекта идёт первым слоем: приоритет «проект → глобальный →
    автоматика». Слияние живёт в одном месте (`pronunciation.rules_for`): анализ,
    preview и рендер должны видеть одни и те же правила, иначе подготовленный
    текст разойдётся с тем, что уходит в модель.
    """
    return get_pronunciation_store().rules_for(project_id, include_disabled=True)


def _replica_speaker(project: dict, replica: dict) -> dict | None:
    """Строка спикера реплики — по ней видно наследуемый голос и его правки."""
    return next((item for item in project["speakers"] if item["key"] == replica["speaker"]), None)


def _effective_voice(project: dict, replica: dict, voices: dict) -> Voice | None:
    """Голос реплики тем же путём, что у синтеза: свой голос важнее голоса спикера."""
    speaker = _replica_speaker(project, replica)
    voice_id = str(replica.get("voice_id") or (speaker or {}).get("voice_id") or "")
    return _resolved_voice(voice_id, voices)


def _invalidate_for_rule(rule: PronunciationRule, *, project_id: str | None) -> list[dict]:
    """Помечает реплики, которых коснулось правило словаря.

    Правило меняет текст, который уходит в модель, поэтому подготовленные реплики
    с этим словом устарели — иначе рендер молча возьмёт текст, собранный по
    прежнему словарю. Выключенное правило (отклонённое предложение) не меняет
    ничего и подготовку не сбрасывает.

    Проверяются только проекты, которых правило может касаться: проектное — один,
    глобальное — все. Отбор идёт тем же шаблоном, что и замена (`compile_rule`),
    а не «похожим» поиском подстроки.
    """
    if not rule.enabled:
        return []
    compiled = compile_rule(rule)
    if compiled is None:
        return []
    store = get_projects_store()
    ids = [project_id] if project_id else [item["id"] for item in store.list_projects()]
    affected: list[dict] = []
    for current in ids:
        if current is None:
            continue
        project = store.get_project(current)
        if project is None:
            continue
        hits = [
            int(replica["index"])
            for replica in project["replicas"]
            if compiled.pattern.search(replica["text"] or "") is not None
        ]
        if not hits:
            continue
        store.invalidate_analysis(
            current,
            indexes=hits,
            reason=f"изменён словарь произношения: правило «{rule.source}»",
        )
        affected.append({"project_id": current, "indexes": hits})
    if affected:
        logger.info(
            "Словарь: правило «%s» устарело подготовку в %s проектах",
            rule.source,
            len(affected),
        )
    return affected


# Последний отчёт прохода LLM по проекту: интерфейсу нужно не только состояние
# («что сейчас»), но и результат запуска («сколько вызовов, что упало»).
_last_llm_report: dict = {}


def _llm_analyzer_for(project_id: str):
    """LLM-проход по проекту с кешем из базы: один объект на вызов анализа.

    Кеш подключается функциями стора, а не SQL внутри анализатора: транзакции живут
    в одном месте (`store`), а планировка «что и когда считать» — здесь.
    """
    store = get_projects_store()

    def lookup(index: int, key) -> "llm_analyzer.ReplicaAnalysis | None":
        """Действительный разбор из кеша или None.

        Кеш возвращает не только разбор, но и причину отказа (`CacheLookup`):
        причина нужна интерфейсу, а интегратору — только сам разбор.
        """
        found = store.lookup_llm_analysis(project_id, index, key)
        return found.analysis if found.hit else None

    return llm_integration.ProjectLlmAnalyzer(
        analyzer=llm_analyzer.get_analyzer(),
        scheduler=llm_scheduler.get_scheduler(),
        lookup=lookup,
        save=lambda index, analysis: store.save_llm_analysis(project_id, index, analysis),
    )


def _analyze_project(project: dict, indexes: list[int] | None, auto_accent: bool | None):
    """Готовит реплики проекта каноническим проходом — без синтеза и моделей.

    Голоса и настройки разрешаются теми же хелперами, что у рендера, правила
    словаря берутся из единственной точки слияния, а стадии считает
    `project_analysis.prepare_replica` (та же `preview_text`, что и у панели
    «Что услышит модель»). Поэтому подготовленный текст не может разойтись с тем,
    что уйдёт в модель, а модели синтеза здесь не поднимаются вовсе.
    """
    speakers = _project_speakers(project)
    voices: dict = {}
    rules = _rules_for_project(project["id"])
    enabled = bool(
        auto_accent
        if auto_accent is not None
        else project["render_settings"].get("auto_accent", True)
    )
    wanted = None if indexes is None else {int(index) for index in indexes}
    selected = [row for row in project["replicas"] if wanted is None or int(row["index"]) in wanted]

    # LLM-проход идёт по той же выборке реплик, что и подготовка: если пользователь
    # пересчитывает одну реплику, модель читает контекст соседей, но разбор
    # сохраняется только для выбранных.
    llm_outcome = None
    if llm_analyzer.get_analyzer().settings.enabled:
        llm_outcome = _llm_analyzer_for(project["id"]).run(
            project_id=project["id"],
            replicas=[
                {
                    "index": int(row["index"]),
                    "text": row["text"],
                    "replica_id": int(row["id"]),
                    # Кто говорит — часть сцены: без этого модель не отличит
                    # вопрос от ответа, а «Правда?» прочитает вне диалога (§7).
                    "speaker": str(row.get("speaker") or ""),
                }
                for row in selected
            ],
            rules=rules,
            # Реплики проекта — это диалог: модель читает сцену окном и отвечает
            # разбором на каждую реплику окна одним запросом (§6, §7).
            scene=True,
        )
        get_projects_store().set_llm_analysis_state(
            project["id"],
            status=llm_outcome.status,
            model_tag=llm_outcome.model_tag,
            error=llm_outcome.error or llm_outcome.blocked_reason,
        )
        # Отчёт прохода (вызовы, кеш, время, неудачные реплики) — рядом со сводкой:
        # без него «FAILED» не объясняет, что именно случилось.
        _last_llm_report[project["id"]] = llm_outcome.to_dict()
    else:
        # Выключенный анализатор — это тоже состояние проекта, а не отсутствие поля:
        # интерфейс должен сказать «выкл», а не «неизвестно».
        get_projects_store().set_llm_analysis_state(
            project["id"], status=llm_analyzer.STATUS_DISABLED
        )
    # Эмоция реплики переносится в данные проекта до подготовки текста: она не
    # влияет ни на одну стадию текста, но нужна карточке и рендеру (UPDATE 2 §6).
    _apply_emotions(project["id"], selected, llm_outcome)

    preparations = []
    for row in selected:
        index = int(row["index"])
        replica = Replica(
            voice=row["speaker"],
            text=row["text"],
            line_number=index + 1,
            overrides=row["overrides"],
            voice_id=row["voice_override"],
        )
        voice = _effective_voice(project, row, voices)
        speaker = speakers.get(row["speaker"]) or SpeakerSettings()
        preparation = project_analysis.prepare_replica(
            replica, speaker, voice, index=index, rules=rules, auto_accent=enabled
        )
        if llm_outcome is not None and index in llm_outcome.analyses:
            # Кандидаты LLM добавляются к детерминированным, но стадии текста не
            # трогаются: модель ничего не применяет, только предлагает.
            candidates = llm_integration.llm_candidates(
                llm_outcome.analyses[index],
                replica_index=index,
                preparation=preparation,
                # Правила передаются целиком (включая выключенные): выключенное
                # правило — память об отклонённом предложении, и предлагать это
                # слово снова значило бы спрашивать одно и то же по кругу.
                rules=rules,
            )
            preparation = llm_integration.merge_preparation_candidates(preparation, candidates)
        preparations.append(preparation)
    return project_analysis.summarize(preparations)


@router.post("/api/projects/{project_id}/analyze")
async def analyze_project(project_id: str, payload: ProjectAnalyzeRequest | None = None) -> dict:
    """Обязательная подготовка диалога: разбор (если нужно) и анализ реплик.

    Рендер без этого шага запрещён (см. `render_project`): сначала текст должен
    стать подготовленным, а найденные неоднозначные слова — подтверждёнными или
    отклонёнными. Разбор делается только когда реплик ещё нет или когда об этом
    попросили явно, чтобы анализ не переписывал уже разобранный диалог.
    """
    payload = payload or ProjectAnalyzeRequest()
    project = _project_or_404(project_id)

    if payload.parse or not project["replicas"]:
        try:
            project = get_projects_store().parse_project(project_id, payload.chunk_strategy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not project["replicas"]:
        raise HTTPException(
            status_code=400,
            detail="Текст не даёт ни одной реплики — вставьте диалог хотя бы из одной фразы",
        )

    known = {int(row["index"]) for row in project["replicas"]}
    if payload.indexes is not None:
        if not payload.indexes:
            raise HTTPException(status_code=400, detail="Список реплик пуст")
        unknown = sorted({int(index) for index in payload.indexes} - known)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Нет таких реплик: {', '.join(str(item + 1) for item in unknown)}."
                f" В проекте {len(known)} реплик",
            )

    get_projects_store().mark_analysis_started(project_id)
    started = time.monotonic()
    try:
        summary = await asyncio.to_thread(
            _analyze_project, project, payload.indexes, payload.auto_accent
        )
    except Exception as exc:  # состояние проекта важнее текста ошибки
        get_projects_store().update_project(
            project_id,
            analysis_status=config.PROJECT_ANALYSIS_ERROR,
            analysis_error=f"{type(exc).__name__}: {exc}",
        )
        raise HTTPException(status_code=500, detail=f"Анализ не удался: {exc}") from exc
    summary.seconds = time.monotonic() - started
    saved = get_projects_store().save_analysis(project_id, summary)

    response = summary.to_dict()
    response.update(
        {
            "project_id": project_id,
            "analysis_version": saved["analysis_version"],
            "analysis_error": saved["analysis_error"],
            "updated_replicas": [item.index for item in summary.replicas],
            "speakers": _speakers_payload(saved, {}),
        }
    )
    return response


def _apply_emotions(project_id: str, selected: list[dict], llm_outcome) -> None:
    """Переносит эмоцию в данные реплик: от LLM, а без неё — детерминированно.

    Эмоция — **предложение**, а не правка текста: она выбирает референс, и ручной
    выбор пользователя (`emotion_override`) здесь не трогается никогда (§5, §11).
    Когда LLM выключена или ответила без эмоции, работает безопасная эвристика по
    самому тексту: приложение обязано продолжать работать без модели (§6), а
    подпись «Авто → Вопрос» должна быть честной — источник виден в API
    (`emotion.source`).
    """
    store = get_projects_store()
    detected: dict[int, dict] = {}
    if llm_outcome is not None:
        try:
            detected = llm_integration.replica_emotions(store.llm_analyses(project_id))
        except Exception as exc:  # noqa: BLE001 — эмоция вторична по отношению к тексту
            logger.warning("Проект %s: эмоции из разборов не прочитаны (%s)", project_id, exc)
    for row in selected:
        index = int(row["index"])
        found = detected.get(index)
        if found is not None:
            store.set_replica_emotion(
                project_id,
                index,
                detected=str(found.get("emotion") or ""),
                confidence=float(found.get("confidence") or 0.0),
                dialogue_act=str(found.get("dialogue_act") or ""),
                context_dependency=str(found.get("context_dependency") or ""),
                # Просодия едет вместе с эмоцией: рекомендованный записываемый
                # профиль, темп и интенсивность — из того же ответа модели (§8).
                prosody=found.get("prosody") or {},
            )
            continue
        guess = emotions.heuristic_emotion(row["text"])
        store.set_replica_emotion(
            project_id,
            index,
            detected=guess.emotion,
            confidence=guess.confidence,
            dialogue_act=guess.reason,
            context_dependency="",
        )


def _llm_candidates_of(project: dict) -> list[dict]:
    """Кандидаты LLM из сохранённой подготовки: отдельный список для review."""
    return [
        {**candidate, "replica_index": int(row["index"])}
        for row in project["replicas"]
        for candidate in (row.get("pronunciation_candidates") or [])
        if candidate.get("source") == llm_integration.LLM_SOURCE
    ]


@router.get("/api/projects/{project_id}/linguistic-analysis")
async def project_linguistic_analysis(project_id: str) -> dict:
    """Состояние лингвистического анализа LLM: только чтение, без запуска модели.

    Отдаёт подстатус (§12), модель, причину отказа и кандидатов с пометкой
    согласия/конфликта с детерминированным слоем. Интерфейсу этого достаточно, чтобы
    показать блок «Лингвистический анализ» и объяснить, почему рендер ждёт.
    """
    project = _project_or_404(project_id)
    analyzer = llm_analyzer.get_analyzer()
    candidates = _llm_candidates_of(project)
    # Причины неудачных разборов лежат в таблице разборов: без них состояние
    # «FAILED» не объясняет, что именно случилось с репликой.
    failed = [
        {"replica_index": int(row["replica_index"]), "error": row["error"] or "разбор не удался"}
        for row in get_projects_store().llm_analyses(project_id)
        if row["status"] == llm_analyzer.STATUS_FAILED
    ]
    return {
        "project_id": project_id,
        "status": project.get("llm_analysis_status") or llm_analyzer.STATUS_DISABLED,
        "model": project.get("llm_analysis_model") or "",
        "error": project.get("llm_analysis_error") or "",
        "updated_at": project.get("llm_analysis_updated_at"),
        "enabled": analyzer.settings.enabled,
        "required_for_render": analyzer.settings.required_for_render,
        "primary_model": analyzer.settings.primary_model,
        "fallback_model": analyzer.settings.fallback_model,
        "prompt_version": analyzer.prompt.version,
        "schema_version": llm_schemas.SCHEMA_VERSION,
        "candidates_total": len(candidates),
        "needs_review_total": sum(1 for item in candidates if item.get("needs_review")),
        "conflicts_total": sum(
            1 for item in candidates if item.get("agreement") == llm_integration.AGREEMENT_CONFLICT
        ),
        "candidates": candidates,
        "replicas_failed": len(failed),
        "failed": failed[:20],
        "run": _last_llm_report.get(project_id) or {},
    }


@router.post("/api/projects/{project_id}/linguistic-analysis")
async def run_project_linguistic_analysis(
    project_id: str, payload: ProjectAnalyzeRequest | None = None
) -> dict:
    """Запускает лингвистический анализ проекта.

    Это **тот же** канонический проход, что и `/analyze` (детерминированная
    подготовка + LLM-разбор в одном месте): отдельный «второй pipeline» для LLM
    запрещён постановкой, и разойдись они — модель анализировала бы не тот текст,
    который уходит в синтез.
    """
    response = await analyze_project(project_id, payload)
    # Состояние — что сейчас в проекте (включая отчёт последнего прохода).
    response["llm"] = await project_linguistic_analysis(project_id)
    return response


@router.get("/api/projects/{project_id}/analysis")
async def project_analysis_state(project_id: str) -> dict:
    """Состояние подготовки проекта без пересчёта: что готово, что требует решения.

    Только чтение. Интерфейсу это нужно, чтобы показать статус и объяснить, почему
    кнопка генерации недоступна, не запуская анализ заново.
    """
    project = _project_or_404(project_id)
    replicas = project["replicas"]
    candidates = [
        {**candidate, "replica_index": int(row["index"])}
        for row in replicas
        for candidate in (row.get("pronunciation_candidates") or [])
    ]
    llm_candidates = _llm_candidates_of(project)
    return {
        "project_id": project_id,
        "status": project["analysis_status"],
        "analysis_version": project["analysis_version"],
        "analysis_error": project["analysis_error"],
        "llm_status": project.get("llm_analysis_status") or llm_analyzer.STATUS_DISABLED,
        "llm_model": project.get("llm_analysis_model") or "",
        "llm_error": project.get("llm_analysis_error") or "",
        "llm_candidates_total": len(llm_candidates),
        "llm_needs_review_total": sum(1 for item in llm_candidates if item.get("needs_review")),
        "analysis_started_at": project["analysis_started_at"],
        "analysis_finished_at": project["analysis_finished_at"],
        "replicas_total": len(replicas),
        "replicas_done": sum(1 for row in replicas if row["analysis_status"] == "done"),
        "replicas_pending": sum(1 for row in replicas if row["analysis_status"] == "pending"),
        "replicas_error": sum(1 for row in replicas if row["analysis_status"] == "error"),
        "candidates_total": len(candidates),
        "candidates": candidates,
        "warnings": [
            {
                "replica_index": int(row["index"]),
                "kind": "accents_unsupported",
                "text": (
                    f"Реплика {int(row['index']) + 1}: движок «{row.get('engine') or '—'}» "
                    "не поддерживает ударения — текст уйдёт без разметки"
                ),
            }
            for row in replicas
            if row["analysis_status"] == "done"
            and row.get("auto_accent")
            and not row.get("supports_accents")
        ],
    }


@router.post("/api/projects/{project_id}/render", status_code=202)
async def render_project(project_id: str, payload: ProjectRenderRequest | None = None) -> dict:
    """Ставит в очередь рендер проекта сохранёнными репликами и голосами.

    Синтез возможен только по подготовленному тексту: сначала анализ, потом звук.
    Проверка состояния стоит здесь, на сервере, а не только на погашенной кнопке в
    интерфейсе — иначе прямой вызов API обходил бы обязательную подготовку.
    """
    payload = payload or ProjectRenderRequest()
    project = _project_or_404(project_id)
    if not project["replicas"]:
        raise HTTPException(
            status_code=400, detail="В проекте нет реплик — сначала разберите текст"
        )

    # Порядок проверок: сначала то, что пользователь может исправить сразу
    # («не назначен голос»), и только потом состояние подготовки. Иначе на проекте
    # без голосов он получил бы «анализ не удался» вместо точной причины.
    speakers = _project_speakers(project)
    missing = sorted(
        key
        for key in {replica["speaker"] for replica in project["replicas"]}
        if not speakers.get(key) or not speakers[key].voice_id
    )
    if missing:
        names = ", ".join(f"«{key}»" for key in missing)
        raise HTTPException(status_code=400, detail=f"Не назначен голос для: {names}")

    analyzer = llm_analyzer.get_analyzer()
    if analyzer.settings.enabled and analyzer.settings.required_for_render:
        llm_status = project.get("llm_analysis_status") or llm_analyzer.STATUS_DISABLED
        if llm_status != llm_analyzer.STATUS_READY:
            # Никакого тихого перехода в детерминированный режим: проект настроен на
            # обязательный анализ, значит пользователь должен увидеть причину и
            # решить её (повторить анализ или разобрать предложения).
            raise HTTPException(
                status_code=409,
                detail=(
                    "Лингвистический анализ обязателен перед рендером, "
                    f"но его состояние — {llm_status}. " + (project.get("llm_analysis_error") or "")
                ).strip(),
            )

    status = project["analysis_status"]
    if status != config.PROJECT_ANALYSIS_READY:
        raise HTTPException(
            status_code=409,
            detail=_not_ready_detail(status, project["analysis_error"]),
        )

    settings, remembered = _resolved_render_settings(project, payload)
    # Контракт рендера проекта: текст берётся из сохранённой подготовки, а не
    # считается заново. Пайплайн сверит это сам и откажется синтезировать реплику
    # без `final_text` (см. `RenderSettings.require_prepared`).
    settings.require_prepared = True
    get_projects_store().update_project(project_id, render_settings=remembered)

    job_payload = JobPayload(
        replicas=[
            Replica(
                voice=replica["speaker"],
                text=replica["text"],
                line_number=index + 1,
                overrides=replica["overrides"],
                # Свой голос реплики: NULL в базе — «как у спикера».
                voice_id=replica["voice_override"],
                # Ровно тот текст, который пользователь видел и подтверждал.
                final_text=replica["final_text"],
                # Эмоция реплики: распознанная и/или выбранная руками. В текст она
                # не попадает — только в выбор референса (UPDATE 2 §4, §10).
                emotion_detected=replica["emotion_detected"],
                emotion_override=replica["emotion_override"],
                reference_profile_id=replica["reference_profile_id"],
                # Рекомендация просодии из анализа (UPDATE 3 §24): вместе с эмоцией
                # она решает, какой профиль уйдёт резолверу. Тоже метаданные.
                **_prosody_metadata(replica),
            )
            for index, replica in enumerate(project["replicas"])
        ],
        speakers=speakers,
        settings=settings,
        project_id=project_id,
    )
    try:
        priority = PRIORITY_BACKGROUND if payload.background else PRIORITY_RENDER
        job = deps.get_queue().submit(job_payload, priority=priority)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    get_projects_store().set_project_status(project_id, config.PROJECT_STATUS_RENDERING, job.id)
    return {"job_id": job.id, "status": job.status.value, "total_replicas": job.total_replicas}


@router.patch("/api/projects/{project_id}/replicas/{index}")
async def update_replica(project_id: str, index: int, payload: ReplicaUpdateRequest) -> dict:
    """Правит одну реплику: голос, отдельные параметры или сброс правок.

    Отсутствие поля и `null` — разные вещи: непришедшее значит «не трогать», а
    `null` — «вернуть наследуемое у спикера». Поэтому смотрим на `exclude_unset`,
    а не на значения: иначе карточка не смогла бы отличить «сбросить скорость»
    от «скорость не меняли».
    """
    fields = payload.model_dump(exclude_unset=True)
    try:
        project = get_projects_store().patch_replica(
            project_id,
            index,
            voice_id=fields.get("voice_id", UNSET),
            overrides=fields.get("overrides"),
            reset_overrides=bool(fields.get("reset_overrides")),
            # Правка текста устаревает подготовку именно этой реплики: остальные
            # остаются подготовленными, и пересчитывать их незачем.
            text=fields.get("text", UNSET),
            # Эмоция правится без пересчёта текста (§11): она меняет только
            # референс, и `null` здесь означает «Авто», а не «не трогать».
            emotion_override=fields.get("emotion_override", UNSET),
            reference_profile_id=fields.get("reference_profile_id", UNSET),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Реплика не найдена") from exc
    return {"project_id": project_id, "replica": _replica_payload(project, index)}


class ReplicaRegenerateRequest(BaseModel):
    """Чем можно поменять пересинтез одной реплики (UPDATE 2 §12).

    Эмоция и явный профиль — то, что пользователь имеет право поменять перед
    повторной генерацией. Текст и произношение сюда не входят: подтверждённые
    слова и смысл реплики пересинтез не меняет (§23).
    """

    emotion_override: str | None = None
    reference_profile_id: str | None = None


@router.post("/api/projects/{project_id}/replicas/{index}/regenerate", status_code=202)
async def regenerate_project_replica(
    project_id: str, index: int, payload: ReplicaRegenerateRequest | None = None
) -> dict:
    """Пересинтезирует одну реплику проекта — остальные не трогаются.

    Результат сохраняется вариантом реплики и становится активным: прежнее
    звучание остаётся доступным, и сравнить две версии можно на слух. Эмоцию
    можно сменить тем же запросом — она применяется до синтеза, а не после.
    """
    payload = payload or ReplicaRegenerateRequest()
    project = _project_or_404(project_id)
    if payload.emotion_override is not None or payload.reference_profile_id is not None:
        try:
            project = get_projects_store().patch_replica(
                project_id,
                index,
                emotion_override=(
                    UNSET if payload.emotion_override is None else payload.emotion_override
                ),
                reference_profile_id=(
                    UNSET if payload.reference_profile_id is None else payload.reference_profile_id
                ),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Реплика не найдена") from exc
    replica = _replica_or_404(project, index)
    if not replica["voice_id"]:
        raise HTTPException(status_code=400, detail=f"Не назначен голос для «{replica['label']}»")
    # Пересинтез берёт тот же сохранённый текст: если реплику правили и подготовка
    # устарела, сначала нужен анализ — иначе в модель ушёл бы старый текст.
    if replica["analysis_status"] != config.REPLICA_ANALYSIS_DONE:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Реплика {index + 1} не подготовлена "
                f"({replica['analysis_error'] or 'нужен анализ'}). "
                "Запустите анализ диалога."
            ),
        )
    try:
        job = deps.get_queue().submit_project_take(
            project_id=project_id,
            index=index,
            replica=Replica(
                voice=replica["speaker"],
                text=replica["text"],
                line_number=index + 1,
                overrides=replica["overrides"],
                voice_id=replica["voice_override"],
                final_text=replica["final_text"],
                emotion_detected=replica["emotion_detected"],
                emotion_override=replica["emotion_override"],
                reference_profile_id=replica["reference_profile_id"],
                # Рекомендация просодии: перегенерация обязана попасть в тот же
                # профиль, что и первая сборка (UPDATE 3 §24, §29).
                **_prosody_metadata(replica),
            ),
            speakers=_project_speakers(project),
            settings=_replica_render_settings(project),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"job_id": job.id, "index": index, "status": job.status.value}


@router.post("/api/projects/{project_id}/replicas/{index}/takes/{take_id}")
async def select_project_take(project_id: str, index: int, take_id: int) -> dict:
    """Ставит выбранный вариант активным — без повторного синтеза.

    Вариант — это готовое аудио: выбор между ними должен быть мгновенным, иначе
    сравнение двух версий на слух превращается в ожидание модели.
    """
    try:
        project = get_projects_store().select_take(project_id, index, take_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Вариант реплики не найден") from exc
    return {"project_id": project_id, "replica": _replica_payload(project, index)}


@router.get("/api/projects/{project_id}/replicas/{index}/takes/{take_id}/audio")
async def project_take_audio(project_id: str, index: int, take_id: int) -> FileResponse:
    """Отдаёт файл варианта реплики — для прослушивания и сравнения на слух."""
    take = get_projects_store().get_take(project_id, index, take_id)
    if take is None:
        raise HTTPException(status_code=404, detail="Вариант реплики не найден")
    path = Path(take["audio_path"])
    if not path.exists():
        raise HTTPException(status_code=410, detail="Файл варианта удалён")
    # Варианты всегда wav: они служат для сравнения, а не для выдачи пользователю.
    return FileResponse(path, media_type="audio/wav")
