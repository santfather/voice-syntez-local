"""Роуты словаря произношения и предпросмотра «что услышит модель»."""

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import (
    audio_pipeline,
    config,
)
from ..accentizer import Accentizer
from ..db.store import get_projects_store
from ..engines.base import (
    ENGINE_INFOS,
    EngineInfo,
)
from ..pronunciation import PronunciationConflict
from ..pronunciation import get_store as get_pronunciation_store
from ..pronunciation_suggest import build_suggestions
from ..text_normalization import PronunciationRule, normalize_stages
from .projects import (
    _analyze_project,
    _invalidate_for_rule,
    _project_or_404,
    _replica_or_404,
    _resolved_voice,
    project_analysis_state,
)

router = APIRouter()


class PronunciationEntryRequest(BaseModel):
    """Новое правило словаря произношения.

    Повторное добавление того же источника (с тем же режимом регистра) обновляет
    правило: пользователь, дважды отправивший форму, ждёт исправленную замену, а не
    409. Так же ведёт себя и импорт словаря из внешнего скрипта.
    """

    source: str
    target: str
    case_sensitive: bool = False
    whole_word: bool = True
    enabled: bool = True
    note: str = ""
    # Словарь уровня проекта: правило действует только в нём и важнее глобального.
    # Без поля правило становится общим — как и было до появления области.
    project_id: str | None = None


class PronunciationUpdateRequest(BaseModel):
    """Правка правила: непришедшее поле значит «не трогать»."""

    source: str | None = None
    target: str | None = None
    case_sensitive: bool | None = None
    whole_word: bool | None = None
    enabled: bool | None = None
    note: str | None = None


class ProjectReviewRequest(BaseModel):
    """Решение по предложенному слову: принять (в проект или глобально) или пропустить.

    Область — часть решения, а не деталь: омограф в конкретном диалоге почти
    всегда надо фиксировать **для проекта**, иначе правило уедет во все будущие
    тексты и сломает там другое чтение. `global` оставлен для терминов и брендов,
    которые читаются одинаково везде.
    """

    source: str
    target: str = ""
    scope: Literal["project", "global"] = "project"
    enabled: bool = True
    replica_index: int | None = None
    note: str = ""


class PronunciationPreviewRequest(BaseModel):
    """Проверка текста словарём. `engine` необязателен и не поднимает модель."""

    text: str
    engine: str | None = None


class PronunciationSuggestionsRequest(BaseModel):
    """Поиск кандидатов в словарь. `engine` необязателен и не поднимает TTS-модель."""

    text: str
    engine: str | None = None


class TextPreviewRequest(BaseModel):
    """Что услышит модель: текст и движок, по которым показать все стадии.

    Источник текста ровно один из двух, и это осознанно разные сценарии: панель
    «Что услышит модель» присылает произвольный `text`, а карточка реплики —
    `project_id` + `replica_index`, чтобы preview показывал текст и голос именно
    этой реплики, а не набранный заново. Движок разрешается по цепочке
    реплика → её голос → `voice_id` → `engine`; чем-то одним он должен
    определиться, иначе непонятно, ставить ли ударения.
    """

    text: str | None = None
    project_id: str | None = None
    replica_index: int | None = None
    voice_id: str | None = None
    engine: str | None = None
    auto_accent: bool = True


@router.get("/api/pronunciation")
async def list_pronunciation(project_id: str | None = None) -> dict:
    """Правила словаря целиком, включая выключенные: интерфейс показывает и их.

    С `project_id` отдаются правила проекта: у них приоритет над глобальными, и
    интерфейсу нужно показывать их отдельно, а не в общем списке.
    """
    entries = get_pronunciation_store().list_entries(project_id)
    return {"entries": entries, "count": len(entries), "project_id": project_id}


@router.post("/api/pronunciation", status_code=201)
async def create_pronunciation(payload: PronunciationEntryRequest) -> dict:
    """Добавляет правило; если источник уже есть — обновляет его, а не плодит дубли.

    Правило меняет текст, который уходит в модель, поэтому реплики с этим словом
    помечаются как требующие повторной подготовки: иначе рендер молча возьмёт
    текст, собранный по прежнему словарю.
    """
    if payload.project_id and get_projects_store().get_project(payload.project_id) is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    try:
        entry = get_pronunciation_store().create(
            source=payload.source,
            target=payload.target,
            case_sensitive=payload.case_sensitive,
            whole_word=payload.whole_word,
            enabled=payload.enabled,
            note=payload.note,
            project_id=payload.project_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    affected = _invalidate_for_rule(
        PronunciationRule(
            source=entry["source"],
            target=entry["target"],
            case_sensitive=entry["case_sensitive"],
            whole_word=entry["whole_word"],
            enabled=entry["enabled"],
        ),
        project_id=payload.project_id,
    )
    return {**entry, "affected": affected}


@router.post("/api/projects/{project_id}/pronunciation/review")
async def review_project_pronunciation(project_id: str, payload: ProjectReviewRequest) -> dict:
    """Решение по предложенному слову: принять (в проект или глобально) или пропустить.

    Отдельного хранилища у решений нет: принятое — обычное правило словаря (проекта
    или общего), пропущенное — выключенное правило. Поэтому после решения достаточно
    пересчитать затронутые реплики, и слово больше не появится в предложениях.
    """
    _project_or_404(project_id)
    if payload.replica_index is not None:
        _replica_or_404(_project_or_404(project_id), payload.replica_index)
    scope = project_id if payload.scope == "project" else None
    try:
        entry = get_pronunciation_store().create(
            source=payload.source,
            target=payload.target or payload.source,
            enabled=payload.enabled and bool(payload.target.strip()),
            note=payload.note
            or (
                "принято при подготовке диалога"
                if payload.target.strip()
                else "пропущено при подготовке диалога"
            ),
            project_id=scope,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    affected = _invalidate_for_rule(
        PronunciationRule(
            source=entry["source"],
            target=entry["target"],
            case_sensitive=entry["case_sensitive"],
            whole_word=entry["whole_word"],
            enabled=entry["enabled"],
        ),
        project_id=scope,
    )
    indexes = [payload.replica_index] if payload.replica_index is not None else None
    summary = await asyncio.to_thread(
        _analyze_project, get_projects_store().get_project(project_id), indexes, None
    )
    get_projects_store().save_analysis(project_id, summary)
    state = await project_analysis_state(project_id)
    return {"entry": entry, "affected": affected, "analysis": state}


@router.patch("/api/pronunciation/{entry_id}")
async def update_pronunciation(
    entry_id: int, payload: PronunciationUpdateRequest, project_id: str | None = None
) -> dict:
    """Меняет поля правила, в том числе `enabled`, не удаляя его из словаря.

    `project_id` в запросе выбирает словарь: правила проекта и глобальные живут в
    разных таблицах и могут иметь одинаковые идентификаторы.
    """
    try:
        entry = get_pronunciation_store().update(
            entry_id, project_id=project_id, **payload.model_dump(exclude_unset=True)
        )
        _invalidate_for_rule(
            PronunciationRule(
                source=entry["source"],
                target=entry["target"],
                case_sensitive=entry["case_sensitive"],
                whole_word=entry["whole_word"],
                enabled=entry["enabled"],
            ),
            project_id=project_id,
        )
        return entry
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Правило словаря не найдено") from exc
    except PronunciationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/pronunciation/{entry_id}")
async def delete_pronunciation(entry_id: int, project_id: str | None = None) -> dict:
    """Удаляет правило. `project_id` выбирает словарь — проектный или глобальный."""
    store = get_pronunciation_store()
    existing = store.get(entry_id, project_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Правило словаря не найдено")
    if not store.delete(entry_id, project_id=project_id):
        raise HTTPException(status_code=404, detail="Правило словаря не найдено")
    # Удаление возвращает текст к автоматическому чтению — это тоже изменение
    # подготовки. Правило берётся из снятой записи: после удаления его источник
    # искать уже негде, а реплики с этим словом надо пометить.
    affected = _invalidate_for_rule(
        PronunciationRule(
            source=existing["source"],
            target=existing["target"],
            case_sensitive=existing["case_sensitive"],
            whole_word=existing["whole_word"],
            enabled=True,
        ),
        project_id=project_id,
    )
    return {"deleted": entry_id, "affected": affected}


@router.post("/api/pronunciation/preview")
async def preview_pronunciation(payload: PronunciationPreviewRequest) -> dict:
    """Показывает стадии обработки текста: нормализация → «ё» → словарь → движок.

    Ничего не пишет в базу и не поднимает TTS-движок: `engine` нужен только для
    флага `supports_accents` из паспорта, а не для синтеза. `matches` — какие
    правила сработали и сколько раз, `yo` — текст после восстановления «ё».
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустой текст для проверки")
    if len(text) > config.MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_TEXT_CHARS} символов — сократите его",
        )
    supports_accents = True
    if payload.engine:
        info = ENGINE_INFOS.get(payload.engine)
        if info is None:
            known = ", ".join(sorted(ENGINE_INFOS))
            raise HTTPException(
                status_code=400,
                detail=f"Неизвестный движок: {payload.engine}. Доступны: {known}",
            )
        supports_accents = info.supports_accents

    entries = get_pronunciation_store().active_rules()
    stages = normalize_stages(text, entries, supports_accents=supports_accents)
    return {
        "original": text,
        "normalized": stages.normalized,
        "yo": stages.yo,
        "result": stages.result,
        "matches": stages.matches,
    }


@router.post("/api/pronunciation/suggestions")
async def suggest_pronunciation(payload: PronunciationSuggestionsRequest) -> dict:
    """Слова, которые стоит уточнить: ё-омографы, омографы ударения и редкие.

    Ничего не пишет и не синтезирует: TTS-движок не поднимается вовсе. RUAccent
    может подняться (он и есть один из источников кандидатов), но его недоступность
    не ошибка — источник просто пропускается. Подтверждение и отклонение идут через
    обычный `POST /api/pronunciation`: отдельного хранилища у предложений нет.
    """
    text = payload.text.strip()
    if not text:
        # Пустой текст — не ошибка: панель предложений просто ничего не показывает.
        return {"candidates": [], "considered": 0}
    if len(text) > config.MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_TEXT_CHARS} символов — сократите его",
        )
    supports_accents = True
    if payload.engine:
        info = ENGINE_INFOS.get(payload.engine)
        if info is None:
            known = ", ".join(sorted(ENGINE_INFOS))
            raise HTTPException(
                status_code=400,
                detail=f"Неизвестный движок: {payload.engine}. Доступны: {known}",
            )
        supports_accents = info.supports_accents

    # Правила берутся целиком, включая выключенные: отклонённое предложение должно
    # оставаться памятью, иначе то же слово вернётся в панель на новом тексте.
    rules = [
        PronunciationRule(
            source=row["source"],
            target=row["target"],
            case_sensitive=row["case_sensitive"],
            whole_word=row["whole_word"],
            enabled=row["enabled"],
        )
        for row in get_pronunciation_store().list_entries()
    ]
    report = await asyncio.to_thread(
        build_suggestions,
        text,
        rules=rules,
        supports_accents=supports_accents,
    )
    return report.to_dict()


def _preview_source(payload: TextPreviewRequest) -> tuple[str, str, EngineInfo]:
    """Разрешает текст и движок preview по цепочке из запроса.

    Возвращает текст, идентификатор движка и его паспорт. Цепочка ровно та же,
    что у синтеза реплики: реплика проекта → её голос (уже с учётом override) →
    `voice_id` из запроса → `engine`. Порядок здесь не формальность: если у
    реплики назначен F5, а в поле `engine` случайно остался XTTS, preview обязан
    показать F5 — иначе пользователь увидит текст без ударений, а услышит с ними.

    Ошибки — 400/404 с понятным русским текстом: preview дешёвый, и лучше
    отказать, чем молча показать «как для F5» чужой сценарий.

    Если пришли и `text`, и реплика, текст берётся из запроса, а голос — из
    реплики: панель может проверить произвольную фразу голосом конкретной строки,
    а карточка реплики просто не присылает `text` и получает и то, и другое.

    Длина ограничена строже, чем у рендера (`MAX_PREVIEW_CHARS`, а не
    `MAX_TEXT_CHARS`): стадии считает та же синхронная функция, что и синтез, а
    панель ждёт их глазами — 50 000 знаков здесь не «долгий запрос», а зависший
    интерфейс. Реплика проекта в этот предел укладывается всегда: её длину
    ограничивает `MAX_REPLICA_CHARS`.
    """
    if payload.replica_index is not None and not payload.project_id:
        raise HTTPException(status_code=400, detail="Для реплики проекта нужен project_id")
    if payload.project_id and payload.replica_index is None:
        raise HTTPException(
            status_code=400,
            detail="Укажите replica_index — preview показывает текст одной реплики",
        )

    replica_text = ""
    replica_voice_id = ""
    if payload.project_id:
        project = _project_or_404(payload.project_id)
        replica = _replica_or_404(project, payload.replica_index)
        replica_text = str(replica.get("text") or "")
        # `voice_id` реплики уже учитывает её собственный override (см. sync_voices).
        replica_voice_id = str(replica.get("voice_id") or "")

    text = payload.text if payload.text and payload.text.strip() else replica_text
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Пустой текст: введите текст или выберите непустую реплику проекта",
        )
    if len(text) > config.MAX_PREVIEW_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_PREVIEW_CHARS} символов — сократите его",
        )

    voices: dict = {}
    engine_id = ""
    replica_voice = _resolved_voice(replica_voice_id, voices) if replica_voice_id else None
    if replica_voice is not None:
        engine_id = replica_voice.engine
    elif payload.voice_id:
        voice = _resolved_voice(payload.voice_id, voices)
        if voice is None:
            raise HTTPException(status_code=404, detail=f"Голос не найден: {payload.voice_id}")
        engine_id = voice.engine

    if not engine_id:
        if not payload.engine:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Не удалось определить движок: укажите голос, engine "
                    "или реплику с назначенным голосом"
                ),
            )
        engine_id = payload.engine

    info = ENGINE_INFOS.get(engine_id)
    if info is None:
        known = ", ".join(sorted(ENGINE_INFOS))
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестный движок: {engine_id}. Доступны: {known}",
        )
    return text, engine_id, info


@router.post("/api/text/preview")
async def preview_text_stages(payload: TextPreviewRequest) -> dict:
    """Что услышит модель: все стадии preprocessing без единого вызова синтеза.

    Модель TTS здесь не поднимается: `supports_accents` берётся из паспорта
    (`ENGINE_INFOS`), а не из живого движка, — поэтому preview стоит миллисекунды и
    не занимает память моделью. RUAccent — исключение: он и есть предмет проверки,
    и поднимается ровно так же, как при синтезе, чтобы preview не обещал ударений,
    которых не будет.

    Отказ RUAccent не роняет запрос: возвращается 200, текст без ударений и явные
    `accentizer.state`/`accentizer.error`. Иначе «почему нет ударений» пришлось бы
    выяснять по логам, а preview — ровно то место, где это должно быть видно.

    Стадии и итог считает `audio_pipeline.preview_text` — та же функция, которой
    пользуется синтез. Ничего в базу не пишется, исходный текст не меняется.
    """
    text, engine_id, info = _preview_source(payload)
    stages = await asyncio.to_thread(
        audio_pipeline.preview_text,
        text,
        supports_accents=info.supports_accents,
        auto_accent=payload.auto_accent,
    )
    accentizer = Accentizer.instance()
    return {
        "original": stages.original,
        "normalized": stages.normalized,
        "yo": stages.yo,
        "dictionary": stages.dictionary,
        "accentized": stages.accentized,
        "final": stages.final,
        "matches": stages.matches,
        "engine": engine_id,
        "engine_label": info.label,
        "supports_accents": stages.supports_accents,
        "accents_applied": stages.accents_applied,
        "accentizer": {"state": accentizer.state, "error": accentizer.last_error},
    }
