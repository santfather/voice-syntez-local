"""Роуты библиотеки голосов: создание, референсы, анализ записи, сравнение движков."""

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import (
    audio_analysis,
    benchmark,
    config,
    emotions,
    engine_lifecycle,
    model_manager,
    transcribe,
)
from ..engines.base import ENGINE_INFOS
from ..llm import memory_policy as llm_memory
from ..llm import scheduler as llm_scheduler
from ..voices_store import ALLOWED_AUDIO_SUFFIXES, MAX_AUDIO_BYTES
from . import deps
from .schemas import QaMode

logger = logging.getLogger("tts.api.voices")
router = APIRouter()


def _seed_builtin_voices() -> int:
    """Заводит карточки встроенных голосов для движков, чьи файлы уже на диске.

    Карточке такого голоса запись не нужна вовсе (см. `EngineInfo.builtin_voices`):
    движок говорит своим встроенным голосом, и пользователю нечего ни записывать,
    ни подкладывать файлом. Заведение идемпотентно, поэтому зовётся и при старте,
    и перед выдачей списка голосов — тогда карточки появляются и сразу после
    скачивания модели, без отдельного шага.

    Ошибка здесь не отменяет список голосов: карточки — удобство, а не условие
    того, чтобы уже записанные голоса были видны.
    """
    available = [
        engine_id for engine_id in ENGINE_INFOS if model_manager.engine_available(engine_id)
    ]
    try:
        return deps.get_store().ensure_builtin_voices(available)
    except Exception as exc:  # noqa: BLE001 — список голосов важнее удобных карточек
        logger.error("Не удалось завести встроенные голоса движков: %s", exc)
        return 0


@router.get("/api/voices")
async def list_voices() -> dict:
    # Встроенные голоса движков заводятся до выдачи списка: они не требуют записи
    # и должны быть видны сразу — в том числе если модель скачали только что
    # (см. `_seed_builtin_voices`).
    await asyncio.to_thread(_seed_builtin_voices)
    return {"voices": [voice.to_dict() for voice in deps.get_store().list()]}


@router.post("/api/voices", status_code=201)
async def create_voice(
    name: str = Form(...),
    gender: str = Form("other"),
    ref_text: str = Form(""),
    verify_ref_text: bool = Form(True),
    engine: str = Form(""),
    denoise: bool = Form(False),
    file: UploadFile | None = File(None),  # noqa: B008 — идиома FastAPI
) -> dict:
    """Создаёт голос из загруженной записи и отдаёт его карточку.

    Файл необязателен: движку со встроенными голосами запись не нужна, и это
    решает `create`; размер проверяется до чтения в память.
    """
    # Файл необязателен: движку со встроенными голосами запись не нужна вовсе
    # (см. `EngineInfo.builtin_voices`). Кому она нужна — скажет `create`: он же
    # выбирает движок по полу, когда он не задан.
    # Размер проверяем до чтения в память: иначе 50-МБ файл целиком окажется в RSS.
    if file is not None and file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Файл больше {MAX_AUDIO_BYTES // (1024 * 1024)} МБ",
        )
    audio_bytes = await file.read() if file is not None else b""
    try:
        # Проверка F0 и демо-файлов — не в event loop: декодирование аудио с ffmpeg
        voice = await asyncio.to_thread(
            deps.get_store().create,
            name=name,
            gender=gender,
            ref_text=ref_text,
            audio_filename=(file.filename or "") if file is not None else "",
            audio_bytes=audio_bytes,
            verify_ref_text=verify_ref_text,
            engine=engine,
            denoise=denoise,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Очистка референса (DeepFilterNet) падает, например, если зависимость не поставлена.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return voice.to_dict()


@router.post("/api/voices/analyze")
async def analyze_voice(file: UploadFile = File(...), gender: str = Form("other")) -> dict:  # noqa: B008 — идиома FastAPI
    """Проверяет запись до сохранения голоса: тон, пол, перегрузка, длительность.

    Запись из браузера нельзя оценить на клиенте: измерение тона живёт в
    `audio_analysis`, и его копия в JS разошлась бы с той проверкой, которая потом
    применяется при сохранении голоса.
    """
    if file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Файл больше {MAX_AUDIO_BYTES // (1024 * 1024)} МБ",
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=400, detail=f"Неподдерживаемый формат аудио: {suffix or '(нет расширения)'}"
        )
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Пустой файл аудио")

    report = await asyncio.to_thread(audio_analysis.analyze, audio_bytes, suffix)
    warnings: list[str] = []
    if report.duration_sec <= 0:
        warnings.append(
            "Не удалось прочитать запись: браузер сохранил формат, который не разбирает ffmpeg."
        )
    elif report.f0_hz is None:
        warnings.append(
            "Высоту тона измерить не удалось: запись пустая, слишком тихая или короче "
            "полсекунды. Проверьте, что микрофон выбран верный и вы говорили в него."
        )
    else:
        mismatch = audio_analysis.check_gender_mismatch(report.f0_hz, gender)
        if mismatch:
            warnings.append(mismatch)
    if report.clipping_warning:
        warnings.append(report.clipping_warning)
    if report.band_warning:
        warnings.append(report.band_warning)

    return {
        "duration_sec": round(report.duration_sec, 2),
        "f0_hz": report.f0_hz,
        "band_high_db": None if report.band_high_db is None else round(report.band_high_db, 1),
        "warnings": warnings,
    }


@router.post("/api/voices/transcribe")
async def transcribe_voice(file: UploadFile = File(...)) -> dict:  # noqa: B008 — идиома FastAPI
    """Расшифровывает запись — кнопка «Распознать» в форме нового голоса."""
    if file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Файл больше {MAX_AUDIO_BYTES // (1024 * 1024)} МБ",
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=400, detail=f"Неподдерживаемый формат аудио: {suffix or '(нет расширения)'}"
        )
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Пустой файл аудио")

    # Префикс — часть контракта с очисткой кеша (`backend/cache_cleanup.py`):
    # свои остатки она узнаёт по явному имени, а не по «похоже на временный
    # файл». Сбой процесса между созданием и удалением оставит опознаваемый файл.
    with tempfile.NamedTemporaryFile(suffix=suffix, prefix="voice-syntez-", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)
    try:
        # Whisper — тяжёлый inference: он не должен идти одновременно с синтезом или
        # LLM-анализом (§14.2 Task 2). Слот берётся здесь, потому что распознавание
        # референса запускается из API, а не из очереди задач.
        with llm_scheduler.get_scheduler().hold(llm_memory.HEAVY_WHISPER, owner="transcribe"):
            # Для F5-TTS запись всё равно обрезается до ~12 с — расшифровываем ровно
            # тот фрагмент, который уйдёт в модель (см. transcribe_worker).
            result = await asyncio.to_thread(transcribe.transcribe_file, tmp_path)
    except llm_scheduler.HeavyBlockedError as exc:
        raise HTTPException(
            status_code=409, detail=f"Распознавание сейчас недоступно: {exc}"
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "ref_text": result.ref_text,
        "effective_sec": result.effective_sec,
        "full_sec": result.full_sec,
    }


# Удаление голоса трогает файлы референсов на диске, поэтому правило очереди то же,
# что у выгрузки движка и сброса приложения: пока в очереди есть задача, голос
# удалять нельзя — синтез читает его референс под идущим рендером.
VOICE_DELETE_QUEUE_BUSY = (
    "В очереди есть задача: голос нужен её репликам, а его референс читается с "
    "диска прямо во время синтеза. Дождитесь окончания задачи и повторите удаление."
)


@router.delete("/api/voices/{voice_id}")
async def delete_voice(voice_id: str) -> dict:
    """Удаляет голос вместе с его референсами и файлами.

    409, пока в очереди есть задача: удаление файла под работающим синтезом
    оборвало бы рендер на середине, а причина выглядела бы случайной. 404 —
    неизвестный голос: молчаливый no-op скрыл бы опечатку.
    """
    if engine_lifecycle.queue_busy_now():
        raise HTTPException(status_code=409, detail=VOICE_DELETE_QUEUE_BUSY)
    if not deps.get_store().delete(voice_id):
        raise HTTPException(status_code=404, detail="Голос не найден")
    return {"deleted": voice_id}


class VoiceReferenceUpdate(BaseModel):
    """Правка референс-профиля: интонация, подпись и выключатели (UPDATE 2 §8, §37;
    UPDATE 3 §18, §35)."""

    emotion: str | None = None
    label: str | None = None
    # `enabled=False` — профиль остаётся в голосе, но автоматика его не выбирает:
    # так неудачная запись не удаляется, а перестаёт влиять на синтез (§35).
    enabled: bool | None = None
    is_default: bool | None = None
    # Право на автоматический выбор по интонации (§35). Ставится вручную — после
    # benchmark'а (§33) и прослушивания (§34); ручной выбор реплики не ограничивает.
    enabled_for_auto: bool | None = None


@router.post("/api/voices/{voice_id}/references", status_code=201)
async def add_voice_reference(
    voice_id: str,
    file: Annotated[UploadFile, File()],
    emotion: Annotated[str, Form(...)] = emotions.EMOTION_NEUTRAL,
    ref_text: Annotated[str, Form()] = "",
    label: Annotated[str, Form()] = "",
    verify_ref_text: Annotated[bool, Form()] = True,
    source_record_phrase_id: Annotated[str, Form()] = "",
    enabled: Annotated[bool, Form()] = True,
    is_default: Annotated[bool, Form()] = False,
    enabled_for_auto: Annotated[bool, Form()] = False,
) -> dict:
    """Добавляет голосу интонационный референс — отдельным профилем.

    Голос остаётся **одним**: другой референс той же интонации — это профиль, а не
    новый голос (§37). Проверка «референс ↔ расшифровка» идёт тем же путём, что и
    у основного: без неё интонационный профиль мог бы перебить нейтральный, не
    совпадая с собственной записью (§38).

    `source_record_phrase_id` — какая фраза `RECORD_PHRASES` записана (§16): мастер
    ведёт по списку и помечает каждый профиль его фразой.

    `enabled_for_auto` по умолчанию `False`: свежая запись ещё не подтверждена
    benchmark'ом, и в автоматическую маршрутизацию не попадает (§35).
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Пустой файл записи")
    try:
        # `add_reference` пишет файл, декодирует запись и сверяет её с текстом —
        # в loop это секунды, в течение которых сервер не отвечает.
        profile = await asyncio.to_thread(
            deps.get_store().add_reference,
            voice_id,
            emotion=emotion,
            audio_filename=file.filename or "reference.wav",
            audio_bytes=data,
            ref_text=ref_text,
            label=label,
            verify_ref_text=verify_ref_text,
            source_record_phrase_id=source_record_phrase_id,
            enabled=enabled,
            is_default=is_default,
            enabled_for_auto=enabled_for_auto,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Голос не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    voice = deps.get_store().get(voice_id)
    return {
        "voice_id": voice_id,
        "profile": profile.to_dict(),
        "reference_profiles": []
        if voice is None
        else [item.to_dict() for item in voice.reference_profiles()],
    }


@router.patch("/api/voices/{voice_id}/references/{profile_id}")
async def update_voice_reference(
    voice_id: str, profile_id: str, payload: VoiceReferenceUpdate
) -> dict:
    """Меняет интонацию, подпись или доступность профиля, не перезаписывая аудио."""
    try:
        profile = deps.get_store().update_reference(
            voice_id,
            profile_id,
            emotion=payload.emotion,
            label=payload.label,
            enabled=payload.enabled,
            is_default=payload.is_default,
            enabled_for_auto=payload.enabled_for_auto,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Референс не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    voice = deps.get_store().get(voice_id)
    return {
        "voice_id": voice_id,
        "profile": profile.to_dict(),
        "reference_profiles": []
        if voice is None
        else [item.to_dict() for item in voice.reference_profiles()],
    }


@router.delete("/api/voices/{voice_id}/references/{profile_id}")
async def delete_voice_reference(voice_id: str, profile_id: str) -> dict:
    """Удаляет эмоциональный референс вместе с его файлом."""
    try:
        removed = deps.get_store().delete_reference(voice_id, profile_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Голос не найден") from exc
    if not removed:
        raise HTTPException(status_code=404, detail="Референс не найден")
    voice = deps.get_store().get(voice_id)
    return {
        "voice_id": voice_id,
        "deleted": profile_id,
        "reference_profiles": []
        if voice is None
        else [item.to_dict() for item in voice.reference_profiles()],
    }


class VoiceEngineUpdate(BaseModel):
    """Смена движка, его ручек и пресета у готового голоса."""

    engine: str | None = None
    engine_params: dict | None = None
    # Пресет: значения, подобранные в «Прослушать». Отсутствие поля означает
    # «не трогать», пустой словарь — «сбросить к паспорту движка».
    preset: dict | None = None


@router.patch("/api/voices/{voice_id}")
async def update_voice(voice_id: str, payload: VoiceEngineUpdate) -> dict:
    """Меняет движок, его ручки и пресет голоса, не трогая запись референса.

    Движок — свойство голоса, а не проекта: один и тот же текст может звучать
    разными моделями, и переключаться между ними приходится на готовом голосе.
    Пресет — тоже свойство голоса: настроив его один раз, пользователь получает
    эти значения во всех новых диалогах (см. settings_resolution).
    """
    try:
        voice = deps.get_store().update(
            voice_id,
            engine=payload.engine,
            engine_params=payload.engine_params,
            preset=payload.preset,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Голос не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return voice.to_dict()


# --- сравнение движков --------------------------------------------------------
class BenchmarkRequest(BaseModel):
    """Сравнение голоса на нескольких движках: одна фраза и один reference.

    Пустой `engines` означает «все объявленные движки»: сравнить голос на всём,
    что установлено, — самый частый сценарий, и заставлять отмечать их руками
    незачем. `qa` — тот же режим проверки, что и у рендера: `off` даёт чистое
    время синтеза, `smart`/`strict` добавляют к строке результата WER.
    """

    text: str = ""
    engines: list[str] = Field(default_factory=list)
    qa: QaMode = config.QA_MODE_OFF
    auto_accent: bool = True


class BenchmarkSelectRequest(BaseModel):
    """Выбор движка, который после сравнения станет движком голоса."""

    engine: str


def _benchmark_engines(requested: list[str]) -> list[str]:
    """Список движков для сравнения; пустой — все объявленные.

    Неизвестный id — ошибка запроса, а не молчаливый пропуск: опечатка должна
    быть видна сразу, иначе она выглядит как «движок почему-то не сравнился».
    """
    engines = list(dict.fromkeys(requested)) or list(ENGINE_INFOS)
    unknown = [engine for engine in engines if engine not in ENGINE_INFOS]
    if unknown:
        known = ", ".join(sorted(ENGINE_INFOS))
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестный движок синтеза: {', '.join(unknown)}. Доступны: {known}",
        )
    return engines


@router.post("/api/voices/{voice_id}/benchmark", status_code=202)
async def start_benchmark(voice_id: str, payload: BenchmarkRequest) -> dict:
    """Ставит сравнение голоса на движках в очередь единственного воркера.

    Сам синтез здесь не запускается: движки поднимаются и читают фразу строго по
    одному в том же воркере, что и рендер (см. `job_queue`). Ошибки запроса —
    400/404, а недоступность модели видна уже в строке результата и не рушит
    остальные движки.
    """
    voice = deps.get_store().get(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="Голос не найден")
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустой текст для сравнения")
    if len(text) > config.MAX_REPLICA_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_REPLICA_CHARS} символов — сократите фразу",
        )
    engines = _benchmark_engines(payload.engines)
    try:
        benchmark.check_reference(voice)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        job, run = deps.get_queue().submit_benchmark(
            voice, text, engines, payload.qa, payload.auto_accent
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"benchmark_id": run.id, "job_id": job.id, "engines": engines}


@router.get("/api/benchmarks/{benchmark_id}")
async def get_benchmark(benchmark_id: str) -> dict:
    """Результаты сравнения: статус запуска и отдельная строка на каждый движок.

    Система ничего не ранжирует: WER и время лежат в строках как справка, выбор
    движка остаётся за пользователем (`.../select`).
    """
    run = benchmark.get_run(benchmark_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Запуск сравнения не найден")
    return run.to_dict()


@router.get("/api/benchmarks/{benchmark_id}/{engine}/audio")
async def benchmark_audio(benchmark_id: str, engine: str) -> FileResponse:
    """Файл результата одного движка — для прослушивания и сравнения на слух."""
    run = benchmark.get_run(benchmark_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Запуск сравнения не найден")
    result = next((item for item in run.results if item.engine == engine), None)
    if result is None or result.audio_path is None:
        raise HTTPException(status_code=404, detail="Для этого движка нет готового результата")
    if not result.audio_path.exists():
        raise HTTPException(status_code=410, detail="Файл сравнения удалён")
    return FileResponse(result.audio_path, media_type="audio/wav")


@router.post("/api/benchmarks/{benchmark_id}/select")
async def select_benchmark_engine(benchmark_id: str, payload: BenchmarkSelectRequest) -> dict:
    """Делает выбранный в сравнении движок движком голоса.

    Меняется только движок: reference, его расшифровка и пресет остаются как
    были. Ручки прошлого движка сбрасываются самим хранилищем — они к новому
    движку не относятся (см. `voices_store.update`).
    """
    run = benchmark.get_run(benchmark_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Запуск сравнения не найден")
    engine = payload.engine
    if engine not in ENGINE_INFOS:
        known = ", ".join(sorted(ENGINE_INFOS))
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестный движок синтеза: {engine or '(пусто)'}. Доступны: {known}",
        )
    succeeded = [
        item
        for item in run.results
        if item.engine == engine and item.status == benchmark.STATUS_DONE
    ]
    if not succeeded:
        raise HTTPException(
            status_code=400,
            detail=f"Движок «{ENGINE_INFOS[engine].label}» не дал результата — выбирать нечего",
        )
    try:
        voice = deps.get_store().update(run.voice_id, engine=engine)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Голос не найден") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return voice.to_dict()
