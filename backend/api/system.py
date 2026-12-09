"""Служебные роуты: дашборд, /healthz, статус, диагностика воркеров, кеш и сброс."""

import asyncio
import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .. import (
    app_reset,
    cache_cleanup,
    config,
    denoise,
    engine_lifecycle,
    resource_guard,
)
from .. import short_utterance as su
from ..accentizer import Accentizer
from ..app_logging import _request_id_var
from ..db.connection import connect
from ..db.store import get_projects_store
from ..engines.base import (
    ENGINE_F5,
    ENGINE_INFOS,
    STATE_FAILED,
)
from ..engines.supervisor import get_supervisor
from ..llm import analyzer as llm_analyzer
from . import deps
from .common import _read_json_body

router = APIRouter()


# --- роуты --------------------------------------------------------------------
@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


def _db_health() -> str:
    """`PRAGMA quick_check` в своём соединении: `ok` или текст повреждения.

    `quick_check` читает таблицы и индексы, но не сверяет каждый индекс с
    данными, поэтому остаётся дешёвым даже на большой базе — а повреждение файла
    всё равно видно. Ошибка открытия тоже говорит о нездоровье: `ok` вернуть
    нечем, но и падать проверке нельзя.
    """
    connection = connect()
    try:
        row = connection.execute("PRAGMA quick_check").fetchone()
    except sqlite3.Error as exc:
        return f"ошибка: {exc}"
    finally:
        connection.close()
    return str(row[0]) if row else "ok"


@router.get("/healthz", include_in_schema=False)
async def healthz() -> JSONResponse:
    """Живость сервиса: цела ли база и нет ли упавших движков (F-A5).

    Отдельно от `/api/status`: тот собирает подробную картину для интерфейса, а
    здесь — быстрый ответ «можно работать или нет». Готовность движка, который
    ещё не поднимался, не проверяется: модели грузятся лениво, и «idle» — это
    норма, а не проблема. Нездоровым считается только состояние `failed`.

    200 — можно работать, 503 — база повреждена или движок упал: внешнему
    сторожу нужна разница между «жив» и «жив, но деградировал».
    """
    database = await asyncio.to_thread(_db_health)
    engines = {engine_id: engine.state for engine_id, engine in deps.created_engines().items()}
    failed = [engine_id for engine_id, state in engines.items() if state == STATE_FAILED]
    healthy = database == "ok" and not failed
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "ok" if healthy else "degraded",
            "database": database,
            "engines": engines,
            "request_id": _request_id_var.get(),
        },
    )


@router.get("/api/status")
async def status() -> dict:
    """Состояние движков, акцентуатора и очереди для дашборда.

    Читается из памяти, без ожидания моделей: статус обязан отвечать, даже
    когда воркер мёртв или модель ещё грузится.
    """
    accentizer = Accentizer.instance()
    engines = deps.created_engines()
    f5 = engines.get(ENGINE_F5)
    return {
        # Совместимые поля: по ним дашборд показывает готовность основного движка.
        "model_loaded": bool(f5 and f5.is_loaded),
        "device": config.pick_device(),
        # Состояние каждого поднятого движка: XTTS грузится десятки секунд, и без
        # этого списка в интерфейсе не отличить «ещё грузится» от «упал».
        "engines": [engine.to_dict() for engine in engines.values()],
        "accentizer_loaded": accentizer.is_loaded,
        "accentizer_state": accentizer.state,
        "accentizer_error": accentizer.last_error,
        # Опциональная очистка референса: без DeepFilterNet тумблер в форме гаснет.
        "denoise_available": denoise.is_available(),
        "queue_size": deps.get_queue().queue_size(),
        # Изоляция синтеза: где живёт модель и что с процессом воркера. Отдельным
        # блоком, а не внутри движков, потому что процесс — единица отказа: он
        # падает, перезапускается и временно отключается независимо от модели.
        # Читается из памяти супервизора: ни модели, ни инференса статус не ждёт,
        # поэтому остаётся доступным, даже когда воркер мёртв.
        "worker_isolation": config.worker_isolation_enabled(),
        "workers": get_supervisor().status(),
        # Слой коротких реплик: включён ли по умолчанию, какая стратегия измерена
        # для каждого движка и какие пороги классов действуют. Интерфейсу это
        # нужно, чтобы показать «Авто» и объяснить, что именно произойдёт.
        "short_utterance": {
            "enabled": config.SHORT_UTTERANCE_DEFAULT_ENABLED,
            "strategies": {engine_id: su.default_strategy(engine_id) for engine_id in ENGINE_INFOS},
            "available_strategies": list(su.SELECTABLE_STRATEGIES),
            "thresholds": su.ShortThresholds().to_dict(),
            "boundary_method": config.SHORT_UTTERANCE_BOUNDARY_METHOD,
        },
        # Прогрев коротких реплик: включён ли, для каких движков и по каким
        # порогам. Интерфейсу это нужно, чтобы галочка показывала то, что сделает
        # сервер, а не собственную догадку.
        "warmup": {
            "enabled": config.WARMUP_ENABLED,
            "engines": list(config.WARMUP_ENGINES),
            "max_chars": config.WARMUP_MAX_CHARS,
            "max_words": config.WARMUP_MAX_WORDS,
            "max_prefix_chars": config.WARMUP_MAX_PREFIX_CHARS,
            "preroll_ms": config.WARMUP_PREROLL_MS,
        },
        # Состояние памяти одной сводкой (NORMAL/WARNING/CRITICAL + причина):
        # очередь решает по нему, начинать ли задачу, watchdog — прерывать ли
        # идущую, а пользователю нужно объяснение («память системы занята на
        # 91 %»), а не только число RSS. Учитывает и процессы синтеза: модели
        # живут именно там (см. memory_monitor).
        "memory_state": resource_guard.memory_state(),
        # Память MPS: на Apple Silicon вес моделей не виден в RSS (см. MAX_RSS_MB),
        # поэтому здесь best-effort счётчики torch. `None` — torch/MPS недоступны;
        # ошибка чтения метрики не должна валить статус.
        "mps_memory": resource_guard.mps_memory_snapshot(),
        **resource_guard.snapshot(),
    }


@router.get("/api/diagnostics/worker")
async def worker_diagnostics(limit: int = 20, project_id: str | None = None) -> dict:
    """Диагностика процесса синтеза: состояние воркеров и последние падения.

    Отдельный роут, а не поля в `/api/status`: статус спрашивают часто и он
    лёгкий, а история падений — это чтение базы и разбор инцидента. Параметр
    `project_id` сужает выборку до одного проекта: вопрос «почему упало здесь»
    задаётся именно так.
    """
    return {
        "isolation": config.worker_isolation_enabled(),
        # Состояние читается из памяти супервизора: роут не ждёт ни модель, ни
        # текущий инференс — иначе диагностика была бы недоступна ровно тогда,
        # когда она нужна (воркер мёртв или занят).
        "workers": get_supervisor().status(),
        "crashes": get_projects_store().list_worker_crashes(limit, project_id),
    }


# --- очистка кеша приложения --------------------------------------------------
# Три категории и только они: транзитные файлы в корне output/, результаты
# сравнения движков и опознаваемые временные файлы пайплайна. Веса моделей и кеш
# huggingface_hub сюда не входят и входить не могут: их удаление — отдельный
# осознанный поток во вкладке «Модели» (`DELETE /api/models/{id}`). Роуты ничего
# не синтезируют, не поднимают модели и не ходят в сеть: это диск, а не инференс.
#
# Тело `POST` — `{"targets": ["output", "benchmarks", "temp_files"]}`; «голый
# список» принимается для совместимости с наброском эндпоинта в постановке.
# Пустой выбор — ошибка, а не «очистить всё»: форма обязана назвать категории.
def parse_cache_targets(raw: Any) -> list[str]:
    """Принимает объект `{"targets": [...]}` и «голый список» — и валидирует.

    Голый список поддержан потому, что именно так эндпоинт набросан в постановке;
    основной контракт — объект. Неизвестная категория и пустой выбор — 400 с
    понятным текстом: молча вернуть ноль значило бы соврать пользователю.
    """
    if isinstance(raw, list):
        targets = raw
    elif isinstance(raw, dict):
        targets = raw.get("targets", [])
        if not isinstance(targets, list):
            raise HTTPException(
                status_code=400,
                detail="Поле «targets» должно быть списком категорий очистки.",
            )
    elif raw is None:
        targets = []
    else:
        raise HTTPException(
            status_code=400,
            detail='Ожидается объект {"targets": [...]} или список категорий очистки.',
        )
    if not all(isinstance(target, str) for target in targets):
        raise HTTPException(status_code=400, detail="Категории очистки должны быть строками.")
    # Дубли схлопываются, порядок объявления категорий сохраняется: отчёт
    # `freed_mb` читается человеком, и произвольный порядок в нём лишний.
    selected = [target for target in cache_cleanup.TARGETS if target in set(targets)]
    unknown = sorted(set(targets) - set(cache_cleanup.TARGETS))
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестная категория очистки: {', '.join(unknown)}. Доступны: "
            + ", ".join(cache_cleanup.TARGETS),
        )
    if not selected:
        raise HTTPException(
            status_code=400,
            detail="Не выбрано ни одной категории очистки. Доступны: "
            + ", ".join(cache_cleanup.TARGETS),
        )
    return selected


@router.get("/api/cache")
async def get_cache() -> dict:
    """Сколько занимает каждая категория — то, что показывает форма очистки.

    Ничего не удаляет и не блокирует: обход каталогов уводится в поток, чтобы
    цикл событий не ждал диск.
    """
    return await asyncio.to_thread(cache_cleanup.inventory)


@router.post("/api/cache/clear")
async def clear_cache(request: Request) -> dict:
    """Освобождает выбранные категории и отчитывается по каждой.

    Тело читается вручную, а не моделью Pydantic: контракт допускает и объект
    `{"targets": [...]}`, и «голый список» из наброска в постановке, а
    аннотированный параметр FastAPI принял бы только одну из этих форм.
    Категория `benchmarks` дополнительно сбрасывает реестр запусков сравнения:
    без этого интерфейс показывал бы строки со ссылками на удалённые файлы.
    """
    raw = await _read_json_body(request)
    targets = parse_cache_targets(raw)
    try:
        return await asyncio.to_thread(cache_cleanup.clear, targets)
    except ValueError as exc:
        # Неизвестную категорию отсекает валидация выше; сюда попадает только
        # расхождение между списком роута и модулем — это 400, а не 500.
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- сброс приложения ----------------------------------------------------------
# Сброс запускается из вкладок озвучки, а не из «Моделей»: чистится то, с чем
# пользователь работал именно там. Правило очереди то же, что у выгрузки движка:
# пока в очереди есть задача, удалять проект нельзя — рендер потеряет из-под себя
# реплики и take'ы, а результат будет уже некуда записать.
RESET_QUEUE_BUSY = (
    "В очереди есть задача: сброс удалил бы текст и take'ы прямо под работающим "
    "рендером. Дождитесь окончания задачи и повторите сброс."
)


class ResetRequest(BaseModel):
    """Что именно сбрасывается: ступень, вкладка и, для диалога, открытый проект."""

    # Ступень и вкладка объявлены строками, а не `Literal`: закрытый список знает
    # `app_reset`, и на неизвестное значение он отвечает текстом с перечислением
    # доступных ступеней. `Literal` отдал бы 422 без этого текста — ошибку в
    # интерфейсе было бы нечем объяснить.
    scope: str = app_reset.SCOPE_CACHE
    tab: str | None = None
    # Проект приходит от клиента, а не ищется «текущим» на сервере: сервер не
    # знает, какой проект открыт в браузере, и угадывать его нельзя — ошибка
    # здесь стоит пользовательского диалога.
    project_id: str | None = None


@router.post("/api/reset")
async def reset_app(payload: ResetRequest) -> dict:
    """Сбрасывает кеш приложения или вкладку целиком.

    Ступени и границы описаны в `backend/app_reset.py`: `cache` — транзитные файлы,
    `full` — они же плюс проект диалога и общие настройки анализатора. Голоса и
    словарь произношения не удаляются ни на одной ступени.

    Анализатор пересоздаётся после сброса, чтобы снятая настройка применилась
    сразу: файл настроек удалён, а живой объект держал бы прочитанное значение до
    перезапуска сервера.
    """
    scope = payload.scope
    if scope == app_reset.SCOPE_FULL and engine_lifecycle.queue_busy_now():
        raise HTTPException(status_code=409, detail=RESET_QUEUE_BUSY)
    try:
        report = await asyncio.to_thread(app_reset.reset, scope, payload.tab, payload.project_id)
    except ValueError as exc:
        # Неизвестная ступень или вкладка — 400 с их списком, а не 500.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if report["llm_settings_reset"]:
        llm_analyzer.reset_analyzer()
    return report
