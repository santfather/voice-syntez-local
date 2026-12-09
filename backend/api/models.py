"""Роуты движков и менеджера моделей: загрузка, выгрузка, скачивание и удаление весов."""

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from .. import (
    engine_lifecycle,
    memory_guard,
    model_manager,
)
from ..engines.base import (
    ENGINE_INFOS,
    STATE_IDLE,
    EngineBusyError,
)
from ..engines.registry import created_engine, get_engine
from ..model_manager import (
    ModelBusyError,
    ModelNotDownloadableError,
    ModelPathError,
    get_manager,
)

logger = logging.getLogger("tts.api.models")
router = APIRouter()


@router.get("/api/engines")
async def list_engines() -> dict:
    """Паспорта движков: подписи, описания и границы ручек для интерфейса.

    Отдаются все объявленные движки, а не только загруженные: выбор движка в
    форме голоса нужен до того, как модель впервые понадобилась.
    """
    return {"engines": [info.to_dict() for info in ENGINE_INFOS.values()]}


# --- выгрузка движков ---------------------------------------------------------
# Возврат памяти без перезапуска приложения (фаза 10). Ручные роуты и фоновую
# задачу объединяет одно правило: движок нельзя выгружать, пока он синтезирует
# или пока очередь занята задачей — иначе следующей реплике придётся поднимать
# его заново, а перегенерация получит выгруженную модель посреди работы.
ENGINE_UNLOAD_QUEUE_BUSY = (
    "В очереди есть задача: движок может понадобиться следующей реплике. "
    "Дождитесь окончания задачи и повторите выгрузку."
)


def _unknown_engine(engine_id: str) -> HTTPException:
    """404 с перечнем доступных движков — общий текст для обоих роутов."""
    return HTTPException(
        status_code=404,
        detail=f"Движок «{engine_id}» не найден. Доступны: " + ", ".join(ENGINE_INFOS),
    )


@router.post("/api/engines/{engine_id}/unload")
async def unload_engine(engine_id: str) -> dict:
    """Выгружает движок и возвращает занятую им память.

    409 в двух случаях: движок прямо сейчас синтезирует (`EngineBusyError`) или
    очередь занята задачей. 404 — неизвестный id: молчаливый no-op скрыл бы
    опечатку. Повторная выгрузка незагруженного движка — успешный no-op.
    """
    info = ENGINE_INFOS.get(engine_id)
    if info is None:
        raise _unknown_engine(engine_id)
    engine = created_engine(engine_id)
    if engine is None:
        return {
            "engine": engine_id,
            "state": STATE_IDLE,
            "unloaded": False,
            "message": f"Движок «{info.label}» и так не поднят — выгружать нечего.",
        }
    if engine.is_loaded and engine_lifecycle.queue_busy_now():
        raise HTTPException(status_code=409, detail=ENGINE_UNLOAD_QUEUE_BUSY)
    try:
        await asyncio.to_thread(engine.unload)
    except EngineBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        # Освободить не удалось, но сервис жив: причина уходит в журнал, а клиенту —
        # общий текст (F-A4): в `str(exc)` бывают пути и внутренние детали.
        logger.exception("Не удалось выгрузить движок %s", engine_id)
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось выгрузить движок «{info.label}». "
            "Подробности — в журнале приложения.",
        ) from exc
    return {
        "engine": engine_id,
        "state": engine.state,
        "unloaded": True,
        "message": f"Движок «{info.label}» выгружен: память освобождена.",
    }


@router.post("/api/engines/{engine_id}/load")
async def load_engine(engine_id: str) -> dict:
    """Поднимает движок заранее, без синтеза — чтобы вернуть выгруженный.

    Модель поднимается десятки секунд, поэтому роут синхронный для вызывающего,
    но не блокирует цикл событий: загрузка идёт в отдельном потоке. Повторный
    вызов на поднятом движке — идемпотентный no-op.
    """
    info = ENGINE_INFOS.get(engine_id)
    if info is None:
        raise _unknown_engine(engine_id)
    try:
        # Бюджет памяти проверяется до подъёма весов и по живому состоянию:
        # `created_engines()` не создаёт движок, поэтому «сколько уже поднято»
        # считается без побочного эффекта. 409 — не ошибка сервиса: пользователю
        # нужно освободить память и повторить, а не искать причину в журнале.
        memory_guard.guard_engine_load(engine_id)
    except memory_guard.MemoryBudgetExceeded as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        engine = get_engine(engine_id)
        await asyncio.to_thread(engine.load)
    except Exception as exc:
        # Не поднялся: причина уходит в журнал, состояние движка уже `failed`,
        # а клиенту — общий текст (F-A4), без внутренних деталей исключения.
        logger.exception("Не удалось поднять движок %s", engine_id)
        raise HTTPException(
            status_code=500,
            detail=f"Движок «{info.label}» не поднялся. Подробности — в журнале приложения.",
        ) from exc
    return {
        "engine": engine_id,
        "state": engine.state,
        "loaded": engine.is_loaded,
        "message": f"Движок «{info.label}» поднят.",
    }


# --- менеджер моделей ---------------------------------------------------------
# Веса — это диск и сеть, а не инференс: скачивание и удаление идут мимо очереди
# синтеза. Но удаление обязано уважать занятость движка: файлы работающей модели
# трогать нельзя (см. `model_manager.guard_delete`).
@router.get("/api/models")
async def list_models() -> dict:
    """Все модели проекта: установка, размер, состояние движка и скачивания.

    Пути и размеры считаются на диске; в сеть этот роут не ходит — список
    моделей открывается и в офлайне.
    """
    manager = get_manager()
    states = await asyncio.to_thread(manager.states)
    return {
        "models": [state.to_dict() for state in states],
        "disk": manager.disk_report(states),
    }


@router.get("/api/models/{model_id}")
async def get_model(model_id: str) -> dict:
    """Одна модель — для опроса прогресса скачивания."""
    try:
        spec = model_manager.model_spec(model_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Модель «{model_id}» не найдена. Доступны: "
            + ", ".join(spec.id for spec in model_manager.model_specs()),
        ) from exc
    return await asyncio.to_thread(lambda: get_manager().state(spec).to_dict())


@router.post("/api/models/{model_id}/download", status_code=202)
async def download_model(model_id: str) -> dict:
    """Запускает скачивание модели в фоне и сразу отдаёт её состояние.

    Уже установленная модель не скачивается повторно: её файлы остаются
    нетронутыми, а состояние помечается `done`.
    """
    try:
        spec = model_manager.model_spec(model_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Модель «{model_id}» не найдена. Доступны: "
            + ", ".join(spec.id for spec in model_manager.model_specs()),
        ) from exc
    try:
        return await asyncio.to_thread(get_manager().download, spec.id)
    except ModelPathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotDownloadableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/models/{model_id}")
async def delete_model(model_id: str) -> dict:
    """Удаляет файлы модели.

    409, пока движок модели занят: поднятая модель держит файлы открытыми, а
    очередь может синтезировать прямо сейчас. Выгрузить движок можно роутом
    `POST /api/engines/{id}/unload` — текст отказа говорит, что именно сделать.
    """
    try:
        spec = model_manager.model_spec(model_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Модель «{model_id}» не найдена. Доступны: "
            + ", ".join(spec.id for spec in model_manager.model_specs()),
        ) from exc
    try:
        return await asyncio.to_thread(get_manager().delete, spec.id)
    except ModelPathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ModelNotDownloadableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
