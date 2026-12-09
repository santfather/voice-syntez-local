"""FastAPI-приложение: жизненный цикл, middleware и сборка роутеров.

Сами роуты живут в `backend/api/` по доменам (голоса, проекты, словарь,
задачи, записи и т. д.); здесь только то, что относится к приложению целиком:
журнал, замок экземпляра, прогрев, порядок запуска и остановки, обработчик
непредвиденных ошибок.
"""

import asyncio
import fcntl
import os
import socket
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import (
    audio_pipeline,
    config,
    engine_lifecycle,
    recovery,
    resource_guard,
)
from .accentizer import Accentizer
from .api import (
    deps,
    exports,
    jobs,
    llm,
    models,
    project_diagnostics,
    projects,
    pronunciation,
    recording,
    synthesis,
    system,
    voices,
)
from .api.common import RESOURCE_ABORT_REASON
from .api.middleware import REQUEST_ID_SCOPE_KEY, RequestIdMiddleware, RequestSizeLimitMiddleware
from .api.voices import _seed_builtin_voices
from .app_logging import (
    _adopt_uvicorn_loggers,
    _configure_file_logging,
    _install_excepthooks,
    _request_id_var,
    logger,
)
from .db.connection import init_db
from .engines.base import ENGINE_F5
from .engines.registry import get_engine
from .engines.supervisor import get_supervisor
from .resource_guard import ResourceGuard

# Лок единственного инстанса (см. _acquire_instance_lock)
INSTANCE_LOCK_PATH = config.BASE_DIR / ".voice_syntez.lock"


# --- жизненный цикл -----------------------------------------------------------
def _target_port() -> int:
    """Порт, на который сядет uvicorn: из его же аргументов, иначе из env PORT."""
    argv = sys.argv
    for index, arg in enumerate(argv):
        if arg == "--port" and index + 1 < len(argv):
            return int(argv[index + 1])
        if arg.startswith("--port="):
            return int(arg.split("=", 1)[1])
    return int(os.environ.get("PORT", "8000"))


def _assert_port_free() -> None:
    """Останавливает старт, если порт уже занят другим живым процессом.

    Запуск в обход run.sh (`uvicorn backend.main:app`) иначе даёт второй живой
    инстанс: лимиты потоков и памяти считаются внутри процесса, и два инстанса
    складываются. Lifespan выполняется до биндинга сокета uvicorn'ом, поэтому
    проверка успевает сработать заранее.
    """
    port = _target_port()
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(
            f"Порт {port} уже занят ({exc}). Похоже, приложение уже запущено — "
            "остановите первый инстанс или задайте другой PORT."
        ) from exc
    finally:
        sock.close()


def _acquire_instance_lock():
    """Берёт эксклюзивный лок на время жизни процесса.

    PIDFILE в run.sh обходится прямым запуском (`uvicorn backend.main:app
    --port 8001`): второй инстанс получает свой Metal-контекст и свою долю
    общей памяти Apple Silicon, а лимиты потоков и RSS считаются внутри
    процесса и сумму по машине не ограничивают. Лок держится ядром до конца
    процесса, поэтому «протухший» файл после падения ничего не блокирует.
    """
    handle = INSTANCE_LOCK_PATH.open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(
            "Другой экземпляр приложения уже работает (держит .voice_syntez.lock). "
            "Остановите его — в том числе если он слушает другой порт."
        ) from exc
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def _warmup() -> None:
    """Тяжёлая инициализация в фоне, чтобы сервер был доступен сразу."""
    # До заведения карточек и до проверки голосов: если `voices.json` пропал,
    # список сначала восстанавливается по файлам (F-F2). Иначе встроенные голоса
    # завелись бы поверх пустого списка, а записи пользователя остались бы
    # невидимыми до ручного вмешательства.
    try:
        deps.get_store().recover_from_files()
    except Exception as exc:  # noqa: BLE001 — восстановление не повод не стартовать
        logger.error("Не удалось восстановить voices.json по файлам: %s", exc)
    # До проверки голосов: карточки встроенных голосов заводятся сами, и
    # `inspect_existing` не должен считать их голосами с потерянным референсом.
    _seed_builtin_voices()
    try:
        deps.get_store().inspect_existing()  # F0 и метки для голосов, загруженных раньше
    except Exception as exc:  # noqa: BLE001 — проверка голосов не повод не стартовать
        logger.error("Не удалось проверить загруженные голоса: %s", exc)
    try:
        # Прогреваем только F5: он движок по умолчанию для новых голосов, а XTTS
        # поднимается по факту выбора (см. engines/registry — движок живёт тёплым
        # до конца процесса, лишние секунды и гигабайты на старте не нужны).
        get_engine(ENGINE_F5).load()
    except Exception as exc:  # noqa: BLE001 — без весов синтез не пойдёт, но UI нужен
        logger.error("Не удалось загрузить TTS-модель: %s", exc)
    Accentizer.instance().load()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Жизненный цикл приложения: подъём ресурсов, прогрев и корректное выключение.

    Порядок шагов обязателен: журнал — первым, а состояния «идёт» приходится
    сбрасывать, потому что очередь живёт в памяти и не переживает перезапуск.
    """
    # Первым делом журнал: всё, что происходит дальше (замок, миграции, прогрев),
    # должно попадать и в файл, а не только в консоль (F-F1).
    _configure_file_logging()
    _adopt_uvicorn_loggers()
    _install_excepthooks()
    app.state.instance_lock = _acquire_instance_lock()
    _assert_port_free()
    torch = config.configure_torch()
    logger.info("MPS available: %s", torch.backends.mps.is_available())
    logger.info("torch threads: %s", torch.get_num_threads())
    logger.info("Устройство синтеза: %s", config.pick_device())

    audio_pipeline.cleanup_output()
    init_db()  # база проектов создаётся сама: ручного SQL от пользователя не требуется
    # Состояния «идёт» не переживают перезапуск: очередь живёт в памяти. Без этого
    # шага проект навсегда остался бы `rendering`, а реплика — `rendering`.
    recovery.recover_after_restart()
    await deps.get_queue().start()
    resource_guard.snapshot()  # прогрев счётчика CPU: первый вызов cpu_percent всегда 0.0
    guard_task = asyncio.create_task(
        ResourceGuard(lambda: deps.get_queue().request_abort(RESOURCE_ABORT_REASON)).run(),
        name="resource-guard",
    )
    warmup_task = asyncio.create_task(asyncio.to_thread(_warmup))
    # Выгрузка простаивающих движков: возвращает память без рестарта, но только
    # когда очередь пуста и порог простоя пройден (см. engine_lifecycle).
    idle_unload_task = asyncio.create_task(
        engine_lifecycle.IdleUnloadWatcher().run(), name="engine-idle-unload"
    )
    try:
        yield
    finally:
        # Порядок выключения важен: сначала супервизор перестаёт считать отказы
        # падениями и не поднимает замены, затем очередь отменяет задачу и
        # прерывает текущий инференс (иначе остановка ждала бы таймаута куска),
        # и только потом процессы останавливаются окончательно.
        get_supervisor().begin_shutdown()
        await deps.get_queue().stop()
        get_supervisor().stop_all()
        guard_task.cancel()
        warmup_task.cancel()
        idle_unload_task.cancel()


app = FastAPI(title="TTS Dashboard", lifespan=lifespan)

config.FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")


# Порядок важен: `add_middleware` кладёт обработчик поверх прежних, поэтому
# request-id ставится последним — иначе отказ по размеру тела уходил бы без
# заголовка, по которому его находят в журнале.
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(RequestIdMiddleware)


@app.exception_handler(Exception)
async def _unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Непредвиденное исключение: трейсбек в журнал, клиенту — общий текст (F-A4).

    Раньше причина уходила в тело ответа (`str(exc)`): в ней бывают пути и
    внутренние детали, а разобрать по ней инцидент всё равно нельзя — стека в
    журнале не было. Теперь наоборот: стек пишется целиком, а в ответе остаётся
    общий текст и request-id, по которому эта запись находится в журнале.
    """
    request_id = request.scope.get(REQUEST_ID_SCOPE_KEY) or _request_id_var.get()
    logger.exception(
        "Необработанная ошибка в %s %s (request_id=%s)",
        request.method,
        request.url.path,
        request_id,
    )
    return JSONResponse(
        status_code=500,
        headers={"x-request-id": request_id},
        content={
            "detail": "Внутренняя ошибка сервера. Подробности — в журнале приложения.",
            "request_id": request_id,
        },
    )


# Роутеры по доменам. Их пути не пересекаются, поэтому порядок подключения на
# сопоставление запросов не влияет; OpenAPI-схема совпадает с той, что была до
# разбиения main.py на модули.
for _router_module in (
    system,
    llm,
    models,
    synthesis,
    voices,
    pronunciation,
    projects,
    exports,
    project_diagnostics,
    jobs,
    recording,
):
    app.include_router(_router_module.router)
