"""Журнал приложения: формат, request-id в каждой строке, файл с ротацией, excepthook'и."""

import logging
import sys
import threading
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler

from . import config

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"
# Метка нашего файлового обработчика: по ней повторный старт в одном процессе
# (тесты поднимают приложение не один раз) снимает прежний обработчик, а не копит
# их — иначе старый писал бы в уже удалённый временный файл.
FILE_HANDLER_MARK = "_tts_file_handler"

# Request-id запроса, внутри которого пишется лог (F-A5). Именно переменная
# контекста, а не аргумент функции: `logging` о запросе ничего не знает, а фильтр
# ниже достаёт значение отсюда и подставляет в каждую строку — так строки лога
# одного запроса сшиваются, включая записи сторонних библиотек.
NO_REQUEST_ID = "-"
_request_id_var: ContextVar[str] = ContextVar("request_id", default=NO_REQUEST_ID)


class _RequestIdFilter(logging.Filter):
    """Подставляет request-id в запись, у которой его ещё нет.

    Фильтр навешивается на обработчики, а не на логгер: фильтры логгера не
    применяются к записям, пришедшим от дочерних логгеров по наследованию, а
    именно так пишет почти весь код.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = _request_id_var.get()
        return True


def _install_request_id_filter() -> None:
    """Навешивает фильтр request-id на все текущие обработчики корневого логгера.

    Обработчик консоли создаётся `basicConfig` при импорте, файловый — в
    `_configure_file_logging`; без фильтра формат с `%(request_id)s` упал бы на
    первой же записи через этот обработчик.
    """
    for handler in logging.getLogger().handlers:
        if not any(isinstance(item, _RequestIdFilter) for item in handler.filters):
            handler.addFilter(_RequestIdFilter())


logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
)
_install_request_id_filter()
# torch сообщает о фолбэке MPS→CPU обычным Python-warning'ом (TORCH_WARN →
# warnings.warn), а не через logging. Без перенаправления этот warning теряется,
# и «тихий» CPU-фолбэк внутри куска остаётся незамеченным — а он даёт микро-артефакты.
logging.captureWarnings(True)
logger = logging.getLogger("tts.main")


def _configure_file_logging() -> None:
    """Подключает к корневому логгеру журнал с ротацией (F-F1).

    До этого в файл всё попадало только перенаправлением вывода лаунчера: файл рос
    без предела, а приложение про свой журнал ничего не знало. Здесь файл — такой же
    обработчик, как вывод в консоль, только с ротацией (см. `LOG_MAX_BYTES`).
    Прежний такой же обработчик снимается: настройка обязана быть идемпотентной.

    Неудачное открытие файла синтез не останавливает — консольный вывод остаётся.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, FILE_HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()
    # Уровень задаётся здесь, а не только в `basicConfig`: та молча ничего не
    # делает, если у корня уже есть обработчики (так бывает под тестовым
    # раннером), и тогда INFO-строки в журнал не попадали бы вовсе.
    root.setLevel(logging.INFO)
    try:
        config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            config.LOG_PATH,
            maxBytes=config.LOG_MAX_BYTES,
            backupCount=config.LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Журнал в файл не подключён: %s", exc)
        return
    setattr(handler, FILE_HANDLER_MARK, True)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root.addHandler(handler)
    _install_request_id_filter()


def _adopt_uvicorn_loggers() -> None:
    """Ведёт логи uvicorn через корневой логгер (F-F1).

    uvicorn ставит своим логгерам собственные обработчики и `propagate=False`,
    поэтому его старт, отказы и трейсбеки обработчиков не доходили бы до журнала.
    Обработчики снимаются, сообщения поднимаются к корню — туда, где файл с
    ротацией и общий формат.
    """
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        for handler in list(uvicorn_logger.handlers):
            uvicorn_logger.removeHandler(handler)
            handler.close()
        uvicorn_logger.propagate = True


def _install_excepthooks() -> None:
    """Ведёт непойманные исключения в журнал — в главном потоке и в рабочих (P1, §3.3).

    Обработчик `@app.exception_handler` видит только запросы; исключение вне
    запроса — в потоке прогрева, в `asyncio.to_thread`, в фоновой задаче — уходило
    в stderr мимо журнала. Ставится из `lifespan`, а не при импорте: журнал к этому
    моменту уже настроен, а тесты, импортирующие приложение, не забирают обработчик
    у pytest.
    """

    def log_uncaught(exc_type, exc_value, exc_tb) -> None:
        logger.critical("Необработанное исключение", exc_info=(exc_type, exc_value, exc_tb))

    sys.excepthook = log_uncaught
    threading.excepthook = lambda args: log_uncaught(
        args.exc_type, args.exc_value, args.exc_traceback
    )
