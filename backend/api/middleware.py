"""ASGI-middleware: предел размера тела запроса и сквозной request-id."""

import json
import re
import uuid

from .. import config
from ..app_logging import _request_id_var

# --- middleware: пределы тела и request-id -------------------------------------
# Импорт архива — единственный путь, тело которого заведомо больше «текстового»
# предела: он переносит файл проекта, а не форму.
_IMPORT_PATH = "/api/projects/import"
# Ключ request-id в ASGI-scope: обработчик необработанных исключений лежит снаружи
# middleware и на момент его вызова переменная контекста уже сброшена, а scope —
# тот же самый словарь, поэтому id достаётся из него.
REQUEST_ID_SCOPE_KEY = "tts.request_id"
# Запас на multipart-обвязку (boundary, заголовки частей), чтобы предел на файл
# архива не отсекал корректный запрос на последних килобайтах.
_MULTIPART_OVERHEAD = 64 * 1024
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _header(headers: list, name: bytes) -> str | None:
    """Значение заголовка ASGI-запроса по имени, или None."""
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _fits(declared_length: str, limit: int) -> bool:
    """Укладывается ли объявленная длина тела в предел. Нечисловой — нет."""
    try:
        return int(declared_length) <= limit
    except ValueError:
        return False


def _request_body_limit(path: str, content_type: str) -> int:
    """Предел тела запроса для этого пути и типа содержимого (SECURITY Major).

    Читается из `config` на каждом запросе, а не на старте: предел — настройка
    развёртывания, и её правка не должна требовать перезапуска. Тело без файла —
    это текст диалога, ему мегабайтов хватает; загрузка файла идёт multipart и
    ограничена выше, по самому крупному из загружаемых типов.
    """
    if path == _IMPORT_PATH:
        return config.MAX_ARCHIVE_BYTES + _MULTIPART_OVERHEAD
    if content_type.startswith("multipart/form-data"):
        return config.MAX_UPLOAD_BYTES
    return config.MAX_JSON_BODY_BYTES


async def _send_too_large(send, limit: int) -> None:
    """413 с понятным текстом — без участия FastAPI: обработчик ещё не вызван."""
    body = json.dumps(
        {"detail": f"Тело запроса больше {limit // (1024 * 1024)} МБ"},
        ensure_ascii=False,
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class _RequestBodyTooLarge(Exception):
    """Тело запроса превысило предел: обработчик не должен его читать."""


class RequestSizeLimitMiddleware:
    """Не даёт прочитать в память тело запроса больше предела.

    Проверяются оба входа: объявленный `Content-Length` и фактически прочитанные
    байты. Одного заголовка мало — клиент вправе его не прислать (chunked), и
    тогда единственный способ не дать обработчику прочитать гигабайты — считать
    их по мере поступления. Отказ отдаётся до вызова обработчика, поэтому ни
    память, ни диск на большое тело не тратятся.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        content_type = _header(scope["headers"], b"content-type") or ""
        limit = _request_body_limit(scope["path"], content_type)
        declared = _header(scope["headers"], b"content-length")
        if declared is not None and not _fits(declared, limit):
            await _send_too_large(send, limit)
            return
        read = 0
        response_started = False

        async def counting_receive():
            nonlocal read
            message = await receive()
            if message["type"] == "http.request":
                read += len(message.get("body", b""))
                if read > limit:
                    raise _RequestBodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _RequestBodyTooLarge:
            # Ответ уже начат — второй отправлять нельзя, поэтому отдаём ошибку
            # наверх: такую ситуацию обработчик создаёт только сам.
            if response_started:
                raise
            await _send_too_large(send, limit)


class RequestIdMiddleware:
    """Проставляет request-id запросу, ответу и логам внутри него (F-A5).

    Заголовок `X-Request-ID` от клиента принимается, но только если похож на
    идентификатор: произвольную строку в ответ отдавать нельзя (перевод строки в
    заголовке — это подмена ответа), поэтому формат проверяется.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = _header(scope["headers"], b"x-request-id") or ""
        request_id = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:12]
        scope[REQUEST_ID_SCOPE_KEY] = request_id
        token = _request_id_var.set(request_id)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message["headers"]) + [
                    (b"x-request-id", request_id.encode("ascii"))
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id_var.reset(token)
