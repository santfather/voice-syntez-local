"""Общие константы и помощники роутеров API."""

import json
from typing import Any

from fastapi import HTTPException, Request

MIME_BY_FORMAT = {"wav": "audio/wav", "mp3": "audio/mpeg"}

# Псевдо-спикер для задачи прослушивания голоса (в диалоге не встречается)
PREVIEW_SPEAKER = "preview"
# Псевдо-спикер для режима «Сплошной текст»: один голос на все куски
TEXT_SPEAKER = "text"
# Причина прерывания задачи watchdog'ом (см. resource_guard)
RESOURCE_ABORT_REASON = "превышен лимит памяти"


async def _read_json_body(request: Request) -> Any:
    """Тело запроса как JSON; пустое и нечитаемое тело — понятные 400.

    Пустое тело — это не «выбрано всё»: форма обязана явно перечислить
    категории, иначе очистка срабатывала бы от случайного запроса.
    """
    body = await request.body()
    if not body.strip():
        raise HTTPException(
            status_code=400,
            detail="Тело запроса пустое: перечислите категории очистки в поле «targets».",
        )
    try:
        return json.loads(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Тело запроса не является JSON.") from exc
