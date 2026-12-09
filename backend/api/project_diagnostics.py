"""Роуты диагностических архивов качества озвучки проекта."""

import asyncio
import logging
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import diagnostics
from . import deps
from .projects import _project_or_404, _resolved_render_settings
from .schemas import ProjectRenderRequest

logger = logging.getLogger("tts.api.project_diagnostics")
router = APIRouter()


# --- диагностика качества озвучки ---------------------------------------------
class DiagnosticsRequest(BaseModel):
    """Что именно положить в архив диагностики.

    `job_id` важен: без него архив описывает проект целиком, а с ним — ещё и тот
    рендер, который пользователь слушал, вместе с его настройками и готовым
    файлом. Ссылки голосов (`include_references`) можно не класть: они полезны
    для разбора тембра, но занимают больше всего места.
    """

    job_id: str | None = None
    include_references: bool = True
    max_audio_mb: float | None = None


@router.get("/api/projects/{project_id}/diagnostics")
async def list_project_diagnostics(project_id: str) -> dict:
    """Собранные архивы диагностики проекта, от свежих к старым."""
    project = _project_or_404(project_id)
    return {"project_id": project_id, "archives": diagnostics.list_archives(project)}


@router.post("/api/projects/{project_id}/diagnostics", status_code=201)
async def create_project_diagnostics(
    project_id: str, payload: DiagnosticsRequest | None = None
) -> dict:
    """Собирает архив диагностики: текст, настройки, решение слоя коротких реплик, аудио.

    Архив — ответ на «почему эта реплика звучит плохо»: рядом лежат исходный и
    подготовленный текст, эффективные настройки рендера, параметры каждого take'а
    (включая откат слоя коротких реплик), результат проверки качества, хвост
    журнала и само аудио. Ничего не меняется: только чтение проекта и файлов.

    Сборка идёт в потоке: это чтение базы, файлов и (best-effort) опрос Ollama —
    в обработчике событий такому месту нечего делать.
    """
    project = _project_or_404(project_id)
    payload = payload or DiagnosticsRequest()

    job = deps.get_queue().get(payload.job_id) if payload.job_id else None
    if payload.job_id and job is None:
        # Указывать на исчезнувшую задачу можно, но молча: архив всё равно
        # соберётся по проекту, а причина видна в предупреждениях.
        logger.warning("Задача %s для диагностики не найдена — собираю по проекту", payload.job_id)
    render_settings = None
    job_output = None
    if job is not None and job.payload is not None:
        render_settings = diagnostics.describe_render_settings(job.payload.settings)
        job_output = job.output_path
    else:
        # Без задачи показываем то, с чем проект собрался бы сейчас: это ближе к
        # делу, чем пустой блок настроек.
        settings = _resolved_render_settings(project, ProjectRenderRequest())[0]
        render_settings = diagnostics.describe_render_settings(settings)

    try:
        bundle = await asyncio.to_thread(
            diagnostics.create_diagnostics_archive,
            project,
            render_settings=render_settings,
            job_output=job_output,
            # Идентификатор задачи нужен трейсу стадий: он лежит отдельным
            # каталогом и отвечает на вопрос «срезан ли звучащий край».
            job_id=str(payload.job_id or ""),
            include_references=payload.include_references,
            max_audio_mb=payload.max_audio_mb,
        )
    except diagnostics.DiagnosticsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "project_id": project_id,
        "bundle": bundle.to_dict(),
        "download_url": f"/api/projects/{project_id}/diagnostics/{quote(bundle.name)}",
        "path": str(bundle.path),
        "archives": diagnostics.list_archives(project),
    }


@router.get("/api/projects/{project_id}/diagnostics/{name}")
async def download_project_diagnostics(project_id: str, name: str) -> FileResponse:
    """Отдаёт готовый архив диагностики. Файл остаётся на диске: его можно найти и глазами."""
    project = _project_or_404(project_id)
    try:
        # Проект передаётся в резолвер: архив соседнего проекта по имени не
        # открывается — принадлежность проверяется там же, где и путь.
        path = diagnostics.resolve_archive(name, project=project)
    except diagnostics.DiagnosticsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    # `media_type` — zip, а имя файла задаёт архив: браузер сохранит его как есть.
    return FileResponse(path, media_type="application/zip", filename=path.name)


@router.delete("/api/projects/{project_id}/diagnostics/{name}")
async def delete_project_diagnostics(project_id: str, name: str) -> dict:
    """Удаляет архив диагностики — разбор закончен, файл больше не нужен."""
    project = _project_or_404(project_id)
    try:
        diagnostics.discard_archive(name, project=project)
    except diagnostics.DiagnosticsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": name}
