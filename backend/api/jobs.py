"""Роуты задач очереди: статус, отмена, варианты реплик и аудио результата."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .. import take_quality
from ..audio_pipeline import QaOutcome
from ..job_queue import (
    Job,
    JobStatus,
)
from . import deps
from .common import MIME_BY_FORMAT

router = APIRouter()


@router.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict:
    """Отменяет задачу: ожидающую — сразу, идущую — на безопасной точке.

    Повторная отмена — не ошибка: ответ тот же, а состояние задачи не меняется
    (`done`/`error`/`cancelled` остаются собой). Неизвестный id — 404.
    """
    job = deps.get_queue().cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return {"job": job.to_dict()}


@router.get("/api/jobs/{job_id}")
async def job_status(job_id: str) -> dict:
    """Статус задачи для опроса интерфейсом.

    Готовый файл дополняется списком реплик с их звучанием (сид, QA, качество,
    варианты) — один раз, вместе с результатом.
    """
    queue = deps.get_queue()
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    data = job.to_dict()
    data["audio_url"] = f"/api/jobs/{job_id}/audio" if job.status is JobStatus.DONE else None
    if job.status is JobStatus.DONE and job.payload is not None:
        # Список реплик отдаём один раз — вместе с готовым файлом: по нему UI
        # показывает, какой кусок какому месту в аудио соответствует.
        data["replicas"] = [
            {
                "index": index,
                "label": replica.label,
                "text": replica.text,
                # Текст, который реально ушёл в модель: у проекта это
                # подготовленный анализом final_text, у разовой задачи — тот же
                # текст, что посчитан на месте. Нужен интерфейсу и диагностике:
                # сравнивать «что написали» и «что прочитала модель» иначе нечем.
                "final_text": replica.final_text or replica.text,
                # Сид текущего звучания: без него понравившийся кусок не повторить.
                "seed": queue.active_seed(job, index),
                # Итог строгой проверки этого звучания; None — проверка не гонялась.
                "qa": _qa_payload(queue.active_qa(job, index)),
                # Диагностика этого звучания (клиппинг, тишина, LUFS...); None —
                # метрик нет (старая задача или вырезанный вариант без замера).
                "quality": _quality_payload(queue.active_quality(job, index)),
                "variants": _variants_payload(job_id, index, job),
            }
            for index, replica in enumerate(job.payload.replicas)
        ]
    return data


def _qa_payload(outcome: QaOutcome | None) -> dict | None:
    """Итог строгой проверки для интерфейса; None — кусок не проверялся."""
    return None if outcome is None else outcome.to_dict()


def _quality_payload(quality: take_quality.TakeQuality | None) -> dict | None:
    """Диагностические метрики take'а для интерфейса; None — их нет.

    `None` — нормальный случай (старые записи, вырезанный вариант), а не ошибка:
    интерфейс обязан показать такой take как раньше, без блока «Диагностика».
    """
    return None if quality is None else quality.to_dict()


def _variants_payload(job_id: str, index: int, job: Job) -> list[dict]:
    """Варианты одной реплики для интерфейса: подпись, сид, ссылка на прослушивание.

    Ссылка на файл варианта, а не на готовый трек: варианты сравнивают между
    собой, а в треке звучит только один из них.
    """
    active = job.active_variant.get(index)
    return [
        {
            "id": variant.id,
            "label": variant.label,
            "seed": variant.seed,
            "duration_sec": round(variant.duration_sec, 2),
            "active": variant.id == active,
            "quality": variant.quality.to_dict() if variant.quality is not None else None,
            "audio_url": f"/api/jobs/{job_id}/replicas/{index}/variants/{variant.id}/audio",
        }
        for variant in job.variants.get(index, [])
    ]


@router.post("/api/jobs/{job_id}/replicas/{index}/regenerate", status_code=202)
async def regenerate_replica(job_id: str, index: int) -> dict:
    """Пересинтезирует одну реплику готового файла, не трогая остальные.

    Прежнее звучание реплики остаётся доступным вариантом: интерфейс даёт
    прослушать оба и вернуть любой обратно (`.../variants/{id}`).
    """
    if deps.get_queue().get(job_id) is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    try:
        deps.get_queue().submit_regenerate(job_id, index)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"job_id": job_id, "index": index, "status": JobStatus.QUEUED.value}


@router.post("/api/jobs/{job_id}/replicas/{index}/variants/{variant_id}", status_code=202)
async def select_replica_variant(job_id: str, index: int, variant_id: str) -> dict:
    """Ставит в готовый файл ранее сохранённый вариант реплики.

    Без пересинтеза: вариант — это уже готовое аудио, поэтому возврат к прежнему
    звучанию мгновенный, а не «ещё один прогон модели».
    """
    queue = deps.get_queue()
    if queue.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    try:
        queue.submit_variant(job_id, index, variant_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "job_id": job_id,
        "index": index,
        "variant_id": variant_id,
        "status": JobStatus.QUEUED.value,
    }


@router.get("/api/jobs/{job_id}/replicas/{index}/variants/{variant_id}/audio")
async def replica_variant_audio(job_id: str, index: int, variant_id: str) -> FileResponse:
    """Отдаёт файл варианта — для прослушивания и сравнения на слух."""
    queue = deps.get_queue()
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    try:
        variant = queue.find_variant(job, index, variant_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not variant.path.exists():
        raise HTTPException(status_code=410, detail="Файл варианта удалён")
    # Варианты всегда wav: они служат для сравнения, а не для выдачи пользователю.
    return FileResponse(variant.path, media_type="audio/wav")


@router.get("/api/jobs/{job_id}/audio")
async def job_audio(job_id: str, download: bool = False) -> FileResponse:
    """Отдаёт готовый файл задачи; 409, пока файл ещё не готов."""
    job = deps.get_queue().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    if job.status is not JobStatus.DONE or job.output_path is None:
        raise HTTPException(status_code=409, detail="Файл ещё не готов")
    if not job.output_path.exists():
        raise HTTPException(status_code=410, detail="Файл удалён (истёк срок хранения)")
    return FileResponse(
        job.output_path,
        media_type=MIME_BY_FORMAT.get(job.output_format, "application/octet-stream"),
        filename=job.output_path.name if download else None,
    )
