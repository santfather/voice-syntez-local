"""Роуты разового синтеза: разбор диалога, preview, generate и сплошной текст."""

import asyncio

from fastapi import APIRouter, HTTPException

from .. import config
from ..audio_pipeline import QaSettings, RenderSettings, SpeakerSettings
from ..db.store import get_projects_store
from ..dialogue_parser import Replica, split_into_chunks
from ..job_queue import (
    PRIORITY_BACKGROUND,
    PRIORITY_PREVIEW,
    PRIORITY_RENDER,
    JobPayload,
)
from ..llm import analyzer as llm_analyzer
from ..llm import integration as llm_integration
from ..llm import scheduler as llm_scheduler
from . import deps
from .common import PREVIEW_SPEAKER, TEXT_SPEAKER
from .projects import _short_settings
from .schemas import GenerateRequest, ParseRequest, PreviewRequest, RenderTextRequest

router = APIRouter()


@router.post("/api/parse")
async def parse(payload: ParseRequest) -> dict:
    try:
        parsed = deps.parse_dialogue(
            payload.dialogue_text, config.chunk_chars(payload.chunk_strategy)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return parsed.to_dict()


@router.post("/api/preview", status_code=202)
async def preview(payload: PreviewRequest) -> dict:
    """Синтез одной фразы выбранным голосом — через ту же очередь, что и диалоги."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустой текст для прослушивания")
    if len(text) > config.MAX_REPLICA_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_REPLICA_CHARS} символов — сократите фразу",
        )

    job_payload = JobPayload(
        replicas=[Replica(voice=PREVIEW_SPEAKER, text=text, line_number=1)],
        # Незаданные поля наследуются от голоса, а не подставляются дефолтами
        # движка: прослушивание и диалог должны считать слои одинаково, иначе
        # подобранные в «Прослушать» настройки в диалоге звучали бы иначе.
        speakers={
            PREVIEW_SPEAKER: SpeakerSettings.from_dict(
                payload.model_dump(exclude_unset=True, exclude={"text"})
            )
        },
        settings=RenderSettings(
            pause_ms=0,
            cross_fade_duration=config.DEFAULT_CROSS_FADE_DURATION,
            auto_accent=True,
            output_format="wav",
        ),
    )
    try:
        # Приоритет 0: прослушивание короткое, и человек ждёт его на месте.
        job = deps.get_queue().submit(job_payload, priority=PRIORITY_PREVIEW)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"job_id": job.id, "status": job.status.value, "total_replicas": 1}


@router.post("/api/generate", status_code=202, deprecated=True)
async def generate(payload: GenerateRequest) -> dict:
    """Legacy: разовая задача по сырому диалогу, без проекта и обязательной подготовки.

    Роут принимает текст как есть: у него нет сохранённой подготовки (`final_text`),
    он не проверяет состояние проекта и не выставляет `require_prepared`, поэтому
    синтезирует то, что ему прислали. Это осознанный обход контракта «сначала
    подготовка, потом звук» — и он нужен только скриптам и разовым прогонам
    (`tools/loadtest.py`), фронтенд им не пользуется и ходит через
    `POST /api/projects/{id}/render`. Помечен `deprecated`, чтобы обход был виден в
    OpenAPI, а не выглядел обычной точкой входа (см. docs/api.md).

    Голос обязателен каждому спикеру: иначе задача встала бы в очередь и упала
    уже в воркере, без понятной пользователю причины.
    """
    try:
        parsed = deps.parse_dialogue(
            payload.dialogue_text, config.chunk_chars(payload.chunk_strategy)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not parsed.replicas:
        raise HTTPException(status_code=400, detail="Диалог пуст — нечего озвучивать")

    labels = {r.voice: r.label for r in parsed.replicas}
    missing = sorted({r.voice for r in parsed.replicas if r.voice not in payload.speakers})
    if missing:
        names = ", ".join(f"«{labels[key]}»" for key in missing)
        raise HTTPException(status_code=400, detail=f"Не назначен голос для: {names}")

    job_payload = JobPayload(
        replicas=parsed.replicas,
        speakers={
            s: SpeakerSettings.from_dict(cfg.model_dump()) for s, cfg in payload.speakers.items()
        },
        settings=RenderSettings(
            pause_ms=payload.pause_ms,
            cross_fade_duration=payload.cross_fade_duration,
            auto_accent=payload.auto_accent,
            output_format=payload.output_format,
            qa=QaSettings.for_mode(payload.qa),
            short_utterance=_short_settings(payload.short_utterance),
            output_name=payload.output_name,
            warmup=payload.warmup_short_replicas,
        ),
    )
    try:
        priority = PRIORITY_BACKGROUND if payload.background else PRIORITY_RENDER
        job = deps.get_queue().submit(job_payload, priority=priority)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"job_id": job.id, "status": job.status.value, "total_replicas": job.total_replicas}


def _analyze_text_chunks(text: str, chunks: list[str]) -> dict:
    """Лингвистический анализ сплошного текста тем же Analyzer'ом, что и диалог.

    Проект для этого не создаётся: у сплошного текста его нет, а разбору нужен лишь
    стабильный ключ кеша — им становится хеш текста. Результат **не применяется** к
    тексту: аннотации только показываются в ответе (и участвуют в review через
    словарь), потому что применять предложения модели без решения человека нельзя.
    """
    analyzer = llm_analyzer.get_analyzer()
    if not analyzer.settings.enabled:
        return {"status": llm_analyzer.STATUS_DISABLED, "candidates_total": 0}
    key = f"text-{llm_analyzer.text_hash(text)}"
    store = get_projects_store()

    def lookup(index: int, cache_key):
        found = store.lookup_llm_analysis(key, index, cache_key)
        return found.analysis if found.hit else None

    outcome = llm_integration.ProjectLlmAnalyzer(
        analyzer=analyzer,
        scheduler=llm_scheduler.get_scheduler(),
        lookup=lookup,
        save=lambda index, analysis: store.save_llm_analysis(key, index, analysis),
    ).run(
        project_id=key,
        replicas=[{"index": index, "text": chunk} for index, chunk in enumerate(chunks)],
    )
    report = outcome.to_dict()
    report["candidates"] = [
        candidate
        for index in sorted(outcome.analyses)
        for candidate in llm_integration.llm_candidates(
            outcome.analyses[index], replica_index=index
        )
    ]
    report["candidates_total"] = len(report["candidates"])
    report["needs_review_total"] = sum(1 for item in report["candidates"] if item["needs_review"])
    if analyzer.settings.required_for_render and outcome.status != llm_analyzer.STATUS_READY:
        report["required_block"] = (
            "Лингвистический анализ обязателен перед рендером, но его состояние — "
            f"{outcome.status}. " + (outcome.error or outcome.blocked_reason or "")
        ).strip()
    return report


@router.post("/api/render-text", status_code=202)
async def render_text(payload: RenderTextRequest) -> dict:
    """Озвучка сплошного текста одним голосом — без спикеров и маркеров."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Текст пуст — нечего озвучивать")
    if len(text) > config.MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Текст длиннее {config.MAX_TEXT_CHARS} символов — разбейте его на части",
        )

    chunks = split_into_chunks(text, config.chunk_chars(payload.chunk_strategy))
    if not chunks:
        raise HTTPException(status_code=400, detail="Текст пуст — нечего озвучивать")

    # Анализ уходит в LLM и синхронный: в loop он держал бы весь сервер, включая
    # `/api/status`, на всё время ответа модели.
    llm_report = await asyncio.to_thread(_analyze_text_chunks, text, chunks)
    if llm_report.get("required_block"):
        raise HTTPException(status_code=409, detail=llm_report["required_block"])

    job_payload = JobPayload(
        replicas=[
            Replica(voice=TEXT_SPEAKER, text=chunk, line_number=index)
            for index, chunk in enumerate(chunks, start=1)
        ],
        speakers={TEXT_SPEAKER: SpeakerSettings.from_dict(payload.model_dump())},
        settings=RenderSettings(
            pause_ms=payload.pause_ms,
            cross_fade_duration=payload.cross_fade_duration,
            auto_accent=payload.auto_accent,
            output_format=payload.output_format,
            qa=QaSettings.for_mode(payload.qa),
            short_utterance=_short_settings(payload.short_utterance),
            output_name=payload.output_name,
            # Прогрев — для коротких реплик диалога. В сплошном тексте он не
            # включается автоматически: куски там длинные, а выигрыш не измерен
            # (UPDATE 3 §20), поэтому поле выключено явно, а не по дефолту.
            warmup=False,
        ),
    )
    try:
        priority = PRIORITY_BACKGROUND if payload.background else PRIORITY_RENDER
        job = deps.get_queue().submit(job_payload, priority=priority)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "job_id": job.id,
        "status": job.status.value,
        "total_replicas": job.total_replicas,
        "llm": llm_report,
    }
