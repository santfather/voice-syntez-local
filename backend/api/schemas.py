"""Pydantic-модели запросов, общие для нескольких роутеров."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator

from .. import (
    audio_pipeline,
    config,
)

# --- модели запросов ----------------------------------------------------------
# Стратегия нарезки текста на куски. Literal, а не свободная строка: опечатка с
# фронта должна быть ошибкой запроса, а не тихой подменой длины куска на дефолт.
ChunkStrategy = Literal["short", "paragraph"]


class SpeakerConfig(BaseModel):
    voice_id: str
    speed: float = config.DEFAULT_SPEED
    cfg_strength: float = config.DEFAULT_CFG_STRENGTH
    nfe_step: int = config.DEFAULT_NFE_STEP
    target_rms: float = config.DEFAULT_TARGET_RMS
    gain_db: float = config.DEFAULT_GAIN_DB
    pitch_semitones: float = config.DEFAULT_PITCH_SEMITONES
    # Пауза перед репликами спикера; None — использовать общую для всего диалога.
    pause_override_ms: int | None = None
    # Ручки движка, переопределённые для этого слота (у XTTS — температура и
    # штраф за повторы). Границы проверяет сам движок: они объявлены в его
    # паспорте (engines/base), и дублировать их здесь означало бы два источника правды.
    engine_params: dict = Field(default_factory=dict)

    @field_validator("speed")
    @classmethod
    def _check_speed(cls, value: float) -> float:
        return min(max(value, config.SPEED_RANGE[0]), config.SPEED_RANGE[1])

    @field_validator("cfg_strength")
    @classmethod
    def _check_cfg(cls, value: float) -> float:
        return min(max(value, config.CFG_RANGE[0]), config.CFG_RANGE[1])

    @field_validator("nfe_step")
    @classmethod
    def _check_nfe(cls, value: int) -> int:
        return value if value in config.NFE_ALLOWED else config.DEFAULT_NFE_STEP

    @field_validator("target_rms")
    @classmethod
    def _check_target_rms(cls, value: float) -> float:
        return min(max(value, config.TARGET_RMS_RANGE[0]), config.TARGET_RMS_RANGE[1])

    @field_validator("gain_db")
    @classmethod
    def _check_gain(cls, value: float) -> float:
        return min(max(value, config.GAIN_DB_RANGE[0]), config.GAIN_DB_RANGE[1])

    @field_validator("pitch_semitones")
    @classmethod
    def _check_pitch(cls, value: float) -> float:
        low, high = config.PITCH_SEMITONES_RANGE
        return min(max(value, low), high)

    @field_validator("pause_override_ms")
    @classmethod
    def _check_pause_override(cls, value: int | None) -> int | None:
        if value is None:
            return None
        return min(max(value, config.PAUSE_MS_RANGE[0]), config.PAUSE_MS_RANGE[1])


class ParseRequest(BaseModel):
    dialogue_text: str
    # Стратегия нарезки нужна и разбору: панель слотов должна показывать ровно
    # те реплики, на которые текст будет разбит при генерации.
    chunk_strategy: ChunkStrategy = config.CHUNK_STRATEGY_DEFAULT


class PreviewRequest(SpeakerConfig):
    """Прослушивание одного голоса: та же логика синтеза, что и у реплики диалога."""

    text: str = config.DEFAULT_PREVIEW_TEXT


class TrackOptions(BaseModel):
    """Параметры сборки итоговой дорожки: пауза между репликами и кроссфейд."""

    pause_ms: int = config.DEFAULT_PAUSE_MS
    cross_fade_duration: float = config.DEFAULT_CROSS_FADE_DURATION

    @field_validator("pause_ms")
    @classmethod
    def _check_pause(cls, value: int) -> int:
        return min(max(value, config.PAUSE_MS_RANGE[0]), config.PAUSE_MS_RANGE[1])

    @field_validator("cross_fade_duration")
    @classmethod
    def _check_crossfade(cls, value: float) -> float:
        return min(max(value, config.CROSS_FADE_RANGE[0]), config.CROSS_FADE_RANGE[1])


def _qa_mode(value: Any, fallback: str | None = None) -> str:
    """Приводит режим проверки к одному из `config.QA_MODES`.

    Булево — это прежний интерфейс, когда режимов было два: `true` означал
    строгую проверку каждого куска, `false` — выключенную. Значение без
    соответствия — ошибка запроса, кроме случая с `fallback`: в сохранённых
    настройках проекта испорченное значение должно откатываться к дефолту, а не
    валить рендер.
    """
    if isinstance(value, bool):
        return config.QA_MODE_STRICT if value else config.QA_MODE_OFF
    if value is None:
        return config.QA_MODE_OFF
    text = str(value).strip().lower()
    if text in config.QA_MODES:
        return text
    if fallback is not None:
        return fallback
    raise ValueError(f"неизвестный режим проверки: {value!r}")


def _qa_mode_or_none(value: Any) -> str | None:
    """Режим из необязательного поля: None здесь значит «не трогать сохранённое».

    Для `ProjectRenderRequest` непришедшее поле — это «как в прошлый раз», а не
    «выключено»: рендер без тела запроса обязан звучать так же, как предыдущий.
    """
    return None if value is None else _qa_mode(value)


QaMode = Annotated[Literal["off", "smart", "strict"], BeforeValidator(_qa_mode)]
QaModeOrNone = Annotated[
    Literal["off", "smart", "strict"] | None, BeforeValidator(_qa_mode_or_none)
]


class ShortUtteranceRequest(BaseModel):
    """Настройки слоя коротких реплик (§23).

    Все поля необязательные: интерфейс присылает только то, что менял, а
    недостающее берётся из политики приложения. `strategy = auto` — измеренная
    политика движка, `direct` — прежнее поведение.
    """

    enabled: bool = config.SHORT_UTTERANCE_DEFAULT_ENABLED
    strategy: Literal[
        "auto", "direct", "punctuation", "same_speaker_context", "synthetic_context"
    ] = "auto"
    side: Literal["prefix", "suffix", "both"] | None = None
    carrier: str | None = None
    thresholds: dict | None = None
    max_attempts: int | None = None
    boundary_method: Literal["asr", "silence"] | None = None

    def to_settings(self) -> audio_pipeline.ShortUtteranceSettings:
        return audio_pipeline.ShortUtteranceSettings.from_dict(self.model_dump())


class GenerateRequest(TrackOptions):
    dialogue_text: str
    speakers: dict[str, SpeakerConfig] = Field(default_factory=dict)
    auto_accent: bool = True
    # Проверка качества (Фаза 7): `off` — как раньше без проверки, `smart` —
    # сначала дешёвый отбор по waveform и только подозрительные куски в Whisper,
    # `strict` — каждый кусок через Whisper. По умолчанию выключено: попытка —
    # это синтез плюс отдельный процесс Whisper, и на длинном диалоге цена растёт
    # кратно. Числа (порог, попытки, бюджет) — из конфига: это не то, что имеет
    # смысл крутить на каждой задаче.
    qa: QaMode = config.QA_MODE_OFF
    output_format: Literal["wav", "mp3"] = config.DEFAULT_OUTPUT_FORMAT
    chunk_strategy: ChunkStrategy = config.CHUNK_STRATEGY_DEFAULT
    # Короткие реплики (§23): выключено по умолчанию, включается настройкой.
    short_utterance: ShortUtteranceRequest | None = None
    # Прогрев коротких реплик: None — политика приложения (`TTS_WARMUP_ENABLED`).
    warmup_short_replicas: bool | None = None
    # Имя готового файла; пусто — имя из id задачи.
    output_name: str = ""
    # Фоновая задача (Фаза 11): рендер уходит в приоритет 3 и пропускает вперёд
    # preview и перегенерацию. Поле необязательное — без него поведение прежнее.
    background: bool = False


class RenderTextRequest(SpeakerConfig, TrackOptions):
    """Сплошной текст одним голосом: те же параметры синтеза, что и у реплики диалога."""

    text: str
    auto_accent: bool = True
    qa: QaMode = config.QA_MODE_OFF
    output_format: Literal["wav", "mp3"] = config.DEFAULT_OUTPUT_FORMAT
    chunk_strategy: ChunkStrategy = config.CHUNK_STRATEGY_DEFAULT
    # См. `GenerateRequest.short_utterance`.
    short_utterance: ShortUtteranceRequest | None = None
    # См. `GenerateRequest.output_name`.
    output_name: str = ""
    # См. `GenerateRequest.background`.
    background: bool = False


# --- модели запросов проектов -------------------------------------------------
class ProjectSpeakerUpdate(BaseModel):
    """Назначение голоса спикеру проекта и его персональные переопределения."""

    voice_id: str = ""
    overrides: dict = Field(default_factory=dict)


class ProjectCreateRequest(BaseModel):
    name: str
    source_text: str = ""
    mode: Literal["dialogue", "text"] = config.PROJECT_MODE_DIALOGUE
    render_settings: dict = Field(default_factory=dict)


class ProjectUpdateRequest(BaseModel):
    """Правка проекта: любое поле по отдельности, включая назначения голосов."""

    name: str | None = None
    source_text: str | None = None
    mode: Literal["dialogue", "text"] | None = None
    render_settings: dict | None = None
    speakers: dict[str, ProjectSpeakerUpdate] | None = None


class ProjectParseRequest(BaseModel):
    """Разбор исходного текста проекта в реплики.

    Стратегия нарезки необязательна: у проекта она уже сохранена в настройках, и
    повторный разбор без параметров должен давать то же разбиение, что и первое.
    """

    chunk_strategy: ChunkStrategy | None = None


class ReplicaUpdateRequest(BaseModel):
    """Правка одной реплики: текст, голос и/или отдельные параметры.

    Различать «поле не пришло» и «пришло null» обязательно: непришедшее значит
    «не трогать», а null — «вернуть наследуемое у спикера» (голос, паузу, ручку).
    Поэтому обработчик смотрит на `exclude_unset`, а не на значения полей.
    """

    # Исходный текст этой реплики. Правка текста устаревает подготовку именно
    # этой реплики: остальные остаются подготовленными.
    text: str | None = None
    # Голос этой реплики; null — снова голос спикера.
    voice_id: str | None = None
    # Точечные правки параметров; null у ключа — сброс к значению спикера.
    overrides: dict[str, Any] | None = None
    # Сбросить все правки реплики разом (кнопка «вернуть как у спикера»).
    reset_overrides: bool = False
    # Эмоция этой реплики (UPDATE 2 §11): null — «Авто», то есть решает анализ.
    # Это metadata, а не текст: ручной выбор не меняет `final_text` и не требует
    # повторного анализа (§5, §11).
    emotion_override: str | None = None
    # Явный референс-профиль реплики; null — выбирать по эмоции.
    reference_profile_id: str | None = None


class ProjectAnalyzeRequest(BaseModel):
    """Обязательная подготовка диалога: разбор (если нужно) и анализ реплик.

    Все поля необязательны. `parse` просит разобрать текст заново (по умолчанию
    разбор делается только тогда, когда реплик ещё нет). `indexes` — точечная
    повторная подготовка: после правки одной реплики или подтверждения слова
    пересчитывать весь большой проект незачем.
    """

    chunk_strategy: ChunkStrategy | None = None
    parse: bool = False
    indexes: list[int] | None = None
    auto_accent: bool | None = None


class ProjectRenderRequest(BaseModel):
    """Запуск рендера проекта сохранёнными настройками.
    запуск без тела запроса должен звучать так же, как предыдущий. Поэтому здесь
    нет ни наследования `TrackOptions` с его дефолтами, ни его валидаторов:
    непришедшее поле означает «как сохранено», а не «значение по умолчанию».
    """

    pause_ms: int | None = None
    cross_fade_duration: float | None = None
    auto_accent: bool | None = None
    qa: QaModeOrNone = None
    output_format: Literal["wav", "mp3"] | None = None
    chunk_strategy: ChunkStrategy | None = None
    # Короткие реплики: None — взять сохранённое в проекте (как у остальных ручек).
    short_utterance: ShortUtteranceRequest | None = None
    # Прогрев коротких реплик (warmup prefix): None — как сохранено в проекте,
    # иначе политика приложения. Скрытый контекст перед короткой фразой; в готовое
    # аудио он не попадает.
    warmup_short_replicas: bool | None = None
    # Имя готового файла. В настройках проекта не запоминается (см.
    # `_resolved_render_settings`): имя выбирают для конкретного файла.
    output_name: str | None = None
    # Фоновая задача (Фаза 11): приоритет 3. Не запоминается в настройках проекта:
    # это свойство запуска, а не сборки.
    background: bool = False
