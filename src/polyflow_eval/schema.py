"""Evaluation task schema.

Every task shares the same envelope (``task_id``, ``task_type``, ``language``,
``input``, ``reference``, ``difficulty``, ``metadata``, ``provenance``). The
shape of ``input`` and ``reference`` depends on ``task_type``: each task type
is a subclass of :class:`BaseTask`, and :data:`EvalTask` is the union of them,
selected by the ``task_type`` field.

To add a new task type (for example an agent task):

1. add a value to :class:`TaskType`,
2. define its input and reference models,
3. subclass :class:`BaseTask` with ``task_type: Literal[TaskType.<NEW>]``,
4. add the subclass to the :data:`EvalTask` union.

Existing task types and datasets are unaffected.
"""

from __future__ import annotations

import unicodedata
from datetime import date
from enum import Enum
from typing import Annotated, ClassVar, Literal, Optional, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_serializer,
    model_validator,
)

# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------


class TaskType(str, Enum):
    SPEECH_TRANSCRIPTION = "speech_transcription"
    INTENT_CLASSIFICATION = "intent_classification"
    PRONUNCIATION_EVALUATION = "pronunciation_evaluation"
    AGENT_TOOL_USE = "agent_tool_use"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    TEST = "test"


class DataSource(str, Enum):
    """Where a task came from.

    ``seed``: a small fixed set curated by hand and checked into the repo.
    ``synthetic``: produced by a generator in this pipeline (usually from seeds).
    ``external``: taken from a corpus made outside this project (for example a
    public speech corpus), with its name and license in ``provenance.corpus``.
    """

    SEED = "seed"
    SYNTHETIC = "synthetic"
    EXTERNAL = "external"


class AuthoringMethod(str, Enum):
    """How the content was written, independent of ``DataSource``."""

    HUMAN = "human"
    LLM_ASSISTED = "llm_assisted"
    PROGRAMMATIC = "programmatic"


class ReviewStatus(str, Enum):
    """Level of human checking.

    ``unreviewed``: no human has checked this task.
    ``human_reviewed``: a human looked at it and accepted it.
    ``human_verified``: a qualified human (e.g. a native speaker) confirmed the
    reference is correct.
    """

    UNREVIEWED = "unreviewed"
    HUMAN_REVIEWED = "human_reviewed"
    HUMAN_VERIFIED = "human_verified"


# Task IDs must start with the prefix for their source, so seed and synthetic
# records cannot be confused even when files are merged or moved.
ID_PREFIX_BY_SOURCE = {
    DataSource.SEED: "seed-",
    DataSource.SYNTHETIC: "syn-",
    DataSource.EXTERNAL: "ext-",
}

# --------------------------------------------------------------------------
# Shared field types
# --------------------------------------------------------------------------


def _check_text(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    if value != value.strip():
        raise ValueError("must not have leading or trailing whitespace")
    if unicodedata.normalize("NFC", value) != value:
        # Matters for Haitian Creole: "è" can be one code point or "e" plus a
        # combining accent. Mixed forms break exact-match metrics and dedup.
        raise ValueError("must be Unicode NFC-normalized")
    return value


Text = Annotated[str, AfterValidator(_check_text)]
TaskId = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]
LanguageTag = Annotated[str, Field(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")]
IntentLabel = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
ToolName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
MetadataValue = Union[str, int, float, bool, None, list[str]]


class StrictModel(BaseModel):
    """Base for all schema models: unknown fields are errors.

    Fields listed in ``_omit_if_none`` are left out of serialized output when
    they are None. Fields added after data was first committed use this, so
    that adding them does not change existing records (and the task IDs and
    hashes computed from them).
    """

    model_config = ConfigDict(extra="forbid")
    _omit_if_none: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self._omit_if_none and isinstance(data, dict):
            for key in self._omit_if_none:
                if key in data and data[key] is None:
                    del data[key]
        return data


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


class GeneratorInfo(StrictModel):
    """Which generator produced a synthetic task, for reproducibility."""

    name: Text
    version: Text
    seed: Optional[int] = None
    parent_task_ids: list[TaskId] = Field(default_factory=list)
    # Which generation strategy produced the task, and exactly what it changed.
    strategy: Optional[Text] = None
    params: dict[str, MetadataValue] = Field(default_factory=dict)


class CorpusInfo(StrictModel):
    """Where an external task came from, and under what terms."""

    name: Text
    # Exact version of the corpus, e.g. a Hugging Face dataset commit.
    revision: Optional[Text] = None
    url: Optional[Text] = None
    license: Text
    # The item's identifier in the corpus (file name, row number, ...).
    item_id: Text
    # The split the corpus itself assigned, if any. Ours may differ.
    corpus_split: Optional[Text] = None
    # What this pipeline changed (some licenses require changes to be marked).
    modifications: list[Text] = Field(default_factory=list)


class Provenance(StrictModel):
    _omit_if_none: ClassVar[frozenset[str]] = frozenset({"corpus"})

    source: DataSource
    authoring: AuthoringMethod
    created_by: Text
    created_at: date
    review_status: ReviewStatus
    reviewed_by: Optional[Text] = None
    reviewed_at: Optional[date] = None
    generator: Optional[GeneratorInfo] = None
    corpus: Optional[CorpusInfo] = None
    notes: Optional[Text] = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "Provenance":
        if self.source is DataSource.SYNTHETIC and self.generator is None:
            raise ValueError("synthetic tasks must record a 'generator'")
        if self.source is DataSource.SEED and self.generator is not None:
            raise ValueError("seed tasks must not have a 'generator'")
        if self.source is DataSource.EXTERNAL:
            if self.corpus is None:
                raise ValueError("external tasks must record a 'corpus'")
            if self.generator is not None:
                raise ValueError("external tasks must not have a 'generator'")
        elif self.corpus is not None:
            raise ValueError(f"'corpus' is only for external tasks, not '{self.source.value}'")

        reviewed = self.review_status is not ReviewStatus.UNREVIEWED
        if reviewed and (self.reviewed_by is None or self.reviewed_at is None):
            raise ValueError(
                f"review_status '{self.review_status.value}' requires "
                "'reviewed_by' and 'reviewed_at'"
            )
        if not reviewed and (self.reviewed_by is not None or self.reviewed_at is not None):
            raise ValueError(
                "'reviewed_by'/'reviewed_at' are set but review_status is 'unreviewed'"
            )
        if self.reviewed_at is not None and self.reviewed_at < self.created_at:
            raise ValueError("'reviewed_at' cannot be earlier than 'created_at'")
        return self


# --------------------------------------------------------------------------
# Task envelope
# --------------------------------------------------------------------------


class BaseTask(StrictModel):
    """Fields shared by every task type."""

    task_id: TaskId
    language: LanguageTag
    difficulty: Difficulty
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    provenance: Provenance
    # Optional train/dev/test assignment. None means "not assigned".
    split: Optional[Split] = None

    @model_validator(mode="after")
    def _check_id_prefix(self) -> "BaseTask":
        prefix = ID_PREFIX_BY_SOURCE[self.provenance.source]
        if not self.task_id.startswith(prefix):
            raise ValueError(
                f"task_id '{self.task_id}' must start with '{prefix}' "
                f"because provenance.source is '{self.provenance.source.value}'"
            )
        return self

    @property
    def has_audio(self) -> Optional[bool]:
        """True/False for audio-based tasks, None when audio does not apply."""
        if "audio_uri" not in type(self.input).model_fields:  # type: ignore[attr-defined]
            return None
        return self.input.audio_uri is not None  # type: ignore[attr-defined]


# --------------------------------------------------------------------------
# speech_transcription
# --------------------------------------------------------------------------


class Speaker(StrictModel):
    """Who is speaking. ``speaker_id`` is a pseudonym, never a name."""

    _omit_if_none: ClassVar[frozenset[str]] = frozenset({"speaker_id", "group", "region", "gender"})

    # Unique per person within a corpus. None when the corpus does not say.
    speaker_id: Optional[Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]] = None
    # A coarse label several speakers share (e.g. CMU's "MW" = male, West).
    group: Optional[Text] = None
    region: Optional[Text] = None
    gender: Optional[Literal["female", "male"]] = None


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class SpeechTranscriptionInput(StrictModel):
    _omit_if_none: ClassVar[frozenset[str]] = frozenset({"audio_sha256", "speaker"})

    # None means the utterance has not been recorded or synthesized yet. Such
    # a task defines a reference but cannot be run against a speech model.
    # A relative path is relative to the directory of the dataset file.
    audio_uri: Optional[Text] = None
    duration_seconds: Optional[float] = Field(default=None, gt=0)
    # Hash of the audio file the reference belongs to, to detect swapped or
    # re-encoded audio.
    audio_sha256: Optional[Sha256] = None
    speaker: Optional[Speaker] = None

    @model_validator(mode="after")
    def _check_duration(self) -> "SpeechTranscriptionInput":
        if self.duration_seconds is not None and self.audio_uri is None:
            raise ValueError("'duration_seconds' is set but 'audio_uri' is null")
        if self.audio_sha256 is not None and self.audio_uri is None:
            raise ValueError("'audio_sha256' is set but 'audio_uri' is null")
        return self


class SpeechTranscriptionReference(StrictModel):
    transcript: Text


class SpeechTranscriptionTask(BaseTask):
    task_type: Literal[TaskType.SPEECH_TRANSCRIPTION]
    input: SpeechTranscriptionInput
    reference: SpeechTranscriptionReference


# --------------------------------------------------------------------------
# intent_classification
# --------------------------------------------------------------------------


class IntentClassificationInput(StrictModel):
    text: Text
    candidate_intents: list[IntentLabel] = Field(min_length=2)

    @model_validator(mode="after")
    def _check_unique(self) -> "IntentClassificationInput":
        if len(set(self.candidate_intents)) != len(self.candidate_intents):
            raise ValueError("'candidate_intents' contains duplicates")
        return self


class IntentClassificationReference(StrictModel):
    intent: IntentLabel


class IntentClassificationTask(BaseTask):
    task_type: Literal[TaskType.INTENT_CLASSIFICATION]
    input: IntentClassificationInput
    reference: IntentClassificationReference

    @model_validator(mode="after")
    def _check_reference_in_candidates(self) -> "IntentClassificationTask":
        if self.reference.intent not in self.input.candidate_intents:
            raise ValueError(
                f"reference.intent '{self.reference.intent}' is not one of "
                f"input.candidate_intents {self.input.candidate_intents}"
            )
        return self


# --------------------------------------------------------------------------
# pronunciation_evaluation
# --------------------------------------------------------------------------

_PUNCTUATION = ".,!?;:\"“”()«»"


def tokenize_words(text: str) -> list[str]:
    """Split on whitespace, strip surrounding punctuation, casefold."""
    words = (token.strip(_PUNCTUATION).casefold() for token in text.split())
    return [word for word in words if word]


class PronunciationErrorType(str, Enum):
    MISPRONUNCIATION = "mispronunciation"  # target word said incorrectly
    OMISSION = "omission"  # target word not said
    INSERTION = "insertion"  # extra word said before position word_index


class PronunciationError(StrictModel):
    """One word-level error. ``word_index`` is 0-based into the target words."""

    word_index: int = Field(ge=0)
    error_type: PronunciationErrorType
    expected: Optional[Text] = None
    produced: Optional[Text] = None

    @model_validator(mode="after")
    def _check_fields(self) -> "PronunciationError":
        kind = self.error_type
        if kind is PronunciationErrorType.MISPRONUNCIATION:
            if self.expected is None or self.produced is None:
                raise ValueError("mispronunciation requires 'expected' and 'produced'")
            if tokenize_words(self.expected) == tokenize_words(self.produced):
                raise ValueError("mispronunciation has identical 'expected' and 'produced'")
        elif kind is PronunciationErrorType.OMISSION:
            if self.expected is None or self.produced is not None:
                raise ValueError("omission requires 'expected' and no 'produced'")
        elif self.produced is None or self.expected is not None:
            raise ValueError("insertion requires 'produced' and no 'expected'")
        return self


class PronunciationEvaluationInput(StrictModel):
    target_text: Text
    # A written rendering of what the learner said. Haitian Creole spelling is
    # largely phonemic, so this works as a text stand-in when no audio exists.
    attempt_text: Optional[Text] = None
    audio_uri: Optional[Text] = None

    @model_validator(mode="after")
    def _check_has_attempt(self) -> "PronunciationEvaluationInput":
        if self.attempt_text is None and self.audio_uri is None:
            raise ValueError("at least one of 'attempt_text' or 'audio_uri' is required")
        return self


class PronunciationEvaluationReference(StrictModel):
    is_correct: bool
    errors: list[PronunciationError] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_flag_matches_errors(self) -> "PronunciationEvaluationReference":
        if self.is_correct and self.errors:
            raise ValueError("'is_correct' is true but 'errors' is not empty")
        if not self.is_correct and not self.errors:
            raise ValueError("'is_correct' is false but 'errors' is empty")
        return self


class PronunciationEvaluationTask(BaseTask):
    task_type: Literal[TaskType.PRONUNCIATION_EVALUATION]
    input: PronunciationEvaluationInput
    reference: PronunciationEvaluationReference

    @model_validator(mode="after")
    def _check_errors_match_input(self) -> "PronunciationEvaluationTask":
        target = tokenize_words(self.input.target_text)
        errors = self.reference.errors
        Kind = PronunciationErrorType

        if [e.word_index for e in errors] != sorted(e.word_index for e in errors):
            raise ValueError("reference.errors must be ordered by 'word_index'")

        replaced: dict[int, PronunciationError] = {}
        inserted: dict[int, list[str]] = {}
        for err in errors:
            i = err.word_index
            if err.error_type is Kind.INSERTION:
                if i > len(target):
                    raise ValueError(
                        f"insertion word_index {i} is out of range for a "
                        f"{len(target)}-word target"
                    )
                inserted.setdefault(i, []).extend(tokenize_words(err.produced or ""))
                continue
            if i >= len(target):
                raise ValueError(
                    f"error word_index {i} is out of range for a {len(target)}-word target"
                )
            if i in replaced:
                raise ValueError(f"more than one error for target word {i}")
            if tokenize_words(err.expected or "") != [target[i]]:
                raise ValueError(
                    f"error at word_index {i} expects '{err.expected}' but the "
                    f"target word there is '{target[i]}'"
                )
            replaced[i] = err

        if self.input.attempt_text is None:
            return self

        # Applying the errors to the target must reproduce the attempt.
        rebuilt: list[str] = []
        for i in range(len(target) + 1):
            rebuilt.extend(inserted.get(i, []))
            if i == len(target):
                break
            err = replaced.get(i)
            if err is None:
                rebuilt.append(target[i])
            elif err.error_type is Kind.MISPRONUNCIATION:
                rebuilt.extend(tokenize_words(err.produced or ""))
        attempt = tokenize_words(self.input.attempt_text)
        if rebuilt != attempt:
            raise ValueError(
                "reference.errors do not explain input.attempt_text: applying "
                f"them to the target gives {rebuilt}, but the attempt is {attempt}"
            )
        return self


# --------------------------------------------------------------------------
# agent_tool_use
# --------------------------------------------------------------------------

# bool is listed first so that JSON true/false is never read as a number.
ArgumentValue = Union[bool, int, float, str]


class ToolCall(StrictModel):
    """One call to a tool: its name and its arguments."""

    tool: ToolName
    arguments: dict[str, ArgumentValue] = Field(default_factory=dict)


class AgentToolUseInput(StrictModel):
    # What the user asks, in the task's language.
    user_request: Text
    # Name of a simulated environment in polyflow_eval.agent.environment. It
    # fixes the tools' behaviour and the starting state, so the task record
    # stays small. The schema does not check that the name exists; the
    # 'task_specific' validation check does.
    environment: ToolName
    available_tools: list[ToolName] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique(self) -> "AgentToolUseInput":
        if len(set(self.available_tools)) != len(self.available_tools):
            raise ValueError("'available_tools' contains duplicates")
        return self


class AgentToolUseReference(StrictModel):
    # The calls a correct agent makes. An empty list means "answer without
    # calling any tool".
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=5)
    # Values the final answer must state. They come from the tool results, so
    # an agent cannot know them without making the calls.
    answer_must_include: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique(self) -> "AgentToolUseReference":
        if len(set(self.answer_must_include)) != len(self.answer_must_include):
            raise ValueError("'answer_must_include' contains duplicates")
        return self


class AgentToolUseTask(BaseTask):
    task_type: Literal[TaskType.AGENT_TOOL_USE]
    input: AgentToolUseInput
    reference: AgentToolUseReference

    @model_validator(mode="after")
    def _check_reference_tools_available(self) -> "AgentToolUseTask":
        for call in self.reference.tool_calls:
            if call.tool not in self.input.available_tools:
                raise ValueError(
                    f"reference.tool_calls uses '{call.tool}', which is not one of "
                    f"input.available_tools {self.input.available_tools}"
                )
        return self


# --------------------------------------------------------------------------
# Union of all task types
# --------------------------------------------------------------------------

EvalTask = Annotated[
    Union[
        SpeechTranscriptionTask,
        IntentClassificationTask,
        PronunciationEvaluationTask,
        AgentToolUseTask,
    ],
    Field(discriminator="task_type"),
]

_TASK_ADAPTER: TypeAdapter = TypeAdapter(EvalTask)


def parse_task(data: Union[str, bytes, dict]) -> BaseTask:
    """Validate one task from a JSON string or an already-parsed dict.

    Raises ``pydantic.ValidationError`` if the record is invalid. JSON input is
    validated strictly (no silent type coercion such as ``"3"`` to ``3``).
    """
    if isinstance(data, (str, bytes)):
        return _TASK_ADAPTER.validate_json(data, strict=True)
    return _TASK_ADAPTER.validate_python(data)
