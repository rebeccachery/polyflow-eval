"""Model adapters: the single interface between a model and the runner.

To evaluate a real model, either

- subclass :class:`ModelAdapter` and implement ``predict``,
- wrap a Python function with :class:`CallableAdapter`, or
- run the model elsewhere, save its outputs to a JSONL file and score them
  with :class:`PrecomputedAdapter`.

Nothing in this module calls a network service or needs an API key.

Output format per task type (``Prediction.output``):

- speech_transcription:     ``{"transcript": "..."}``
- intent_classification:    ``{"intent": "<one of the task's candidate_intents>"}``
- pronunciation_evaluation: ``{"word_labels": [...]}``, one label per target
  word, each of ``correct``, ``mispronounced``, ``missing``, ``unclear``
- agent_tool_use:           ``{"tool_calls": [{"tool": ..., "arguments": {...}}],
  "final_answer": "..."}`` (see ``polyflow_eval.agent.adapters``)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

from polyflow_eval.agent.scoring import validate_agent_output
from polyflow_eval.evaluation.metrics import (
    DELETE,
    MATCH,
    SUBSTITUTE,
    WORD_CORRECT,
    WORD_LABELS,
    WORD_MISPRONOUNCED,
    WORD_MISSING,
    align,
    target_word_count,
)
from polyflow_eval.schema import (
    AgentToolUseTask,
    BaseTask,
    IntentClassificationTask,
    PronunciationEvaluationTask,
    SpeechTranscriptionTask,
    tokenize_words,
)
from polyflow_eval.text import normalize_for_comparison
from polyflow_eval.version import __version__

STATUS_OK = "ok"
STATUS_ABSTAINED = "abstained"  # the model chose not to answer
STATUS_FAILED = "failed"  # the model raised an error or returned unusable output
STATUSES = (STATUS_OK, STATUS_ABSTAINED, STATUS_FAILED)


@dataclass(frozen=True)
class Prediction:
    status: str
    output: Optional[dict] = None
    detail: str = ""  # why the model abstained, or the error message

    @classmethod
    def ok(cls, output: dict) -> "Prediction":
        return cls(STATUS_OK, output)

    @classmethod
    def abstain(cls, reason: str) -> "Prediction":
        return cls(STATUS_ABSTAINED, None, reason)

    @classmethod
    def failed(cls, error: str) -> "Prediction":
        return cls(STATUS_FAILED, None, error)


class ModelAdapter(ABC):
    """A model under evaluation.

    ``name`` and ``version`` identify the model in stored results. ``config``
    must contain every setting that affects predictions, so that two runs
    with the same name, version and config are comparable.
    """

    name: str = "model"
    version: str = "unversioned"

    @property
    def config(self) -> dict:
        return {}

    @abstractmethod
    def predict(self, task: BaseTask) -> Prediction:
        """Return a prediction for one task.

        Return ``Prediction.abstain(reason)`` to decline. Exceptions are
        caught by the runner and recorded as failed predictions.
        """


def validate_output(task: BaseTask, output) -> Optional[str]:
    """Why ``output`` is not a usable prediction for ``task``, or None if it is."""
    if not isinstance(output, dict):
        return "output must be a JSON object"
    if isinstance(task, SpeechTranscriptionTask):
        if set(output) != {"transcript"} or not isinstance(output["transcript"], str):
            return 'expected {"transcript": "<text>"}'
    elif isinstance(task, IntentClassificationTask):
        if set(output) != {"intent"} or not isinstance(output["intent"], str):
            return 'expected {"intent": "<label>"}'
        if output["intent"] not in task.input.candidate_intents:
            return f"intent '{output['intent']}' is not one of the task's candidate_intents"
    elif isinstance(task, PronunciationEvaluationTask):
        labels = output.get("word_labels") if set(output) == {"word_labels"} else None
        if not isinstance(labels, list):
            return 'expected {"word_labels": [...]}'
        words = target_word_count(task)
        if len(labels) != words:
            return f"word_labels has {len(labels)} labels but the target has {words} words"
        bad = sorted({str(label) for label in labels if label not in WORD_LABELS})
        if bad:
            return f"unknown word label(s): {', '.join(bad)}; expected one of {', '.join(WORD_LABELS)}"
    elif isinstance(task, AgentToolUseTask):
        return validate_agent_output(output)
    else:
        return f"no output format is defined for task type '{task.task_type.value}'"
    return None


# --------------------------------------------------------------------------
# Deterministic baseline
# --------------------------------------------------------------------------

INTENT_STRATEGIES = ("first_candidate", "keyword")
PRONUNCIATION_STRATEGIES = ("always_correct", "align")


class BaselineAdapter(ModelAdapter):
    """Simple rule-based reference points. Not a trained model.

    Intent classification:
      - ``first_candidate``: always the first candidate intent.
      - ``keyword``: the first label in ``keyword_rules`` one of whose keywords
        occurs in the text (ignoring case, punctuation and accents); falls
        back to the first candidate.

    Pronunciation evaluation (text attempts only):
      - ``always_correct``: labels every word correct.
      - ``align``: aligns target and attempt words; a differing word is
        "mispronounced", a word absent from the attempt is "missing".
      Abstains when a task has no ``attempt_text``.

    Speech transcription: always abstains. The baseline has no recognizer.
    """

    name = "baseline"
    version = __version__

    def __init__(self, config: Optional[dict] = None, version: Optional[str] = None) -> None:
        config = dict(config or {})
        unknown = set(config) - {"intent_strategy", "pronunciation_strategy", "keyword_rules"}
        if unknown:
            raise ValueError(f"unknown baseline setting: {', '.join(sorted(unknown))}")
        self.intent_strategy = config.get("intent_strategy", "first_candidate")
        self.pronunciation_strategy = config.get("pronunciation_strategy", "always_correct")
        self.keyword_rules: dict[str, list[str]] = config.get("keyword_rules", {})
        if self.intent_strategy not in INTENT_STRATEGIES:
            raise ValueError(f"intent_strategy must be one of {', '.join(INTENT_STRATEGIES)}")
        if self.pronunciation_strategy not in PRONUNCIATION_STRATEGIES:
            raise ValueError(f"pronunciation_strategy must be one of {', '.join(PRONUNCIATION_STRATEGIES)}")
        if self.intent_strategy == "keyword" and not self.keyword_rules:
            raise ValueError("intent_strategy 'keyword' needs 'keyword_rules'")
        if not isinstance(self.keyword_rules, dict) or not all(
            isinstance(v, list) and all(isinstance(k, str) for k in v) for v in self.keyword_rules.values()
        ):
            raise ValueError("keyword_rules must map each label to a list of keywords")
        if version:
            self.version = version

    @property
    def config(self) -> dict:
        return {
            "intent_strategy": self.intent_strategy,
            "pronunciation_strategy": self.pronunciation_strategy,
            "keyword_rules": self.keyword_rules,
        }

    def predict(self, task: BaseTask) -> Prediction:
        if isinstance(task, IntentClassificationTask):
            return Prediction.ok({"intent": self._intent(task)})
        if isinstance(task, PronunciationEvaluationTask):
            if task.input.attempt_text is None:
                return Prediction.abstain("no attempt_text; the baseline cannot process audio")
            return Prediction.ok({"word_labels": self._word_labels(task)})
        if isinstance(task, SpeechTranscriptionTask):
            why = "the baseline has no speech recognizer"
            if task.input.audio_uri is None:
                why += ", and this task has no audio"
            return Prediction.abstain(why)
        return Prediction.abstain(f"the baseline does not handle {task.task_type.value} tasks")

    def _intent(self, task: IntentClassificationTask) -> str:
        candidates = task.input.candidate_intents
        if self.intent_strategy == "keyword":
            text = f" {normalize_for_comparison(task.input.text)} "
            for label, keywords in self.keyword_rules.items():
                if label in candidates and any(
                    f" {normalize_for_comparison(keyword)} " in text for keyword in keywords
                ):
                    return label
        return candidates[0]

    def _word_labels(self, task: PronunciationEvaluationTask) -> list[str]:
        target = tokenize_words(task.input.target_text)
        if self.pronunciation_strategy == "always_correct":
            return [WORD_CORRECT] * len(target)
        labels = [WORD_CORRECT] * len(target)
        for op, target_index, _ in align(target, tokenize_words(task.input.attempt_text)):
            if op == SUBSTITUTE:
                labels[target_index] = WORD_MISPRONOUNCED
            elif op == DELETE:
                labels[target_index] = WORD_MISSING
            elif op == MATCH:
                labels[target_index] = WORD_CORRECT
        return labels


# --------------------------------------------------------------------------
# Real models
# --------------------------------------------------------------------------


class PrecomputedAdapter(ModelAdapter):
    """Scores predictions that another program already produced.

    The file is JSONL with one line per task::

        {"task_id": "...", "output": {"transcript": "..."}}
        {"task_id": "...", "status": "abstained", "detail": "audio too noisy"}

    A task with no line in the file is recorded as a failed prediction.
    """

    def __init__(self, path: Union[str, Path], name: str, version: str, extra_config: Optional[dict] = None) -> None:
        if not name or not version:
            raise ValueError("a precomputed model needs a name and a version")
        self.name, self.version = name, version
        self.path = Path(path)
        # Settings of the program that produced the predictions (e.g. decoding).
        self.extra_config = dict(extra_config or {})
        self._by_id: dict[str, dict] = {}
        with self.path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                task_id = record.get("task_id") if isinstance(record, dict) else None
                if not isinstance(task_id, str):
                    raise ValueError(f"{self.path}: line {line_no} has no task_id")
                if task_id in self._by_id:
                    raise ValueError(f"{self.path}: more than one prediction for {task_id}")
                self._by_id[task_id] = record

    @property
    def config(self) -> dict:
        return {"predictions_file": self.path.name, **self.extra_config}

    def predict(self, task: BaseTask) -> Prediction:
        record = self._by_id.get(task.task_id)
        if record is None:
            raise LookupError(f"no prediction for this task in {self.path.name}")
        status = record.get("status", STATUS_OK)
        if status == STATUS_ABSTAINED:
            return Prediction.abstain(str(record.get("detail", "")))
        if status == STATUS_FAILED:
            return Prediction.failed(str(record.get("detail", "")))
        return Prediction.ok(record.get("output"))


class CallableAdapter(ModelAdapter):
    """Wraps a Python function ``fn(task)`` as a model.

    ``fn`` may return a :class:`Prediction`, an output dict (treated as an
    answer), or ``None`` (treated as abstaining).
    """

    def __init__(self, name: str, version: str, fn: Callable, config: Optional[dict] = None) -> None:
        self.name, self.version, self._fn, self._config = name, version, fn, dict(config or {})

    @property
    def config(self) -> dict:
        return self._config

    def predict(self, task: BaseTask) -> Prediction:
        result = self._fn(task)
        if isinstance(result, Prediction):
            return result
        if result is None:
            return Prediction.abstain("model returned no answer")
        return Prediction.ok(result)
