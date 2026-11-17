"""Generator interface and the shared helper that builds a synthetic task."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from polyflow_eval.schema import (
    AgentToolUseTask,
    AuthoringMethod,
    BaseTask,
    DataSource,
    IntentClassificationTask,
    SpeechTranscriptionTask,
    parse_task,
)

# What a strategy claims about its output. These are expectations, not
# guarantees: every generated task is written as "unreviewed".
SAME_MEANING_EXPECTED = "same_meaning_expected"
SAME_LABEL_EXPECTED = "same_label_expected"
REFERENCE_RECOMPUTED = "reference_recomputed"


@dataclass(frozen=True)
class Variation:
    """A proposed change to a seed task.

    ``changes`` replaces top-level task fields (``input``, ``reference``,
    ``difficulty``). ``params`` describes the edit for reviewers.
    """

    changes: dict
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Rejection:
    """A variation that was discarded, and why."""

    parent_task_id: str
    strategy: str
    reason: str


class TaskGenerator(ABC):
    """Creates variations of a seed task.

    Implementations must be deterministic for a given seed task and
    configuration, or say clearly that they are not (see ``LLMGenerator``).
    """

    name: str = "generator"

    def __init__(self) -> None:
        # Variations discarded because they failed schema validation.
        self.rejected: list[Rejection] = []

    @abstractmethod
    def generate(self, seed_task: BaseTask, num_variations: int) -> list[BaseTask]:
        """Return up to ``num_variations`` distinct, schema-valid synthetic tasks.

        May return fewer (or none) if the generator has nothing more to offer
        for this seed task.
        """


def content_key(task_or_dict) -> str:
    """Canonical string of the parts of a task a model sees and is scored on.

    Two tasks with the same key are duplicates regardless of ID or provenance.
    """
    data = task_or_dict if isinstance(task_or_dict, dict) else task_or_dict.model_dump(mode="json")
    parts = [data["task_type"], data["language"], data["input"], data["reference"]]
    return json.dumps(parts, sort_keys=True, ensure_ascii=False)


def get_text(task: BaseTask) -> Optional[str]:
    """The main text of a text-rewritable task, or None if not applicable."""
    if isinstance(task, SpeechTranscriptionTask):
        return task.reference.transcript
    if isinstance(task, IntentClassificationTask):
        return task.input.text
    if isinstance(task, AgentToolUseTask):
        return task.input.user_request
    return None


def text_change(task: BaseTask, new_text: str) -> dict:
    """The ``changes`` dict that swaps a task's main text for ``new_text``."""
    if isinstance(task, SpeechTranscriptionTask):
        # A new transcript is a new utterance: the parent's audio no longer applies.
        return {
            "input": {"audio_uri": None, "duration_seconds": None},
            "reference": {"transcript": new_text},
        }
    if isinstance(task, IntentClassificationTask):
        new_input = task.input.model_dump(mode="json")
        new_input["text"] = new_text
        return {"input": new_input}
    if isinstance(task, AgentToolUseTask):
        new_input = task.input.model_dump(mode="json")
        new_input["user_request"] = new_text
        return {"input": new_input}
    raise TypeError(f"{task.task_type.value} tasks have no rewritable text")


def make_synthetic_task(
    seed_task: BaseTask,
    variation: Variation,
    *,
    generator_name: str,
    generator_version: str,
    random_seed: Optional[int],
    strategy: str,
    claim: str,
    authoring: AuthoringMethod,
    created_at: date,
) -> BaseTask:
    """Apply a variation to a seed task and return a validated synthetic task.

    The task ID is ``syn-<parent>-<strategy>-<hash of content>``, so it is
    stable across runs and unique for distinct content. Raises
    ``pydantic.ValidationError`` if the result breaks the schema.
    """
    data = seed_task.model_dump(mode="json")
    data.update(variation.changes)

    digest = hashlib.sha1(content_key(data).encode("utf-8")).hexdigest()[:8]
    parent = seed_task.task_id.removeprefix("seed-")[:36]
    data["task_id"] = f"syn-{parent}-{strategy.replace('_', '-')}-{digest}"
    data["provenance"] = {
        "source": DataSource.SYNTHETIC.value,
        "authoring": authoring.value,
        "created_by": f"polyflow-eval {generator_name} generator",
        "created_at": created_at.isoformat(),
        "review_status": "unreviewed",
        "generator": {
            "name": generator_name,
            "version": generator_version,
            "seed": random_seed,
            "parent_task_ids": [seed_task.task_id],
            "strategy": strategy,
            "params": {"claim": claim, **variation.params},
        },
    }
    return parse_task(data)
