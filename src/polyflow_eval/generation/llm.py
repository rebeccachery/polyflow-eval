"""Optional LLM-based generator.

This module defines an interface only. It ships no provider, makes no network
calls, and needs no API key: you pass in any object with a
``complete(prompt) -> str`` method. Nothing in the baseline workflow uses it.

Unlike the rule-based generator, output is only as reproducible as the client
you supply. Tasks are marked ``authoring: llm_assisted`` and ``unreviewed``.
"""

from __future__ import annotations

import json
import unicodedata
from datetime import date
from typing import Optional, Protocol

from pydantic import ValidationError

from polyflow_eval.generation.base import (
    SAME_MEANING_EXPECTED,
    Rejection,
    TaskGenerator,
    Variation,
    content_key,
    get_text,
    make_synthetic_task,
    text_change,
)
from polyflow_eval.schema import AuthoringMethod, BaseTask
from polyflow_eval.version import __version__

STRATEGY_NAME = "llm_paraphrase"


class LLMClient(Protocol):
    """Anything that turns a prompt into a completion."""

    def complete(self, prompt: str) -> str: ...


def build_prompt(text: str, language: str, num_variations: int) -> str:
    return (
        f"Rewrite the following sentence (language tag: {language}) in "
        f"{num_variations} different ways. Keep the same language, the same "
        "meaning, and the same speaker intent. Reply with only a JSON array "
        f"of strings.\n\nSentence: {text}"
    )


class LLMGenerator(TaskGenerator):
    """Paraphrases the text of transcription and intent tasks using an LLM.

    Pronunciation tasks are not supported and yield no variations. Malformed
    or invalid model output is discarded and recorded in ``self.rejected``.
    """

    name = "llm"

    def __init__(
        self,
        client: LLMClient,
        model_name: str,
        seed: Optional[int] = None,
        created_at: Optional[date] = None,
    ) -> None:
        super().__init__()
        if client is None or not hasattr(client, "complete"):
            raise ValueError(
                "LLMGenerator needs a client with a complete(prompt) -> str method; "
                "no LLM provider is bundled with polyflow-eval"
            )
        self.client = client
        self.model_name = model_name
        self.seed = seed
        self.created_at = created_at or date.today()

    def generate(self, seed_task: BaseTask, num_variations: int) -> list[BaseTask]:
        text = get_text(seed_task)
        if text is None or num_variations <= 0:
            return []

        raw = self.client.complete(build_prompt(text, seed_task.language, num_variations))
        try:
            rewrites = json.loads(raw)
            if not isinstance(rewrites, list) or not all(isinstance(r, str) for r in rewrites):
                raise ValueError("expected a JSON array of strings")
        except ValueError as exc:
            self._reject(seed_task, f"unusable model output: {exc}")
            return []

        seen = {content_key(seed_task)}
        tasks: list[BaseTask] = []
        for rewrite in rewrites:
            if len(tasks) >= num_variations:
                break
            new_text = unicodedata.normalize("NFC", rewrite).strip()
            try:
                task = make_synthetic_task(
                    seed_task,
                    Variation(text_change(seed_task, new_text), {"model": self.model_name}),
                    generator_name=self.name,
                    generator_version=__version__,
                    random_seed=self.seed,
                    strategy=STRATEGY_NAME,
                    claim=SAME_MEANING_EXPECTED,
                    authoring=AuthoringMethod.LLM_ASSISTED,
                    created_at=self.created_at,
                )
            except ValidationError as exc:
                self._reject(seed_task, "; ".join(e["msg"] for e in exc.errors()))
                continue
            key = content_key(task)
            if key not in seen:
                seen.add(key)
                tasks.append(task)
        return tasks

    def _reject(self, seed_task: BaseTask, reason: str) -> None:
        self.rejected.append(Rejection(seed_task.task_id, STRATEGY_NAME, reason))
