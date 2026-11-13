"""Rule-based generator: deterministic, no network, no API keys."""

from __future__ import annotations

import random
from datetime import date
from typing import Iterable, Optional

from pydantic import ValidationError

from polyflow_eval.generation.base import (
    Rejection,
    TaskGenerator,
    content_key,
    make_synthetic_task,
)
from polyflow_eval.generation.strategies import ALL_STRATEGIES, STRATEGY_NAMES
from polyflow_eval.schema import AuthoringMethod, BaseTask
from polyflow_eval.version import __version__


class RuleBasedGenerator(TaskGenerator):
    """Generates variations by applying hand-written rules to seed tasks.

    For one seed task the result depends only on ``seed``, the task's ID and
    content, the chosen strategies, and ``created_at``. It does not depend on
    which other tasks are processed or in what order.
    """

    name = "rule_based"

    def __init__(
        self,
        strategies: Optional[Iterable[str]] = None,
        seed: int = 0,
        created_at: Optional[date] = None,
    ) -> None:
        super().__init__()
        chosen = set(strategies) if strategies is not None else set(STRATEGY_NAMES)
        unknown = chosen - set(STRATEGY_NAMES)
        if unknown:
            raise ValueError(
                f"unknown strategy: {', '.join(sorted(unknown))}; "
                f"expected one of: {', '.join(STRATEGY_NAMES)}"
            )
        self.strategies = tuple(s for s in ALL_STRATEGIES if s.name in chosen)
        self.seed = seed
        self.created_at = created_at or date.today()

    @property
    def strategy_names(self) -> list[str]:
        return [s.name for s in self.strategies]

    def generate(self, seed_task: BaseTask, num_variations: int) -> list[BaseTask]:
        if num_variations <= 0:
            return []
        rng = random.Random(f"{self.seed}:{seed_task.task_id}")

        # Shuffle within each strategy, then take turns across strategies so
        # one prolific strategy does not crowd out the others.
        queues = []
        for strategy in self.strategies:
            if strategy.applies_to(seed_task):
                candidates = strategy.variations(seed_task)
                rng.shuffle(candidates)
                if candidates:
                    queues.append((strategy, candidates))

        seen = {content_key(seed_task)}
        tasks: list[BaseTask] = []
        while queues and len(tasks) < num_variations:
            for strategy, candidates in list(queues):
                if len(tasks) >= num_variations:
                    break
                variation = candidates.pop(0)
                if not candidates:
                    queues.remove((strategy, candidates))
                try:
                    task = make_synthetic_task(
                        seed_task,
                        variation,
                        generator_name=self.name,
                        generator_version=__version__,
                        random_seed=self.seed,
                        strategy=strategy.name,
                        claim=strategy.claim,
                        authoring=AuthoringMethod.PROGRAMMATIC,
                        created_at=self.created_at,
                    )
                except ValidationError as exc:
                    reason = "; ".join(e["msg"] for e in exc.errors())
                    self.rejected.append(Rejection(seed_task.task_id, strategy.name, reason))
                    continue
                key = content_key(task)
                if key in seen:
                    continue  # same as the seed or as an earlier variation
                seen.add(key)
                tasks.append(task)
        return tasks
