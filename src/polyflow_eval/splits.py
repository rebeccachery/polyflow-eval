"""Seed families and train/dev/test assignment.

A *family* is a seed task plus every task generated from it. Family members
are near-copies of each other, so they must share a split; otherwise a model
could see a test item's twin during training (leakage).
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

from polyflow_eval.schema import BaseTask, Split

DEFAULT_RATIOS = {Split.TRAIN: 0.8, Split.DEV: 0.1, Split.TEST: 0.1}


def family_id(task: BaseTask, known: Mapping[str, BaseTask]) -> str:
    """ID of the root ancestor: follow first parents until there are none."""
    seen = set()
    current = task
    while True:
        generator = current.provenance.generator
        if generator is None or not generator.parent_task_ids:
            return current.task_id
        parent_id = generator.parent_task_ids[0]
        if parent_id in seen or parent_id not in known:
            return parent_id  # unknown or cyclic parent: its ID still names the family
        seen.add(parent_id)
        current = known[parent_id]


def split_for_family(family: str, ratios: Mapping[Split, float] = DEFAULT_RATIOS, salt: str = "0") -> Split:
    """Deterministic split for a family, from a hash of its ID and a salt.

    With few families the realized proportions only roughly follow ``ratios``.
    """
    total = sum(ratios.values())
    digest = hashlib.sha256(f"{salt}:{family}".encode("utf-8")).hexdigest()
    point = int(digest[:12], 16) / 16**12 * total
    cumulative = 0.0
    for split, share in ratios.items():
        cumulative += share
        if point < cumulative:
            return split
    return list(ratios)[-1]


def assign_splits(
    tasks: Sequence[BaseTask],
    known: Mapping[str, BaseTask],
    ratios: Mapping[Split, float] = DEFAULT_RATIOS,
    salt: str = "0",
) -> list[BaseTask]:
    """Return copies of ``tasks`` with ``split`` set, one split per family."""
    lookup = {**known, **{t.task_id: t for t in tasks}}
    return [
        t.model_copy(update={"split": split_for_family(family_id(t, lookup), ratios, salt)})
        for t in tasks
    ]


def families(tasks: Iterable[BaseTask], known: Mapping[str, BaseTask]) -> dict[str, list[BaseTask]]:
    grouped: dict[str, list[BaseTask]] = {}
    for task in tasks:
        grouped.setdefault(family_id(task, known), []).append(task)
    return grouped
