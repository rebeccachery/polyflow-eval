"""Export a dataset filtered by validation verdicts and review decisions."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from polyflow_eval.dataset import rebase_audio_uri
from polyflow_eval.review import APPROVE, REJECT, Decision, apply_approval, current_decision
from polyflow_eval.schema import BaseTask
from polyflow_eval.splits import assign_splits
from polyflow_eval.validation.results import Status

PathLike = Union[str, Path]


@dataclass
class ExportResult:
    tasks: list[BaseTask]
    counts: dict = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)  # task_id -> why


def export_tasks(
    tasks: Sequence[BaseTask],
    verdicts: Mapping[str, Status],
    decisions: Mapping[str, Decision],
    *,
    include_rejected: bool = False,
    exclude_unreviewed: bool = False,
    known: Optional[Mapping[str, BaseTask]] = None,
    split_salt: Optional[str] = None,
) -> ExportResult:
    """Select tasks for export and stamp approvals into their provenance.

    - Tasks whose validation verdict is ``failed`` are always excluded.
    - Rejected tasks are excluded unless ``include_rejected``.
    - With ``exclude_unreviewed``, tasks without a current approval are excluded.
    - Approved tasks get ``review_status``/``reviewed_by``/``reviewed_at`` from
      the decision record. Nothing else ever raises a task's review status.
    - With ``split_salt``, splits are assigned by seed family (``known`` should
      include the seed tasks).
    """
    kept: list[BaseTask] = []
    excluded: dict[str, str] = {}
    for task in tasks:
        if verdicts.get(task.task_id) is Status.FAILED:
            excluded[task.task_id] = "validation_failed"
            continue
        decision = current_decision(task, decisions)
        if decision is not None and decision.decision == REJECT:
            if not include_rejected:
                excluded[task.task_id] = "rejected"
                continue
            kept.append(task)
        elif decision is not None and decision.decision == APPROVE:
            kept.append(apply_approval(task, decision))
        elif exclude_unreviewed:
            excluded[task.task_id] = "unreviewed"
        else:
            kept.append(task)

    if split_salt is not None:
        kept = assign_splits(kept, known or {}, salt=split_salt)

    counts = {
        "input": len(tasks),
        "exported": len(kept),
        "excluded": dict(Counter(excluded.values())),
        "exported_by_review_status": dict(Counter(t.provenance.review_status.value for t in kept)),
        "exported_by_split": dict(Counter(t.split.value if t.split else "unassigned" for t in kept)),
    }
    return ExportResult(tasks=kept, counts=counts, excluded=excluded)


def write_export(
    result: ExportResult, output_path: PathLike, info: dict, source_path: Optional[PathLike] = None
) -> tuple[Path, Path]:
    """Write exported tasks as JSONL plus a small manifest of what was dropped.

    With ``source_path`` (the dataset the tasks were read from), relative
    audio paths are rewritten so they still find the audio from the new file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in result.tasks:
            if source_path is not None:
                task = rebase_audio_uri(task, source_path, output_path)
            handle.write(json.dumps(task.model_dump(mode="json"), ensure_ascii=False) + "\n")
    manifest_path = output_path.with_suffix(".export.json")
    manifest = {**info, "counts": result.counts, "excluded": result.excluded}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path, manifest_path
