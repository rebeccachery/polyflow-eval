"""Human review decisions, stored in an append-only JSONL file.

Each decision is tied to the exact content of the task it was made on (by a
hash). If the task is edited afterwards the decision no longer applies and the
task counts as undecided again. The latest decision per task wins; earlier
ones stay in the file as history.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Union

from polyflow_eval.generation.base import content_key
from polyflow_eval.schema import BaseTask, ReviewStatus

PathLike = Union[str, Path]

APPROVE = "approve"
REJECT = "reject"
LEVEL_REVIEWED = "reviewed"  # a person looked at it and accepted it
LEVEL_VERIFIED = "verified"  # a qualified person confirmed the reference is correct

_STATUS_FOR_LEVEL = {
    LEVEL_REVIEWED: ReviewStatus.HUMAN_REVIEWED,
    LEVEL_VERIFIED: ReviewStatus.HUMAN_VERIFIED,
}


def content_hash(task: BaseTask) -> str:
    return hashlib.sha256(content_key(task).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Decision:
    task_id: str
    decision: str  # "approve" or "reject"
    reviewer: str
    reason: str
    decided_at: str  # ISO 8601 timestamp, UTC
    content_sha256: str
    level: Optional[str] = None  # set for approvals only

    @property
    def decided_on(self) -> date:
        return datetime.fromisoformat(self.decided_at).date()

    @property
    def review_status(self) -> Optional[ReviewStatus]:
        return _STATUS_FOR_LEVEL.get(self.level) if self.decision == APPROVE else None


def load_decisions(path: Optional[PathLike]) -> list[Decision]:
    """All recorded decisions, oldest first. A missing file means none."""
    if path is None or not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as handle:
        return [Decision(**json.loads(line)) for line in handle if line.strip()]


def latest_decisions(decisions: list[Decision]) -> dict[str, Decision]:
    return {d.task_id: d for d in decisions}  # later lines overwrite earlier ones


def current_decision(task: BaseTask, latest: Mapping[str, Decision]) -> Optional[Decision]:
    """The latest decision for this task, if it was made on the current content."""
    decision = latest.get(task.task_id)
    if decision is None or decision.content_sha256 != content_hash(task):
        return None
    return decision


def record_decision(
    path: PathLike,
    task: BaseTask,
    decision: str,
    reviewer: str,
    reason: str = "",
    verified: bool = False,
    now: Optional[datetime] = None,
) -> Decision:
    """Append a decision to the decisions file and return it.

    A rejection must give a reason. ``verified=True`` records the stronger
    claim that a qualified reviewer confirmed the reference is correct; it is
    never set unless the caller asks for it.
    """
    reviewer = reviewer.strip()
    reason = reason.strip()
    if decision not in (APPROVE, REJECT):
        raise ValueError(f"decision must be '{APPROVE}' or '{REJECT}'")
    if not reviewer:
        raise ValueError("a reviewer name is required")
    if decision == REJECT and not reason:
        raise ValueError("a rejection needs a reason")
    if decision == REJECT and verified:
        raise ValueError("'verified' only applies to approvals")

    moment = now or datetime.now(timezone.utc)
    if moment.date() < task.provenance.created_at:
        raise ValueError("a decision cannot be dated before the task was created")
    record = Decision(
        task_id=task.task_id,
        decision=decision,
        reviewer=reviewer,
        reason=reason,
        decided_at=moment.isoformat(timespec="seconds"),
        content_sha256=content_hash(task),
        level=(LEVEL_VERIFIED if verified else LEVEL_REVIEWED) if decision == APPROVE else None,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return record


def apply_approval(task: BaseTask, decision: Decision) -> BaseTask:
    """Copy of ``task`` whose provenance reflects an approval decision."""
    if decision.decision != APPROVE:
        raise ValueError("only approvals change a task's review status")
    provenance = task.provenance.model_copy(
        update={
            "review_status": decision.review_status,
            "reviewed_by": decision.reviewer,
            "reviewed_at": decision.decided_on,
        }
    )
    return task.model_copy(update={"provenance": provenance})
