"""Validation result records, verdicts, and saving/loading."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, Path]

# task_id used for results that describe the dataset as a whole.
DATASET_LEVEL = "(dataset)"


class Status(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"
    SKIPPED = "skipped"  # the check could not run (e.g. no seed data given)


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ValidationResult:
    task_id: str
    check_name: str
    status: Status
    severity: Severity
    reason: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        data["severity"] = self.severity.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ValidationResult":
        return cls(
            task_id=data["task_id"],
            check_name=data["check_name"],
            status=Status(data["status"]),
            severity=Severity(data["severity"]),
            reason=data["reason"],
            metadata=data.get("metadata", {}),
        )


_RANK = {Status.SKIPPED: 0, Status.PASSED: 1, Status.NEEDS_REVIEW: 2, Status.FAILED: 3}


def task_verdicts(results: Iterable[ValidationResult]) -> dict[str, Status]:
    """Overall status per task: the worst status among its results.

    Dataset-level results are not included. "passed" means no check objected;
    it does not mean a human has looked at the task.
    """
    verdicts: dict[str, Status] = {}
    for result in results:
        if result.task_id == DATASET_LEVEL:
            continue
        current = verdicts.get(result.task_id, Status.SKIPPED)
        verdicts[result.task_id] = max(current, result.status, key=_RANK.get)
    for task_id, status in verdicts.items():
        if status is Status.SKIPPED:
            verdicts[task_id] = Status.PASSED
    return verdicts


def summarize_results(results: Iterable[ValidationResult]) -> dict:
    results = list(results)
    verdicts = task_verdicts(results)
    by_check: dict[str, dict[str, int]] = {}
    for result in results:
        row = by_check.setdefault(result.check_name, {})
        row[result.status.value] = row.get(result.status.value, 0) + 1
    return {
        "tasks": len(verdicts),
        "task_verdicts": dict(Counter(v.value for v in verdicts.values())),
        "results": len(results),
        "by_check": by_check,
        "dataset_level": [r.to_dict() for r in results if r.task_id == DATASET_LEVEL],
    }


def summary_path_for(results_path: PathLike) -> Path:
    path = Path(results_path)
    return path.with_name(path.stem + ".summary.json")


def save_results(results: Iterable[ValidationResult], path: PathLike, extra: dict) -> tuple[Path, Path]:
    """Write all results as JSONL and a summary JSON next to it."""
    results = list(results)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    summary = {**extra, **summarize_results(results)}
    summary["note"] = (
        "'passed' means no automatic check objected. It does not mean the task "
        "is correct, natural, or reviewed by a human."
    )
    summary_path = summary_path_for(path)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path, summary_path


def load_results(path: PathLike) -> list[ValidationResult]:
    with Path(path).open(encoding="utf-8") as handle:
        return [ValidationResult.from_dict(json.loads(line)) for line in handle if line.strip()]
