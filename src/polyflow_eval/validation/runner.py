"""Run all validation checks over a dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

from pydantic import ValidationError

from polyflow_eval.dataset import _record_error, load_dataset
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.review import latest_decisions, load_decisions
from polyflow_eval.schema import BaseTask, parse_task
from polyflow_eval.validation.checks import CHECKS, Context, ValidationConfig
from polyflow_eval.validation.results import Severity, Status, ValidationResult, task_verdicts
from polyflow_eval.version import __version__

PathLike = Union[str, Path]


@dataclass
class ValidationRun:
    results: list[ValidationResult]
    tasks: list[BaseTask]  # the schema-valid tasks, in file order
    info: dict = field(default_factory=dict)  # written into the summary file

    @property
    def verdicts(self) -> dict[str, Status]:
        return task_verdicts(self.results)

    @property
    def has_failures(self) -> bool:
        return any(r.status is Status.FAILED for r in self.results)


def _schema_check(path: Path, config: ValidationConfig) -> tuple[list[BaseTask], list[ValidationResult]]:
    """Parse every line; report each schema problem with its line and field."""
    tasks: list[BaseTask] = []
    results: list[ValidationResult] = []
    severity = config.severity("schema")

    def fail(task_id: str, line_no: int, field_name: str, message: str) -> None:
        reason = f"{field_name}: {message}"
        meta = {"line": line_no, "field": field_name}
        results.append(ValidationResult(task_id, "schema", Status.FAILED, severity, reason, meta))

    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            placeholder = f"(line {line_no})"
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                fail(placeholder, line_no, "(record)", f"invalid JSON: {exc.msg}")
                continue
            if not isinstance(record, dict):
                fail(placeholder, line_no, "(record)", "must be a JSON object")
                continue
            raw_id = record.get("task_id")
            task_id = raw_id if isinstance(raw_id, str) and raw_id else placeholder
            try:
                task = parse_task(raw)
            except ValidationError as exc:
                for item in exc.errors():
                    err = _record_error(line_no, task_id, item)
                    fail(task_id, line_no, err.field, err.message)
                continue
            tasks.append(task)
            results.append(
                ValidationResult(
                    task.task_id, "schema", Status.PASSED, Severity.INFO,
                    "record matches the task schema", {"line": line_no},
                )
            )
    return tasks, results


def validate_tasks(
    tasks: Sequence[BaseTask],
    seeds: Optional[Sequence[BaseTask]] = None,
    decisions: Optional[dict] = None,
    config: Optional[ValidationConfig] = None,
    dataset_path: Optional[Path] = None,
    seed_path: Optional[Path] = None,
) -> tuple[list[ValidationResult], dict]:
    """Run every enabled check (except schema) on already-parsed tasks.

    Returns ``(results, notes)``.
    """
    config = config or ValidationConfig()
    ctx = Context(
        tasks=list(tasks),
        config=config,
        seeds={s.task_id: s for s in seeds} if seeds is not None else None,
        decisions=decisions,
        dataset_path=dataset_path,
        seed_path=seed_path,
    )
    results: list[ValidationResult] = []
    for name, check in CHECKS.items():
        if name not in config.disabled_checks:
            results.extend(check(ctx))
    return results, ctx.notes


def run_validation(
    dataset_path: PathLike,
    seed_path: Optional[PathLike] = None,
    decisions_path: Optional[PathLike] = None,
    config: Optional[ValidationConfig] = None,
) -> ValidationRun:
    """Validate a JSONL dataset file.

    ``seed_path`` enables parent and manifest checks. ``decisions_path``
    enables confirming review claims; pass it even if the file does not exist
    yet (then no claim can be confirmed). The seed file itself must be valid.
    """
    config = config or ValidationConfig()
    dataset_path = Path(dataset_path)
    tasks, results = _schema_check(dataset_path, config)

    seeds = load_dataset(seed_path) if seed_path is not None else None
    decisions = latest_decisions(load_decisions(decisions_path)) if decisions_path is not None else None
    more, notes = validate_tasks(
        tasks,
        seeds=seeds,
        decisions=decisions,
        config=config,
        dataset_path=dataset_path,
        seed_path=Path(seed_path) if seed_path is not None else None,
    )
    results.extend(more)

    info = {
        "polyflow_eval_version": __version__,
        "dataset": str(dataset_path),
        "dataset_sha256": file_sha256(dataset_path),
        "seed_data": str(seed_path) if seed_path is not None else None,
        "decisions": str(decisions_path) if decisions_path is not None else None,
        "config": config.to_dict(),
        "notes": notes,
    }
    return ValidationRun(results=results, tasks=tasks, info=info)
