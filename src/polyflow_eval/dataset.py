"""Load, validate, filter, and summarize task datasets.

A dataset is a JSONL file: one task per line, blank lines ignored.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional, Union

from pydantic import ValidationError

from polyflow_eval.schema import (
    BaseTask,
    DataSource,
    Difficulty,
    ReviewStatus,
    TaskType,
    parse_task,
)

PathLike = Union[str, Path]


@dataclass(frozen=True)
class RecordError:
    """One problem found in a dataset file."""

    line: int
    task_id: Optional[str]
    field: str
    message: str

    def __str__(self) -> str:
        who = f" (task_id={self.task_id})" if self.task_id else ""
        return f"line {self.line}{who}: {self.field}: {self.message}"


class DatasetValidationError(ValueError):
    """Raised when a dataset file contains invalid records."""

    def __init__(self, path: PathLike, errors: list[RecordError]):
        self.path = Path(path)
        self.errors = errors
        lines = "\n".join(f"  {err}" for err in errors)
        super().__init__(f"{self.path}: {len(errors)} validation error(s)\n{lines}")


_TASK_TYPE_VALUES = {t.value for t in TaskType}


def _field_path(loc: tuple) -> str:
    # Pydantic prefixes locations with the matched task type; drop it.
    parts = [str(p) for p in loc]
    if parts and parts[0] in _TASK_TYPE_VALUES:
        parts = parts[1:]
    return ".".join(parts) or "(record)"


def _record_error(line_no: int, task_id: Optional[str], item: dict) -> RecordError:
    """Turn one Pydantic error into a RecordError with a readable message."""
    if item["type"] in ("union_tag_invalid", "union_tag_not_found"):
        expected = ", ".join(sorted(_TASK_TYPE_VALUES))
        got = item.get("ctx", {}).get("tag")
        problem = f"unknown task type '{got}'" if got is not None else "missing or not a string"
        return RecordError(line_no, task_id, "task_type", f"{problem}; expected one of: {expected}")
    message = item["msg"].removeprefix("Value error, ")
    return RecordError(line_no, task_id, _field_path(item["loc"]), message)


def validate_dataset(path: PathLike) -> tuple[list[BaseTask], list[RecordError]]:
    """Read a JSONL file and return ``(valid_tasks, errors)`` without raising.

    Checks each record against the schema and checks that task IDs are unique
    within the file. All problems are collected, not just the first.
    """
    tasks: list[BaseTask] = []
    errors: list[RecordError] = []
    first_seen: dict[str, int] = {}

    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(RecordError(line_no, None, "(record)", f"invalid JSON: {exc.msg}"))
                continue
            if not isinstance(record, dict):
                errors.append(RecordError(line_no, None, "(record)", "must be a JSON object"))
                continue

            raw_id = record.get("task_id")
            task_id = raw_id if isinstance(raw_id, str) else None
            try:
                task = parse_task(raw)
            except ValidationError as exc:
                errors.extend(_record_error(line_no, task_id, item) for item in exc.errors())
                continue

            if task.task_id in first_seen:
                errors.append(
                    RecordError(
                        line_no,
                        task.task_id,
                        "task_id",
                        f"duplicate task_id (first seen on line {first_seen[task.task_id]})",
                    )
                )
                continue
            first_seen[task.task_id] = line_no
            tasks.append(task)

    return tasks, errors


def load_dataset(
    path: PathLike, *, expected_source: Union[DataSource, str, None] = None
) -> list[BaseTask]:
    """Load a JSONL dataset, raising ``DatasetValidationError`` on any problem.

    ``expected_source`` guards against mixing data: pass ``"seed"`` or
    ``"synthetic"`` to fail if the file contains tasks from another source.
    """
    tasks, errors = validate_dataset(path)
    if errors:
        raise DatasetValidationError(path, errors)
    if expected_source is not None:
        expected = DataSource(expected_source)
        wrong = [t for t in tasks if t.provenance.source is not expected]
        if wrong:
            ids = ", ".join(t.task_id for t in wrong[:5])
            more = f" (and {len(wrong) - 5} more)" if len(wrong) > 5 else ""
            raise ValueError(
                f"{path}: expected only '{expected.value}' tasks but found "
                f"{len(wrong)} from another source: {ids}{more}"
            )
    return tasks


def _is_relative_path(uri: str) -> bool:
    return "://" not in uri and not Path(uri).is_absolute()


def resolve_audio_path(task: BaseTask, dataset_path: PathLike) -> Optional[Path]:
    """Where a task's audio file is. A relative ``audio_uri`` is relative to
    the dataset file's folder. None if the task has no audio; a URI with a
    scheme (``https://...``) is returned unchanged as a Path."""
    uri = getattr(task.input, "audio_uri", None)
    if uri is None:
        return None
    if not _is_relative_path(uri):
        return Path(uri)
    return Path(dataset_path).parent / uri


def rebase_audio_uri(task: BaseTask, from_dataset: PathLike, to_dataset: PathLike) -> BaseTask:
    """Copy of ``task`` whose relative ``audio_uri`` still points at the same
    file when the task is written to ``to_dataset`` instead of ``from_dataset``."""
    uri = getattr(task.input, "audio_uri", None)
    if uri is None or not _is_relative_path(uri):
        return task
    target = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(from_dataset)), uri))
    new_uri = Path(os.path.relpath(target, os.path.dirname(os.path.abspath(to_dataset)))).as_posix()
    if new_uri == uri:
        return task
    return task.model_copy(update={"input": task.input.model_copy(update={"audio_uri": new_uri})})


def _as_set(value, enum_cls: Optional[type[Enum]] = None) -> Optional[set]:
    """Normalize a filter argument (single value or iterable) to a set."""
    if value is None:
        return None
    items = [value] if isinstance(value, (str, Enum)) else list(value)
    if enum_cls is not None:
        return {enum_cls(item) for item in items}  # ValueError on unknown values
    return set(items)


def filter_tasks(
    tasks: Iterable[BaseTask],
    *,
    task_type=None,
    difficulty=None,
    language=None,
    source=None,
    review_status=None,
) -> list[BaseTask]:
    """Return tasks matching every given criterion.

    Each criterion accepts a single value or a collection of allowed values,
    as enum members or their string values. ``None`` means "do not filter".
    Unknown values (e.g. ``difficulty="impossible"``) raise ``ValueError``.
    """
    types = _as_set(task_type, TaskType)
    difficulties = _as_set(difficulty, Difficulty)
    languages = _as_set(language)
    sources = _as_set(source, DataSource)
    statuses = _as_set(review_status, ReviewStatus)

    return [
        t
        for t in tasks
        if (types is None or t.task_type in types)
        and (difficulties is None or t.difficulty in difficulties)
        and (languages is None or t.language in languages)
        and (sources is None or t.provenance.source in sources)
        and (statuses is None or t.provenance.review_status in statuses)
    ]


def summarize(tasks: Iterable[BaseTask]) -> dict:
    """Count tasks by type, difficulty, language, source, and review status.

    All counts are computed from the given tasks; nothing is estimated.
    """
    tasks = list(tasks)
    by_type_difficulty: dict[str, dict[str, int]] = {}
    for t in tasks:
        row = by_type_difficulty.setdefault(t.task_type.value, {})
        row[t.difficulty.value] = row.get(t.difficulty.value, 0) + 1

    audio_tasks = [t for t in tasks if t.has_audio is not None]
    return {
        "total": len(tasks),
        "by_task_type": dict(Counter(t.task_type.value for t in tasks)),
        "by_difficulty": dict(Counter(t.difficulty.value for t in tasks)),
        "by_task_type_and_difficulty": by_type_difficulty,
        "by_language": dict(Counter(t.language for t in tasks)),
        "by_source": dict(Counter(t.provenance.source.value for t in tasks)),
        "by_authoring": dict(Counter(t.provenance.authoring.value for t in tasks)),
        "by_review_status": dict(Counter(t.provenance.review_status.value for t in tasks)),
        "by_split": dict(Counter(t.split.value if t.split else "unassigned" for t in tasks)),
        "audio": {
            "audio_based_tasks": len(audio_tasks),
            "with_audio": sum(1 for t in audio_tasks if t.has_audio),
        },
    }
