"""Generation pipeline: seeds in, validated synthetic dataset and manifest out."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from polyflow_eval.dataset import filter_tasks
from polyflow_eval.generation.base import Rejection, TaskGenerator, content_key
from polyflow_eval.schema import BaseTask, DataSource, parse_task
from polyflow_eval.version import __version__

PathLike = Union[str, Path]


@dataclass
class GenerationReport:
    """Counts describing one pipeline run. Everything here is measured, not estimated."""

    requested: int
    generated: int
    seed_tasks_considered: int
    seed_tasks_used: int
    seed_tasks_without_variations: list[str]
    by_strategy: dict[str, int]
    by_task_type: dict[str, int]
    duplicates_dropped: int
    rejected: list[Rejection] = field(default_factory=list)

    @property
    def shortfall(self) -> int:
        return self.requested - self.generated


@dataclass
class GenerationResult:
    tasks: list[BaseTask]
    report: GenerationReport


class GenerationPipeline:
    """Runs a generator over seed tasks and collects ``count`` synthetic tasks.

    Checks applied to every generated task (structural only; they cannot tell
    whether a sentence is natural or a label is still right):

    - it passes the task schema (done by the generator, re-checked here);
    - it is synthetic, unreviewed, and names exactly one parent in the seed set;
    - its content differs from every seed task and every other generated task;
    - its task ID is unique.
    """

    def __init__(self, generator: TaskGenerator) -> None:
        self.generator = generator

    def run(
        self,
        seed_tasks: Sequence[BaseTask],
        count: int,
        task_types: Optional[Iterable] = None,
    ) -> GenerationResult:
        if count <= 0:
            raise ValueError("count must be a positive integer")
        not_seed = [t.task_id for t in seed_tasks if t.provenance.source is not DataSource.SEED]
        if not_seed:
            raise ValueError(
                "generation input must contain only seed tasks; found non-seed: "
                + ", ".join(not_seed[:5])
            )

        seeds = filter_tasks(seed_tasks, task_type=task_types)
        seed_ids = {t.task_id for t in seeds}
        rejected_before = len(self.generator.rejected)

        # Ask each seed for its variations, then take one per seed in turn so
        # the output is spread evenly across seeds.
        pools = [list(self.generator.generate(seed, count)) for seed in seeds]
        without = [seed.task_id for seed, pool in zip(seeds, pools) if not pool]

        seen_content = {content_key(t) for t in seed_tasks}
        seen_ids: set[str] = set()
        picked: list[tuple[int, BaseTask]] = []
        duplicates = 0
        while len(picked) < count and any(pools):
            for seed_index, pool in enumerate(pools):
                if len(picked) >= count:
                    break
                while pool:
                    task = pool.pop(0)
                    self._check(task, seeds[seed_index].task_id, seed_ids)
                    key = content_key(task)
                    if key in seen_content or task.task_id in seen_ids:
                        duplicates += 1
                        continue
                    seen_content.add(key)
                    seen_ids.add(task.task_id)
                    picked.append((seed_index, task))
                    break

        picked.sort(key=lambda item: item[0])  # group by parent, keep pick order within
        tasks = [task for _, task in picked]
        report = GenerationReport(
            requested=count,
            generated=len(tasks),
            seed_tasks_considered=len(seeds),
            seed_tasks_used=len({i for i, _ in picked}),
            seed_tasks_without_variations=without,
            by_strategy=dict(Counter(t.provenance.generator.strategy for t in tasks)),
            by_task_type=dict(Counter(t.task_type.value for t in tasks)),
            duplicates_dropped=duplicates,
            rejected=list(self.generator.rejected[rejected_before:]),
        )
        return GenerationResult(tasks, report)

    @staticmethod
    def _check(task: BaseTask, expected_parent: str, seed_ids: set[str]) -> None:
        """Fail loudly if a generator returns something it must never return."""
        parse_task(task.model_dump_json())  # full strict re-validation
        prov = task.provenance
        problems = []
        if prov.source is not DataSource.SYNTHETIC:
            problems.append("provenance.source is not 'synthetic'")
        if prov.review_status.value != "unreviewed":
            problems.append("generated tasks must be 'unreviewed'")
        parents = prov.generator.parent_task_ids if prov.generator else []
        if parents != [expected_parent] or expected_parent not in seed_ids:
            problems.append(f"parent_task_ids must be ['{expected_parent}'], got {parents}")
        if problems:
            raise ValueError(f"generator returned an invalid task {task.task_id}: " + "; ".join(problems))


def file_sha256(path: PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_path_for(output_path: PathLike) -> Path:
    return Path(output_path).with_suffix(".manifest.json")


def write_outputs(
    result: GenerationResult, output_path: PathLike, config: dict
) -> tuple[Path, Path]:
    """Write the dataset (JSONL) and a manifest describing how it was made.

    ``config`` is whatever is needed to rerun the generation (seed, strategies,
    seed data path and hash, and so on). Returns ``(dataset_path, manifest_path)``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in result.tasks:
            handle.write(json.dumps(task.model_dump(mode="json"), ensure_ascii=False) + "\n")

    report = asdict(result.report)
    manifest = {
        "polyflow_eval_version": __version__,
        "config": config,
        "output_sha256": file_sha256(output_path),
        "report": report,
        "note": (
            "All tasks are synthetic and unreviewed. Automatic checks are "
            "structural only; meaning and label correctness are not verified."
        ),
    }
    manifest_path = manifest_path_for(output_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path, manifest_path
