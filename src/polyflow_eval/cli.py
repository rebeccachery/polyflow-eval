"""Command-line interface.

``polyflow-eval inspect <dataset.jsonl>``  validate and summarize a dataset
``polyflow-eval generate --count 100``     generate synthetic tasks from seeds
``polyflow-eval validate [dataset]``       run quality checks and save results
``polyflow-eval review ...``               inspect flagged tasks, approve or reject
``polyflow-eval export [dataset]``         write a filtered dataset
``polyflow-eval evaluate --model baseline`` run a model and store predictions and metrics
``polyflow-eval compare RUN_A RUN_B``      compare two evaluation runs
``polyflow-eval report --runs RUN ...``    write a benchmark report
``polyflow-eval demo``                     run everything on the bundled data
``polyflow-eval ingest-asr cmu``          turn a speech corpus into tasks with real audio
``polyflow-eval transcribe``              run a speech model over a dataset (resumable)
``polyflow-eval asr-report RUN ...``      compare ASR runs: WER/CER with speaker-bootstrap intervals
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from typing import Optional, Sequence

from polyflow_eval import cli_asr, cli_eval, cli_qc, cli_report
from polyflow_eval.dataset import filter_tasks, summarize, validate_dataset
from polyflow_eval.generation import (
    STRATEGY_NAMES,
    GenerationPipeline,
    RuleBasedGenerator,
    write_outputs,
)
from polyflow_eval.generation.base import get_text
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.schema import DataSource, Difficulty, ReviewStatus, TaskType

_DIFFICULTY_ORDER = [d.value for d in Difficulty]
DEFAULT_SEED_DATA = "data/seed/ht_seed_v0.jsonl"
DEFAULT_OUTPUT = "data/synthetic/ht_synthetic_v0.jsonl"


def _values(enum_cls) -> list[str]:
    return [member.value for member in enum_cls]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polyflow-eval", description="Evaluation dataset tools."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser(
        "inspect",
        help="Validate a JSONL dataset and summarize it.",
        description=(
            "Validate a JSONL dataset and print task counts. Exits with status 1 "
            "and lists every problem if any record is invalid."
        ),
    )
    inspect.add_argument("path", help="Path to a JSONL dataset file.")
    inspect.add_argument("--task-type", action="append", choices=_values(TaskType))
    inspect.add_argument("--difficulty", action="append", choices=_values(Difficulty))
    inspect.add_argument("--language", action="append")
    inspect.add_argument("--source", action="append", choices=_values(DataSource))
    inspect.add_argument("--review-status", action="append", choices=_values(ReviewStatus))
    inspect.add_argument(
        "--show", type=int, default=0, metavar="N", help="Also print the first N matching tasks."
    )
    inspect.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    inspect.set_defaults(func=_cmd_inspect)

    generate = sub.add_parser(
        "generate",
        help="Generate synthetic tasks from seed tasks (rule-based, no API keys).",
        description=(
            "Generate synthetic variations of seed tasks with the rule-based "
            "generator and write them, plus a manifest, to the output path. "
            "The same seed data, --seed, strategies, task types and --created-at "
            "always produce the same file. All output is marked unreviewed."
        ),
    )
    generate.add_argument("--count", type=int, required=True, help="Number of tasks to generate.")
    generate.add_argument(
        "--seed-data", default=DEFAULT_SEED_DATA, help=f"Seed dataset (default: {DEFAULT_SEED_DATA})."
    )
    generate.add_argument(
        "--output", default=DEFAULT_OUTPUT, help=f"Output JSONL path (default: {DEFAULT_OUTPUT})."
    )
    generate.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    generate.add_argument(
        "--task-type",
        action="append",
        choices=_values(TaskType),
        help="Only generate from seeds of this type. Repeatable. Default: all.",
    )
    generate.add_argument(
        "--strategy",
        action="append",
        choices=STRATEGY_NAMES,
        help="Generation strategy to use. Repeatable. Default: all.",
    )
    generate.add_argument(
        "--created-at",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
        help="Creation date written into provenance (default: today).",
    )
    generate.add_argument(
        "--preview", type=int, default=0, metavar="N", help="Print N parent/variation pairs."
    )
    generate.set_defaults(func=_cmd_generate)

    cli_qc.add_parsers(sub)
    cli_eval.add_parsers(sub)
    cli_report.add_parsers(sub)
    cli_asr.add_parsers(sub)
    return parser


def _print_counts(title: str, counts: dict[str, int], out) -> None:
    print(f"\n{title}", file=out)
    if not counts:
        print("  (none)", file=out)
    for key, value in sorted(counts.items()):
        print(f"  {key:<28}{value:>5}", file=out)


def _print_summary(summary: dict, out) -> None:
    print(f"Tasks: {summary['total']}", file=out)

    print("\nBy task type and difficulty", file=out)
    header = "".join(f"{d:>8}" for d in _DIFFICULTY_ORDER)
    print(f"  {'':<28}{header}{'total':>8}", file=out)
    table = summary["by_task_type_and_difficulty"]
    for task_type in sorted(table):
        row = table[task_type]
        cells = "".join(f"{row.get(d, 0):>8}" for d in _DIFFICULTY_ORDER)
        print(f"  {task_type:<28}{cells}{sum(row.values()):>8}", file=out)
    totals = "".join(f"{summary['by_difficulty'].get(d, 0):>8}" for d in _DIFFICULTY_ORDER)
    print(f"  {'total':<28}{totals}{summary['total']:>8}", file=out)

    _print_counts("By language", summary["by_language"], out)
    _print_counts("By source", summary["by_source"], out)
    _print_counts("By authoring method", summary["by_authoring"], out)
    _print_counts("By review status", summary["by_review_status"], out)

    if set(summary["by_split"]) != {"unassigned"}:
        _print_counts("By split", summary["by_split"], out)

    audio = summary["audio"]
    print(
        f"\nAudio: {audio['with_audio']} of {audio['audio_based_tasks']} "
        "audio-based tasks have an audio file",
        file=out,
    )


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        tasks, errors = validate_dataset(args.path)
    except OSError as exc:
        print(f"error: cannot read {args.path}: {exc.strerror or exc}", file=sys.stderr)
        return 2

    if errors:
        print(f"{args.path}: {len(errors)} validation error(s)", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    selected = filter_tasks(
        tasks,
        task_type=args.task_type,
        difficulty=args.difficulty,
        language=args.language,
        source=args.source,
        review_status=args.review_status,
    )
    summary = summarize(selected)

    if args.json:
        if args.show > 0:
            summary["tasks"] = [t.model_dump(mode="json") for t in selected[: args.show]]
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(f"Dataset: {args.path}")
    if len(selected) != len(tasks):
        print(f"Filter matched {len(selected)} of {len(tasks)} tasks")
    _print_summary(summary, sys.stdout)
    if args.show > 0:
        print(f"\nFirst {min(args.show, len(selected))} task(s)")
        for task in selected[: args.show]:
            print(json.dumps(task.model_dump(mode="json"), ensure_ascii=False))
    return 0


def _describe(task) -> str:
    """One-line view of the part of a task that generation changes."""
    text = get_text(task)
    if text is not None:
        return text
    errors = len(task.reference.errors)
    return f"target: {task.input.target_text!r}  attempt: {task.input.attempt_text!r}  errors: {errors}"


def _cmd_generate(args: argparse.Namespace) -> int:
    try:
        seed_tasks, errors = validate_dataset(args.seed_data)
    except OSError as exc:
        print(f"error: cannot read {args.seed_data}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    if errors:
        print(f"{args.seed_data}: {len(errors)} validation error(s)", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    generator = RuleBasedGenerator(
        strategies=args.strategy, seed=args.seed, created_at=args.created_at
    )
    try:
        result = GenerationPipeline(generator).run(
            seed_tasks, count=args.count, task_types=args.task_type
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    config = {
        "generator": generator.name,
        "seed": args.seed,
        "count": args.count,
        "strategies": generator.strategy_names,
        "task_types": sorted(args.task_type) if args.task_type else None,
        "created_at": generator.created_at.isoformat(),
        "seed_data": str(args.seed_data),
        "seed_data_sha256": file_sha256(args.seed_data),
    }
    output_path, manifest_path = write_outputs(result, args.output, config)

    report = result.report
    print(f"Generated {report.generated} of {report.requested} requested synthetic tasks")
    print(f"  from {report.seed_tasks_used} of {report.seed_tasks_considered} seed tasks")
    print(f"  random seed: {args.seed}   created_at: {config['created_at']}")
    _print_counts("By task type", report.by_task_type, sys.stdout)
    _print_counts("By strategy", report.by_strategy, sys.stdout)
    print(f"\nDropped: {report.duplicates_dropped} duplicate(s), {len(report.rejected)} invalid")
    for rejection in report.rejected:
        print(f"  {rejection.parent_task_id} [{rejection.strategy}]: {rejection.reason}")
    if report.seed_tasks_without_variations:
        ids = ", ".join(report.seed_tasks_without_variations)
        print(f"Seed tasks with no variations: {ids}")
    if report.shortfall > 0:
        print(
            f"\nwarning: {report.shortfall} fewer than requested; the selected "
            "seeds and strategies have no more distinct variations",
            file=sys.stderr,
        )

    if args.preview > 0:
        by_id = {t.task_id: t for t in seed_tasks}
        print(f"\nPreview ({min(args.preview, len(result.tasks))} task(s))")
        step = max(1, len(result.tasks) // args.preview)
        for task in result.tasks[::step][: args.preview]:
            gen = task.provenance.generator
            parent = by_id[gen.parent_task_ids[0]]
            print(f"  {task.task_id}  [{gen.strategy}]")
            print(f"    parent : {_describe(parent)}")
            print(f"    variant: {_describe(task)}")

    print(f"\nWrote {output_path}")
    print(f"Wrote {manifest_path}")
    print("All generated tasks are unreviewed; checks are structural only.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except cli_qc.CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
