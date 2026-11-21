"""Evaluation commands: ``evaluate`` and ``compare``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from polyflow_eval.agent.baseline import BaselineAgent
from polyflow_eval.cli_qc import CliError
from polyflow_eval.dataset import DatasetValidationError, load_dataset
from polyflow_eval.evaluation import (
    BaselineAdapter,
    EvalConfig,
    IncomparableRunsError,
    PrecomputedAdapter,
    UnreviewedDataError,
    compare_runs,
    load_run,
    run_evaluation,
    write_run,
)
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.schema import TaskType

DEFAULT_DATASET = "data/exports/ht_synthetic_v0.jsonl"
MODELS = ("baseline", "agent-baseline", "precomputed")


def add_parsers(sub) -> None:
    evaluate = sub.add_parser(
        "evaluate",
        help="Run a model on a dataset and store predictions and metrics.",
        description=(
            "Run a model adapter over a dataset, save every prediction, and compute "
            "metrics. Refuses datasets containing unreviewed tasks unless "
            "--allow-unreviewed is given. The same inputs always produce the same files."
        ),
    )
    evaluate.add_argument("--model", required=True, choices=MODELS, help="Which adapter to run.")
    evaluate.add_argument("--dataset", default=DEFAULT_DATASET, help=f"Dataset to evaluate on (default: {DEFAULT_DATASET}).")
    evaluate.add_argument("--config", help="Evaluation config (JSON): normalization, task types, model settings.")
    evaluate.add_argument("--model-version", help="Version label stored with the results. Required for --model precomputed.")
    evaluate.add_argument("--model-name", help="Model name stored with the results (precomputed models).")
    evaluate.add_argument("--predictions", help="JSONL file of predictions, for --model precomputed.")
    evaluate.add_argument("--output", help="Directory for results. Default: runs/<model>-<run id>")
    evaluate.add_argument("--task-type", action="append", choices=[t.value for t in TaskType], help="Only evaluate this task type. Repeatable.")
    evaluate.add_argument("--allow-unreviewed", action="store_true", help="Evaluate even if tasks have not been reviewed by a person.")
    evaluate.add_argument(
        "--timing", action="store_true",
        help="Also record how long each prediction took (timing.jsonl, timing_summary.json). "
        "Timings differ between runs, so they are kept out of metrics.json and the run ID.",
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    compare = sub.add_parser(
        "compare",
        help="Compare two evaluation runs made on the same dataset.",
        description="Show metric differences (B minus A) and per-task head-to-head counts for two runs.",
    )
    compare.add_argument("run_a", help="Directory of the first run (A).")
    compare.add_argument("run_b", help="Directory of the second run (B).")
    compare.add_argument("--output", help="Also save the comparison as JSON to this path.")
    compare.set_defaults(func=_cmd_compare)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _cmd_evaluate(args) -> int:
    if not Path(args.dataset).exists():
        raise CliError(
            f"dataset not found: {args.dataset} (create one with 'polyflow-eval export', or pass --dataset)"
        )
    try:
        config = EvalConfig.from_file(args.config) if args.config else EvalConfig()
        if args.task_type:
            config = replace(config, task_types=tuple(sorted(args.task_type)))
        if args.allow_unreviewed:
            config = replace(config, allow_unreviewed=True)

        if args.model == "baseline":
            adapter = BaselineAdapter(config.model, version=args.model_version)
        elif args.model == "agent-baseline":
            adapter = BaselineAgent(config.model, version=args.model_version)
        else:
            if not args.predictions or not args.model_version:
                raise CliError("--model precomputed needs --predictions FILE and --model-version")
            adapter = PrecomputedAdapter(args.predictions, args.model_name or "precomputed", args.model_version)
    except (OSError, ValueError) as exc:
        raise CliError(f"invalid evaluation setup: {exc}")

    try:
        tasks = load_dataset(args.dataset)
    except DatasetValidationError as exc:
        raise CliError(f"the dataset is invalid; run 'polyflow-eval validate' on it:\n{exc}", code=1)

    info = {"path": str(args.dataset), "sha256": file_sha256(args.dataset)}
    try:
        run = run_evaluation(tasks, adapter, config, info, record_timing=args.timing)
    except UnreviewedDataError as exc:
        raise CliError(str(exc), code=1)
    except ValueError as exc:
        raise CliError(str(exc), code=1)

    summary = run.summary
    out = write_run(run, args.output or Path("runs") / f"{adapter.name}-{summary['run_id']}")

    counts = summary["counts"]
    print(f"Run {summary['run_id']}: model {adapter.name} (version {adapter.version})")
    print(f"Dataset: {args.dataset}  ({counts['tasks']} tasks)")
    print(f"Predictions: {counts['ok']} answered, {counts['abstained']} abstained, {counts['failed']} failed")

    shown = {
        "speech_transcription": ["wer", "cer", "wer_answered_only", "cer_answered_only"],
        "intent_classification": ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
        "pronunciation_evaluation": ["word_accuracy", "missing_or_unclear_rate"],
        "agent_tool_use": [
            "task_completion_rate", "tool_selection_accuracy", "tool_argument_accuracy",
            "final_state_accuracy", "final_answer_accuracy", "invalid_tool_calls", "unnecessary_tool_calls",
        ],
    }
    for task_type, metrics in summary["metrics"].items():
        print(f"\n{task_type}  ({metrics['tasks']} tasks: {metrics['answered']} answered, "
              f"{metrics['abstained']} abstained, {metrics['failed']} failed)")
        for name in shown[task_type] + ["abstention_rate"]:
            print(f"  {name:<28}{_fmt(metrics[name]):>10}")
        if metrics.get("failure_counts"):
            print("  tasks per failure (a task can have several; all are in per_task_metrics.jsonl)")
            for code, count in metrics["failure_counts"].items():
                print(f"    {code:<26}{count:>10}")

    failed = [p for p in run.predictions if p["status"] == "failed"]
    if failed:
        print(f"\nFailed predictions ({len(failed)}), each counted as a wrong answer:")
        for p in failed[:10]:
            print(f"  {p['task_id']}: {p['detail']}")
        if len(failed) > 10:
            print(f"  ... and {len(failed) - 10} more in {out / 'predictions.jsonl'}")
    if summary["caveats"]:
        print("\nCaveats")
        for caveat in summary["caveats"]:
            print(f"  - {caveat}")
    print(f"\nWrote {out}/ (predictions.jsonl, per_task_metrics.jsonl, metrics.json)")
    return 0


def _cmd_compare(args) -> int:
    try:
        a, b = load_run(args.run_a), load_run(args.run_b)
    except (OSError, ValueError) as exc:
        raise CliError(f"cannot read run: {exc}")
    try:
        comparison = compare_runs(a, b)
    except IncomparableRunsError as exc:
        raise CliError(f"these runs cannot be compared: {exc}", code=1)

    print(f"A: {comparison['a']['label']}")
    print(f"B: {comparison['b']['label']}")
    print(f"Dataset: {comparison['dataset'].get('path')}  ({comparison['dataset']['tasks']} tasks)")
    for task_type, block in comparison["task_types"].items():
        print(f"\n{task_type}  ({block['tasks']} tasks)")
        print(f"  {'metric':<26}{'A':>10}{'B':>10}{'B - A':>10}")
        for name, row in block["metrics"].items():
            delta = "n/a" if row["b_minus_a"] is None else f"{row['b_minus_a']:+.4f}"
            print(f"  {name:<26}{_fmt(row['a']):>10}{_fmt(row['b']):>10}{delta:>10}")
        per_task = block["per_task"]
        print(f"  per task ({per_task['score']}): B better on {per_task['b_better']}, "
              f"A better on {per_task['a_better']}, same on {per_task['same']}")
    print("\nCaveats")
    for caveat in comparison["caveats"]:
        print(f"  - {caveat}")
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {path}")
    return 0
