"""``report`` and ``demo`` commands."""

from __future__ import annotations

import json
import shlex
import shutil
import sys
from pathlib import Path

from polyflow_eval.cli_qc import CliError
from polyflow_eval.reporting import ReportError, ReportInputs, write_report

DEFAULT_SEED_DATA = "data/seed/ht_seed_v0.jsonl"
DEFAULT_GENERATED = "data/synthetic/ht_synthetic_v0.jsonl"
DEFAULT_DECISIONS = "data/review/decisions.jsonl"
DEFAULT_DEMO_CONFIG = "configs/demo.json"
DEMO_MARKER = ".polyflow-demo"


def add_parsers(sub) -> None:
    report = sub.add_parser(
        "report",
        help="Write a benchmark report from saved pipeline outputs.",
        description=(
            "Summarize generation, validation, review and one or more evaluation runs "
            "as Markdown (plus the same data as JSON). Every number comes from the "
            "files given; nothing is estimated. The first run is compared with each other run."
        ),
    )
    report.add_argument("--runs", nargs="+", required=True, metavar="RUN_DIR", help="Evaluation run folders.")
    report.add_argument("--dataset", help="The dataset the runs were evaluated on. Default: the one recorded in the first run.")
    report.add_argument("--generated", default=DEFAULT_GENERATED, help=f"Generated dataset (default: {DEFAULT_GENERATED}).")
    report.add_argument("--seed-data", default=DEFAULT_SEED_DATA, help=f"Seed dataset (default: {DEFAULT_SEED_DATA}).")
    report.add_argument("--validation", help="Validation results for the generated dataset. Default: data/validation/<generated>.validation.jsonl")
    report.add_argument("--decisions", default=DEFAULT_DECISIONS, help=f"Review decisions file (default: {DEFAULT_DECISIONS}).")
    report.add_argument("--note", action="append", default=[], help="A note to print under Limitations. Repeatable.")
    report.add_argument("--failure-cases", type=int, default=3, metavar="N", help="Wrong answers to show per run and task type (default: 3).")
    report.add_argument("--output", default="reports/report.md", help="Markdown output path (default: reports/report.md).")
    report.set_defaults(func=_cmd_report)

    demo = sub.add_parser(
        "demo",
        help="Run the whole pipeline on the bundled data and write a report.",
        description=(
            "Generate, validate, export, evaluate two baseline configurations, compare "
            "them and write a report, all into one folder. Prints the equivalent "
            "commands. Run from the repository root. Needs no network or API keys."
        ),
    )
    demo.add_argument("--config", default=DEFAULT_DEMO_CONFIG, help=f"Demo config (default: {DEFAULT_DEMO_CONFIG}).")
    demo.add_argument("--output", default="demo", help="Folder for all demo outputs (default: demo). Replaced on each run.")
    demo.set_defaults(func=_cmd_demo)


def _cmd_report(args) -> int:
    generated = args.generated if Path(args.generated).exists() else None
    validation = args.validation
    if validation is None and generated:
        default = Path("data/validation") / f"{Path(generated).stem}.validation.jsonl"
        validation = str(default) if default.exists() else None
    inputs = ReportInputs(
        runs=args.runs,
        dataset=args.dataset,
        generated=generated,
        seed_data=args.seed_data if Path(args.seed_data).exists() else None,
        validation=validation,
        decisions=args.decisions,
        notes=args.note,
        failure_cases=args.failure_cases,
    )
    try:
        markdown, data = write_report(inputs, args.output)
    except (ReportError, OSError) as exc:
        raise CliError(str(exc), code=1)
    print(f"Wrote {markdown}")
    print(f"Wrote {data}")
    return 0


# --------------------------------------------------------------------------
# demo
# --------------------------------------------------------------------------


def _load_demo_config(path: str) -> dict:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise CliError(f"cannot read demo config {path}: {exc.strerror or exc} (run from the repository root)")
    for key in ("seed_data", "generation", "models"):
        if key not in config:
            raise CliError(f"demo config {path} has no '{key}'")
    return config


def _prepare_output(folder: Path) -> None:
    """Start from an empty folder. Only ever deletes a folder an earlier demo made."""
    if folder.exists():
        if not (folder / DEMO_MARKER).exists():
            if any(folder.iterdir()):
                raise CliError(f"{folder} exists and was not made by 'polyflow-eval demo'; choose another --output")
        else:
            shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DEMO_MARKER).write_text("Created by polyflow-eval demo. Safe to delete.\n", encoding="utf-8")


def _cmd_demo(args) -> int:
    from polyflow_eval.cli import main  # imported here to avoid a cycle

    config = _load_demo_config(args.config)
    seed_data = config["seed_data"]
    if not Path(seed_data).exists():
        raise CliError(f"seed data not found: {seed_data} (run from the repository root)")
    out = Path(args.output)
    _prepare_output(out)

    # Optional config keys, so the same demo can run another dataset and adapter
    # (configs/agent_demo.json): "dataset_name" and "model".
    stem = config.get("dataset_name", "ht_synthetic_v0")
    model_kind = config.get("model", "baseline")
    generated = out / "synthetic" / f"{stem}.jsonl"
    validation = out / "validation" / f"{stem}.validation.jsonl"
    decisions = out / "review" / "decisions.jsonl"  # intentionally absent: no human review in the demo
    export = out / "export" / f"{stem}.jsonl"
    gen, exp = config["generation"], config.get("export", {})

    steps = [
        ("Generate synthetic tasks from the seed set", [
            "generate", "--count", str(gen["count"]), "--seed", str(gen["seed"]),
            "--created-at", gen["created_at"], "--seed-data", seed_data, "--output", str(generated),
            *[a for s in gen.get("strategies") or [] for a in ("--strategy", s)],
            *[a for t in gen.get("task_types") or [] for a in ("--task-type", t)],
        ]),
        ("Validate the generated tasks", [
            "validate", str(generated), "--seed-data", seed_data, "--decisions", str(decisions),
            "--output", str(validation),
        ]),
        ("Export: drop failed or rejected tasks, assign splits", [
            "export", str(generated), "--seed-data", seed_data, "--decisions", str(decisions), "--output", str(export),
            *(["--exclude-unreviewed"] if exp.get("exclude_unreviewed") else []),
            *(["--assign-splits", "--split-salt", str(exp.get("split_salt", "0"))] if exp.get("assign_splits") else []),
        ]),
    ]
    run_dirs = []
    for model in config["models"]:
        run_dir = out / "runs" / f"{model_kind}-{model['version']}"
        run_dirs.append(run_dir)
        steps.append((f"Evaluate {model_kind} '{model['version']}'", [
            "evaluate", "--model", model_kind, "--dataset", str(export), "--config", model["config"],
            "--model-version", model["version"], "--output", str(run_dir),
            *(["--allow-unreviewed"] if config.get("allow_unreviewed") else []),
        ]))
    if len(run_dirs) >= 2:
        steps.append(("Compare the two runs", ["compare", str(run_dirs[0]), str(run_dirs[1]), "--output", str(out / "comparison.json")]))
    report_args = [
        "report", "--runs", *map(str, run_dirs), "--dataset", str(export), "--generated", str(generated),
        "--seed-data", seed_data, "--validation", str(validation), "--decisions", str(decisions),
        "--output", str(out / "report.md"),
    ]
    for note in config.get("report_notes", []):
        report_args += ["--note", note]
    steps.append(("Write the report", report_args))

    for number, (title, step_args) in enumerate(steps, start=1):
        print(f"\n=== {number}/{len(steps)} {title}")
        shown = [a if not a.startswith("--note") else a for a in step_args]
        print("$ polyflow-eval " + " ".join(shlex.quote(a) for a in shown))
        sys.stdout.flush()
        code = main(step_args)
        if code != 0:
            print(f"\nDemo stopped: step {number} exited with status {code}.", file=sys.stderr)
            return code

    print(f"\nDemo finished. Open {out / 'report.md'}")
    return 0
