"""Quality-control commands: ``validate``, ``review`` and ``export``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from polyflow_eval.dataset import DatasetValidationError, load_dataset, validate_dataset
from polyflow_eval.export import export_tasks, write_export
from polyflow_eval.generation.base import get_text
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.review import (
    APPROVE,
    REJECT,
    current_decision,
    latest_decisions,
    load_decisions,
    record_decision,
)
from polyflow_eval.schema import (
    AgentToolUseTask,
    BaseTask,
    IntentClassificationTask,
    PronunciationEvaluationTask,
)
from polyflow_eval.validation import (
    CHECK_NAMES,
    DATASET_LEVEL,
    Status,
    ValidationConfig,
    load_results,
    run_validation,
    save_results,
    summarize_results,
    task_verdicts,
    validate_tasks,
)
from polyflow_eval.validation.results import summary_path_for

DEFAULT_SEED_DATA = "data/seed/ht_seed_v0.jsonl"
DEFAULT_DATASET = "data/synthetic/ht_synthetic_v0.jsonl"
DEFAULT_DECISIONS = "data/review/decisions.jsonl"
_STATUS_ORDER = ["passed", "needs_review", "failed", "skipped"]


def _default_validation_path(dataset: str) -> str:
    return str(Path("data/validation") / f"{Path(dataset).stem}.validation.jsonl")


def _default_export_path(dataset: str) -> str:
    return str(Path("data/exports") / f"{Path(dataset).stem}.jsonl")


def _add_common(parser: argparse.ArgumentParser, dataset_positional: bool = True) -> None:
    if dataset_positional:
        parser.add_argument(
            "dataset", nargs="?", default=DEFAULT_DATASET,
            help=f"Dataset to work on (default: {DEFAULT_DATASET}).",
        )
    else:
        parser.add_argument(
            "--dataset", default=DEFAULT_DATASET, help=f"Dataset (default: {DEFAULT_DATASET})."
        )
    parser.add_argument(
        "--seed-data", default=DEFAULT_SEED_DATA,
        help=f"Seed dataset used to look up parents (default: {DEFAULT_SEED_DATA}).",
    )
    parser.add_argument(
        "--no-seed-data", action="store_true", help="Do not use seed data (parent checks are skipped)."
    )
    parser.add_argument(
        "--decisions", default=DEFAULT_DECISIONS,
        help=f"Review decisions file (default: {DEFAULT_DECISIONS}).",
    )


def _add_rule_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="JSON file with validation rules.")
    parser.add_argument(
        "--disable", action="append", choices=[c for c in CHECK_NAMES if c != "schema"],
        default=[], help="Disable a check. Repeatable.",
    )
    parser.add_argument(
        "--near-duplicate-threshold", type=float, default=None, metavar="0-1",
        help="Similarity at or above which two tasks count as near-duplicates (default: 0.9).",
    )


def add_parsers(sub) -> None:
    validate = sub.add_parser(
        "validate",
        help="Run quality checks on a dataset and save the results.",
        description=(
            "Run every validation check on a dataset, save one result per task "
            "per check, and print a summary. Exits with status 1 if any check failed."
        ),
    )
    _add_common(validate)
    _add_rule_options(validate)
    validate.add_argument("--output", help="Where to save results (JSONL). Default: data/validation/<dataset>.validation.jsonl")
    validate.set_defaults(func=_cmd_validate)

    review = sub.add_parser(
        "review",
        help="Inspect flagged tasks and record approve/reject decisions.",
        description="Human review of validated tasks. Decisions are appended to the decisions file.",
    )
    review_sub = review.add_subparsers(dest="review_command", required=True)

    def review_parser(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = review_sub.add_parser(name, help=help_text, description=help_text)
        _add_common(parser, dataset_positional=False)
        parser.add_argument("--validation", help="Validation results file. Default: data/validation/<dataset>.validation.jsonl")
        return parser

    status_choices = ["needs_review", "failed", "passed", "all"]
    listing = review_parser("list", "List tasks waiting for review.")
    listing.add_argument("--status", choices=status_choices, default="needs_review")
    listing.add_argument("--include-decided", action="store_true", help="Also list tasks that already have a decision.")
    listing.add_argument("--limit", type=int, default=0, help="Show at most N tasks.")
    listing.set_defaults(func=_cmd_review_list)

    show = review_parser("show", "Show one task with its parent, reference and flags.")
    show.add_argument("task_id")
    show.set_defaults(func=_cmd_review_show)

    for name, help_text in ((APPROVE, "Approve one or more tasks."), (REJECT, "Reject one or more tasks.")):
        decide = review_parser(name, help_text)
        decide.add_argument("task_ids", nargs="+", metavar="task_id")
        decide.add_argument("--reviewer", required=True, help="Your name or reviewer ID.")
        decide.add_argument("--reason", default="", required=(name == REJECT), help="Why. Required for rejections.")
        if name == APPROVE:
            decide.add_argument(
                "--verified", action="store_true",
                help="Record 'human_verified': you are qualified and confirm the reference is correct.",
            )
        decide.set_defaults(func=_cmd_review_decide, decision=name)

    run = review_parser("run", "Walk through the review queue interactively.")
    run.add_argument("--reviewer", required=True, help="Your name or reviewer ID.")
    run.add_argument("--status", choices=status_choices, default="needs_review")
    run.set_defaults(func=_cmd_review_run)

    listen = review_sub.add_parser(
        "listen",
        help="Listen to a random sample of clips and record whether each transcript is right.",
        description=(
            "Draw a seeded random sample of speech clips from one split (saved to --sample, so the same "
            "clips come back next time), play each one, show its reference transcript, and record your "
            "answer as a review decision. 'polyflow-eval asr-report --spot-check' turns the answers into a "
            "measured reference error rate."
        ),
    )
    listen.add_argument("--dataset", required=True, help="Dataset JSONL with audio.")
    listen.add_argument("--decisions", required=True, help="Review decisions file to append to.")
    listen.add_argument("--sample", help="Sample file (default: data/review/<dataset folder>.spot_check.json).")
    listen.add_argument("--split", default="test", choices=["train", "dev", "test"])
    listen.add_argument("--size", type=int, default=50)
    listen.add_argument("--seed", type=int, default=0)
    listen.add_argument("--reviewer", required=True, help="Your name or reviewer ID.")
    listen.add_argument(
        "--verified", action="store_true",
        help="Record approvals as 'human_verified': you are qualified (e.g. a fluent speaker) and confirm the transcript.",
    )
    listen.add_argument("--player", help="Audio player command (default: afplay, ffplay or aplay, whichever exists).")
    listen.set_defaults(func=_cmd_review_listen)

    summary = review_parser("status", "Show how many tasks are approved, rejected or undecided.")
    summary.set_defaults(func=_cmd_review_status)

    export = sub.add_parser(
        "export",
        help="Write a filtered dataset using validation results and review decisions.",
        description=(
            "Validate the dataset, drop tasks that failed validation or were rejected, "
            "and stamp approved tasks with the recorded reviewer. Unreviewed tasks are "
            "kept (still marked unreviewed) unless --exclude-unreviewed is given."
        ),
    )
    _add_common(export)
    _add_rule_options(export)
    export.add_argument("--output", help="Output JSONL. Default: data/exports/<dataset>.jsonl")
    export.add_argument("--exclude-unreviewed", action="store_true", help="Keep only tasks a reviewer approved.")
    export.add_argument("--include-rejected", action="store_true", help="Keep rejected tasks (excluded by default).")
    export.add_argument("--assign-splits", action="store_true", help="Assign train/dev/test by seed family (80/10/10).")
    export.add_argument("--split-salt", default="0", help="Changes which family goes to which split (default: 0).")
    export.set_defaults(func=_cmd_export)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


class CliError(Exception):
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def _seed_path(args) -> Optional[str]:
    if args.no_seed_data:
        return None
    if not Path(args.seed_data).exists():
        raise CliError(f"seed data not found: {args.seed_data} (use --seed-data PATH or --no-seed-data)")
    return args.seed_data


def _config(args) -> ValidationConfig:
    try:
        base = ValidationConfig.from_file(args.config) if args.config else ValidationConfig()
        return ValidationConfig(
            disabled_checks=frozenset(base.disabled_checks) | frozenset(args.disable),
            near_duplicate_threshold=(
                args.near_duplicate_threshold
                if args.near_duplicate_threshold is not None
                else base.near_duplicate_threshold
            ),
            severity_overrides=base.severity_overrides,
        )
    except (OSError, ValueError) as exc:
        raise CliError(f"invalid validation config: {exc}")


def _run_validation(args, config: ValidationConfig):
    if not Path(args.dataset).exists():
        raise CliError(f"dataset not found: {args.dataset}")
    try:
        return run_validation(args.dataset, _seed_path(args), args.decisions, config)
    except DatasetValidationError as exc:
        raise CliError(f"the seed data itself is invalid:\n{exc}", code=1)


def _reference_line(task: BaseTask) -> str:
    if isinstance(task, AgentToolUseTask):
        calls = "; ".join(
            f"{c.tool}({', '.join(f'{k}={v!r}' for k, v in c.arguments.items())})" for c in task.reference.tool_calls
        )
        must = ", ".join(task.reference.answer_must_include) or "nothing specific"
        return f"calls: {calls or 'none'}   answer must state: {must}"
    if isinstance(task, IntentClassificationTask):
        return f"intent = {task.reference.intent}"
    if isinstance(task, PronunciationEvaluationTask):
        if task.reference.is_correct:
            return "attempt is correct (no errors)"
        parts = []
        for e in task.reference.errors:
            detail = {"mispronunciation": f"{e.expected} -> {e.produced}", "omission": f"{e.expected} left out", "insertion": f"{e.produced} added"}[e.error_type.value]
            parts.append(f"word {e.word_index}: {detail}")
        return "errors: " + "; ".join(parts)
    return f"transcript = {task.reference.transcript}"


def _content_line(task: BaseTask) -> str:
    text = get_text(task)
    if text is not None:
        return text
    return f"target {task.input.target_text!r}  attempt {task.input.attempt_text!r}"


def _print_card(task: BaseTask, known: dict, results: list, decision, out=None) -> None:
    out = out or sys.stdout
    gen = task.provenance.generator
    print(task.task_id, file=out)
    line = f"  type: {task.task_type.value}   difficulty: {task.difficulty.value}"
    line += f"   source: {task.provenance.source.value}   review status: {task.provenance.review_status.value}"
    print(line, file=out)
    if gen is not None:
        edit = {k: v for k, v in gen.params.items() if k != "claim"}
        print(f"  strategy: {gen.strategy}   claim: {gen.params.get('claim')}   edit: {json.dumps(edit, ensure_ascii=False)}", file=out)
        parent = known.get(gen.parent_task_ids[0]) if gen.parent_task_ids else None
        if parent is not None:
            print(f"  parent   : {_content_line(parent)}", file=out)
    print(f"  this task: {_content_line(task)}", file=out)
    print(f"  reference: {_reference_line(task)}", file=out)
    flags = [r for r in results if r.status in (Status.FAILED, Status.NEEDS_REVIEW)]
    if flags:
        print("  flagged by:", file=out)
        for r in flags:
            print(f"    [{r.status.value}/{r.severity.value}] {r.check_name}: {r.reason}", file=out)
    else:
        print("  flagged by: nothing", file=out)
    if decision is not None:
        level = f" ({decision.level})" if decision.level else ""
        reason = f": {decision.reason}" if decision.reason else ""
        print(f"  decision: {decision.decision}{level} by {decision.reviewer} at {decision.decided_at}{reason}", file=out)
    else:
        print("  decision: none", file=out)


class _ReviewState:
    """Dataset, parents, saved validation results and decisions for review commands."""

    def __init__(self, args) -> None:
        if not Path(args.dataset).exists():
            raise CliError(f"dataset not found: {args.dataset}")
        self.validation_path = Path(args.validation or _default_validation_path(args.dataset))
        if not self.validation_path.exists():
            raise CliError(
                f"no validation results at {self.validation_path}; run "
                f"'polyflow-eval validate {args.dataset}' first"
            )
        self.tasks, _ = validate_dataset(args.dataset)  # schema-valid tasks only
        self.by_id = {t.task_id: t for t in self.tasks}
        seed_path = _seed_path(args)
        seeds = load_dataset(seed_path) if seed_path else []
        self.known = {**{s.task_id: s for s in seeds}, **self.by_id}
        self.results_by_task: dict[str, list] = {}
        for result in load_results(self.validation_path):
            self.results_by_task.setdefault(result.task_id, []).append(result)
        self.verdicts = task_verdicts(r for rs in self.results_by_task.values() for r in rs)
        self.decisions_path = args.decisions
        self.reload_decisions()

        summary_path = summary_path_for(self.validation_path)
        if summary_path.exists():
            recorded = json.loads(summary_path.read_text(encoding="utf-8")).get("dataset_sha256")
            if recorded and recorded != file_sha256(args.dataset):
                print(
                    "warning: the dataset has changed since it was validated; run "
                    "'polyflow-eval validate' again",
                    file=sys.stderr,
                )

    def reload_decisions(self) -> None:
        self.latest = latest_decisions(load_decisions(self.decisions_path))

    def decision_for(self, task: BaseTask):
        return current_decision(task, self.latest)

    def queue(self, status: str, include_decided: bool = False) -> list[BaseTask]:
        selected = []
        for task in self.tasks:
            verdict = self.verdicts.get(task.task_id, Status.PASSED)
            if status != "all" and verdict.value != status:
                continue
            if not include_decided and self.decision_for(task) is not None:
                continue
            selected.append(task)
        return selected

    def card(self, task: BaseTask) -> None:
        _print_card(task, self.known, self.results_by_task.get(task.task_id, []), self.decision_for(task))

    def decide(self, task: BaseTask, decision: str, reviewer: str, reason: str, verified: bool = False):
        if decision == APPROVE and self.verdicts.get(task.task_id) is Status.FAILED:
            raise ValueError(
                f"{task.task_id} failed validation and cannot be approved; fix or reject it"
            )
        record = record_decision(self.decisions_path, task, decision, reviewer, reason, verified)
        self.reload_decisions()
        return record


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------


def _cmd_validate(args) -> int:
    run = _run_validation(args, _config(args))
    output = args.output or _default_validation_path(args.dataset)
    results_path, summary_path = save_results(run.results, output, run.info)
    summary = summarize_results(run.results)

    print(f"Dataset: {args.dataset}")
    verdicts = summary["task_verdicts"]
    print(f"Tasks: {summary['tasks']}   " + "   ".join(f"{s}: {verdicts.get(s, 0)}" for s in _STATUS_ORDER[:3]))
    print("\nResults by check")
    print(f"  {'':<24}" + "".join(f"{s:>14}" for s in _STATUS_ORDER))
    for check in CHECK_NAMES:
        row = summary["by_check"].get(check)
        if row is None:
            print(f"  {check:<24}{'(disabled)':>14}")
            continue
        print(f"  {check:<24}" + "".join(f"{row.get(s, 0):>14}" for s in _STATUS_ORDER))

    failed = [r for r in run.results if r.status is Status.FAILED]
    if failed:
        print(f"\nFailed ({len(failed)})")
        for r in failed:
            print(f"  {r.task_id}: [{r.check_name}] {r.reason}")
    dataset_notes = [r for r in run.results if r.task_id == DATASET_LEVEL and r.status is not Status.PASSED]
    if dataset_notes:
        print("\nDataset-level")
        for r in dataset_notes:
            print(f"  [{r.status.value}] {r.check_name}: {r.reason}")
    within = run.info["notes"].get("near_duplicate_pairs_within_family")
    if within:
        print(f"\nNote: {within} pair(s) of tasks from the same seed are near-copies. That is expected for variations; keep each seed family in one split.")
    needs = verdicts.get("needs_review", 0)
    if needs:
        print(f"\n{needs} task(s) need human review: polyflow-eval review list")
    print(f"\nWrote {results_path}")
    print(f"Wrote {summary_path}")
    print("'passed' means no automatic check objected; it is not a human review.")
    return 1 if run.has_failures else 0


# --------------------------------------------------------------------------
# review
# --------------------------------------------------------------------------


def _cmd_review_list(args) -> int:
    state = _ReviewState(args)
    queue = state.queue(args.status, args.include_decided)
    shown = queue[: args.limit] if args.limit > 0 else queue
    label = "all tasks" if args.status == "all" else f"tasks with verdict '{args.status}'"
    undecided = "" if args.include_decided else " and no decision yet"
    print(f"{len(queue)} {label}{undecided}" + (f" (showing {len(shown)})" if len(shown) < len(queue) else ""))
    for task in shown:
        print()
        state.card(task)
    return 0


def _cmd_review_show(args) -> int:
    state = _ReviewState(args)
    task = state.by_id.get(args.task_id)
    if task is None:
        raise CliError(f"no valid task with ID {args.task_id} in {args.dataset}", code=1)
    state.card(task)
    return 0


def _cmd_review_decide(args) -> int:
    state = _ReviewState(args)
    missing = [i for i in args.task_ids if i not in state.by_id]
    if missing:
        raise CliError(f"no valid task with ID {', '.join(missing)} in {args.dataset}", code=1)
    for task_id in args.task_ids:
        try:
            record = state.decide(
                state.by_id[task_id], args.decision, args.reviewer, args.reason,
                verified=getattr(args, "verified", False),
            )
        except ValueError as exc:
            raise CliError(str(exc), code=1)
        level = f" ({record.level})" if record.level else ""
        print(f"{record.decision}{level}: {task_id} by {record.reviewer}")
    print(f"Saved to {args.decisions}")
    return 0


def _cmd_review_listen(args) -> int:
    from polyflow_eval.asr.spotcheck import default_player, listen, load_or_create_sample

    try:
        tasks = load_dataset(args.dataset)
    except (OSError, DatasetValidationError) as exc:
        raise CliError(f"cannot read the dataset: {exc}", code=1)
    sample_path = args.sample or f"data/review/{Path(args.dataset).resolve().parent.name}.spot_check.json"
    try:
        sample = load_or_create_sample(sample_path, tasks, args.split, args.size, args.seed)
    except ValueError as exc:
        raise CliError(str(exc))
    player = args.player.split() if args.player else default_player()
    print(f"Sample: {sample_path} ({sample['size']} of {sample['pool']} {sample['split']} clips, seed {sample['seed']})")
    counts = listen(tasks, args.dataset, sample, args.decisions, args.reviewer, verified=args.verified, player=player)
    print(f"\nThis session: {counts['approved']} right, {counts['rejected']} wrong, {counts['skipped']} skipped. "
          f"Saved to {args.decisions}.")
    return 0


def _cmd_review_run(args) -> int:
    state = _ReviewState(args)
    queue = state.queue(args.status)
    print(f"{len(queue)} task(s) to review. Decisions are saved as you go to {args.decisions}.")
    done = 0
    for position, task in enumerate(queue, start=1):
        print(f"\n[{position}/{len(queue)}]")
        state.card(task)
        while True:
            try:
                answer = input("[a]pprove  [r]eject  [s]kip  [q]uit > ").strip().lower()
            except EOFError:
                answer = "q"
            if answer in ("a", "r", "s", "q"):
                break
        if answer == "q":
            break
        if answer == "s":
            continue
        try:
            if answer == "a":
                reason = input("reason (optional) > ").strip()
                state.decide(task, APPROVE, args.reviewer, reason)
            else:
                reason = ""
                while not reason:
                    reason = input("reason (required) > ").strip()
                state.decide(task, REJECT, args.reviewer, reason)
            done += 1
        except EOFError:
            break
        except ValueError as exc:
            print(f"not recorded: {exc}")
    print(f"\nRecorded {done} decision(s).")
    return 0


def _cmd_review_status(args) -> int:
    state = _ReviewState(args)
    counts = {"approve": 0, "reject": 0, "undecided": 0}
    by_verdict: dict[str, dict[str, int]] = {}
    for task in state.tasks:
        decision = state.decision_for(task)
        key = decision.decision if decision else "undecided"
        counts[key] += 1
        verdict = state.verdicts.get(task.task_id, Status.PASSED).value
        by_verdict.setdefault(verdict, {}).setdefault(key, 0)
        by_verdict[verdict][key] += 1
    stale = sum(1 for t in state.tasks if t.task_id in state.latest and state.decision_for(t) is None)
    print(f"Tasks: {len(state.tasks)}   approved: {counts['approve']}   rejected: {counts['reject']}   undecided: {counts['undecided']}")
    print(f"\n  {'validation verdict':<20}{'approved':>10}{'rejected':>10}{'undecided':>11}")
    for verdict in ("needs_review", "failed", "passed"):
        row = by_verdict.get(verdict, {})
        print(f"  {verdict:<20}{row.get('approve', 0):>10}{row.get('reject', 0):>10}{row.get('undecided', 0):>11}")
    if stale:
        print(f"\n{stale} earlier decision(s) no longer apply because the task content changed.")
    return 0


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def _cmd_export(args) -> int:
    config = _config(args)
    run = _run_validation(args, config)
    seed_path = _seed_path(args)
    seeds = load_dataset(seed_path) if seed_path else []
    known = {s.task_id: s for s in seeds}
    decisions = latest_decisions(load_decisions(args.decisions))

    result = export_tasks(
        run.tasks,
        run.verdicts,
        decisions,
        include_rejected=args.include_rejected,
        exclude_unreviewed=args.exclude_unreviewed,
        known=known,
        split_salt=args.split_salt if args.assign_splits else None,
    )

    # Re-check what is about to be written (review claims, splits, duplicates).
    recheck, _ = validate_tasks(result.tasks, seeds=seeds if seed_path else None, decisions=decisions, config=config)
    problems = [r for r in recheck if r.status is Status.FAILED]

    info = {
        "dataset": args.dataset,
        "dataset_sha256": file_sha256(args.dataset),
        "decisions": args.decisions,
        "include_rejected": args.include_rejected,
        "exclude_unreviewed": args.exclude_unreviewed,
        "assign_splits": args.assign_splits,
        "split_salt": args.split_salt if args.assign_splits else None,
        "post_export_failures": len(problems),
    }
    output_path, manifest_path = write_export(
        result, args.output or _default_export_path(args.dataset), info, source_path=args.dataset
    )

    counts = result.counts
    print(f"Exported {counts['exported']} of {counts['input']} valid tasks")
    for why in ("validation_failed", "rejected", "unreviewed"):
        print(f"  excluded, {why.replace('_', ' ')}: {counts['excluded'].get(why, 0)}")
    schema_invalid = len({r.task_id for r in run.results if r.check_name == "schema" and r.status is Status.FAILED})
    if schema_invalid:
        print(f"  excluded, not valid records: {schema_invalid}")
    print("\nExported by review status")
    for status, n in sorted(counts["exported_by_review_status"].items()):
        print(f"  {status:<28}{n:>5}")
    if args.assign_splits:
        print("\nExported by split")
        for split, n in sorted(counts["exported_by_split"].items()):
            print(f"  {split:<28}{n:>5}")
    if problems:
        print(f"\nerror: {len(problems)} problem(s) in the exported data", file=sys.stderr)
        for r in problems:
            print(f"  {r.task_id}: [{r.check_name}] {r.reason}", file=sys.stderr)
    print(f"\nWrote {output_path}")
    print(f"Wrote {manifest_path}")
    return 1 if problems else 0
