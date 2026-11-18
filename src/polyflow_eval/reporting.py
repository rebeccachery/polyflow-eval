"""Benchmark report: a Markdown (and JSON) summary of files the pipeline wrote.

Every number in the report is read from, or computed from, these inputs:

- the seed dataset and the generated (synthetic) dataset with its manifest;
- saved validation results and their summary;
- the review decisions file (a missing file means no decisions);
- the dataset that was evaluated, and its export manifest if there is one;
- one or more evaluation run folders.

Nothing is estimated or filled in. A value that cannot be computed is shown
as "n/a", and a missing input is reported as missing.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

from polyflow_eval.dataset import load_dataset
from polyflow_eval.evaluation.compare import HEADLINE_METRICS, IncomparableRunsError, compare_runs
from polyflow_eval.evaluation.metrics import reference_word_labels
from polyflow_eval.evaluation.runner import EvalRun, load_run
from polyflow_eval.generation.base import get_text
from polyflow_eval.generation.pipeline import file_sha256, manifest_path_for
from polyflow_eval.review import APPROVE, REJECT, current_decision, latest_decisions, load_decisions
from polyflow_eval.schema import (
    AgentToolUseTask,
    AuthoringMethod,
    BaseTask,
    IntentClassificationTask,
    PronunciationEvaluationTask,
    ReviewStatus,
    SpeechTranscriptionTask,
)
from polyflow_eval.validation.results import Status, load_results, summary_path_for, task_verdicts
from polyflow_eval.version import __version__

PathLike = Union[str, Path]

TASK_TYPES = ("speech_transcription", "intent_classification", "pronunciation_evaluation", "agent_tool_use")
# Column headings: (dataset table, model table).
TASK_TYPE_COLUMNS = {
    "speech_transcription": ("Transcription", "Transcription WER ↓"),
    "intent_classification": ("Intent", "Intent accuracy ↑"),
    "pronunciation_evaluation": ("Pronunciation", "Pronunciation word accuracy ↑"),
    "agent_tool_use": ("Agent", "Agent task completion ↑"),
}
SPEECH_TASK_TYPES = TASK_TYPES[:3]
DIFFICULTIES = ("easy", "medium", "hard")

# Main score per task type: (metric name, higher is better, per-task field).
PRIMARY = {
    "speech_transcription": ("wer", False, "wer"),
    "intent_classification": ("accuracy", True, "correct"),
    "pronunciation_evaluation": ("word_accuracy", True, "word_accuracy"),
    "agent_tool_use": ("task_completion_rate", True, "task_completed"),
}
DETAIL_METRICS = {
    "speech_transcription": ["wer", "cer", "wer_answered_only", "cer_answered_only", "abstention_rate", "failure_rate"],
    "intent_classification": [
        "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "accuracy_answered_only", "abstention_rate", "failure_rate",
    ],
    "pronunciation_evaluation": [
        "word_accuracy", "missing_or_unclear_rate", "reference_missing_rate",
        "word_accuracy_answered_only", "abstention_rate", "failure_rate",
    ],
    "agent_tool_use": [
        "task_completion_rate", "tool_selection_accuracy", "tool_argument_accuracy", "final_state_accuracy",
        "final_answer_accuracy", "tool_calls", "invalid_tool_calls", "unnecessary_tool_calls",
        "tasks_with_any_failure", "abstention_rate", "failure_rate",
    ],
}
SMALL_SET = 100  # below this many tasks of a type, the report warns that differences are noisy


class ReportError(ValueError):
    """The inputs cannot be combined into a report (e.g. runs on another dataset)."""


@dataclass
class ReportInputs:
    runs: Sequence[PathLike]
    dataset: Optional[PathLike] = None  # default: the dataset recorded in the first run
    generated: Optional[PathLike] = None
    seed_data: Optional[PathLike] = None
    validation: Optional[PathLike] = None
    decisions: Optional[PathLike] = None
    notes: Sequence[str] = field(default_factory=list)
    failure_cases: int = 3


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _display_path(path: Optional[PathLike], base: Path) -> Optional[str]:
    """A short, location-independent way to show a path in the report."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    for root in (base.resolve(), Path.cwd().resolve()):
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return Path(path).name


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    def cell(value) -> str:
        text = value if isinstance(value, str) else _fmt(value)
        return text.replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _clip(text: str, limit: int = 90) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _run_label(run: EvalRun) -> str:
    model = run.summary["model"]
    return f"{model['name']} {model['version']}"


# --------------------------------------------------------------------------
# Gathering
# --------------------------------------------------------------------------


def _dataset_profile(tasks: Sequence[BaseTask]) -> dict:
    by_type_difficulty: dict[str, dict[str, int]] = {}
    for t in tasks:
        row = by_type_difficulty.setdefault(t.task_type.value, {})
        row[t.difficulty.value] = row.get(t.difficulty.value, 0) + 1
    return {
        "tasks": len(tasks),
        "by_task_type": dict(Counter(t.task_type.value for t in tasks)),
        "by_task_type_and_difficulty": by_type_difficulty,
        "by_source": dict(Counter(t.provenance.source.value for t in tasks)),
        "by_authoring": dict(Counter(t.provenance.authoring.value for t in tasks)),
        "by_review_status": dict(Counter(t.provenance.review_status.value for t in tasks)),
        "by_split": dict(Counter(t.split.value if t.split else "unassigned" for t in tasks)),
        "audio_based_tasks": sum(1 for t in tasks if t.has_audio is not None),
        "tasks_with_audio": sum(1 for t in tasks if t.has_audio),
        "pronunciation_text_only": sum(
            1 for t in tasks if isinstance(t, PronunciationEvaluationTask) and t.input.audio_uri is None
        ),
    }


def _review_status(tasks: Sequence[BaseTask], verdicts: dict, decisions_path: Optional[PathLike]) -> dict:
    """Approved / rejected / undecided, broken down by validation verdict."""
    latest = latest_decisions(load_decisions(decisions_path))
    rows: dict[str, Counter] = {}
    approved_levels: Counter = Counter()
    stale = 0
    for task in tasks:
        verdict = verdicts.get(task.task_id, Status.PASSED).value if verdicts else "not validated"
        decision = current_decision(task, latest)
        if decision is None and task.task_id in latest:
            stale += 1
        key = "undecided" if decision is None else decision.decision
        if decision is not None and decision.decision == APPROVE:
            approved_levels[decision.level] += 1
        rows.setdefault(verdict, Counter())[key] += 1
    totals = Counter()
    for counter in rows.values():
        totals.update(counter)
    needs_review_undecided = rows.get("needs_review", Counter())["undecided"]
    return {
        "decisions_file": decisions_path is not None and Path(decisions_path).exists(),
        "decisions_recorded": len(load_decisions(decisions_path)),
        "approved": totals[APPROVE],
        "approved_reviewed": approved_levels["reviewed"],
        "approved_verified": approved_levels["verified"],
        "rejected": totals[REJECT],
        "undecided": totals["undecided"],
        "needs_review_undecided": needs_review_undecided,
        "by_verdict": {verdict: dict(counter) for verdict, counter in sorted(rows.items())},
        "stale_decisions": stale,
    }


def _per_task_score(row: dict) -> Optional[float]:
    task_type = row["task_type"]
    field_name = PRIMARY[task_type][2]
    value = row["metrics"].get(field_name)
    if task_type in ("intent_classification", "agent_tool_use"):
        return 1.0 if value else 0.0
    return value


def _is_perfect(row: dict) -> bool:
    if row["status"] != "ok":
        return False
    score = _per_task_score(row)
    perfect = 0.0 if row["task_type"] == "speech_transcription" else 1.0
    return score == perfect


def _describe_case(task: BaseTask, prediction: dict, row: dict) -> dict:
    status, output, detail = prediction["status"], prediction["output"], prediction["detail"]
    case = {
        "task_id": task.task_id,
        "difficulty": task.difficulty.value,
        "status": status,
        "detail": detail,
        "score": _per_task_score(row),
        "score_name": PRIMARY[row["task_type"]][2],
    }
    if isinstance(task, SpeechTranscriptionTask):
        case["input"] = "(audio)" if task.input.audio_uri else "(no audio)"
        case["reference"] = task.reference.transcript
        case["prediction"] = output["transcript"] if status == "ok" else None
    elif isinstance(task, IntentClassificationTask):
        case["input"] = task.input.text
        case["reference"] = task.reference.intent
        case["prediction"] = output["intent"] if status == "ok" else None
    elif isinstance(task, PronunciationEvaluationTask):
        case["input"] = f"target: {task.input.target_text} / attempt: {task.input.attempt_text}"
        case["reference"] = " ".join(reference_word_labels(task))
        case["prediction"] = " ".join(output["word_labels"]) if status == "ok" else None
    elif isinstance(task, AgentToolUseTask):
        case["input"] = task.input.user_request
        case["reference"] = _calls_line(c.model_dump(mode="json") for c in task.reference.tool_calls)
        if task.reference.answer_must_include:
            case["reference"] += f"; answer must state: {', '.join(task.reference.answer_must_include)}"
        if status == "ok":
            case["prediction"] = f"{_calls_line(output['tool_calls'])}; answer: {output['final_answer']}"
        else:
            case["prediction"] = None
        case["failures"] = row["metrics"]["failures"]
    return case


def _calls_line(calls) -> str:
    parts = [
        f"{c['tool']}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in c['arguments'].items())})"
        for c in calls
    ]
    return "calls: " + ("; ".join(parts) or "none")


def _failure_cases(run: EvalRun, tasks_by_id: dict, limit: int) -> dict:
    """Representative tasks the run did not score perfectly on, per task type.

    Wrong answers come first, worst score first (ties keep dataset order).
    Non-answers are grouped by their message, with one example each.
    """
    predictions = {p["task_id"]: p for p in run.predictions}
    out = {}
    for task_type in TASK_TYPES:
        rows = [r for r in run.per_task if r["task_type"] == task_type]
        if not rows:
            continue
        imperfect = [r for r in rows if not _is_perfect(r)]
        wrong = [r for r in imperfect if r["status"] == "ok"]
        higher_is_better = PRIMARY[task_type][1]
        wrong.sort(key=lambda r: _per_task_score(r) if higher_is_better else -_per_task_score(r))

        non_answer_groups: dict[tuple, list] = {}
        for r in imperfect:
            if r["status"] != "ok":
                key = (r["status"], predictions[r["task_id"]]["detail"])
                non_answer_groups.setdefault(key, []).append(r)

        out[task_type] = {
            "tasks": len(rows),
            "imperfect": len(imperfect),
            "wrong": len(wrong),
            "abstained": sum(1 for r in imperfect if r["status"] == "abstained"),
            "failed": sum(1 for r in imperfect if r["status"] == "failed"),
            "wrong_examples": [
                _describe_case(tasks_by_id[r["task_id"]], predictions[r["task_id"]], r) for r in wrong[:limit]
            ],
            "non_answer_groups": [
                {
                    "status": status,
                    "detail": detail,
                    "count": len(group),
                    "example": _describe_case(tasks_by_id[group[0]["task_id"]], predictions[group[0]["task_id"]], group[0]),
                }
                for (status, detail), group in non_answer_groups.items()
            ],
        }
    return out


def _limitations(data: dict) -> list[str]:
    """Limitations that follow from the data in this report."""
    items: list[str] = []
    evaluated = data["evaluated_dataset"]
    unreviewed = evaluated["by_review_status"].get(ReviewStatus.UNREVIEWED.value, 0)
    if unreviewed:
        items.append(
            f"{unreviewed} of {evaluated['tasks']} evaluated tasks are unreviewed. Their references "
            "may be wrong, so the scores above are not benchmark results."
        )
    review = data["review"]
    if review and review["decisions_recorded"] == 0:
        items.append("No human review decision has been recorded for any generated task.")

    seed = data.get("seed_dataset")
    if seed:
        drafted = seed["by_authoring"].get(AuthoringMethod.LLM_ASSISTED.value, 0)
        if drafted:
            items.append(
                f"{drafted} of {seed['tasks']} seed tasks were drafted with LLM assistance; every "
                "generated task inherits their content."
            )
    if evaluated["audio_based_tasks"] and evaluated["tasks_with_audio"] == 0:
        items.append(
            f"None of the {evaluated['audio_based_tasks']} audio-based tasks has audio, so no speech "
            "model can be evaluated on them."
        )
    if evaluated["pronunciation_text_only"]:
        items.append(
            f"{evaluated['pronunciation_text_only']} pronunciation tasks give a written attempt instead "
            "of a recording. Scores on them measure text comparison, not listening."
        )
    agent_tasks = evaluated["by_task_type"].get("agent_tool_use", 0)
    if agent_tasks:
        items.append(
            "Agent tasks ran against simulated tools with invented data. The scores say nothing about "
            "behaviour with real services."
        )
        items.append(
            "Agent scores come from deterministic checks only: which tools were called, with which "
            "arguments, the resulting state, and whether the answer states the required values. No "
            "model-judged or human-judged check (language, naturalness, unsupported claims) was run."
        )
        agent_metrics = next((r["metrics"]["agent_tool_use"] for r in data["runs"] if "agent_tool_use" in r["metrics"]), None)
        if agent_metrics:
            unchecked = agent_metrics["tasks"] - agent_metrics["tasks_with_checkable_answer"]
            if unchecked:
                items.append(
                    f"{unchecked} of {agent_metrics['tasks']} agent tasks name no value the answer must "
                    "state; on them the final answer is only checked for not being empty."
                )
    for task_type, n in sorted(evaluated["by_task_type"].items()):
        if n < SMALL_SET:
            items.append(f"Only {n} {task_type} tasks were evaluated; small differences between runs are noise.")

    for task_type in TASK_TYPES:
        runs = [r for r in data["runs"] if task_type in r["metrics"]]
        if runs and all(r["metrics"][task_type]["answered"] == 0 for r in runs):
            items.append(f"{task_type} was not evaluated: no run answered any of its tasks.")
        for run in runs:
            name, higher_is_better, _ = PRIMARY[task_type]
            m = run["metrics"][task_type]
            perfect = 1.0 if higher_is_better else 0.0
            if m["answered"] == m["tasks"] and m.get(name) == perfect:
                items.append(
                    f"{run['label']} scores a perfect {name} on {task_type}. The set cannot tell it "
                    "apart from a better model on this task."
                )
    if len(data["runs"]) > 1:
        items.append("Run comparisons use no significance test.")
    validation = data.get("validation")
    if validation:
        items.append(
            "Automatic validation is structural. It does not check whether a sentence is natural "
            "Haitian Creole, whether a label is right, or whether a simulated error is realistic."
        )
    return items


def gather(inputs: ReportInputs, report_dir: Path) -> dict:
    """Collect everything the report shows into one JSON-serialisable dict."""
    if not inputs.runs:
        raise ReportError("at least one evaluation run is needed")
    runs = [load_run(path) for path in inputs.runs]

    dataset_path = Path(inputs.dataset or runs[0].summary["dataset"].get("path") or "")
    if not dataset_path.is_file():
        raise ReportError(f"evaluated dataset not found: {dataset_path} (pass --dataset)")
    dataset_hash = file_sha256(dataset_path)
    for path, run in zip(inputs.runs, runs):
        if run.summary["dataset_sha256"] != dataset_hash:
            raise ReportError(
                f"run {path} was made on a different dataset than {dataset_path} "
                "(its recorded hash does not match)"
            )

    shown = lambda p: _display_path(p, report_dir)  # noqa: E731
    tasks = load_dataset(dataset_path)
    tasks_by_id = {t.task_id: t for t in tasks}
    warnings: list[str] = []

    data: dict = {
        "polyflow_eval_version": __version__,
        "evaluated_dataset": {"path": shown(dataset_path), "sha256": dataset_hash, **_dataset_profile(tasks)},
        "notes": list(inputs.notes),
    }

    export_manifest = dataset_path.with_suffix(".export.json")
    if export_manifest.exists():
        manifest = json.loads(export_manifest.read_text(encoding="utf-8"))
        data["export"] = {
            "counts": manifest["counts"],
            "exclude_unreviewed": manifest.get("exclude_unreviewed"),
            "include_rejected": manifest.get("include_rejected"),
            "assign_splits": manifest.get("assign_splits"),
            "split_salt": manifest.get("split_salt"),
            "post_export_failures": manifest.get("post_export_failures"),
        }
        if manifest.get("dataset_sha256") and inputs.generated and manifest["dataset_sha256"] != file_sha256(inputs.generated):
            warnings.append("The evaluated export was not made from the generated dataset given to this report.")

    if inputs.seed_data and Path(inputs.seed_data).is_file():
        seeds = load_dataset(inputs.seed_data)
        data["seed_dataset"] = {
            "path": shown(inputs.seed_data), "sha256": file_sha256(inputs.seed_data), **_dataset_profile(seeds)
        }

    generated_tasks: list[BaseTask] = []
    if inputs.generated and Path(inputs.generated).is_file():
        generated_tasks = load_dataset(inputs.generated)
        generated = {
            "path": shown(inputs.generated), "sha256": file_sha256(inputs.generated), **_dataset_profile(generated_tasks)
        }
        manifest_path = manifest_path_for(inputs.generated)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            config = dict(manifest["config"])
            config["seed_data"] = shown(config["seed_data"]) if config.get("seed_data") else None
            generated["config"] = config
            generated["report"] = {
                k: manifest["report"][k]
                for k in ("requested", "generated", "seed_tasks_considered", "seed_tasks_used",
                          "seed_tasks_without_variations", "by_strategy", "by_task_type", "duplicates_dropped")
            }
            generated["rejected_by_schema"] = len(manifest["report"].get("rejected", []))
            if manifest.get("output_sha256") != generated["sha256"]:
                warnings.append("The generated dataset has changed since its manifest was written.")
            seed_hash = data.get("seed_dataset", {}).get("sha256")
            if seed_hash and config.get("seed_data_sha256") != seed_hash:
                warnings.append("The seed data has changed since the generated dataset was made.")
        else:
            warnings.append(f"No generation manifest found next to {generated['path']}.")
        data["generated_dataset"] = generated

    verdicts: dict = {}
    if inputs.validation and Path(inputs.validation).is_file():
        results = load_results(inputs.validation)
        verdicts = task_verdicts(results)
        summary_path = summary_path_for(inputs.validation)
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        validated_hash = summary.get("dataset_sha256")
        stale = bool(inputs.generated) and validated_hash not in (None, data.get("generated_dataset", {}).get("sha256"))
        if stale:
            warnings.append("The validation results were made on a different version of the generated dataset.")
        by_check: dict[str, dict[str, int]] = {}
        for r in results:
            row = by_check.setdefault(r.check_name, {})
            row[r.status.value] = row.get(r.status.value, 0) + 1
        flagged = Counter(
            r.check_name for r in results if r.status in (Status.FAILED, Status.NEEDS_REVIEW)
        )
        data["validation"] = {
            "path": shown(inputs.validation),
            "tasks": len(verdicts),
            "task_verdicts": dict(Counter(v.value for v in verdicts.values())),
            "by_check": by_check,
            "flagged_by_check": dict(flagged),
            "config": summary.get("config"),
            "near_duplicate_pairs_within_family": summary.get("notes", {}).get("near_duplicate_pairs_within_family"),
            "dataset_level": [
                {"check_name": r.check_name, "status": r.status.value, "reason": r.reason}
                for r in results if r.task_id == "(dataset)"
            ],
        }
    elif inputs.validation:
        warnings.append(f"Validation results not found: {shown(inputs.validation)}")

    data["review"] = (
        {**_review_status(generated_tasks, verdicts, inputs.decisions), "decisions_path": shown(inputs.decisions)}
        if generated_tasks else None
    )

    data["runs"] = []
    for path, run in zip(inputs.runs, runs):
        s = run.summary
        data["runs"].append({
            "label": _run_label(run),
            "run_id": s["run_id"],
            "path": shown(path),
            "model": s["model"],
            "scoring": s["scoring"],
            "counts": s["counts"],
            "metrics": s["metrics"],
            "by_difficulty": s["by_difficulty"],
            "caveats": s["caveats"],
            "failure_cases": _failure_cases(run, tasks_by_id, inputs.failure_cases),
        })

    data["comparisons"] = []
    for other in runs[1:]:
        try:
            data["comparisons"].append({"ok": True, **compare_runs(runs[0], other)})
        except IncomparableRunsError as exc:
            data["comparisons"].append({"ok": False, "a": _run_label(runs[0]), "b": _run_label(other), "reason": str(exc)})

    data["warnings"] = warnings
    data["limitations"] = _limitations(data)
    return data


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _counts_line(counts: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"


def _section_summary(data: dict) -> list[str]:
    evaluated = data["evaluated_dataset"]
    lines = ["## Summary", ""]
    unreviewed = evaluated["by_review_status"].get("unreviewed", 0)
    if unreviewed:
        lines += [
            f"> **These are not benchmark results.** {unreviewed} of {evaluated['tasks']} evaluated tasks "
            "have not been reviewed by a person. The numbers describe how the models behave on "
            "unchecked data. See [Limitations](#limitations).",
            "",
        ]
    facts = [("Evaluated tasks", evaluated["tasks"])]
    if "seed_dataset" in data:
        facts.append(("Seed tasks", data["seed_dataset"]["tasks"]))
    generated = data.get("generated_dataset", {})
    if "report" in generated:
        facts.append(("Generated tasks", f"{generated['report']['generated']} of {generated['report']['requested']} requested"))
    review = data.get("review")
    if review:
        facts.append(("Human review", f"{review['approved']} approved, {review['rejected']} rejected, "
                                       f"{review['needs_review_undecided']} flagged and waiting, "
                                       f"{review['undecided']} undecided in total"))
    validation = data.get("validation")
    if validation:
        facts.append(("Validation verdicts", _counts_line(validation["task_verdicts"])))
    facts.append(("Model runs", ", ".join(r["label"] for r in data["runs"])))
    lines += [_table(["", "Value"], facts), ""]
    if data["warnings"]:
        lines += ["**Input warnings**", ""] + [f"- {w}" for w in data["warnings"]] + [""]
    return lines


def _section_datasets(data: dict) -> list[str]:
    lines = ["## Datasets", ""]
    rows = []
    profiles = [
        (name, data[key])
        for name, key in (("Seed", "seed_dataset"), ("Generated", "generated_dataset"), ("Evaluated", "evaluated_dataset"))
        if data.get(key)
    ]
    shown_types = _shown_task_types(set().union(*(p["by_task_type"] for _, p in profiles)))
    for name, profile in profiles:
        t = profile["by_task_type"]
        rows.append([
            name, f"`{profile['path']}`", profile["tasks"],
            *[t.get(task_type, 0) for task_type in shown_types],
            _counts_line(profile["by_review_status"]),
        ])
    headings = [TASK_TYPE_COLUMNS[task_type][0] for task_type in shown_types]
    lines += [_table(["Dataset", "File", "Tasks", *headings, "Review status"], rows), ""]

    evaluated = data["evaluated_dataset"]
    lines += ["Evaluated tasks by task type and difficulty:", ""]
    table_rows = []
    for task_type in TASK_TYPES:
        row = evaluated["by_task_type_and_difficulty"].get(task_type)
        if row:
            table_rows.append([task_type] + [row.get(d, 0) for d in DIFFICULTIES] + [sum(row.values())])
    lines += [_table(["Task type", *DIFFICULTIES, "total"], table_rows), ""]
    splits = f"Splits: {_counts_line(evaluated['by_split'])}."
    if evaluated["audio_based_tasks"]:
        splits += (
            f" Audio: {evaluated['tasks_with_audio']} of "
            f"{evaluated['audio_based_tasks']} audio-based tasks have a recording."
        )
    lines.append(splits)
    export = data.get("export")
    if export:
        c = export["counts"]
        lines.append(
            f"Export: {c['exported']} of {c['input']} tasks kept; excluded: {_counts_line(c['excluded'])}. "
            f"Unreviewed tasks {'excluded' if export['exclude_unreviewed'] else 'kept'}; splits "
            f"{'assigned by seed family' if export['assign_splits'] else 'not assigned'}. "
            f"Validation re-run on the exported tasks (including split leakage): "
            f"{_fmt(export['post_export_failures'])} failure(s)."
        )
    return lines + [""]


def _section_generation(data: dict) -> list[str]:
    generated = data.get("generated_dataset")
    lines = ["## Generation", ""]
    if not generated or "config" not in generated:
        return lines + ["No generation manifest was supplied.", ""]
    config, report = generated["config"], generated["report"]
    rows = [
        ("Generator", config.get("generator")),
        ("Random seed", config.get("seed")),
        ("Requested / generated", f"{report['requested']} / {report['generated']}"),
        ("Strategies", ", ".join(config.get("strategies") or [])),
        ("Task types", ", ".join(config["task_types"]) if config.get("task_types") else "all"),
        ("created_at", config.get("created_at")),
        ("Seed data", f"{config.get('seed_data')} (sha256 {str(config.get('seed_data_sha256'))[:12]}…)"),
        ("Seed tasks used", f"{report['seed_tasks_used']} of {report['seed_tasks_considered']}"),
        ("Seeds with no variation", ", ".join(report["seed_tasks_without_variations"]) or "none"),
        ("Dropped as duplicates / invalid", f"{report['duplicates_dropped']} / {generated['rejected_by_schema']}"),
    ]
    lines += [_table(["Setting", "Value"], rows), ""]
    lines += [_table(["Strategy", "Tasks"], sorted(report["by_strategy"].items())), ""]
    return lines


def _section_validation(data: dict) -> list[str]:
    validation = data.get("validation")
    lines = ["## Validation", ""]
    if not validation:
        return lines + ["No validation results were supplied.", ""]
    lines += [
        f"{validation['tasks']} tasks validated from `{validation['path']}`. "
        f"Verdicts: {_counts_line(validation['task_verdicts'])}. A task's verdict is its worst check result; "
        "`passed` means no automatic check objected, not that the task is correct.",
        "",
    ]
    statuses = ("passed", "needs_review", "failed", "skipped")
    rows = [[check, *[counts.get(s, 0) for s in statuses]] for check, counts in validation["by_check"].items()]
    lines += [_table(["Check", *statuses], rows), ""]
    if validation.get("near_duplicate_pairs_within_family"):
        lines.append(
            f"{validation['near_duplicate_pairs_within_family']} pairs of tasks from the same seed are near-copies. "
            "This is expected for variations; they are kept in the same split rather than flagged."
        )
    skipped = [d for d in validation["dataset_level"] if d["status"] != "passed"]
    for d in skipped:
        lines.append(f"- `{d['check_name']}` ({d['status']}): {d['reason']}")
    return lines + [""]


def _section_review(data: dict) -> list[str]:
    review = data.get("review")
    lines = ["## Human review", ""]
    if not review:
        return lines + ["No generated dataset was supplied, so review status was not computed.", ""]
    if not review["decisions_file"]:
        lines.append(f"No decisions file exists at `{review['decisions_path']}`: no task has been reviewed.")
    else:
        lines.append(f"{review['decisions_recorded']} decision(s) recorded in `{review['decisions_path']}`.")
    lines += [
        "",
        _table(
            ["", "Tasks"],
            [
                ("Approved (human_reviewed)", review["approved_reviewed"]),
                ("Approved (human_verified)", review["approved_verified"]),
                ("Rejected", review["rejected"]),
                ("Flagged by validation, no decision yet", review["needs_review_undecided"]),
                ("No decision yet (all)", review["undecided"]),
            ],
        ),
        "",
    ]
    rows = [[verdict, c.get("approve", 0), c.get("reject", 0), c.get("undecided", 0)] for verdict, c in review["by_verdict"].items()]
    lines += [_table(["Validation verdict", "Approved", "Rejected", "Undecided"], rows), ""]
    if review["stale_decisions"]:
        lines.append(f"{review['stale_decisions']} earlier decision(s) no longer apply because the task content changed.")
    return lines


def _shown_task_types(present: set) -> list[str]:
    """Task types that get a table column: the three speech types always
    (so speech reports keep their layout), the agent type only when present."""
    any_speech = bool(present & set(SPEECH_TASK_TYPES))
    return [t for t in TASK_TYPES if (any_speech and t in SPEECH_TASK_TYPES) or t in present]


def _section_models(data: dict) -> list[str]:
    lines = ["## Model runs", ""]
    rows = []
    shown_types = _shown_task_types(set().union(*(run["metrics"] for run in data["runs"])))
    for run in data["runs"]:
        c = run["counts"]
        primaries = []
        for task_type in shown_types:
            m = run["metrics"].get(task_type)
            primaries.append(_fmt(m[PRIMARY[task_type][0]]) if m else "n/a")
        rows.append([run["label"], f"`{run['run_id']}`", c["tasks"], c["ok"], c["abstained"], c["failed"], *primaries])
    unanswered = []
    if any(t in SPEECH_TASK_TYPES for t in shown_types):
        unanswered.append("an empty transcript, a wrong label, or every word `unclear`")
    if "agent_tool_use" in shown_types:
        unanswered.append("an agent task with every check failed")
    lines += [
        _table(
            ["Run", "Run ID", "Tasks", "Answered", "Abstained", "Failed", *[TASK_TYPE_COLUMNS[t][1] for t in shown_types]],
            rows,
        ),
        "",
        "Unanswered tasks count against the model: an abstained or failed task is scored as "
        f"{', or '.join(unanswered)}.",
        "",
    ]
    for run in data["runs"]:
        settings = json.dumps(run["model"]["config"], ensure_ascii=False, sort_keys=True)
        lines.append(f"- **{run['label']}** (`{run['path']}`): model settings `{_clip(settings, 160)}`")
    scoring = data["runs"][0]["scoring"]
    lines += ["", f"Scoring settings: `{json.dumps(scoring, sort_keys=True)}`", ""]
    return lines


def _section_by_task_type(data: dict) -> list[str]:
    lines = ["## Metrics by task type", ""]
    for task_type in TASK_TYPES:
        runs = [r for r in data["runs"] if task_type in r["metrics"]]
        if not runs:
            continue
        first = runs[0]["metrics"][task_type]
        lines += [f"### {task_type} ({first['tasks']} tasks)", ""]
        rows = [[name, *[r["metrics"][task_type].get(name) for r in runs]] for name in DETAIL_METRICS[task_type]]
        rows.append(["answered / abstained / failed", *[
            f"{r['metrics'][task_type]['answered']} / {r['metrics'][task_type]['abstained']} / {r['metrics'][task_type]['failed']}"
            for r in runs
        ]])
        lines += [_table(["Metric", *[r["label"] for r in runs]], rows), ""]
    return lines


def _section_by_difficulty(data: dict) -> list[str]:
    lines = ["## Metrics by difficulty", "", "Primary metric per task type and difficulty level (n = tasks).", ""]
    for task_type in TASK_TYPES:
        runs = [r for r in data["runs"] if task_type in r["by_difficulty"]]
        if not runs:
            continue
        name = PRIMARY[task_type][0]
        lines += [f"**{task_type}: {name}**", ""]
        rows = []
        for level in DIFFICULTIES:
            cells = [r["by_difficulty"][task_type].get(level) for r in runs]
            if not any(cells):
                continue
            n = next(c["tasks"] for c in cells if c)
            rows.append([level, n, *[c.get(name) if c else None for c in cells]])
        lines += [_table(["Difficulty", "n", *[r["label"] for r in runs]], rows), ""]
    return lines


def _section_comparison(data: dict) -> list[str]:
    lines = ["## Model comparison", ""]
    if not data["comparisons"]:
        return lines + ["Only one run was supplied.", ""]
    for comparison in data["comparisons"]:
        if not comparison["ok"]:
            lines += [f"{comparison['a']} vs {comparison['b']}: not comparable ({comparison['reason']}).", ""]
            continue
        a, b = comparison["a"]["label"], comparison["b"]["label"]
        lines += [f"A = {a}, B = {b}. Differences are B minus A.", ""]
        rows = []
        for task_type, block in comparison["task_types"].items():
            for name, row in block["metrics"].items():
                delta = None if row["b_minus_a"] is None else f"{row['b_minus_a']:+.3f}"
                rows.append([task_type, name, row["a"], row["b"], delta])
        lines += [_table(["Task type", "Metric", "A", "B", "B − A"], rows), ""]
        rows = [
            [task_type, block["per_task"]["score"], block["per_task"]["b_better"], block["per_task"]["a_better"], block["per_task"]["same"]]
            for task_type, block in comparison["task_types"].items()
        ]
        lines += ["Per-task head-to-head:", "", _table(["Task type", "Per-task score", "B better", "A better", "Same"], rows), ""]
    return lines


def _render_case(case: dict) -> list[str]:
    score = "n/a" if case["score"] is None else _fmt(case["score"])
    if case["score_name"] == "correct":
        score = "correct" if case["score"] == 1.0 else "wrong"
    elif case["score_name"] == "task_completed":
        score = "completed" if case["score"] == 1.0 else "not completed: " + ", ".join(case.get("failures") or ["no failure code"])
    else:
        score = f"{case['score_name']} {score}"
    prediction = case["prediction"] if case["prediction"] is not None else f"({case['status']}: {case['detail']})"
    return [
        f"- `{case['task_id']}` ({case['difficulty']}, {score})",
        f"  - input: {_clip(case['input'], 120)}",
        f"  - reference: {_clip(case['reference'], 120)}",
        f"  - prediction: {_clip(prediction, 120)}",
    ]


def _section_failures(data: dict) -> list[str]:
    lines = [
        "## Representative failure cases",
        "",
        "Tasks each run did not score perfectly on. Wrong answers are listed worst first; "
        "tasks the model did not answer are grouped by the reason it gave.",
        "",
    ]
    for run in data["runs"]:
        lines += [f"### {run['label']}", ""]
        for task_type, block in run["failure_cases"].items():
            summary = (
                f"**{task_type}**: {block['imperfect']} of {block['tasks']} not perfect "
                f"({block['wrong']} wrong, {block['abstained']} abstained, {block['failed']} failed)"
            )
            lines.append(summary)
            if not block["imperfect"]:
                lines += ["", "- none", ""]
                continue
            lines.append("")
            for case in block["wrong_examples"]:
                lines += _render_case(case)
            if block["wrong"] > len(block["wrong_examples"]):
                lines.append(f"- … and {block['wrong'] - len(block['wrong_examples'])} more wrong answers")
            for group in block["non_answer_groups"]:
                lines.append(f"- {group['count']} task(s) {group['status']}: \"{group['detail']}\". Example:")
                lines += ["  " + line for line in _render_case(group["example"])]
            lines.append("")
    return lines


def _section_limitations(data: dict) -> list[str]:
    lines = ["## Limitations", ""]
    lines += [f"- {item}" for item in data["limitations"]]
    if data["notes"]:
        lines += ["", "Notes from whoever ran this report:", ""] + [f"- {note}" for note in data["notes"]]
    return lines + [""]


def _section_reproducibility(data: dict) -> list[str]:
    rows = []
    for key, label in (("seed_dataset", "Seed data"), ("generated_dataset", "Generated data"), ("evaluated_dataset", "Evaluated data")):
        if data.get(key):
            rows.append([label, f"`{data[key]['path']}`", f"`{data[key]['sha256'][:16]}…`"])
    for run in data["runs"]:
        rows.append([f"Run: {run['label']}", f"`{run['path']}`", f"run ID `{run['run_id']}`"])
    lines = ["## Reproducibility", "", _table(["Input", "File", "Fingerprint"], rows), ""]
    lines.append(
        f"Report written by polyflow-eval {data['polyflow_eval_version']}. Run IDs are hashes of the model "
        "name, version and settings, the scoring settings, the dataset and the package version; the same "
        "inputs give the same run ID and the same files. This report contains no timestamps."
    )
    return lines + [""]


def render_markdown(data: dict) -> str:
    lines = ["# polyflow-eval benchmark report", ""]
    for section in (
        _section_summary, _section_datasets, _section_generation, _section_validation, _section_review,
        _section_models, _section_by_task_type, _section_by_difficulty, _section_comparison,
        _section_failures, _section_limitations, _section_reproducibility,
    ):
        lines += section(data)
    text = "\n".join(lines).rstrip() + "\n"
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def write_report(inputs: ReportInputs, output: PathLike) -> tuple[Path, Path]:
    """Write ``report.md`` (at ``output``) and a ``.json`` with the same data next to it."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = gather(inputs, output.parent)
    output.write_text(render_markdown(data), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return output, json_path
