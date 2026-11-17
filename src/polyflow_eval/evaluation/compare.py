"""Compare two evaluation runs made on the same dataset."""

from __future__ import annotations

from polyflow_eval.evaluation.runner import EvalRun

# Per-task score used for head-to-head counts, and whether higher is better.
PRIMARY_SCORE = {
    "speech_transcription": ("wer", False),
    "intent_classification": ("correct", True),
    "pronunciation_evaluation": ("word_accuracy", True),
    "agent_tool_use": ("task_completed", True),
}

# Aggregate metrics shown in a comparison, per task type.
HEADLINE_METRICS = {
    "speech_transcription": ["wer", "cer", "abstention_rate", "failure_rate"],
    "intent_classification": ["accuracy", "macro_precision", "macro_recall", "macro_f1", "abstention_rate", "failure_rate"],
    "pronunciation_evaluation": ["word_accuracy", "missing_or_unclear_rate", "abstention_rate", "failure_rate"],
    "agent_tool_use": [
        "task_completion_rate", "tool_selection_accuracy", "tool_argument_accuracy", "final_state_accuracy",
        "final_answer_accuracy", "invalid_tool_calls", "unnecessary_tool_calls", "abstention_rate", "failure_rate",
    ],
}


class IncomparableRunsError(ValueError):
    pass


def _label(run: EvalRun) -> str:
    model = run.summary["model"]
    return f"{model['name']} {model['version']} ({run.summary['run_id']})"


def compare_runs(a: EvalRun, b: EvalRun) -> dict:
    """Metric differences (B minus A) and per-task head-to-head counts.

    Raises ``IncomparableRunsError`` unless both runs scored the same tasks
    with the same scoring settings. No significance test is performed.
    """
    sa, sb = a.summary, b.summary
    if sa["task_ids_sha256"] != sb["task_ids_sha256"] or sa["dataset_sha256"] != sb["dataset_sha256"]:
        raise IncomparableRunsError("the two runs were made on different datasets or task selections")
    if sa["scoring"] != sb["scoring"]:
        raise IncomparableRunsError("the two runs used different scoring settings (normalization or task types)")

    b_rows = {r["task_id"]: r for r in b.per_task}
    task_types = {}
    for task_type, metric_names in HEADLINE_METRICS.items():
        if task_type not in sa["metrics"]:
            continue
        ma, mb = sa["metrics"][task_type], sb["metrics"][task_type]
        metrics = {}
        for name in metric_names:
            va, vb = ma.get(name), mb.get(name)
            delta = round(vb - va, 6) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            metrics[name] = {"a": va, "b": vb, "b_minus_a": delta}

        score, higher_is_better = PRIMARY_SCORE[task_type]
        b_better = a_better = same = 0
        for row in a.per_task:
            if row["task_type"] != task_type:
                continue
            va, vb = row["metrics"][score], b_rows[row["task_id"]]["metrics"][score]
            if va == vb:
                same += 1
            elif (vb > va) == higher_is_better:
                b_better += 1
            else:
                a_better += 1
        task_types[task_type] = {
            "tasks": ma["tasks"],
            "metrics": metrics,
            "per_task": {"score": score, "b_better": b_better, "a_better": a_better, "same": same},
        }

    return {
        "a": {"label": _label(a), "run_id": sa["run_id"], "model": sa["model"]},
        "b": {"label": _label(b), "run_id": sb["run_id"], "model": sb["model"]},
        "dataset": sa["dataset"],
        "task_types": task_types,
        "caveats": sa["caveats"] + ["No significance test was run; treat small differences as noise."],
    }
