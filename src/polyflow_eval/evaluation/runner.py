"""Evaluation runner: dataset + model adapter -> predictions and metrics."""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

from polyflow_eval.agent.scoring import aggregate_agent, score_agent_task
from polyflow_eval.dataset import filter_tasks
from polyflow_eval.evaluation.adapters import (
    STATUS_ABSTAINED,
    STATUS_FAILED,
    STATUS_OK,
    ModelAdapter,
    Prediction,
    validate_output,
)
from polyflow_eval.evaluation.metrics import (
    EditCounts,
    Normalization,
    WordLabelCounts,
    char_edit_counts,
    classification_report,
    reference_word_labels,
    word_edit_counts,
    word_label_counts,
)
from polyflow_eval.schema import (
    AgentToolUseTask,
    BaseTask,
    IntentClassificationTask,
    PronunciationEvaluationTask,
    ReviewStatus,
    SpeechTranscriptionTask,
    TaskType,
)
from polyflow_eval.version import __version__

PathLike = Union[str, Path]
_DIGITS = 6  # decimals kept in stored metrics


class UnreviewedDataError(ValueError):
    """Raised when a dataset contains unreviewed tasks and that is not allowed."""


@dataclass(frozen=True)
class EvalConfig:
    """Settings that affect what is evaluated and how it is scored."""

    normalization: Normalization = Normalization()
    task_types: Optional[tuple[str, ...]] = None  # None: all task types in the dataset
    allow_unreviewed: bool = False
    model: dict = field(default_factory=dict)  # settings passed to the model adapter

    @classmethod
    def from_dict(cls, data: dict) -> "EvalConfig":
        unknown = set(data) - {"normalization", "task_types", "allow_unreviewed", "model"}
        if unknown:
            raise ValueError(f"unknown config key: {', '.join(sorted(unknown))}")
        norm = data.get("normalization", {})
        bad = set(norm) - {"lowercase", "strip_punctuation", "strip_diacritics"}
        if bad:
            raise ValueError(f"unknown normalization setting: {', '.join(sorted(bad))}")
        task_types = data.get("task_types")
        if task_types is not None:
            task_types = tuple(sorted(TaskType(t).value for t in task_types))
        return cls(
            normalization=Normalization(**norm),
            task_types=task_types,
            allow_unreviewed=bool(data.get("allow_unreviewed", False)),
            model=dict(data.get("model", {})),
        )

    @classmethod
    def from_file(cls, path: PathLike) -> "EvalConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def scoring_dict(self) -> dict:
        """The settings two runs must share to be comparable."""
        return {
            "normalization": self.normalization.to_dict(),
            "task_types": list(self.task_types) if self.task_types else None,
        }


@dataclass
class EvalRun:
    predictions: list[dict]
    per_task: list[dict]
    summary: dict
    # Wall-clock time per prediction. Only recorded when asked for, and kept
    # out of ``summary`` and the run ID: timings differ every time a model
    # runs, while everything else in a run is reproducible.
    timing: list[dict] = field(default_factory=list)


def _round(value):
    return round(value, _DIGITS) if isinstance(value, float) else value


def _rounded(data):
    if isinstance(data, dict):
        return {k: _rounded(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_rounded(v) for v in data]
    return _round(data)


def predict_one(adapter: ModelAdapter, task: BaseTask) -> Prediction:
    """Call the adapter and turn anything unusable into a failed prediction."""
    try:
        prediction = adapter.predict(task)
    except Exception as exc:  # a model error must not stop the run or drop the task
        return Prediction.failed(f"{type(exc).__name__}: {exc}")
    if not isinstance(prediction, Prediction):
        return Prediction.failed(f"adapter returned {type(prediction).__name__}, not a Prediction")
    if prediction.status == STATUS_OK:
        problem = validate_output(task, prediction.output)
        if problem:
            return Prediction.failed(f"invalid output: {problem}")
    elif prediction.status not in (STATUS_ABSTAINED, STATUS_FAILED):
        return Prediction.failed(f"unknown prediction status '{prediction.status}'")
    return prediction


def score_task(task: BaseTask, prediction: Prediction, normalization: Normalization) -> dict:
    """Per-task metrics. A task that was not answered is scored as empty/wrong."""
    answered = prediction.status == STATUS_OK
    if isinstance(task, SpeechTranscriptionTask):
        hypothesis = prediction.output["transcript"] if answered else ""
        words = word_edit_counts(task.reference.transcript, hypothesis, normalization)
        chars = char_edit_counts(task.reference.transcript, hypothesis, normalization)
        return {
            "wer": words.rate,
            "cer": chars.rate,
            "word_substitutions": words.substitutions,
            "word_deletions": words.deletions,
            "word_insertions": words.insertions,
            "reference_words": words.reference_length,
            "char_substitutions": chars.substitutions,
            "char_deletions": chars.deletions,
            "char_insertions": chars.insertions,
            "reference_chars": chars.reference_length,
            "has_audio": task.input.audio_uri is not None,
        }
    if isinstance(task, IntentClassificationTask):
        predicted = prediction.output["intent"] if answered else None
        return {
            "correct": predicted == task.reference.intent,
            "reference": task.reference.intent,
            "predicted": predicted,
        }
    if isinstance(task, PronunciationEvaluationTask):
        reference = reference_word_labels(task)
        counts = word_label_counts(reference, prediction.output["word_labels"] if answered else None)
        return {
            "word_accuracy": counts.word_accuracy,
            "words": counts.words,
            "words_matching": counts.matching,
            "predicted_missing_or_unclear": counts.predicted_missing_or_unclear,
            "reference_missing": counts.reference_missing,
            "has_audio": task.input.audio_uri is not None,
        }
    if isinstance(task, AgentToolUseTask):
        # Deterministic checks only. A failed episode may still carry the
        # calls made before the failure, so the output is passed either way.
        return score_agent_task(task, prediction.status, prediction.output)
    return {}


def _status_counts(rows: list[dict]) -> dict:
    n = len(rows)
    by_status = Counter(r["status"] for r in rows)
    return {
        "tasks": n,
        "answered": by_status[STATUS_OK],
        "abstained": by_status[STATUS_ABSTAINED],
        "failed": by_status[STATUS_FAILED],
        "abstention_rate": by_status[STATUS_ABSTAINED] / n if n else None,
        "failure_rate": by_status[STATUS_FAILED] / n if n else None,
    }


def _edit_total(rows: list[dict], unit: str) -> EditCounts:
    prefix = "word" if unit == "words" else "char"
    total = EditCounts()
    for r in rows:
        m = r["metrics"]
        total += EditCounts(
            m[f"{prefix}_substitutions"], m[f"{prefix}_deletions"], m[f"{prefix}_insertions"], m[f"reference_{unit}"]
        )
    return total


def aggregate(task_type: str, rows: list[dict]) -> dict:
    """Aggregate per-task rows of one task type."""
    result = _status_counts(rows)
    answered = [r for r in rows if r["status"] == STATUS_OK]

    if task_type == TaskType.SPEECH_TRANSCRIPTION.value:
        words, chars = _edit_total(rows, "words"), _edit_total(rows, "chars")
        result.update(
            wer=words.rate,
            cer=chars.rate,
            wer_answered_only=_edit_total(answered, "words").rate if answered else None,
            cer_answered_only=_edit_total(answered, "chars").rate if answered else None,
            word_substitutions=words.substitutions,
            word_deletions=words.deletions,
            word_insertions=words.insertions,
            reference_words=words.reference_length,
            reference_chars=chars.reference_length,
            tasks_without_audio=sum(1 for r in rows if not r["metrics"]["has_audio"]),
        )
    elif task_type == TaskType.INTENT_CLASSIFICATION.value:
        report = classification_report([(r["metrics"]["reference"], r["metrics"]["predicted"]) for r in rows])
        result.update(report)
        result["accuracy_answered_only"] = (
            sum(1 for r in answered if r["metrics"]["correct"]) / len(answered) if answered else None
        )
    elif task_type == TaskType.PRONUNCIATION_EVALUATION.value:
        def total(subset):
            counts = WordLabelCounts()
            for r in subset:
                m = r["metrics"]
                counts += WordLabelCounts(
                    m["words"], m["words_matching"], m["predicted_missing_or_unclear"], m["reference_missing"]
                )
            return counts

        everything, only_answered = total(rows), total(answered)
        result.update(
            word_accuracy=everything.word_accuracy,
            missing_or_unclear_rate=everything.missing_or_unclear_rate,
            word_accuracy_answered_only=only_answered.word_accuracy,
            missing_or_unclear_rate_answered_only=only_answered.missing_or_unclear_rate,
            reference_missing_rate=everything.reference_missing / everything.words if everything.words else None,
            target_words=everything.words,
            tasks_scored_from_text=sum(1 for r in rows if not r["metrics"]["has_audio"]),
        )
    elif task_type == TaskType.AGENT_TOOL_USE.value:
        result.update(aggregate_agent(rows))
    return result


def _caveats(tasks: Sequence[BaseTask], metrics: dict) -> list[str]:
    caveats = []
    unreviewed = sum(1 for t in tasks if t.provenance.review_status is ReviewStatus.UNREVIEWED)
    if unreviewed:
        caveats.append(
            f"{unreviewed} of {len(tasks)} tasks are unreviewed: references may be wrong, "
            "so these numbers are not benchmark results."
        )
    asr = metrics.get(TaskType.SPEECH_TRANSCRIPTION.value)
    if asr and asr["tasks_without_audio"]:
        caveats.append(
            f"{asr['tasks_without_audio']} of {asr['tasks']} transcription tasks have no audio, "
            "so no speech model can be run on them."
        )
    pron = metrics.get(TaskType.PRONUNCIATION_EVALUATION.value)
    if pron and pron["tasks_scored_from_text"]:
        caveats.append(
            f"{pron['tasks_scored_from_text']} of {pron['tasks']} pronunciation tasks use a written "
            "attempt instead of audio; scores on them measure text comparison, not listening."
        )
    agent = metrics.get(TaskType.AGENT_TOOL_USE.value)
    if agent:
        environments = sorted({t.input.environment for t in tasks if isinstance(t, AgentToolUseTask)})
        caveats.append(
            f"Agent tasks ran against simulated tools ({', '.join(environments)}) with invented data; "
            "the scores say nothing about behaviour with real services."
        )
        caveats.append(
            "Agent scores come from deterministic checks only. No model-judged or human-judged check "
            "(language, naturalness, unsupported claims) was run."
        )
        unchecked = agent["tasks"] - agent["tasks_with_checkable_answer"]
        if unchecked:
            caveats.append(
                f"{unchecked} of {agent['tasks']} agent tasks name no value the answer must state; "
                "on them the final answer is only checked for not being empty."
            )
    for task_type, m in metrics.items():
        if 0 < m["tasks"] < 100:
            caveats.append(f"{task_type}: only {m['tasks']} tasks; small differences are not meaningful.")
    return caveats


def run_evaluation(
    tasks: Sequence[BaseTask],
    adapter: ModelAdapter,
    config: Optional[EvalConfig] = None,
    dataset_info: Optional[dict] = None,
    record_timing: bool = False,
) -> EvalRun:
    """Run ``adapter`` over ``tasks`` and compute metrics.

    Every selected task yields exactly one prediction record and one per-task
    metrics record, whatever the model does. Raises ``UnreviewedDataError``
    if the dataset holds unreviewed tasks and ``config.allow_unreviewed`` is
    false.
    """
    config = config or EvalConfig()
    tasks = filter_tasks(tasks, task_type=list(config.task_types) if config.task_types else None)
    if not tasks:
        raise ValueError("no tasks to evaluate")
    unreviewed = sum(1 for t in tasks if t.provenance.review_status is ReviewStatus.UNREVIEWED)
    if unreviewed and not config.allow_unreviewed:
        raise UnreviewedDataError(
            f"{unreviewed} of {len(tasks)} tasks are unreviewed. Evaluate an approved export "
            "(polyflow-eval export --exclude-unreviewed), or pass --allow-unreviewed to run "
            "anyway; the results will be marked as not being benchmark results."
        )

    predictions, per_task, timing = [], [], []
    for task in tasks:
        started = time.perf_counter()
        prediction = predict_one(adapter, task)
        elapsed = time.perf_counter() - started
        if record_timing:
            audio_seconds = getattr(task.input, "duration_seconds", None)
            timing.append({
                "task_id": task.task_id,
                "status": prediction.status,
                "seconds": round(elapsed, 6),
                "audio_seconds": audio_seconds,
            })
        base = {"task_id": task.task_id, "task_type": task.task_type.value, "status": prediction.status}
        predictions.append({**base, "output": prediction.output, "detail": prediction.detail})
        per_task.append(
            {**base, "difficulty": task.difficulty.value,
             "metrics": _rounded(score_task(task, prediction, config.normalization))}
        )

    metrics, by_difficulty = {}, {}
    for task_type in sorted({r["task_type"] for r in per_task}):
        rows = [r for r in per_task if r["task_type"] == task_type]
        metrics[task_type] = aggregate(task_type, rows)
        by_difficulty[task_type] = {
            level: aggregate(task_type, [r for r in rows if r["difficulty"] == level])
            for level in ("easy", "medium", "hard")
            if any(r["difficulty"] == level for r in rows)
        }

    identity = {
        "polyflow_eval_version": __version__,
        "model": {"name": adapter.name, "version": adapter.version, "config": adapter.config},
        "scoring": config.scoring_dict(),
        "dataset_sha256": (dataset_info or {}).get("sha256"),
        "task_ids_sha256": hashlib.sha256("\n".join(t.task_id for t in tasks).encode()).hexdigest(),
    }
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False)
    summary = {
        "run_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12],
        **identity,
        "dataset": {
            **(dataset_info or {}),
            "tasks": len(tasks),
            "by_review_status": dict(Counter(t.provenance.review_status.value for t in tasks)),
            "by_source": dict(Counter(t.provenance.source.value for t in tasks)),
            "contains_unreviewed": bool(unreviewed),
        },
        "counts": {
            "tasks": len(tasks),
            **{s: sum(1 for p in predictions if p["status"] == s) for s in (STATUS_OK, STATUS_ABSTAINED, STATUS_FAILED)},
        },
        "metrics": _rounded(metrics),
        "by_difficulty": _rounded(by_difficulty),
        "caveats": _caveats(tasks, metrics),
    }
    return EvalRun(predictions=predictions, per_task=per_task, summary=summary, timing=timing)


PREDICTIONS_FILE = "predictions.jsonl"
PER_TASK_FILE = "per_task_metrics.jsonl"
METRICS_FILE = "metrics.json"
TIMING_FILE = "timing.jsonl"
TIMING_SUMMARY_FILE = "timing_summary.json"


def machine_info() -> dict:
    """Where a timing was measured. Latency means nothing without this."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": sys.version.split()[0],
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_timing(rows: list[dict], adapter_config: Optional[dict] = None) -> dict:
    """Latency statistics over answered predictions (abstentions take no work)."""
    answered = [r for r in rows if r["status"] == STATUS_OK]
    seconds = [r["seconds"] for r in answered]
    audio = [r["audio_seconds"] for r in answered if r.get("audio_seconds")]
    with_audio = [r for r in answered if r.get("audio_seconds")]
    summary = {
        "machine": machine_info(),
        "model_settings": adapter_config or {},
        "predictions_timed": len(rows),
        "answered": len(answered),
        "total_seconds": round(sum(r["seconds"] for r in rows), 3),
        "median_seconds": round(statistics.median(seconds), 6) if seconds else None,
        "p90_seconds": round(_percentile(seconds, 0.9), 6) if seconds else None,
        "audio_seconds": round(sum(audio), 3) if audio else None,
        # Real-time factor: processing time / audio length. Below 1 is faster than real time.
        "real_time_factor": (
            round(sum(r["seconds"] for r in with_audio) / sum(audio), 6) if audio else None
        ),
        "note": "Wall-clock time of each adapter.predict call, measured on the machine above; includes any model loading done inside predict.",
    }
    return summary


def write_run(run: EvalRun, output_dir: PathLike) -> Path:
    """Save predictions, per-task metrics and the summary. Contains no timestamps."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in ((PREDICTIONS_FILE, run.predictions), (PER_TASK_FILE, run.per_task)):
        with (out / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / METRICS_FILE).write_text(
        json.dumps(run.summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if run.timing:
        with (out / TIMING_FILE).open("w", encoding="utf-8") as handle:
            for row in run.timing:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        timing_summary = summarize_timing(run.timing, run.summary.get("model", {}).get("config"))
        (out / TIMING_SUMMARY_FILE).write_text(
            json.dumps(timing_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return out


def load_run(run_dir: PathLike) -> EvalRun:
    run_dir = Path(run_dir)

    def rows(name):
        with (run_dir / name).open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    summary = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
    timing = rows(TIMING_FILE) if (run_dir / TIMING_FILE).exists() else []
    return EvalRun(predictions=rows(PREDICTIONS_FILE), per_task=rows(PER_TASK_FILE), summary=summary, timing=timing)
