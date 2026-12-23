"""ASR benchmark scoring and the comparison table (``polyflow-eval asr-report``).

Input: evaluation run folders (``polyflow-eval evaluate``) made on the same
dataset and the same tasks, usually one per model. Everything is recomputed
from the saved predictions and the dataset; nothing is typed in by hand.

Per model:

- corpus WER and CER (total errors / total reference length) with 95%
  confidence intervals from a **speaker bootstrap**: speakers are resampled
  with replacement, because utterances from one speaker are not independent
  and the test set has few speakers;
- WER with accents ignored (``è`` = ``e``), to separate spelling of accents
  from recognition;
- WER on utterances whose reference has no digits (references write some
  numbers as digits and some as words, so a model can be "wrong" either way);
- WER by speaker region and gender;
- output problems: failed or unanswered, empty transcripts, runaway outputs
  (more than twice the reference's words plus 5), and insertion rate;
- with a baseline model: each model's WER minus the baseline's, with a 95%
  interval from resampling the same speakers for both (paired), which can
  separate two models whose own intervals overlap;
- latency and real-time factor from ``timing_summary.json`` if present.

A prediction that failed or abstained counts as an empty transcript, as in
the evaluation runner.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

from polyflow_eval.asr.registry import model_facts
from polyflow_eval.dataset import load_dataset
from polyflow_eval.evaluation.metrics import EditCounts, Normalization, char_edit_counts, word_edit_counts
from polyflow_eval.evaluation.runner import load_run
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.review import REJECT, APPROVE, current_decision, latest_decisions, load_decisions
from polyflow_eval.schema import SpeechTranscriptionTask

PathLike = Union[str, Path]
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
RUNAWAY_FACTOR, RUNAWAY_SLACK = 2, 5
FEW_SPEAKERS = 10  # below this, say that the intervals are rough


@dataclass(frozen=True)
class Utterance:
    task_id: str
    speaker: str
    region: str
    gender: str
    reference: str
    hypothesis: str
    status: str
    duration: float

    @property
    def has_digits(self) -> bool:
        return bool(re.search(r"\d", self.reference))


def _sum(counts: Sequence[EditCounts]) -> EditCounts:
    total = EditCounts()
    for c in counts:
        total = total + c
    return total


def _rate(counts: EditCounts) -> Optional[float]:
    return None if counts.reference_length == 0 else counts.errors / counts.reference_length


def speaker_bootstrap(per_utt: Sequence[EditCounts], speakers: Sequence[str],
                      samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> Optional[tuple[float, float]]:
    """95% interval of a corpus error rate, resampling speakers."""
    by_speaker: dict[str, EditCounts] = defaultdict(EditCounts)
    for counts, speaker in zip(per_utt, speakers):
        by_speaker[speaker] = by_speaker[speaker] + counts
    groups = list(by_speaker.values())
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    rates = []
    for _ in range(samples):
        drawn = [groups[rng.randrange(len(groups))] for _ in groups]
        errors, length = sum(g.errors for g in drawn), sum(g.reference_length for g in drawn)
        if length:
            rates.append(errors / length)
    rates.sort()
    low = rates[int(0.025 * (len(rates) - 1))]
    high = rates[int(math.ceil(0.975 * (len(rates) - 1)))]
    return (round(low, 6), round(high, 6))


def paired_wer_difference(ours: Sequence[EditCounts], baseline: Sequence[EditCounts], speakers: Sequence[str],
                          samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """WER(ours) - WER(baseline) on the same utterances; negative means ours is better.

    Each resample draws speakers once and scores both models on them, so what
    the two models find hard in common cancels out.
    """
    if not len(ours) == len(baseline) == len(speakers):
        raise ValueError("paired comparison needs the same utterances for both models")
    by_speaker: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [difference in errors, reference words]
    for a, b, speaker in zip(ours, baseline, speakers):
        if a.reference_length != b.reference_length:
            raise ValueError("paired comparison needs the same references for both models")
        by_speaker[speaker][0] += a.errors - b.errors
        by_speaker[speaker][1] += a.reference_length
    groups = list(by_speaker.values())
    total = sum(g[1] for g in groups)
    result = {"wer_difference": _round(sum(g[0] for g in groups) / total) if total else None, "ci95": None}
    if len(groups) < 2 or not total:
        return result
    rng = random.Random(seed)
    diffs = []
    for _ in range(samples):
        drawn = [groups[rng.randrange(len(groups))] for _ in groups]
        length = sum(g[1] for g in drawn)
        if length:
            diffs.append(sum(g[0] for g in drawn) / length)
    diffs.sort()
    result["ci95"] = (_round(diffs[int(0.025 * (len(diffs) - 1))]),
                      _round(diffs[int(math.ceil(0.975 * (len(diffs) - 1)))]))
    return result


def load_utterances(run_dir: PathLike, dataset_path: Optional[PathLike] = None) -> tuple[dict, list[Utterance]]:
    run = load_run(run_dir)
    summary = run.summary
    path = Path(dataset_path or summary["dataset"]["path"])
    if file_sha256(path) != summary.get("dataset_sha256"):
        raise ValueError(f"{path} is not the dataset run {summary['run_id']} was made on (hash differs)")
    tasks = {t.task_id: t for t in load_dataset(path)}
    utts = []
    for pred in run.predictions:
        task = tasks[pred["task_id"]]
        if not isinstance(task, SpeechTranscriptionTask):
            continue
        speaker = task.input.speaker
        hyp = (pred.get("output") or {}).get("transcript", "") if pred["status"] == "ok" else ""
        utts.append(Utterance(
            task_id=task.task_id,
            speaker=(speaker.speaker_id if speaker and speaker.speaker_id else f"unknown:{task.task_id}"),
            region=(speaker.region if speaker and speaker.region else "unknown"),
            gender=(speaker.gender if speaker and speaker.gender else "unknown"),
            reference=task.reference.transcript,
            hypothesis=hyp,
            status=pred["status"],
            duration=task.input.duration_seconds or 0.0,
        ))
    if not utts:
        raise ValueError(f"run {summary['run_id']} has no speech_transcription predictions")
    return summary, utts


def score_run(run_dir: PathLike, dataset_path: Optional[PathLike] = None) -> dict:
    summary, utts = load_utterances(run_dir, dataset_path)
    norm = Normalization(**summary["scoring"]["normalization"])
    no_accents = Normalization(norm.lowercase, norm.strip_punctuation, True)
    words = [word_edit_counts(u.reference, u.hypothesis, norm) for u in utts]
    chars = [char_edit_counts(u.reference, u.hypothesis, norm) for u in utts]
    words_na = [word_edit_counts(u.reference, u.hypothesis, no_accents) for u in utts]
    speakers = [u.speaker for u in utts]
    total_w, total_c = _sum(words), _sum(chars)

    def subset_wer(keep) -> dict:
        idx = [i for i, u in enumerate(utts) if keep(u)]
        counts = _sum([words[i] for i in idx])
        return {"utterances": len(idx), "speakers": len({utts[i].speaker for i in idx}), "wer": _round(_rate(counts))}

    def breakdown(attr: str) -> dict:
        values = sorted({getattr(u, attr) for u in utts})
        return {v: subset_wer(lambda u, v=v: getattr(u, attr) == v) for v in values}

    hyp_words = [len(norm.apply(u.hypothesis).split()) for u in utts]
    model_name = summary["model"]["name"]
    transcribe = summary["model"]["config"].get("transcribe", {})
    timing_path = Path(run_dir) / "timing_summary.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else None
    meta_path = Path(run_dir) / "transcribe.json"
    if timing is not None and meta_path.exists():
        # Re-derive the machine from the sessions: timing summaries written before
        # this fix took it from the last session, even one that transcribed nothing.
        from polyflow_eval.asr.transcribe import transcribing_machine

        sessions = json.loads(meta_path.read_text(encoding="utf-8")).get("sessions", [])
        timing = {**timing, "machine": transcribing_machine(sessions) or timing.get("machine")}
    return {
        "run_id": summary["run_id"],
        "run_dir": str(run_dir),
        "model": {"name": model_name, "version": summary["model"]["version"], "settings": transcribe,
                  **model_facts(transcribe.get("model_id") or model_name)},
        "dataset": {"path": summary["dataset"]["path"], "sha256": summary["dataset_sha256"],
                    "split": summary["dataset"].get("split"),
                    "task_ids_sha256": summary["task_ids_sha256"],
                    "by_review_status": summary["dataset"].get("by_review_status", {})},
        "utterances": len(utts),
        "hours": round(sum(u.duration for u in utts) / 3600, 3),
        "speakers": len(set(speakers)),
        "normalization": norm.to_dict(),
        "wer": _round(_rate(total_w)),
        "wer_ci95": speaker_bootstrap(words, speakers),
        "cer": _round(_rate(total_c)),
        "cer_ci95": speaker_bootstrap(chars, speakers),
        "wer_no_accents": _round(_rate(_sum(words_na))),
        "no_digit_subset": subset_wer(lambda u: not u.has_digits),
        "digit_subset": subset_wer(lambda u: u.has_digits),
        "by_region": breakdown("region"),
        "by_gender": breakdown("gender"),
        "errors": {
            "substitution_rate": _round(total_w.substitutions / total_w.reference_length),
            "deletion_rate": _round(total_w.deletions / total_w.reference_length),
            "insertion_rate": _round(total_w.insertions / total_w.reference_length),
        },
        "outputs": {
            "answered": sum(1 for u in utts if u.status == "ok"),
            "failed_or_abstained": sum(1 for u in utts if u.status != "ok"),
            "empty": sum(1 for u, n in zip(utts, hyp_words) if u.status == "ok" and n == 0),
            "runaway": sum(
                1 for w, n in zip(words, hyp_words) if n > RUNAWAY_FACTOR * w.reference_length + RUNAWAY_SLACK
            ),
        },
        "timing": timing,
    }


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 6)


# --------------------------------------------------------------------------
# Reference spot check
# --------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def spot_check(sample_path: PathLike, decisions_path: PathLike, dataset_path: PathLike) -> dict:
    """Share of sampled references a reviewer rejected, with a 95% Wilson interval."""
    sample = json.loads(Path(sample_path).read_text(encoding="utf-8"))
    tasks = {t.task_id: t for t in load_dataset(dataset_path)}
    latest = latest_decisions(load_decisions(decisions_path))
    approved = rejected = undecided = 0
    reasons = []
    for task_id in sample["task_ids"]:
        decision = current_decision(tasks[task_id], latest) if task_id in tasks else None
        if decision is None:
            undecided += 1
        elif decision.decision == REJECT:
            rejected += 1
            reasons.append(decision.reason)
        elif decision.decision == APPROVE:
            approved += 1
    checked = approved + rejected
    return {
        "sample": {k: sample[k] for k in ("split", "size", "seed") if k in sample},
        "checked": checked, "approved": approved, "rejected": rejected, "undecided": undecided,
        "reference_error_rate": round(rejected / checked, 4) if checked else None,
        "reference_error_rate_ci95": wilson_interval(rejected, checked),
        "rejection_reasons": reasons,
    }


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def compare_with_baseline(scores: Sequence[dict], baseline: str, dataset_path: Optional[PathLike] = None) -> dict:
    """Paired WER differences against one model. Models trained on CMU are left out."""
    matches = [s for s in scores if s["model"]["name"] == baseline]
    if len(matches) != 1:
        raise ValueError(f"--baseline {baseline}: expected one run of that model, found {len(matches)}")

    def words(score: dict) -> dict[str, tuple[str, EditCounts]]:
        norm = Normalization(**score["normalization"])
        _, utts = load_utterances(score["run_dir"], dataset_path)
        return {u.task_id: (u.speaker, word_edit_counts(u.reference, u.hypothesis, norm)) for u in utts}

    base = words(matches[0])
    differences = []
    for s in scores:
        if s is matches[0] or s["model"]["trained_on_cmu"] == "yes":
            continue
        ours = words(s)
        if ours.keys() != base.keys():
            raise ValueError(f"{s['model']['name']} and {baseline} were not scored on the same clips")
        ids = sorted(base)
        differences.append({"model": s["model"]["name"], **paired_wer_difference(
            [ours[i][1] for i in ids], [base[i][1] for i in ids], [base[i][0] for i in ids])})
    return {"baseline": baseline, "differences": sorted(differences, key=lambda d: d["wer_difference"] or 0.0)}


def build_report(run_dirs: Sequence[PathLike], dataset_path: Optional[PathLike] = None,
                 spot: Optional[dict] = None, baseline: Optional[str] = None) -> dict:
    scores = [score_run(d, dataset_path) for d in run_dirs]
    if not scores:
        raise ValueError("give at least one run")
    keys = {(s["dataset"]["sha256"], s["dataset"]["task_ids_sha256"]) for s in scores}
    if len(keys) > 1:
        raise ValueError("the runs were made on different datasets or different tasks; they cannot share a table")
    first = scores[0]
    paired = {"paired_comparison": compare_with_baseline(scores, baseline, dataset_path)} if baseline else {}
    return {
        "dataset": {**first["dataset"], "utterances": first["utterances"], "hours": first["hours"],
                    "speakers": first["speakers"]},
        "method": {
            "normalization": first["normalization"],
            "confidence_intervals": f"speaker bootstrap, {BOOTSTRAP_SAMPLES} resamples, seed {BOOTSTRAP_SEED}",
            "runaway_output": f"more than {RUNAWAY_FACTOR} x reference words + {RUNAWAY_SLACK}",
        },
        "spot_check": spot,
        "models": sorted(scores, key=lambda s: (s["model"]["trained_on_cmu"] == "yes", s["wer"] if s["wer"] is not None else 9)),
        **paired,
    }


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def _ci(ci) -> str:
    return "" if not ci else f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _points(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:+.1f}"


def _points_ci(ci) -> str:
    return "" if not ci else f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def _reading(ci) -> str:
    if not ci:
        return "no interval"
    if ci[1] < 0:
        return "fewer errors"
    return "more errors" if ci[0] > 0 else "not separated"


def _latency(t: Optional[dict]) -> tuple[str, str, str]:
    if not t or t.get("median_seconds") is None:
        return "n/a", "n/a", "n/a"
    m = t.get("machine") or {}
    hardware = m.get("gpu") or f"{m.get('device', '?')} ({m.get('machine', '?')})"
    rtf = "n/a" if t.get("real_time_factor") is None else f"{t['real_time_factor']:.3f}"
    return f"{t['median_seconds']:.2f} / {t['p90_seconds']:.2f}", rtf, hardware


def render_markdown(report: dict) -> str:
    d = report["dataset"]
    statuses = ", ".join(f"{n} {k}" for k, n in sorted(d["by_review_status"].items()))
    stem = Path(d["path"]).stem
    name = Path(d["path"]).parent.name if stem == "tasks" else stem
    lines = [
        f"# ASR benchmark: {name} ({d['split'] or 'all splits'})",
        "",
        f"{d['utterances']} utterances, {d['hours']} h, {d['speakers']} speakers. "
        f"References: {statuses or 'unknown'}.",
        "",
    ]
    if any("unreviewed" == k for k in d["by_review_status"]):
        lines += ["> References are the corpus's own transcripts and have **not** been checked against the audio "
                  "by a person, except for the spot check below. These are not human-verified results.", ""]

    header = ("| Model | Params | License | WER % [95% CI] | CER % [95% CI] | WER no accents | WER no-digit utts "
              "| Median / p90 s | RTF | Hardware |")
    rule = "|---|---|---|---|---|---|---|---|---|---|"

    def row(s: dict) -> str:
        lat, rtf, hw = _latency(s["timing"])
        nd = s["no_digit_subset"]
        return (f"| {s['model']['name']} | {s['model']['parameters'] or '?'} | {s['model']['license'] or '?'} "
                f"| {_pct(s['wer'])}{_ci(s['wer_ci95'])} | {_pct(s['cer'])}{_ci(s['cer_ci95'])} "
                f"| {_pct(s['wer_no_accents'])} | {_pct(nd['wer'])} ({nd['utterances']}) | {lat} | {rtf} | {hw} |")

    clean = [s for s in report["models"] if s["model"]["trained_on_cmu"] != "yes"]
    dirty = [s for s in report["models"] if s["model"]["trained_on_cmu"] == "yes"]
    lines += ["## Results", "", header, rule, *[row(s) for s in clean], ""]
    if not clean:
        lines += ["(none)", ""]
    if dirty:
        lines += ["## Models trained on CMU data (not comparable)", "",
                  "Their model cards list CMU Haitian Creole recordings in training, so they may have heard these "
                  "test clips. Shown for completeness only.", "", header, rule, *[row(s) for s in dirty], ""]

    paired = report.get("paired_comparison")
    if paired:
        lines += [f"## Paired comparison with {paired['baseline']}", "",
                  f"WER of each model minus WER of {paired['baseline']}, in points, on the same clips. Negative means fewer "
                  "errors. The interval resamples the same speakers for both models; if it includes 0, this test set "
                  "does not separate the two.", "",
                  "| Model | WER difference [95% CI] | Reading |", "|---|---|---|"]
        for c in paired["differences"]:
            lines.append(f"| {c['model']} | {_points(c['wer_difference'])}{_points_ci(c['ci95'])} | {_reading(c['ci95'])} |")
        lines.append("")

    groups = sorted({g for s in report["models"] for g in s["by_region"]})
    lines += ["## WER % by speaker region", "", "| Model | " + " | ".join(groups) + " |",
              "|---|" + "---|" * len(groups)]
    for s in report["models"]:
        lines.append(f"| {s['model']['name']} | " + " | ".join(
            f"{_pct(s['by_region'].get(g, {}).get('wer'))} ({s['by_region'].get(g, {}).get('speakers', 0)} spk)"
            for g in groups) + " |")
    genders = sorted({g for s in report["models"] for g in s["by_gender"]})
    lines += ["", "## WER % by gender", "", "| Model | " + " | ".join(genders) + " |", "|---|" + "---|" * len(genders)]
    for s in report["models"]:
        lines.append(f"| {s['model']['name']} | " + " | ".join(
            f"{_pct(s['by_gender'].get(g, {}).get('wer'))} ({s['by_gender'].get(g, {}).get('speakers', 0)} spk)"
            for g in genders) + " |")

    lines += ["", "## Output problems", "", "| Model | Failed | Empty | Runaway | Substitution % | Deletion % | Insertion % |",
              "|---|---|---|---|---|---|---|"]
    for s in report["models"]:
        o, e = s["outputs"], s["errors"]
        lines.append(f"| {s['model']['name']} | {o['failed_or_abstained']} | {o['empty']} | {o['runaway']} "
                     f"| {_pct(e['substitution_rate'])} | {_pct(e['deletion_rate'])} | {_pct(e['insertion_rate'])} |")

    spot = report.get("spot_check")
    lines += ["", "## Reference spot check", ""]
    if spot and spot["checked"]:
        lo, hi = spot["reference_error_rate_ci95"]
        lines.append(f"A reviewer listened to {spot['checked']} randomly sampled clips (seed {spot['sample'].get('seed')}) "
                     f"and rejected {spot['rejected']} references: {_pct(spot['reference_error_rate'])}% "
                     f"[{100 * lo:.1f}, {100 * hi:.1f}] (Wilson 95%).")
        if spot["undecided"]:
            lines.append(f"{spot['undecided']} sampled clips are not decided yet.")
    else:
        lines.append("Not done yet.")

    m = report["method"]
    lines += ["", "## How these numbers were computed", "",
              f"- Text is compared after: {', '.join(k for k, v in m['normalization'].items() if v) or 'no normalization'}; "
              "Unicode NFC. Accents are kept except in the \"no accents\" column.",
              f"- Confidence intervals: {m['confidence_intervals']}."
              + (f" With only {d['speakers']} speakers they are rough." if d["speakers"] < FEW_SPEAKERS else ""),
              "- \"WER no-digit utts\": only utterances whose reference has no digits (count in brackets). "
              "References write some numbers as digits, so other utterances penalize a model for writing them as words, or the reverse.",
              f"- Runaway output: {m['runaway_output']}.",
              "- Latency: wall-clock seconds per clip on the hardware shown, model loading excluded. "
              "RTF = processing time / audio length (below 1 is faster than real time). Hardware differs between rows, "
              "so latency is only comparable within one machine.",
              "- A failed prediction counts as an empty transcript.",
              f"- Dataset {d['path']} (sha256 {d['sha256'][:12]}), tasks {d['task_ids_sha256'][:12]}.",
              "", "Runs: " + ", ".join(f"`{s['run_id']}` ({s['model']['name']})" for s in report["models"]), ""]
    return "\n".join(lines)


def write_report(report: dict, output_dir: PathLike) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md, js = out / "asr_report.md", out / "asr_report.json"
    md.write_text(render_markdown(report), encoding="utf-8")
    js.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return md, js
