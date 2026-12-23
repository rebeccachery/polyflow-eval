"""Run an ASR backend over a dataset and save transcripts, resumably.

Output folder::

    predictions.jsonl     one line per clip: {"task_id", "output": {"transcript"}}
                          or {"task_id", "status": "failed", "detail"}; appended
                          after every batch, so an interrupted run can resume
    transcribe.json       what ran: dataset hash, split, backend settings, the
                          model's resolved commit, hardware, library versions,
                          one entry per session (a resumed run adds a session)
    timing.jsonl          seconds per clip, with the clip's audio length
    timing_summary.json   median/p90 latency and real-time factor

Score the result with ``polyflow-eval evaluate --model precomputed
--predictions <folder>/predictions.jsonl``; it reads transcribe.json for the
model's name and version and copies the timing files into the run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from polyflow_eval.asr.models import ASRBackend, Clip, hardware_info, resolve_revision
from polyflow_eval.dataset import resolve_audio_path
from polyflow_eval.evaluation.runner import summarize_timing
from polyflow_eval.schema import BaseTask, SpeechTranscriptionTask
from polyflow_eval.version import __version__

PathLike = Union[str, Path]
PREDICTIONS_FILE = "predictions.jsonl"
META_FILE = "transcribe.json"
TIMING_FILE = "timing.jsonl"
TIMING_SUMMARY_FILE = "timing_summary.json"


class ResumeMismatch(ValueError):
    """The output folder holds a run made with different settings."""


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def transcribing_machine(sessions: Sequence[dict]) -> Optional[dict]:
    """Hardware of the latest session that transcribed clips.

    A re-run with nothing left to do still adds a session, but it never loads
    the model, so its hardware is only the requested device (often "auto").
    Reporting that session would hide the machine that did the work.
    """
    for session in reversed(sessions):
        if session.get("clips"):
            return session.get("hardware")
    return sessions[-1].get("hardware") if sessions else None


def select_tasks(tasks: Sequence[BaseTask], split: Optional[str] = None, limit: Optional[int] = None) -> list:
    chosen = [
        t for t in tasks
        if isinstance(t, SpeechTranscriptionTask) and t.input.audio_uri is not None
        and (split is None or (t.split is not None and t.split.value == split))
    ]
    return chosen[:limit] if limit is not None else chosen


def run_transcription(
    tasks: Sequence[BaseTask],
    dataset_path: PathLike,
    dataset_sha256: str,
    backend: ASRBackend,
    output_dir: PathLike,
    *,
    split: Optional[str] = None,
    limit: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda _msg: None)
    selected = select_tasks(tasks, split, limit)
    if not selected:
        raise ValueError("no transcription tasks with audio match the dataset and --split")
    missing = [t.task_id for t in selected if not resolve_audio_path(t, dataset_path).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} audio file(s) not found, e.g. for {missing[0]}; run ingest-asr to create them"
        )

    identity = {"dataset_sha256": dataset_sha256, "split": split, "limit": limit, "settings": backend.settings()}
    meta_path = out / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    if meta is not None and meta.get("identity") != identity:
        raise ResumeMismatch(
            f"{out} holds a run with different settings or data; use another --output "
            "(or delete the folder to start again)"
        )

    done = {row["task_id"] for row in _read_jsonl(out / PREDICTIONS_FILE)}
    todo = [t for t in selected if t.task_id not in done]
    say(f"{len(selected)} clips selected, {len(done)} already done, {len(todo)} to transcribe")

    resolved = resolve_revision(backend.model_id, backend.revision)
    if meta is not None:
        earlier = {s.get("resolved_revision") for s in meta["sessions"]} - {None}
        if resolved is not None and earlier and resolved not in earlier:
            raise ResumeMismatch(
                f"the model's commit changed since this run started ({sorted(earlier)[0][:12]} -> {resolved[:12]}); "
                "pin --revision, or start a new --output"
            )
    started = time.perf_counter()
    if todo:
        backend.load()
    load_seconds = round(time.perf_counter() - started, 3)
    session = {
        "polyflow_eval_version": __version__,
        "resolved_revision": resolved,
        "hardware": hardware_info(backend.device or backend.requested_device, backend.gpu_count),
        "library_versions": backend.library_versions(),
        "load_seconds": load_seconds,
        "clips": len(todo),
    }
    meta = meta or {"identity": identity, "dataset_path": str(dataset_path), "sessions": []}
    meta["sessions"].append(session)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out / PREDICTIONS_FILE).open("a", encoding="utf-8") as preds, (out / TIMING_FILE).open("a", encoding="utf-8") as timing:
        for start in range(0, len(todo), backend.batch_size):
            batch = todo[start:start + backend.batch_size]
            clips = [Clip(t.task_id, resolve_audio_path(t, dataset_path), t.input.duration_seconds or 0.0) for t in batch]
            t0 = time.perf_counter()
            try:
                texts = backend.transcribe(clips)
                if len(texts) != len(clips):
                    raise RuntimeError(f"backend returned {len(texts)} transcripts for {len(clips)} clips")
                rows = [{"task_id": c.task_id, "output": {"transcript": text}} for c, text in zip(clips, texts)]
                status = "ok"
            except Exception as exc:  # one bad clip must not stop the run
                rows = [{"task_id": c.task_id, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"} for c in clips]
                status = "failed"
            elapsed = time.perf_counter() - t0
            for row, clip in zip(rows, clips):
                preds.write(json.dumps(row, ensure_ascii=False) + "\n")
                timing.write(json.dumps({
                    "task_id": clip.task_id, "status": status, "seconds": round(elapsed / len(clips), 6),
                    "batch_size": len(clips), "audio_seconds": clip.duration_seconds,
                }) + "\n")
            preds.flush()
            timing.flush()
            done_now = start + len(batch)
            if done_now % max(1, 50 // backend.batch_size * backend.batch_size) == 0 or done_now == len(todo):
                say(f"  {done_now}/{len(todo)}")

    timing_rows = _read_jsonl(out / TIMING_FILE)
    summary = summarize_timing(timing_rows, backend.settings())
    machines = {json.dumps(s["hardware"], sort_keys=True) for s in meta["sessions"] if s["clips"]}
    summary["machine"] = transcribing_machine(meta["sessions"])
    summary["sessions"] = len(meta["sessions"])
    if len(machines) > 1:
        summary["warning"] = "clips were transcribed on more than one machine; latency mixes them"
    if any(r.get("batch_size", 1) > 1 for r in timing_rows):
        summary["note"] += " With batches, each clip's time is its batch's time divided by the batch size."
    (out / TIMING_SUMMARY_FILE).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    finished = {row["task_id"] for row in _read_jsonl(out / PREDICTIONS_FILE)}
    return {
        "selected": len(selected),
        "transcribed_this_session": len(todo),
        "complete": finished >= {t.task_id for t in selected},
        "failed": sum(1 for r in _read_jsonl(out / PREDICTIONS_FILE) if r.get("status") == "failed"),
    }
