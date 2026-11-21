"""Turn a speech corpus into ``speech_transcription`` tasks with real audio.

Corpus-specific readers (see ``cmu.py``) yield :class:`SourceUtterance`
records. :func:`ingest` does the rest, the same way for every corpus:

1. clean the transcript (Unicode NFC, single spaces); drop empty ones,
2. hash the original audio; drop exact duplicates,
3. convert the audio to canonical WAV (``audio.py``) and run quality checks,
4. assign train/dev/test with no shared speakers or sentences
   (``splitting.py``),
5. write ``tasks.jsonl``, ``tasks.manifest.json``, ``dropped.jsonl`` and the
   corpus license next to them.

Output folder::

    <output>/tasks.jsonl      one task per kept utterance (small; can be committed)
    <output>/tasks.manifest.json  counts, hashes, settings, tool versions
    <output>/dropped.jsonl    every utterance that was left out, and why
    <output>/LICENSE-*.txt    the corpus license, when it requires a copy
    <output>/audio/*.wav      converted audio (large; never committed)

Nothing here is estimated: every count in the manifest is computed from the
files that were written. The same input and settings give the same files.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

from polyflow_eval.asr import audio as audio_mod
from polyflow_eval.asr.splitting import DEFAULT_RATIOS, SplitItem, assign_splits
from polyflow_eval.schema import Speaker, Split, parse_task
from polyflow_eval.version import __version__

PathLike = Union[str, Path]

TASKS_FILE = "tasks.jsonl"
MANIFEST_FILE = "tasks.manifest.json"  # same naming as generated datasets, so `validate` checks it
DROPPED_FILE = "dropped.jsonl"
AUDIO_DIR = "audio"
MANIFEST_KIND = "polyflow-eval asr ingest"

# Difficulty for external utterances is not a judgment of how hard they are,
# only their length in words; tasks record this in metadata.difficulty_basis.
EASY_MAX_WORDS = 8
MEDIUM_MAX_WORDS = 16


@dataclass(frozen=True)
class SourceUtterance:
    item_id: str  # identifier in the corpus
    transcript: str
    audio_path: Optional[Path] = None  # a file on disk, or
    audio_bytes: Optional[bytes] = None  # the file's bytes
    audio_suffix: str = ".wav"  # file type of audio_bytes, for ffmpeg
    speaker: Optional[Speaker] = None
    corpus_split: Optional[str] = None


@dataclass(frozen=True)
class CorpusMeta:
    key: str  # short lowercase name used in task IDs, e.g. "cmuht"
    name: str
    license: str
    revision: Optional[str] = None
    url: Optional[str] = None
    notes: Optional[str] = None  # copied to every task's provenance.notes
    modifications: tuple[str, ...] = ()
    license_file: Optional[str] = None  # written to the output when set
    license_text: Optional[str] = None


@dataclass
class _Kept:
    task_id: str
    source: SourceUtterance
    transcript: str
    source_sha256: str
    audio_sha256: str
    duration: float
    flags: tuple[str, ...]


def clean_transcript(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def word_count(text: str) -> int:
    return len(re.findall(r"[\w']+", text))


def difficulty_for(text: str) -> str:
    words = word_count(text)
    return "easy" if words <= EASY_MAX_WORDS else "medium" if words <= MEDIUM_MAX_WORDS else "hard"


def _prepare_output(out: Path) -> None:
    """Refuse to write into a folder that holds anything but an earlier ingest."""
    if out.exists() and any(out.iterdir()):
        manifest = out / MANIFEST_FILE
        try:
            ours = json.loads(manifest.read_text(encoding="utf-8")).get("kind") == MANIFEST_KIND
        except (OSError, ValueError):
            ours = False
        if not ours:
            raise FileExistsError(f"{out} is not empty and was not written by ingest-asr; choose another --output")
    (out / AUDIO_DIR).mkdir(parents=True, exist_ok=True)


def _task_record(kept: _Kept, split: Split, corpus: CorpusMeta, created_at: date, language: str) -> dict:
    return {
        "task_id": kept.task_id,
        "task_type": "speech_transcription",
        "language": language,
        "input": {
            "audio_uri": f"{AUDIO_DIR}/{kept.task_id}.wav",
            "duration_seconds": round(kept.duration, 3),
            "audio_sha256": kept.audio_sha256,
            **({"speaker": kept.source.speaker.model_dump(mode="json")} if kept.source.speaker else {}),
        },
        "reference": {"transcript": kept.transcript},
        "difficulty": difficulty_for(kept.transcript),
        "metadata": {
            "difficulty_basis": "word_count",
            "quality_flags": list(kept.flags),
            "source_audio_sha256": kept.source_sha256,
        },
        "provenance": {
            "source": "external",
            "authoring": "human",
            "created_by": "polyflow-eval ingest-asr",
            "created_at": created_at.isoformat(),
            "review_status": "unreviewed",
            "corpus": {
                "name": corpus.name,
                "revision": corpus.revision,
                "url": corpus.url,
                "license": corpus.license,
                "item_id": kept.source.item_id,
                "corpus_split": kept.source.corpus_split,
                "modifications": list(corpus.modifications),
            },
            "notes": corpus.notes,
        },
        "split": split.value,
    }


def ingest(
    utterances: Iterable[SourceUtterance],
    corpus: CorpusMeta,
    output_dir: PathLike,
    *,
    created_at: date,
    language: str = "ht",
    ratios: Mapping[Split, float] = DEFAULT_RATIOS,
    salt: str = "0",
    drop_shared_sentences: bool = True,
    drop_unknown_speakers: bool = False,
    held_out_ok: Optional[Callable[[Optional[Speaker]], bool]] = None,
    ffmpeg: Optional[str] = None,
    source_files: Sequence[PathLike] = (),
    settings: Optional[dict] = None,
) -> dict:
    """Convert, check, split and write. Returns the manifest.

    ``drop_unknown_speakers`` leaves out utterances with no speaker ID, so
    every kept utterance can be kept apart by speaker. ``held_out_ok`` says
    which speakers may go to dev or test; the others go to train.
    """
    if not re.fullmatch(r"[a-z0-9]+", corpus.key):
        raise ValueError("corpus key must be lowercase letters and digits")
    out = Path(output_dir)
    _prepare_output(out)
    audio_dir = out / AUDIO_DIR

    kept: list[_Kept] = []
    dropped: list[dict] = []
    seen_sources: dict[str, str] = {}
    normalized_transcripts = 0
    converters: Counter = Counter()
    total = 0

    with tempfile.TemporaryDirectory(prefix="polyflow-ingest-") as tmp:
        for utt in utterances:
            total += 1
            text = clean_transcript(utt.transcript)
            if text != utt.transcript:
                normalized_transcripts += 1
            base = {"item_id": utt.item_id, "corpus_split": utt.corpus_split}
            if not text:
                dropped.append({**base, "reason": "empty transcript"})
                continue
            if drop_unknown_speakers and not (utt.speaker and utt.speaker.speaker_id):
                dropped.append({**base, "reason": "no speaker ID"})
                continue

            if utt.audio_bytes is not None:
                src = Path(tmp) / f"source{utt.audio_suffix}"
                src.write_bytes(utt.audio_bytes)
            elif utt.audio_path is not None:
                src = Path(utt.audio_path)
            else:
                dropped.append({**base, "reason": "no audio"})
                continue
            source_sha = audio_mod.sha256_file(src)
            if source_sha in seen_sources:
                dropped.append({**base, "reason": f"same audio as {seen_sources[source_sha]}"})
                continue
            seen_sources[source_sha] = utt.item_id

            task_id = f"ext-{corpus.key}-{source_sha[:16]}"
            dst = audio_dir / f"{task_id}.wav"
            try:
                converters[audio_mod.to_canonical(src, dst, ffmpeg)] += 1
                quality = audio_mod.check_quality(dst)
            except audio_mod.AudioError as exc:
                dst.unlink(missing_ok=True)
                dropped.append({**base, "reason": f"audio could not be converted: {exc}"})
                continue
            if quality.duration_seconds <= 0:
                dst.unlink(missing_ok=True)
                dropped.append({**base, "reason": "audio has no samples"})
                continue
            kept.append(_Kept(task_id, utt, text, source_sha, audio_mod.sha256_file(dst), quality.duration_seconds, quality.flags))

    split = assign_splits(
        [
            SplitItem(
                k.task_id,
                k.transcript,
                k.source.speaker.speaker_id if k.source.speaker else None,
                held_out_ok(k.source.speaker) if held_out_ok else True,
            )
            for k in kept
        ],
        ratios,
        salt,
        drop_shared_sentences,
    )
    final: list[tuple[_Kept, Split]] = []
    for k in kept:
        if k.task_id in split.assignment:
            final.append((k, split.assignment[k.task_id]))
        else:
            dropped.append({"item_id": k.source.item_id, "corpus_split": k.source.corpus_split, "reason": split.dropped[k.task_id]})
    final.sort(key=lambda pair: pair[0].task_id)

    # Remove audio that is no longer referenced (dropped now, or left by an earlier ingest).
    wanted = {f"{k.task_id}.wav" for k, _ in final}
    for path in audio_dir.glob("*.wav"):
        if path.name not in wanted:
            path.unlink()

    lines = []
    for k, s in final:
        record = _task_record(k, s, corpus, created_at, language)
        parse_task(record)  # never write a task the schema would reject
        lines.append(json.dumps(record, ensure_ascii=False))
    tasks_text = "".join(line + "\n" for line in lines)
    (out / TASKS_FILE).write_text(tasks_text, encoding="utf-8")
    dropped.sort(key=lambda d: (str(d.get("corpus_split")), d["item_id"]))
    (out / DROPPED_FILE).write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dropped), encoding="utf-8"
    )
    if corpus.license_file and corpus.license_text:
        (out / corpus.license_file).write_text(corpus.license_text, encoding="utf-8")

    manifest = _manifest(
        corpus, final, dropped, total, normalized_transcripts, converters, split.report,
        tasks_text, ffmpeg, source_files, settings or {}, created_at, language,
    )
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _reason_kind(reason: str) -> str:
    if reason.startswith("same audio as"):
        return "duplicate audio"
    if reason.startswith("audio could not be converted"):
        return "audio could not be converted"
    if reason.startswith("sentence also in"):
        return "sentence overlap with a more held-out split"
    return reason


def _manifest(corpus, final, dropped, total, normalized, converters, split_report, tasks_text,
              ffmpeg, source_files, settings, created_at, language) -> dict:
    per_split: dict[str, dict] = {}
    for s in (Split.TRAIN, Split.DEV, Split.TEST):
        rows = [k for k, assigned in final if assigned is s]
        flags = Counter(f for k in rows for f in k.flags)
        per_split[s.value] = {
            "utterances": len(rows),
            "hours": round(sum(k.duration for k in rows) / 3600, 3),
            "speakers_with_id": len({k.source.speaker.speaker_id for k in rows if k.source.speaker and k.source.speaker.speaker_id}),
            "by_speaker_group": dict(sorted(Counter((k.source.speaker.group if k.source.speaker else None) or "unknown" for k in rows).items())),
            "quality_flags": {f: flags.get(f, 0) for f in audio_mod.QUALITY_FLAGS},
            "transcripts_with_digits": sum(1 for k in rows if re.search(r"\d", k.transcript)),
        }
    return {
        "kind": MANIFEST_KIND,
        "polyflow_eval_version": __version__,
        "created_at": created_at.isoformat(),
        "language": language,
        "corpus": {
            "name": corpus.name, "revision": corpus.revision, "url": corpus.url,
            "license": corpus.license, "license_file": corpus.license_file,
            "modifications": list(corpus.modifications),
        },
        "source_files": [
            {"name": Path(p).name, "bytes": Path(p).stat().st_size, "sha256": audio_mod.sha256_file(p)}
            for p in source_files
        ],
        "settings": settings,
        "audio": {
            "format": audio_mod.CANONICAL_FORMAT,
            "ffmpeg": audio_mod.ffmpeg_version(ffmpeg),
            "converted_with": dict(sorted(converters.items())),
            "quality_thresholds": {
                "min_seconds": audio_mod.MIN_SECONDS, "max_seconds": audio_mod.MAX_SECONDS,
                "silent_below_dbfs": audio_mod.SILENT_DBFS, "clipped_fraction_above": audio_mod.CLIPPED_FRACTION,
            },
        },
        "counts": {
            "utterances_read": total,
            "kept": len(final),
            "dropped": len(dropped),
            "dropped_by_reason": dict(sorted(Counter(_reason_kind(d["reason"]) for d in dropped).items())),
            "transcripts_whitespace_or_unicode_normalized": normalized,
        },
        "splits": per_split,
        "split_method": split_report,
        "output": TASKS_FILE,
        "output_sha256": hashlib.sha256(tasks_text.encode("utf-8")).hexdigest(),
    }
