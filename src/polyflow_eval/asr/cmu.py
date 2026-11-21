"""Reader for the CMU Haitian Creole speech corpus (Hugging Face mirror).

Source: https://huggingface.co/datasets/phatjmo/cmu_haitian, a Parquet
conversion of "CMU Haitian Creole Speech Recognition and Synthesis Databases
V0.1" (Carnegie Mellon University, 2010). Columns: ``audio`` (a struct with
the file's ``bytes`` and original ``path``) and ``transcription``.

Download it first (needs ``pip install huggingface_hub``)::

    hf download phatjmo/cmu_haitian --repo-type dataset \\
        --revision <REVISION> --local-dir data/cache/cmu_haitian

**Speakers.** File names look like ``BEMW_HH01.wav``: a prefix (``BE``),
then the corpus's two-letter gender/region code (``MW`` = male, West of
Haiti; the README writes the pattern as ``*XX_***``), then what looks like a
prompt ID (``HH01``). The gender/region code is shared by many people, so it
is recorded as ``speaker.group``, never as a speaker ID.

``--inspect`` on the real corpus (2026-11-21) showed four naming styles:

- initials + code: ``BEMW``, ``bemw`` (one speaker, 15-125 files each);
- initials + code + prompt number: ``AAFM1165``, ``BCMN0000`` (one file each);
- code first, then initials: ``FMAA000101``, ``MRAB0002`` (the same people
  as ``AAFM...`` and ``ABMR...``);
- no speaker: ``new-AA01`` (about 260 files); initials only: ``be``, ``ad0004``.

Speaker patterns:

- ``group`` (default): only the gender/region code; no speaker IDs.
- ``prefix``: the whole part before ``_`` is one speaker. Splits one person
  into several IDs (``BEMW`` / ``bemw`` / ``AAFM1165`` / ``AAFM1167``), so it
  is **not** safe for this corpus.
- ``initials``: the two-letter initials, read from any of the styles above,
  are the speaker ID (``cmu-be`` for ``BEMW``, ``bemw`` and ``be``). Two
  people with the same initials are merged. That is the safe direction:
  merging only limits how the split can be drawn; it never puts one person
  in two splits.

The corpus also has speakers from Martinique, Guadeloupe, Reunion and France
(codes ``*M``, ``*G``, ``*R``, ``*F``) and an undocumented region ``X``.
``--held-out-speakers haitian`` keeps everyone but those with a Haitian
region code out of dev and test.

**License.** The mirror is tagged MIT, but the license that comes with the
data is CMU's own (below): use and redistribution are allowed, but the
copyright notice must be kept, changes must be marked, and published work
must acknowledge where the data came from. Every task records the changes
this pipeline makes in ``provenance.corpus.modifications``.

Reading Parquet needs ``pyarrow`` (``pip install -e ".[asr]"``).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

from polyflow_eval.asr import audio as audio_mod
from polyflow_eval.asr.ingest import CorpusMeta, SourceUtterance, clean_transcript
from polyflow_eval.asr.splitting import SplitItem, assign_splits, sentence_key
from polyflow_eval.schema import Speaker

PathLike = Union[str, Path]

REPO_ID = "phatjmo/cmu_haitian"
# Commit of the dataset that the Hugging Face Dataset Viewer showed on
# 2026-11-18. Pinning it means everyone ingests the same files.
DEFAULT_REVISION = "da8aec66f8ecb3dc78944503a1e57b8b4d87e6f5"
CORPUS_SPLITS = ("train", "test")

SPEAKER_GROUPS = {
    "MN": ("male", "North of Haiti"), "MW": ("male", "West of Haiti"),
    "ME": ("male", "East of Haiti"), "MS": ("male", "South of Haiti"),
    "MM": ("male", "Martinique"), "MG": ("male", "Guadeloupe"),
    "MR": ("male", "Reunion"), "MF": ("male", "brought up in France"),
    "FN": ("female", "North of Haiti"), "FW": ("female", "West of Haiti"),
    "FE": ("female", "East of Haiti"), "FS": ("female", "South of Haiti"),
    "FM": ("female", "Martinique"), "FG": ("female", "Guadeloupe"),
    "FR": ("female", "Reunion"), "FF": ("female", "brought up in France"),
    # Not in the corpus README, but used in file names (BBMX, EPMX, eqmx, fcmx).
    "MX": ("male", None), "FX": ("female", None),
}
HAITIAN_REGIONS = frozenset({"North of Haiti", "West of Haiti", "East of Haiti", "South of Haiti"})
# Group code just before the first "_", e.g. "MW" in "BEMW_HH01.wav".
DEFAULT_SPEAKER_PATTERN = r"^[A-Z]*(?P<group>[MF][NWESMGRF])_"
# Whole prefix before the first "_" as the speaker ("BEMW"), plus its group.
PREFIX_SPEAKER_PATTERN = r"^(?P<speaker>[A-Z]*(?P<group>[MF][NWESMGRF]))_"
# Not a regular expression: selects parse_speaker_initials below.
INITIALS = "initials"
SPEAKER_PATTERNS = {"group": DEFAULT_SPEAKER_PATTERN, "prefix": PREFIX_SPEAKER_PATTERN, "initials": INITIALS}

_INITIALS_FIRST = re.compile(r"^(?P<initials>[A-Za-z]{2})(?P<group>[MFmf][A-Za-z])\d*$")
_GROUP_FIRST = re.compile(r"^(?P<group>[MFmf][A-Za-z])(?P<initials>[A-Za-z]{2})\d+$")
_INITIALS_ONLY = re.compile(r"^(?P<initials>[A-Za-z]{2})\d*$")
NAMING_STYLES = (("initials+code", _INITIALS_FIRST), ("code+initials", _GROUP_FIRST), ("initials only", _INITIALS_ONLY))


def naming_style(path: Optional[str]) -> Optional[str]:
    """Which CMU naming style a file name follows, or None."""
    if not path:
        return None
    prefix = Path(path).stem.partition("_")[0]
    return next((name for name, rx in NAMING_STYLES if rx.match(prefix)), None)


def is_ambiguous(path: Optional[str]) -> bool:
    """True if the prefix could be read both as initials+code and as code+initials."""
    if not path:
        return False
    prefix = Path(path).stem.partition("_")[0]
    return bool(_INITIALS_FIRST.match(prefix) and _GROUP_FIRST.match(prefix))


def parse_speaker_initials(path: Optional[str]) -> Optional[Speaker]:
    """Speaker from a CMU file name, keyed by the speaker's two-letter initials."""
    if not path:
        return None
    prefix = Path(path).stem.partition("_")[0]
    match = next((m for _, rx in NAMING_STYLES if (m := rx.match(prefix))), None)
    if match is None:
        return None
    found = match.groupdict()
    group = found.get("group").upper() if found.get("group") else None
    gender = {"M": "male", "F": "female"}[group[0]] if group else None
    region = SPEAKER_GROUPS.get(group, (None, None))[1] if group else None
    return Speaker(speaker_id=f"cmu-{found['initials'].lower()}", group=group, region=region, gender=gender)


def is_haitian(speaker: Optional[Speaker]) -> bool:
    """True only for a speaker whose code names a region of Haiti."""
    return bool(speaker and speaker.region in HAITIAN_REGIONS)


def resolve_pattern(value: Optional[str]) -> str:
    """A preset name ("group", "prefix") or a regular expression."""
    if value is None:
        return DEFAULT_SPEAKER_PATTERN
    return SPEAKER_PATTERNS.get(value, value)

LICENSE_TEXT = """\
CMU Haitian Creole Speech Recognition and Synthesis Databases V0.1

Language Technologies Institute
Carnegie Mellon University
Copyright (c) 2010
All Rights Reserved.

Permission is hereby granted, free of charge, to use and distribute this data and its documentation without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of this work, and to permit persons to whom this work is furnished to do so, subject to the following conditions:

1. The data must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Any modifications must be clearly marked as such.
3. The author names and institution are retained.
4. Neither the authors nor the institution are used to endorse or promote products derived from this data without specific prior written permission.
5. Any commercial, public or published work that uses this data must contain a clearly visible acknowledgment as to the provenance of the data.

CARNEGIE MELLON UNIVERSITY AND THE CONTRIBUTORS TO THIS WORK DISCLAIM ALL WARRANTIES WITH REGARD TO THIS SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS, IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY NOR THE CONTRIBUTORS BE LIABLE FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---
Modified by polyflow-eval: audio converted to 16 kHz mono 16-bit PCM WAV;
transcripts Unicode-NFC-normalized with whitespace collapsed; train/dev/test
reassigned; duplicate and overlapping utterances removed (see dropped.jsonl).
Source: https://huggingface.co/datasets/phatjmo/cmu_haitian
"""


def corpus_meta(revision: Optional[str] = DEFAULT_REVISION) -> CorpusMeta:
    return CorpusMeta(
        key="cmuht",
        name="CMU Haitian Creole Speech Recognition and Synthesis Databases V0.1",
        revision=f"{REPO_ID}@{revision}" if revision else REPO_ID,
        url=f"https://huggingface.co/datasets/{REPO_ID}",
        license="CMU LTI 2010 data license (permissive; keep notice, mark changes, acknowledge source)",
        notes=(
            "Reference transcript comes from the corpus; it has not been checked against "
            "the audio by Polyflow. Speech is read, not spontaneous."
        ),
        modifications=(
            "audio converted to 16 kHz mono 16-bit PCM WAV",
            "transcript Unicode-NFC-normalized, whitespace collapsed",
            "split reassigned by polyflow-eval (speaker- and sentence-disjoint)",
        ),
        license_file="LICENSE-CMU.txt",
        license_text=LICENSE_TEXT,
    )


@dataclass(frozen=True)
class CmuRow:
    corpus_split: str
    index: int  # row number within the corpus split
    path: Optional[str]  # original file name, if the Parquet kept it
    audio: Optional[bytes]
    transcription: str


def parquet_files(source_dir: PathLike) -> dict[str, list[Path]]:
    """Parquet files per corpus split, in a fixed order."""
    root = Path(source_dir)
    files = {s: sorted(root.rglob(f"{s}-*.parquet")) for s in CORPUS_SPLITS}
    if not any(files.values()):
        raise FileNotFoundError(
            f"no train-*.parquet or test-*.parquet files under {root}; download the corpus first "
            f"(hf download {REPO_ID} --repo-type dataset --revision {DEFAULT_REVISION} --local-dir {root})"
        )
    return files


def iter_rows(source_dir: PathLike, limit: Optional[int] = None) -> Iterator[CmuRow]:
    """Rows of every split; ``limit`` keeps only the first N rows of each split."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('reading the CMU corpus needs pyarrow: pip install -e ".[asr]"') from exc
    for split, files in parquet_files(source_dir).items():
        index = 0
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=["audio", "transcription"]):
                for row in batch.to_pylist():
                    if limit is not None and index >= limit:
                        break
                    audio = row.get("audio") or {}
                    yield CmuRow(split, index, audio.get("path"), audio.get("bytes"), row.get("transcription") or "")
                    index += 1
                if limit is not None and index >= limit:
                    break
            if limit is not None and index >= limit:
                break


def parse_speaker(path: Optional[str], pattern: str = DEFAULT_SPEAKER_PATTERN) -> Optional[Speaker]:
    """Speaker group (and, if ``pattern`` captures it, ID) from a file name."""
    if pattern == INITIALS:
        return parse_speaker_initials(path)
    if not path:
        return None
    match = re.search(pattern, Path(path).name, re.IGNORECASE)
    if not match:
        return None
    found = match.groupdict()
    group = (found.get("group") or "").upper() or None
    gender, region = SPEAKER_GROUPS.get(group, (None, None)) if group else (None, None)
    speaker_id = None
    if found.get("speaker"):
        raw = re.sub(r"[^a-z0-9]+", "-", f"cmu-{found['speaker'].lower()}").strip("-")
        speaker_id = raw[:64]
    if not (group or speaker_id):
        return None
    return Speaker(speaker_id=speaker_id, group=group, region=region, gender=gender)


def _suffix(path: Optional[str]) -> str:
    suffix = Path(path).suffix.lower() if path else ""
    return suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ".wav"


def utterances(rows: Iterator[CmuRow], speaker_pattern: str = DEFAULT_SPEAKER_PATTERN) -> Iterator[SourceUtterance]:
    for row in rows:
        yield SourceUtterance(
            item_id=f"{row.corpus_split}/{row.index}" + (f" ({Path(row.path).name})" if row.path else ""),
            transcript=row.transcription,
            audio_bytes=row.audio,
            audio_suffix=_suffix(row.path),
            speaker=parse_speaker(row.path, speaker_pattern),
            corpus_split=row.corpus_split,
        )


def _name_parts(path: str) -> tuple[str, str]:
    """("BEMW", "HH01") for "BEMW_HH01.wav"."""
    first, _, rest = Path(path).stem.partition("_")
    return first, rest


def _split_preview(items: list, hours: dict, drop: bool) -> dict:
    result = assign_splits(items, drop_shared_sentences=drop)
    report = result.report
    return {
        "train_only_items": report["train_only_items"],
        "utterances": report["by_split"],
        "hours": {s: round(sum(hours[i] for i, v in result.assignment.items() if v.value == s) / 3600, 3)
                  for s in ("train", "dev", "test")},
        "speakers": report["speakers"],
        "dropped_for_sentence_overlap": sum(report["dropped_for_sentence_overlap"].values()),
        "speaker_disjoint": report["speaker_disjoint"],
        "sentences_in_several_splits": report["sentences_in_several_splits"],
    }


def inspect(
    rows: Iterator[CmuRow],
    speaker_pattern: str = DEFAULT_SPEAKER_PATTERN,
    samples: int = 15,
    unknown_speakers: str = "keep",
    held_out_speakers: str = "any",
) -> dict:
    """Facts about the corpus that decide how to split it. Writes nothing.

    ``split_preview`` runs the real split on transcripts and speaker IDs
    only, so it does not account for utterances the ingest would drop for
    other reasons (duplicate or broken audio).
    """
    by_split: Counter = Counter()
    example_paths: list[str] = []
    no_path = parsed_group = parsed_id = empty = with_digits = 0
    formats: Counter = Counter()
    groups: Counter = Counter()
    sentences: dict[str, Counter] = {s: Counter() for s in CORPUS_SPLITS}
    speaker_ids: set = set()
    prefixes: Counter = Counter()
    prefix_splits: dict[str, set] = {}
    prompt_sentences: dict[str, set] = {}
    prompt_prefixes: dict[str, set] = {}
    items: list[SplitItem] = []
    hours: dict[str, float] = {}
    styles: Counter = Counter()
    ambiguous = 0
    for row in rows:
        styles[naming_style(row.path) or "none"] += 1
        ambiguous += is_ambiguous(row.path)
        by_split[row.corpus_split] += 1
        if row.path is None:
            no_path += 1
        else:
            if len(example_paths) < samples:
                example_paths.append(row.path)
            prefix, prompt = _name_parts(row.path)
            prefixes[prefix] += 1
            prefix_splits.setdefault(prefix, set()).add(row.corpus_split)
        speaker = parse_speaker(row.path, speaker_pattern)
        if speaker and speaker.group:
            parsed_group += 1
            groups[speaker.group] += 1
        if speaker and speaker.speaker_id:
            parsed_id += 1
            speaker_ids.add(speaker.speaker_id)
        text = clean_transcript(row.transcription)
        if not text:
            empty += 1
            continue
        if re.search(r"\d", text):
            with_digits += 1
        key = sentence_key(text)
        sentences[row.corpus_split][key] += 1
        if row.path is not None and prompt:
            prompt_sentences.setdefault(prompt, set()).add(key)
            prompt_prefixes.setdefault(prompt, set()).add(prefix)
        item_id = f"{row.corpus_split}/{row.index}"
        hours[item_id] = 0.0
        speaker_id = speaker.speaker_id if speaker else None
        if speaker_id or unknown_speakers == "keep":
            held_out_ok = held_out_speakers == "any" or is_haitian(speaker)
            items.append(SplitItem(item_id, text, speaker_id, held_out_ok))
        if row.audio:
            try:
                info = audio_mod.wav_info(row.audio)
                hours[item_id] = info.duration_seconds
                if sum(formats.values()) < 200:
                    formats[f"wav {info.sample_rate} Hz, {info.channels} ch, {8 * info.sample_width}-bit"] += 1
            except audio_mod.AudioError:
                if sum(formats.values()) < 200:
                    formats[f"not PCM WAV ({_suffix(row.path)})"] += 1

    all_sentences = sentences["train"] + sentences["test"]
    repeated = {k: n for k, n in all_sentences.items() if n > 1}
    test_in_train = sum(n for k, n in sentences["test"].items() if k in sentences["train"])
    prompt_counts = Counter(len(v) for v in prompt_prefixes.values())
    return {
        "rows_by_corpus_split": dict(by_split),
        "audio_hours_by_corpus_split": {
            s: round(sum(h for i, h in hours.items() if i.startswith(f"{s}/")) / 3600, 3) for s in CORPUS_SPLITS
        },
        "example_file_names": example_paths,
        "rows_without_file_name": no_path,
        "file_name_prefixes": {
            "note": "part of the file name before the first '_'; if each is one person, use --speaker-pattern prefix",
            "distinct": len(prefixes),
            "rows_per_prefix": {"min": min(prefixes.values(), default=0), "max": max(prefixes.values(), default=0)},
            "in_both_corpus_splits": sum(1 for v in prefix_splits.values() if len(v) > 1),
            "counts": dict(sorted(prefixes.items())),
        },
        "prompt_ids": {
            "note": "part after the first '_' (e.g. HH01); a real prompt ID maps to one sentence",
            "distinct": len(prompt_sentences),
            "with_exactly_one_sentence": sum(1 for v in prompt_sentences.values() if len(v) == 1),
            "read_by_n_prefixes": {str(n): c for n, c in sorted(prompt_counts.items())},
        },
        "naming_styles": dict(sorted(styles.items())),
        "ambiguous_prefixes": ambiguous,
        "speaker_pattern": speaker_pattern,
        "rows_with_speaker_group": parsed_group,
        "rows_with_speaker_id": parsed_id,
        "speaker_ids_found": len(speaker_ids),
        "speaker_groups": dict(sorted(groups.items())),
        "audio_formats_first_200": dict(formats),
        "empty_transcripts": empty,
        "transcripts_with_digits": with_digits,
        "distinct_sentences": len(all_sentences),
        "sentences_read_more_than_once": len(repeated),
        "most_readings_of_one_sentence": max(repeated.values(), default=1),
        "corpus_test_rows_whose_sentence_is_in_corpus_train": test_in_train,
        "split_preview": {
            "note": "the 0.8/0.1/0.1 split these settings would give, before other drops",
            "unknown_speakers": unknown_speakers,
            "held_out_speakers": held_out_speakers,
            "utterances_without_speaker_dropped": len(hours) - len(items),
            "strict": _split_preview(items, hours, drop=True),
            "allow_shared_sentences": _split_preview(items, hours, drop=False),
        },
        "ffmpeg": audio_mod.ffmpeg_version(),
    }
