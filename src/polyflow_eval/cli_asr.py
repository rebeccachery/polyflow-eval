"""``polyflow-eval ingest-asr``: turn a speech corpus into tasks with real audio."""

from __future__ import annotations

import json
import re
import shlex
import sys
from datetime import date
from pathlib import Path

from polyflow_eval.asr.splitting import parse_ratios

DEFAULT_CMU_SOURCE = "data/cache/cmu_haitian"
DEFAULT_CMU_OUTPUT = "data/external/cmu_ht_v0"


def add_parsers(sub) -> None:
    ingest = sub.add_parser(
        "ingest-asr",
        help="Turn a speech corpus into speech_transcription tasks with converted audio.",
        description=(
            "Convert a corpus's audio to 16 kHz mono WAV, check its quality, assign "
            "train/dev/test so that no speaker or sentence is shared between splits, "
            "and write tasks.jsonl, tasks.manifest.json and dropped.jsonl. Run with --inspect "
            "first to see what the corpus contains without writing anything."
        ),
    )
    ingest.add_argument("corpus", choices=["cmu"], help="Which corpus reader to use.")
    ingest.add_argument("--source", default=DEFAULT_CMU_SOURCE, help=f"Downloaded corpus folder (default: {DEFAULT_CMU_SOURCE}).")
    ingest.add_argument("--output", default=DEFAULT_CMU_OUTPUT, help=f"Output folder (default: {DEFAULT_CMU_OUTPUT}).")
    ingest.add_argument("--inspect", action="store_true", help="Only report what the corpus contains; write nothing.")
    ingest.add_argument("--created-at", type=date.fromisoformat, help="Date stored in every task (YYYY-MM-DD). Required unless --inspect.")
    ingest.add_argument("--limit", type=int, help="Use only the first N rows of each corpus split (for a quick trial).")
    ingest.add_argument(
        "--speaker-pattern",
        help="How to read speakers from file names: 'group' (default: only the gender/region code, "
        "no speaker IDs), 'initials' (two-letter initials are the speaker ID; recommended for CMU), "
        "'prefix' (the part before the first '_' is one speaker; splits people, not safe for CMU), "
        "or a regular expression with (?P<group>..) and/or (?P<speaker>..) groups.",
    )
    ingest.add_argument(
        "--unknown-speakers", choices=["keep", "drop"], default="keep",
        help="Utterances whose speaker cannot be read: 'keep' (default; grouped by sentence, so their "
        "speakers are not guaranteed separate) or 'drop' (every kept utterance is kept apart by speaker).",
    )
    ingest.add_argument(
        "--held-out-speakers", choices=["any", "haitian"], default="any",
        help="Who may go to dev/test: 'any' (default) or 'haitian' (only speakers with a Haitian region "
        "code; everyone else goes to train).",
    )
    ingest.add_argument("--ratios", default="0.8,0.1,0.1", help="train,dev,test shares (default: 0.8,0.1,0.1).")
    ingest.add_argument(
        "--allow-shared-sentences", action="store_true",
        help="Keep speakers apart but let the same sentence appear in more than one split. "
        "Use only if --inspect shows most sentences are read by many speakers; the manifest records it.",
    )
    ingest.add_argument("--salt", default="0", help="Changes which speakers land in which split (default: 0).")
    ingest.add_argument("--revision", help="Corpus revision recorded in the tasks (default: the pinned one).")
    ingest.add_argument("--ffmpeg", help="Path to ffmpeg, if it is not on PATH.")
    ingest.set_defaults(func=_cmd_ingest)


def _cmd_ingest(args) -> int:
    from polyflow_eval.asr import cmu
    from polyflow_eval.asr.ingest import ingest

    pattern = cmu.resolve_pattern(args.speaker_pattern)
    try:
        if pattern != cmu.INITIALS:
            re.compile(pattern)
    except re.error as exc:
        print(f"error: invalid --speaker-pattern: {exc}", file=sys.stderr)
        return 2
    try:
        ratios = parse_ratios(args.ratios)
        files = cmu.parquet_files(args.source)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        rows = cmu.iter_rows(args.source, limit=args.limit)
        if args.inspect:
            facts = cmu.inspect(rows, pattern, unknown_speakers=args.unknown_speakers,
                                held_out_speakers=args.held_out_speakers)
            print(json.dumps(facts, indent=2, ensure_ascii=False))
            return 0
        if args.created_at is None:
            print("error: --created-at is required (it is stored in every task, so the output is reproducible)",
                  file=sys.stderr)
            return 2
        command = ["polyflow-eval", "ingest-asr", "cmu", "--source", args.source, "--output", args.output,
                   "--created-at", args.created_at.isoformat(), "--ratios", args.ratios, "--salt", args.salt]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        if args.speaker_pattern:
            command += ["--speaker-pattern", args.speaker_pattern]
        if args.revision:
            command += ["--revision", args.revision]
        if args.allow_shared_sentences:
            command += ["--allow-shared-sentences"]
        if args.unknown_speakers != "keep":
            command += ["--unknown-speakers", args.unknown_speakers]
        if args.held_out_speakers != "any":
            command += ["--held-out-speakers", args.held_out_speakers]
        settings = {"limit_per_corpus_split": args.limit, "speaker_pattern": pattern,
                    "unknown_speakers": args.unknown_speakers, "held_out_speakers": args.held_out_speakers,
                    "command": shlex.join(command)}
        manifest = ingest(
            cmu.utterances(rows, pattern),
            cmu.corpus_meta(args.revision or cmu.DEFAULT_REVISION),
            args.output,
            created_at=args.created_at,
            ratios=ratios,
            salt=args.salt,
            drop_shared_sentences=not args.allow_shared_sentences,
            drop_unknown_speakers=args.unknown_speakers == "drop",
            held_out_ok=cmu.is_haitian if args.held_out_speakers == "haitian" else None,
            ffmpeg=args.ffmpeg,
            source_files=[f for split_files in files.values() for f in split_files],
            settings=settings,
        )
    except (ImportError, FileExistsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    counts, splits = manifest["counts"], manifest["splits"]
    print(f"Read {counts['utterances_read']} utterances; kept {counts['kept']}, dropped {counts['dropped']}.")
    for reason, n in manifest["counts"]["dropped_by_reason"].items():
        print(f"  dropped: {n} x {reason}")
    for name in ("train", "dev", "test"):
        s = splits[name]
        print(f"  {name:5}: {s['utterances']} utterances, {s['hours']} h, flags {s['quality_flags']}")
    print(f"Speakers kept apart: {manifest['split_method']['speaker_disjoint']}")
    print(f"Sentences in more than one split: {manifest['split_method']['sentences_in_several_splits']}")
    print(f"Wrote {Path(args.output) / 'tasks.jsonl'} and tasks.manifest.json; audio in {Path(args.output) / 'audio'}/")
    print(f"Next: polyflow-eval validate {Path(args.output) / 'tasks.jsonl'} --no-seed-data")
    return 0
