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

    transcribe = sub.add_parser(
        "transcribe",
        help="Run a speech recognition model over a dataset and save its transcripts (resumable).",
        description=(
            "Run one ASR model over the transcription tasks of a dataset and save the transcripts, "
            "timing and the exact model revision to --output. Re-running with the same settings "
            "resumes where it stopped. Score the result with: polyflow-eval evaluate --model "
            "precomputed --predictions <output>/predictions.jsonl. Needs: pip install -e \".[asr-models]\"."
        ),
    )
    transcribe.add_argument("dataset", help="Dataset JSONL (audio paths are relative to it).")
    from polyflow_eval.asr.models import BACKENDS

    transcribe.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    transcribe.add_argument("--model-id", required=True, help="Hugging Face model ID, e.g. openai/whisper-small.")
    transcribe.add_argument("--revision", help="Model commit or tag to pin (recommended).")
    transcribe.add_argument("--split", choices=["train", "dev", "test"], help="Only tasks in this split.")
    transcribe.add_argument("--output", required=True, help="Output folder.")
    transcribe.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cuda, mps or cpu.")
    transcribe.add_argument("--batch-size", type=int, default=1, help="Clips per batch (default 1: cleanest latency).")
    transcribe.add_argument("--num-beams", type=int, default=1, help="Beam size (default 1: greedy).")
    transcribe.add_argument("--limit", type=int, help="Only the first N selected clips (smoke test).")
    transcribe.set_defaults(func=_cmd_transcribe)

    report = sub.add_parser(
        "asr-report",
        help="Compare ASR runs: WER/CER with speaker-bootstrap intervals, breakdowns, latency.",
        description=(
            "Build a Markdown and JSON comparison of evaluation runs made on the same dataset and tasks "
            "(one per model). Every number is recomputed from the saved predictions and the dataset."
        ),
    )
    report.add_argument("runs", nargs="+", help="Evaluation run folders.")
    report.add_argument("--output", required=True, help="Folder for asr_report.md and asr_report.json.")
    report.add_argument("--dataset", help="Dataset file, if it moved since the runs were made.")
    report.add_argument("--baseline", metavar="MODEL", help="Also compare every model with this one, clip by clip "
                        "(paired WER difference), e.g. facebook/mms-1b-all.")
    report.add_argument("--spot-check", help="Sample file from 'review listen' (needs --decisions).")
    report.add_argument("--decisions", help="Review decisions file with the spot-check answers.")
    report.add_argument(
        "--spot-check-dataset",
        help="The dataset the spot check was done on (the ingested tasks.jsonl, not an export: "
        "decisions are tied to the exact task content, including its audio path).",
    )
    report.set_defaults(func=_cmd_asr_report)


def _cmd_asr_report(args) -> int:
    from polyflow_eval.asr.benchmark import build_report, spot_check, write_report

    if len({bool(args.spot_check), bool(args.decisions), bool(args.spot_check_dataset)}) > 1:
        print("error: --spot-check, --decisions and --spot-check-dataset go together", file=sys.stderr)
        return 2
    try:
        spot = spot_check(args.spot_check, args.decisions, args.spot_check_dataset) if args.spot_check else None
        report = build_report(args.runs, args.dataset, spot, args.baseline)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    md, js = write_report(report, args.output)
    for s in report["models"]:
        ci = s["wer_ci95"]
        ci_text = f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else ""
        flag = "  (trained on CMU)" if s["model"]["trained_on_cmu"] == "yes" else ""
        wer = "n/a" if s["wer"] is None else f"{100 * s['wer']:.1f}%"
        print(f"  {s['model']['name']}: WER {wer}{ci_text}{flag}")
    print(f"Wrote {md} and {js}")
    return 0


def _cmd_transcribe(args) -> int:
    from polyflow_eval.asr.models import BACKENDS
    from polyflow_eval.asr.transcribe import ResumeMismatch, run_transcription
    from polyflow_eval.dataset import DatasetValidationError, load_dataset
    from polyflow_eval.generation.pipeline import file_sha256

    try:
        tasks = load_dataset(args.dataset)
        backend = BACKENDS[args.backend](
            args.model_id, revision=args.revision, device=args.device,
            batch_size=args.batch_size, num_beams=args.num_beams,
        )
        result = run_transcription(
            tasks, args.dataset, file_sha256(args.dataset), backend, args.output,
            split=args.split, limit=args.limit, progress=print,
        )
    except (DatasetValidationError, ResumeMismatch, FileNotFoundError, ImportError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    state = "complete" if result["complete"] else "incomplete (run the same command again to resume)"
    print(f"Done: {result['selected']} clips, {result['failed']} failed; {state}.")
    print(f"Next: polyflow-eval evaluate --model precomputed --predictions {Path(args.output) / 'predictions.jsonl'} "
          f"--dataset {args.dataset}" + (f" --split {args.split}" if args.split else "") + " --allow-unreviewed")
    return 0 if result["failed"] == 0 else 1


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
