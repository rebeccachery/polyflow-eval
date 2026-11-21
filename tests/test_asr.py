"""Real-audio ASR data: schema fields, audio conversion, splits, ingest, CMU reader."""

import io
import json
import math
import struct
import wave
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from polyflow_eval.asr import audio
from polyflow_eval.asr.cmu import (
    INITIALS, PREFIX_SPEAKER_PATTERN, CmuRow, inspect as inspect_cmu, is_ambiguous, is_haitian, naming_style,
    parse_speaker, parse_speaker_initials, resolve_pattern, utterances,
)
from polyflow_eval.asr.ingest import MANIFEST_FILE, CorpusMeta, SourceUtterance, difficulty_for, ingest
from polyflow_eval.asr.splitting import SplitItem, assign_splits, check_disjoint, parse_ratios
from polyflow_eval.cli import main
from polyflow_eval.dataset import load_dataset
from polyflow_eval.evaluation import BaselineAdapter, load_run, run_evaluation, write_run
from polyflow_eval.evaluation.runner import EvalConfig
from polyflow_eval.schema import Speaker, Split, parse_task
from polyflow_eval.validation import run_validation, validate_tasks

HAS_FFMPEG = audio.find_ffmpeg() is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg is not installed")
CREATED = date(2026, 11, 18)


def wav_bytes(rate=16000, channels=1, seconds=1.0, amplitude=0.3, freq=220.0) -> bytes:
    frames = bytearray()
    for i in range(int(rate * seconds)):
        value = int(max(-1.0, min(1.0, amplitude * math.sin(2 * math.pi * freq * i / rate))) * 32767)
        frames += struct.pack("<h", value) * channels
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(bytes(frames))
    return buffer.getvalue()


def write_wav(path: Path, **kwargs) -> Path:
    path.write_bytes(wav_bytes(**kwargs))
    return path


CORPUS = CorpusMeta(
    key="testcorp", name="Test corpus", license="test license", revision="r1",
    notes="test notes", modifications=("converted",), license_file="LICENSE-TEST.txt", license_text="keep me\n",
)


def utt(i, text, speaker=None, **audio_kwargs):
    audio_kwargs.setdefault("freq", 200.0 + 7 * i)  # distinct audio per utterance
    return SourceUtterance(
        item_id=f"item-{i}", transcript=text, audio_bytes=wav_bytes(**audio_kwargs),
        speaker=Speaker(speaker_id=speaker) if speaker else None, corpus_split="train",
    )


# ---- schema -----------------------------------------------------------------


def external_record(**input_extra):
    return {
        "task_id": "ext-test-0001",
        "task_type": "speech_transcription",
        "language": "ht",
        "input": {"audio_uri": "audio/x.wav", "duration_seconds": 1.0, **input_extra},
        "reference": {"transcript": "Bonjou"},
        "difficulty": "easy",
        "provenance": {
            "source": "external", "authoring": "human", "created_by": "t", "created_at": "2026-11-18",
            "review_status": "unreviewed",
            "corpus": {"name": "C", "license": "L", "item_id": "1"},
        },
    }


def test_external_tasks_need_a_corpus_and_the_ext_prefix():
    parse_task(external_record())
    record = external_record()
    del record["provenance"]["corpus"]
    with pytest.raises(ValidationError, match="must record a 'corpus'"):
        parse_task(record)
    record = external_record()
    record["task_id"] = "seed-test-0001"
    with pytest.raises(ValidationError, match="must start with 'ext-'"):
        parse_task(record)


def test_corpus_is_only_allowed_on_external_tasks(record):
    seed = record("asr")
    seed["provenance"]["corpus"] = {"name": "C", "license": "L", "item_id": "1"}
    with pytest.raises(ValidationError, match="only for external tasks"):
        parse_task(seed)


def test_speaker_and_audio_hash_fields():
    task = parse_task(external_record(audio_sha256="a" * 64, speaker={"speaker_id": "spk01", "gender": "female"}))
    assert task.input.speaker.speaker_id == "spk01"
    with pytest.raises(ValidationError):
        parse_task(external_record(audio_sha256="not-a-hash"))
    with pytest.raises(ValidationError):
        parse_task(external_record(speaker={"speaker_id": "Jean Pierre"}))  # names are not IDs
    record = external_record(audio_sha256="a" * 64)
    record["input"]["audio_uri"] = None
    record["input"].pop("duration_seconds")
    with pytest.raises(ValidationError, match="'audio_sha256' is set but 'audio_uri' is null"):
        parse_task(record)


def test_new_optional_fields_are_not_written_when_empty(record):
    """Old records must serialize exactly as before, or task IDs and hashes would change."""
    dumped = parse_task(record("asr")).model_dump(mode="json")
    assert "audio_sha256" not in dumped["input"] and "speaker" not in dumped["input"]
    assert "corpus" not in dumped["provenance"]
    speaker = Speaker(group="MW").model_dump(mode="json")
    assert speaker == {"group": "MW"}


# ---- audio -------------------------------------------------------------------


def test_canonical_wav_is_rewritten_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "find_ffmpeg", lambda ffmpeg=None: None)
    src = write_wav(tmp_path / "in.wav")
    assert audio.to_canonical(src, tmp_path / "out.wav") == "python-wave"
    assert audio.wav_info(tmp_path / "out.wav").is_canonical


def test_other_formats_need_ffmpeg_and_say_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "find_ffmpeg", lambda ffmpeg=None: None)
    src = write_wav(tmp_path / "in.wav", rate=44100, channels=2)
    with pytest.raises(audio.AudioError, match="brew install ffmpeg"):
        audio.to_canonical(src, tmp_path / "out.wav")


@needs_ffmpeg
def test_ffmpeg_conversion_is_canonical_and_repeatable(tmp_path):
    src = write_wav(tmp_path / "in.wav", rate=44100, channels=2, seconds=0.8)
    assert audio.to_canonical(src, tmp_path / "a.wav") == "ffmpeg"
    audio.to_canonical(src, tmp_path / "b.wav")
    info = audio.wav_info(tmp_path / "a.wav")
    assert info.is_canonical and abs(info.duration_seconds - 0.8) < 0.01
    assert audio.sha256_file(tmp_path / "a.wav") == audio.sha256_file(tmp_path / "b.wav")


@needs_ffmpeg
def test_unreadable_audio_raises_a_clear_error(tmp_path):
    src = tmp_path / "broken.webm"
    src.write_bytes(b"this is not audio")
    with pytest.raises(audio.AudioError, match="ffmpeg could not convert broken.webm"):
        audio.to_canonical(src, tmp_path / "out.wav")
    assert not (tmp_path / "out.wav").exists()


@pytest.mark.parametrize(
    "kwargs, flag",
    [
        ({"seconds": 0.2}, audio.FLAG_TOO_SHORT),
        ({"seconds": 31.0}, audio.FLAG_TOO_LONG),
        ({"amplitude": 0.0001}, audio.FLAG_SILENT),
        ({"amplitude": 2.0}, audio.FLAG_CLIPPED),
    ],
)
def test_quality_flags(tmp_path, kwargs, flag):
    quality = audio.check_quality(write_wav(tmp_path / "x.wav", **kwargs))
    assert flag in quality.flags


def test_normal_clip_has_no_flags(tmp_path):
    quality = audio.check_quality(write_wav(tmp_path / "x.wav", seconds=2.0))
    assert quality.flags == () and quality.duration_seconds == 2.0
    assert -15 < quality.rms_dbfs < -10  # 0.3 amplitude sine is about -13.5 dBFS


def test_quality_flags_do_not_depend_on_numpy(tmp_path, monkeypatch):
    import builtins

    path = write_wav(tmp_path / "x.wav", amplitude=2.0)
    with_numpy = audio.check_quality(path)
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "numpy" else real_import(name, *a, **k))
    assert audio.check_quality(path) == with_numpy


# ---- splitting -----------------------------------------------------------------


def corpus_items(speakers=8, sentences_per_speaker=10, shared=False):
    items = []
    for s in range(speakers):
        for j in range(sentences_per_speaker):
            text = f"fraz {j}" if shared else f"fraz {s} {j}"
            items.append(SplitItem(f"s{s}-{j}", text, f"spk{s}"))
    return items


def test_speakers_and_sentences_never_cross_splits():
    items = corpus_items(speakers=20) + [SplitItem("x1", "fraz 3 4", "spk-other")]  # one sentence repeated by a new speaker
    result = assign_splits(items)
    assert check_disjoint(items, result.assignment) == {"speakers_in_several_splits": 0, "sentences_in_several_splits": 0}
    assert set(result.assignment.values()) == {Split.TRAIN, Split.DEV, Split.TEST}
    assert result.report["speaker_disjoint"].startswith("guaranteed")


def test_sentence_overlap_is_removed_from_train_never_from_test():
    items = corpus_items(speakers=10, shared=True)  # everyone reads the same 10 sentences
    result = assign_splits(items)
    kept = set(result.assignment.values())
    assert Split.TEST in kept and Split.TRAIN not in kept  # test intact, train emptied
    assert all("removed from" in reason and "removed from test" not in reason for reason in result.dropped.values())
    assert check_disjoint(items, result.assignment)["sentences_in_several_splits"] == 0


def test_shared_sentences_can_be_allowed_and_are_reported():
    items = corpus_items(speakers=10, shared=True)
    result = assign_splits(items, drop_shared_sentences=False)
    assert not result.dropped
    assert result.report["sentences_in_several_splits"] == 10
    assert result.report["speakers_in_several_splits"] == 0
    assert result.report["shared_sentences"].startswith("allowed")


def test_items_without_speaker_are_grouped_by_sentence_and_reported():
    items = [SplitItem(f"i{i}", f"fraz {i % 5}") for i in range(50)]
    result = assign_splits(items)
    assert result.report["speaker_disjoint"] == "not guaranteed: no utterance has a speaker ID"
    assert not result.dropped and check_disjoint(items, result.assignment)["sentences_in_several_splits"] == 0


def test_split_is_deterministic_and_salt_changes_it():
    items = corpus_items(speakers=30)
    assert assign_splits(items).assignment == assign_splits(items).assignment
    assert assign_splits(items).assignment != assign_splits(items, salt="1").assignment


def test_split_sizes_follow_ratios_roughly():
    result = assign_splits(corpus_items(speakers=50, sentences_per_speaker=4))
    by_split = result.report["by_split"]
    assert by_split["test"] == 20 and by_split["dev"] == 20 and by_split["train"] == 160


def test_ratio_parsing_and_duplicate_ids():
    assert parse_ratios("0.7,0.15,0.15")[Split.TEST] == 0.15
    for bad in ("0.8,0.2", "a,b,c", "-1,1,1", "0,0,0"):
        with pytest.raises(ValueError):
            parse_ratios(bad)
    with pytest.raises(ValueError, match="unique"):
        assign_splits([SplitItem("a", "x"), SplitItem("a", "y")])


# ---- ingest --------------------------------------------------------------------


def run_ingest(out, items, **kwargs):
    kwargs.setdefault("ratios", {Split.TRAIN: 0.5, Split.DEV: 0.25, Split.TEST: 0.25})
    return ingest(items, CORPUS, out, created_at=CREATED, **kwargs)


# Distinct, unrelated sentences, so text-similarity checks have nothing to flag.
WORDS = ["dlo", "pen", "kay", "lari", "solèy", "lapli", "machin", "liv", "zanmi", "mache", "lekòl", "travay",
         "manje", "bato", "pye", "tèt", "jaden", "radyo", "lajan", "chat", "chen", "flè", "mòn", "lanmè"]


def sample_utterances():
    items = [utt(i, f"{w.capitalize()} se yon bon bagay pou {WORDS[(i * 7 + 3) % 24]}.", speaker=f"spk{i % 6}") for i, w in enumerate(WORDS)]
    items.append(SourceUtterance("dup", items[0].transcript, audio_bytes=items[0].audio_bytes, corpus_split="train"))
    items.append(SourceUtterance("empty", "   ", audio_bytes=wav_bytes(freq=999), corpus_split="train"))
    items.append(SourceUtterance("noaudio", "Pa gen odyo.", corpus_split="train"))
    items.append(utt(90, "Fraz  ki gen   espas.", speaker="spk0", amplitude=0.00001))
    return items


def test_ingest_writes_valid_tasks_and_explains_every_drop(tmp_path):
    out = tmp_path / "out"
    manifest = run_ingest(out, sample_utterances())
    tasks = load_dataset(out / "tasks.jsonl", expected_source="external")
    assert len(tasks) == manifest["counts"]["kept"] == 25
    assert manifest["counts"]["dropped_by_reason"] == {"duplicate audio": 1, "empty transcript": 1, "no audio": 1}
    dropped = [json.loads(line) for line in (out / "dropped.jsonl").read_text().splitlines()]
    assert {d["item_id"] for d in dropped} == {"dup", "empty", "noaudio"}

    for task in tasks:
        wav = out / task.input.audio_uri
        assert audio.wav_info(wav).is_canonical and audio.sha256_file(wav) == task.input.audio_sha256
        assert task.provenance.review_status.value == "unreviewed"
        assert task.provenance.corpus.license == "test license"
        assert task.metadata["difficulty_basis"] == "word_count"
    assert sorted(p.name for p in (out / "audio").iterdir()) == sorted(f"{t.task_id}.wav" for t in tasks)
    assert (out / "LICENSE-TEST.txt").read_text() == "keep me\n"

    quiet = next(t for t in tasks if t.provenance.corpus.item_id == "item-90")
    assert quiet.reference.transcript == "Fraz ki gen espas."  # whitespace collapsed
    assert quiet.metadata["quality_flags"] == ["silent"]  # flagged, not dropped
    assert manifest["counts"]["transcripts_whitespace_or_unicode_normalized"] == 2  # incl. the empty one

    assert sum(s["utterances"] for s in manifest["splits"].values()) == len(tasks)
    assert manifest["split_method"]["speakers_in_several_splits"] == 0
    # The only utterances without a speaker were dropped before splitting.
    assert manifest["split_method"]["speaker_disjoint"].startswith("guaranteed")


def test_ingest_is_reproducible(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    run_ingest(first, sample_utterances())
    run_ingest(second, sample_utterances())
    files = lambda root: {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert files(first) == files(second)


def test_rerun_removes_audio_that_is_no_longer_used(tmp_path):
    out = tmp_path / "out"
    run_ingest(out, sample_utterances())
    run_ingest(out, sample_utterances()[:6])
    tasks = load_dataset(out / "tasks.jsonl")
    assert len(list((out / "audio").iterdir())) == len(tasks) == 6


def test_ingest_refuses_a_folder_it_did_not_write(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="not written by ingest-asr"):
        run_ingest(tmp_path, sample_utterances()[:3])
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_difficulty_is_word_count_only():
    assert difficulty_for("Wi.") == "easy"
    assert difficulty_for(" ".join(["mo"] * 12)) == "medium"
    assert difficulty_for(" ".join(["mo"] * 17)) == "hard"


def test_ingested_data_passes_validation_and_validate_checks_the_manifest(tmp_path):
    out = tmp_path / "out"
    run_ingest(out, sample_utterances())
    path = out / "tasks.jsonl"
    report = run_validation(path)
    by_check = {}
    for r in report.results:
        by_check.setdefault(r.check_name, set()).add(r.status.value)
    assert by_check["split_leakage"] == {"passed"}
    assert by_check["near_duplicate"] == {"passed"}
    assert by_check["dataset_manifest"] == {"passed"}

    path.write_text(path.read_text().replace("Fraz", "Fwaz", 1))
    report = run_validation(path)
    manifest = [r for r in report.results if r.check_name == "dataset_manifest"]
    assert manifest[0].status.value == "needs_review" and "changed" in manifest[0].reason


def test_validation_flags_shared_speakers_and_cross_split_sentences(tmp_path):
    out = tmp_path / "out"
    run_ingest(out, [utt(i, "Menm fraz la.", speaker=f"spk{i}") for i in range(8)],
               drop_shared_sentences=False)
    path = out / "tasks.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    # Same sentence, different recordings: flagged only across splits.
    results, _ = validate_tasks(load_dataset(path))
    near = [r for r in results if r.check_name == "near_duplicate" and r.status.value != "passed"]
    assert near and all("different recording in another split" in r.reason for r in near)

    # Give two tasks in different splits the same speaker: a leak.
    a = lines[0]
    b = next(r for r in lines if r["split"] != a["split"])
    b["input"]["speaker"] = a["input"]["speaker"]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines))
    results, _ = validate_tasks(load_dataset(path))
    leaks = [r for r in results if r.check_name == "split_leakage" and r.status.value == "failed"]
    assert {r.task_id for r in leaks} == {a["task_id"], b["task_id"]}
    assert "appears in more than one split" in leaks[0].reason


# ---- CMU reader ------------------------------------------------------------------


def test_cmu_speaker_codes_are_groups_not_speakers():
    # Real CMU file names: prefix, gender/region code, "_", prompt ID.
    speaker = parse_speaker("BEMW_HH01.wav")
    assert speaker == Speaker(group="MW", region="West of Haiti", gender="male")  # no speaker_id
    assert parse_speaker("FMMW_HH01.wav").group == "MW"  # the code is the two letters before "_"
    assert parse_speaker("MW_0012.wav").group == "MW"
    assert parse_speaker("recording_0012.wav") is None
    assert parse_speaker(None) is None


def test_cmu_prefix_preset_reads_one_speaker_per_prefix():
    assert resolve_pattern("prefix") == PREFIX_SPEAKER_PATTERN and resolve_pattern(None) != PREFIX_SPEAKER_PATTERN
    assert resolve_pattern(r"^x(?P<speaker>\d+)") == r"^x(?P<speaker>\d+)"
    speaker = parse_speaker("BEMW_HH01.wav", PREFIX_SPEAKER_PATTERN)
    assert speaker.speaker_id == "cmu-bemw" and speaker.group == "MW" and speaker.gender == "male"
    custom = parse_speaker("FN_jean_003.wav", r"^(?P<group>[MF][NWESMGRF])_(?P<speaker>[a-z]+)_")
    assert custom.speaker_id == "cmu-jean" and custom.gender == "female"


def cmu_rows():
    rows = []
    for split, speakers in (("train", ["BEMW", "JPFN", "ALMS"]), ("test", ["MCFW"])):
        for n, sp in enumerate(speakers):
            for j in range(3):
                rows.append(CmuRow(split, n * 3 + j, f"{sp}_HH0{j + 1}.wav", wav_bytes(freq=100 + 10 * n + j), ["Bonjou.", "Mèsi anpil.", "Orevwa zanmi."][j]))
    rows.append(CmuRow("train", 9, "BEMW_HH09.wav", wav_bytes(freq=999), "Li gen 15 an."))
    return rows


def test_cmu_inspect_reports_what_decides_the_split():
    facts = inspect_cmu(iter(cmu_rows()))
    assert facts["rows_by_corpus_split"] == {"train": 10, "test": 3}
    assert facts["rows_with_speaker_group"] == 13 and facts["rows_with_speaker_id"] == 0
    assert facts["sentences_read_more_than_once"] == 3 and facts["most_readings_of_one_sentence"] == 4
    assert facts["corpus_test_rows_whose_sentence_is_in_corpus_train"] == 3  # the corpus's own split leaks
    assert facts["transcripts_with_digits"] == 1
    assert facts["audio_formats_first_200"] == {"wav 16000 Hz, 1 ch, 16-bit": 13}
    assert facts["file_name_prefixes"]["distinct"] == 4 and facts["file_name_prefixes"]["counts"]["BEMW"] == 4
    assert facts["file_name_prefixes"]["in_both_corpus_splits"] == 0
    assert facts["prompt_ids"] == {**facts["prompt_ids"], "distinct": 4, "with_exactly_one_sentence": 4,
                                   "read_by_n_prefixes": {"1": 1, "4": 3}}
    assert facts["audio_hours_by_corpus_split"]["train"] > 0
    # Without speaker IDs the preview groups by sentence and says speakers are not kept apart.
    assert facts["split_preview"]["strict"]["speaker_disjoint"].startswith("not guaranteed")


def test_cmu_inspect_previews_the_split_with_prefix_speakers():
    facts = inspect_cmu(iter(cmu_rows()), PREFIX_SPEAKER_PATTERN)
    assert facts["speaker_ids_found"] == 4 and facts["rows_with_speaker_id"] == 13
    strict, shared = facts["split_preview"]["strict"], facts["split_preview"]["allow_shared_sentences"]
    assert strict["speaker_disjoint"].startswith("guaranteed") and strict["sentences_in_several_splits"] == 0
    assert shared["dropped_for_sentence_overlap"] == 0
    assert sum(strict["utterances"].values()) + strict["dropped_for_sentence_overlap"] == 13


def test_cmu_utterances_carry_corpus_ids_and_groups():
    first = next(utterances(iter(cmu_rows())))
    assert first.item_id == "train/0 (BEMW_HH01.wav)" and first.corpus_split == "train"
    assert first.speaker.group == "MW" and first.speaker.speaker_id is None


@pytest.fixture
def cmu_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    schema = pa.schema([("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("transcription", pa.string())])
    root = tmp_path / "cmu" / "data"
    root.mkdir(parents=True)
    rows = cmu_rows()
    for split in ("train", "test"):
        records = [{"audio": {"bytes": r.audio, "path": r.path}, "transcription": r.transcription} for r in rows if r.corpus_split == split]
        pq.write_table(pa.Table.from_pylist(records, schema=schema), root / f"{split}-00000-of-00001.parquet")
    return tmp_path / "cmu"


def test_cli_inspect_and_ingest_cmu(cmu_parquet, tmp_path, capsys):
    assert main(["ingest-asr", "cmu", "--source", str(cmu_parquet), "--inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["rows_by_corpus_split"] == {"train": 10, "test": 3}

    out = tmp_path / "out"
    assert main(["ingest-asr", "cmu", "--source", str(cmu_parquet), "--output", str(out)]) == 2
    assert "--created-at is required" in capsys.readouterr().err

    args = ["ingest-asr", "cmu", "--source", str(cmu_parquet), "--output", str(out), "--created-at", "2026-11-18",
            "--speaker-pattern", "prefix"]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "Speakers kept apart: guaranteed" in printed and "Sentences in more than one split: 0" in printed
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert manifest["corpus"]["license_file"] == "LICENSE-CMU.txt" and (out / "LICENSE-CMU.txt").exists()
    assert "Any modifications must be clearly marked" in (out / "LICENSE-CMU.txt").read_text()
    assert [f["name"] for f in manifest["source_files"]] == ["train-00000-of-00001.parquet", "test-00000-of-00001.parquet"]
    assert manifest["settings"]["command"].startswith("polyflow-eval ingest-asr cmu ")
    tasks = load_dataset(out / "tasks.jsonl", expected_source="external")
    assert tasks and all(t.task_id.startswith("ext-cmuht-") for t in tasks)
    assert all(t.provenance.corpus.revision.startswith("phatjmo/cmu_haitian@") for t in tasks)


def test_cli_ingest_reports_missing_corpus(tmp_path, capsys):
    assert main(["ingest-asr", "cmu", "--source", str(tmp_path), "--inspect"]) == 2
    assert "hf download phatjmo/cmu_haitian" in capsys.readouterr().err


# ---- timing ---------------------------------------------------------------------


def test_timing_is_opt_in_and_kept_out_of_the_run_id(tmp_path):
    out = tmp_path / "ingest"
    run_ingest(out, sample_utterances()[:6])
    tasks = load_dataset(out / "tasks.jsonl")
    config = EvalConfig(allow_unreviewed=True)
    plain = run_evaluation(tasks, BaselineAdapter(), config)
    timed = run_evaluation(tasks, BaselineAdapter(), config, record_timing=True)
    assert plain.timing == [] and len(timed.timing) == len(tasks)
    assert plain.summary == timed.summary  # same run ID and metrics
    assert timed.timing[0]["audio_seconds"] == tasks[0].input.duration_seconds

    assert "timing.jsonl" not in {p.name for p in write_run(plain, tmp_path / "plain").iterdir()}
    run_dir = write_run(timed, tmp_path / "timed")
    summary = json.loads((run_dir / "timing_summary.json").read_text())
    assert summary["predictions_timed"] == len(tasks) and summary["answered"] == 0  # the baseline abstains
    assert summary["machine"]["python"] and summary["real_time_factor"] is None
    assert load_run(run_dir).timing == timed.timing


# ---- CMU naming styles, large speakers, train-only speakers ----------------------


@pytest.mark.parametrize(
    "name, speaker_id, group, region",
    [
        ("BEMW_HH01.wav", "cmu-be", "MW", "West of Haiti"),
        ("bemw_HH01.wav", "cmu-be", "MW", "West of Haiti"),  # lowercase variant: same person
        ("be_HH01.wav", "cmu-be", None, None),  # initials only
        ("AAFM1165_x.wav", "cmu-aa", "FM", "Martinique"),  # initials + code + prompt number
        ("FMAA000101_x.wav", "cmu-aa", "FM", "Martinique"),  # code first: same person as AAFM
        ("MRAB0002_x.wav", "cmu-ab", "MR", "Reunion"),
        ("EPMX_A01.wav", "cmu-ep", "MX", None),  # region X is not in the legend
        ("ad0004_x.wav", "cmu-ad", None, None),
    ],
)
def test_cmu_initials_reader_handles_every_naming_style(name, speaker_id, group, region):
    speaker = parse_speaker(name, INITIALS)
    assert (speaker.speaker_id, speaker.group, speaker.region) == (speaker_id, group, region)


def test_cmu_files_without_speaker_information():
    assert parse_speaker_initials("new-AA01.wav") is None
    assert naming_style("new-AA01.wav") is None and naming_style("BEMW_HH01.wav") == "initials+code"
    assert naming_style("FMAA000101_x.wav") == "code+initials"
    assert is_ambiguous("MMFW0001_x.wav") and not is_ambiguous("BEMW_HH01.wav")
    assert resolve_pattern("initials") == INITIALS


def test_haitian_speakers_are_those_with_a_haitian_region_code():
    assert is_haitian(parse_speaker_initials("BEMW_HH01.wav"))
    assert not is_haitian(parse_speaker_initials("AAFM1165_x.wav"))  # Martinique
    assert not is_haitian(parse_speaker_initials("EPMX_A01.wav"))  # unknown region
    assert not is_haitian(parse_speaker_initials("be_HH01.wav")) and not is_haitian(None)


def test_one_large_speaker_cannot_fill_a_held_out_split():
    items = [SplitItem(f"big-{i}", f"fraz gwo {i}", "big") for i in range(80)]
    items += [SplitItem(f"s{s}-{j}", f"fraz {s} {j}", f"spk{s}") for s in range(40) for j in range(5)]
    for salt in ("0", "1", "2", "3"):
        result = assign_splits(items, salt=salt)
        assert all(result.assignment[f"big-{i}"] is Split.TRAIN for i in range(80))
        target = round(len(items) * 0.1)
        assert target * 0.9 <= result.report["by_split"]["test"] <= target * 1.1


def test_train_only_speakers_never_reach_dev_or_test():
    items = [SplitItem(f"s{s}-{j}", f"fraz {s} {j}", f"spk{s}", held_out_ok=s % 2 == 0) for s in range(40) for j in range(5)]
    result = assign_splits(items)
    assert all(result.assignment[i.item_id] is Split.TRAIN for i in items if not i.held_out_ok)
    assert result.report["train_only_items"] == 100 and result.report["by_split"]["test"] == 20


def test_ingest_can_drop_unknown_speakers_and_restrict_held_out_speakers(tmp_path):
    items = [utt(i, f"{w.capitalize()} se yon bon bagay pou {WORDS[(i * 7 + 3) % 24]}.", speaker=f"spk{i % 6}") for i, w in enumerate(WORDS)]
    items.append(utt(50, "Pa gen moun ki di sa.", speaker=None))
    out = tmp_path / "out"
    manifest = run_ingest(out, items, drop_unknown_speakers=True, held_out_ok=lambda s: s.speaker_id in {"spk0", "spk1"})
    assert manifest["counts"]["dropped_by_reason"] == {"no speaker ID": 1}
    assert manifest["split_method"]["speaker_disjoint"].startswith("guaranteed")
    tasks = load_dataset(out / "tasks.jsonl")
    assert {t.input.speaker.speaker_id for t in tasks if t.split is not Split.TRAIN} <= {"spk0", "spk1"}


def mixed_cmu_rows():
    """File names in every style the real corpus uses."""
    names = [f"BEMW_HH{j:02d}.wav" for j in range(1, 6)] + [f"bemw_HH{j:02d}.wav" for j in range(6, 9)]
    names += [f"AAFM{1165 + 2 * j}_x.wav" for j in range(4)] + [f"FMAA0001{j:02d}_y.wav" for j in range(1, 4)]
    names += [f"CKMN_KK{j:02d}.wav" for j in range(1, 6)] + [f"new-ZZ{j:02d}.wav" for j in range(1, 4)]
    return [CmuRow("train", i, n, wav_bytes(freq=150 + 9 * i), f"{WORDS[i % 24].capitalize()} {WORDS[(i * 5) % 24]} {i}.")
            for i, n in enumerate(names)]


def test_cmu_inspect_counts_naming_styles_and_applies_split_options():
    facts = inspect_cmu(iter(mixed_cmu_rows()), INITIALS, unknown_speakers="drop", held_out_speakers="haitian")
    assert facts["naming_styles"] == {"code+initials": 3, "initials+code": 17, "none": 3}
    assert facts["speaker_ids_found"] == 3  # cmu-be, cmu-aa, cmu-ck
    preview = facts["split_preview"]
    assert preview["utterances_without_speaker_dropped"] == 3
    assert preview["strict"]["train_only_items"] == 7  # the Martinique speaker
    assert preview["strict"]["speaker_disjoint"].startswith("guaranteed")


def test_cli_ingest_with_initials_and_options(tmp_path, capsys):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    schema = pa.schema([("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("transcription", pa.string())])
    root = tmp_path / "cmu" / "data"
    root.mkdir(parents=True)
    records = [{"audio": {"bytes": r.audio, "path": r.path}, "transcription": r.transcription} for r in mixed_cmu_rows()]
    pq.write_table(pa.Table.from_pylist(records, schema=schema), root / "train-00000-of-00001.parquet")
    out = tmp_path / "out"
    args = ["ingest-asr", "cmu", "--source", str(tmp_path / "cmu"), "--output", str(out), "--created-at", "2026-11-21",
            "--speaker-pattern", "initials", "--unknown-speakers", "drop", "--held-out-speakers", "haitian"]
    assert main(args) == 0
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert manifest["settings"]["unknown_speakers"] == "drop" and manifest["settings"]["held_out_speakers"] == "haitian"
    assert "--held-out-speakers haitian" in manifest["settings"]["command"]
    tasks = load_dataset(out / "tasks.jsonl")
    assert len(tasks) == 20 and all(t.input.speaker.speaker_id for t in tasks)
    assert all(t.input.speaker.region != "Martinique" for t in tasks if t.split is not Split.TRAIN)
