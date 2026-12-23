"""Sprint 7a: audio paths, transcribe (with a fake model), ASR report, spot check."""

import io
import json
import math
import struct
import unicodedata
import wave
from datetime import date
from pathlib import Path

import pytest

from polyflow_eval.asr import models
from polyflow_eval.asr.benchmark import (
    build_report, paired_wer_difference, render_markdown, score_run, speaker_bootstrap, spot_check, wilson_interval,
)
from polyflow_eval.asr.ingest import CorpusMeta, SourceUtterance, ingest
from polyflow_eval.asr.models import ASRBackend, Clip, max_new_tokens
from polyflow_eval.asr.registry import model_facts
from polyflow_eval.asr.spotcheck import listen, load_or_create_sample, make_sample
from polyflow_eval.asr.transcribe import ResumeMismatch, run_transcription, select_tasks
from polyflow_eval.cli import main
from polyflow_eval.dataset import load_dataset, rebase_audio_uri, resolve_audio_path
from polyflow_eval.evaluation.metrics import EditCounts, word_error_rate
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.schema import Speaker, Split

WORDS = ["dlo", "pen", "kay", "lari", "solèy", "lapli", "machin", "liv", "zanmi", "mache", "lekòl", "travay",
         "manje", "bato", "pye", "tèt", "jaden", "radyo", "lajan", "chat", "chen", "flè", "mòn", "lanmè"]
REGIONS = ["West of Haiti", "North of Haiti"]


def wav_bytes(seconds=1.0, freq=200.0):
    frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / 16000))) for i in range(int(16000 * seconds)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(frames)
    return buf.getvalue()


def make_dataset(tmp_path, speakers=12, per_speaker=4):
    items = []
    for s in range(speakers):
        for j in range(per_speaker):
            i = s * per_speaker + j
            text = f"{WORDS[i % 24].capitalize()} ak {WORDS[(i * 7 + 5) % 24]} nan {WORDS[(i * 11 + 3) % 24]} {i}." if j == 0 \
                else f"{WORDS[i % 24].capitalize()} ak {WORDS[(i * 7 + 5) % 24]} nan {WORDS[(i * 11 + 3) % 24]} la."
            items.append(SourceUtterance(
                f"item-{i}", text, audio_bytes=wav_bytes(0.5 + 0.1 * j, 150 + 3 * i),
                speaker=Speaker(speaker_id=f"spk{s:02d}", region=REGIONS[s % 2], gender=["female", "male"][s % 2 == 0]),
                corpus_split="train",
            ))
    corpus = CorpusMeta(key="bench", name="Bench corpus", license="test")
    out = tmp_path / "ingest"
    ingest(items, corpus, out, created_at=date(2026, 11, 21),
           ratios={Split.TRAIN: 0.5, Split.DEV: 0.17, Split.TEST: 0.33})
    return out / "tasks.jsonl"


class FakeBackend(ASRBackend):
    """Returns the reference with a fixed corruption, so scores are known."""

    kind = "fake"
    refs: dict = {}
    fail_ids: set = set()

    def load(self):
        self.device = "cpu"
        self.loaded = True

    def transcribe(self, clips):
        if any(c.task_id in self.fail_ids for c in clips):
            raise RuntimeError("model crashed")
        out = []
        for c in clips:
            words = self.refs[c.task_id].split()
            if self.model_id == "fake/drop-half":
                words = words[::2]
            elif self.model_id == "fake/decomposed":
                words = [unicodedata.normalize("NFD", w) for w in words]
            out.append(" ".join(words))
        return out


@pytest.fixture
def dataset(tmp_path):
    path = make_dataset(tmp_path)
    FakeBackend.refs = {t.task_id: t.reference.transcript for t in load_dataset(path)}
    FakeBackend.fail_ids = set()
    return path


@pytest.fixture(autouse=True)
def no_hub_lookups(monkeypatch):
    """Tests never contact the Hugging Face Hub."""
    monkeypatch.setattr("polyflow_eval.asr.transcribe.resolve_revision", lambda model_id, revision: None)


@pytest.fixture
def fake_backend(monkeypatch):
    monkeypatch.setitem(models.BACKENDS, "fake", FakeBackend)
    return FakeBackend


# ---- audio paths ------------------------------------------------------------------


def test_audio_paths_resolve_relative_to_the_dataset_and_survive_export(dataset, tmp_path):
    task = load_dataset(dataset)[0]
    assert resolve_audio_path(task, dataset) == dataset.parent / task.input.audio_uri
    moved = rebase_audio_uri(task, dataset, tmp_path / "exports" / "x.jsonl")
    assert moved.input.audio_uri == "../ingest/" + task.input.audio_uri
    assert resolve_audio_path(moved, tmp_path / "exports" / "x.jsonl").resolve() == (dataset.parent / task.input.audio_uri).resolve()
    assert rebase_audio_uri(task, dataset, dataset) is task


def test_export_rewrites_audio_paths(dataset, tmp_path):
    out = tmp_path / "exports" / "bench.jsonl"
    assert main(["export", str(dataset), "--no-seed-data", "--decisions", str(tmp_path / "none.jsonl"), "--output", str(out)]) == 0
    for task in load_dataset(out):
        assert resolve_audio_path(task, out).exists()


def test_scoring_treats_decomposed_accents_as_equal():
    assert word_error_rate("Li fè cho", unicodedata.normalize("NFD", "li fè cho")) == 0.0


# ---- transcribe -------------------------------------------------------------------


def test_transcribe_writes_predictions_timing_and_identity(dataset, tmp_path, fake_backend):
    tasks = load_dataset(dataset)
    out = tmp_path / "pred"
    result = run_transcription(tasks, dataset, file_sha256(dataset), FakeBackend("fake/exact"), out, split="test")
    test_ids = {t.task_id for t in tasks if t.split is Split.TEST}
    preds = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert {p["task_id"] for p in preds} == test_ids and result["complete"] and result["failed"] == 0
    assert all(p["output"]["transcript"] == FakeBackend.refs[p["task_id"]] for p in preds)
    meta = json.loads((out / "transcribe.json").read_text())
    assert meta["identity"]["split"] == "test" and meta["identity"]["settings"]["model_id"] == "fake/exact"
    assert meta["sessions"][0]["hardware"]["device"] == "cpu"
    timing = [json.loads(line) for line in (out / "timing.jsonl").read_text().splitlines()]
    assert len(timing) == len(test_ids) and all(t["audio_seconds"] > 0 for t in timing)
    assert json.loads((out / "timing_summary.json").read_text())["answered"] == len(test_ids)


def test_transcribe_resumes_and_refuses_other_settings(dataset, tmp_path, fake_backend):
    tasks = load_dataset(dataset)
    out = tmp_path / "pred"
    sha = file_sha256(dataset)
    first = run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="test", limit=3)
    assert first["transcribed_this_session"] == 3
    backend = FakeBackend("fake/exact")
    again = run_transcription(tasks, dataset, sha, backend, out, split="test", limit=3)
    assert again["transcribed_this_session"] == 0 and not hasattr(backend, "loaded")  # nothing to do: no model load
    with pytest.raises(ResumeMismatch):
        run_transcription(tasks, dataset, sha, FakeBackend("fake/exact", num_beams=4), out, split="test", limit=3)
    with pytest.raises(ResumeMismatch):
        run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="dev", limit=3)


def test_a_rerun_with_nothing_to_do_keeps_the_machine_that_did_the_work(dataset, tmp_path, fake_backend):
    # As on Colab: a full run, then the same command again (nothing left, no model load).
    tasks = load_dataset(dataset)
    out, sha = tmp_path / "pred", file_sha256(dataset)
    run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="test")
    run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="test")
    sessions = json.loads((out / "transcribe.json").read_text())["sessions"]
    assert [s["clips"] > 0 for s in sessions] == [True, False]
    assert sessions[1]["hardware"]["device"] == "auto"  # the no-op session only knows what was requested
    assert json.loads((out / "timing_summary.json").read_text())["machine"]["device"] == "cpu"


def test_report_takes_hardware_from_sessions_that_transcribed(dataset, tmp_path, fake_backend):
    run = transcribe_and_score(dataset, tmp_path, "fake/exact")
    # Simulate a run folder written before the fix: a no-op session last, and its
    # hardware copied into timing_summary.json.
    meta = json.loads((run / "transcribe.json").read_text())
    meta["sessions"][0]["hardware"]["gpu"] = "Tesla T4"
    meta["sessions"].append({**meta["sessions"][0], "clips": 0, "hardware": {"device": "auto", "machine": "x86_64"}})
    (run / "transcribe.json").write_text(json.dumps(meta))
    summary = json.loads((run / "timing_summary.json").read_text())
    summary["machine"] = {"device": "auto", "machine": "x86_64"}
    (run / "timing_summary.json").write_text(json.dumps(summary))
    scored = score_run(run)
    assert scored["timing"]["machine"]["gpu"] == "Tesla T4"
    assert "| Tesla T4 |" in render_markdown(build_report([run]))


def test_the_models_commit_is_recorded_and_must_not_change_on_resume(dataset, tmp_path, fake_backend, monkeypatch):
    tasks = load_dataset(dataset)
    out, sha = tmp_path / "pred", file_sha256(dataset)
    monkeypatch.setattr("polyflow_eval.asr.transcribe.resolve_revision", lambda m, r: "a" * 40)
    run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="test", limit=2)
    assert json.loads((out / "transcribe.json").read_text())["sessions"][0]["resolved_revision"] == "a" * 40
    monkeypatch.setattr("polyflow_eval.asr.transcribe.resolve_revision", lambda m, r: "b" * 40)
    with pytest.raises(ResumeMismatch, match="commit changed"):
        run_transcription(tasks, dataset, sha, FakeBackend("fake/exact"), out, split="test", limit=2)


def test_a_failing_batch_is_recorded_and_the_run_continues(dataset, tmp_path, fake_backend):
    tasks = load_dataset(dataset)
    victim = select_tasks(tasks, "test")[1].task_id
    FakeBackend.fail_ids = {victim}
    out = tmp_path / "pred"
    result = run_transcription(tasks, dataset, file_sha256(dataset), FakeBackend("fake/exact", batch_size=2), out, split="test")
    preds = {json.loads(line)["task_id"]: json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()}
    assert result["failed"] == 2  # the whole batch of two
    assert preds[victim]["status"] == "failed" and "model crashed" in preds[victim]["detail"]
    assert len(preds) == len(select_tasks(tasks, "test"))


def test_transcribe_requires_the_audio_files(dataset, tmp_path, fake_backend):
    tasks = load_dataset(dataset)
    (dataset.parent / select_tasks(tasks, "test")[0].input.audio_uri).unlink()
    with pytest.raises(FileNotFoundError, match="run ingest-asr"):
        run_transcription(tasks, dataset, file_sha256(dataset), FakeBackend("fake/exact"), tmp_path / "p", split="test")


def test_max_new_tokens_grows_with_audio_and_respects_the_ceiling():
    short, long = Clip("a", Path("a"), 2.0), Clip("b", Path("b"), 29.5)
    assert max_new_tokens([short]) == 20 + 30
    assert max_new_tokens([short, long], 440) == 440


def test_models_report_missing_libraries_clearly():
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        with pytest.raises(ImportError, match="asr-models"):
            models.WhisperBackend("openai/whisper-tiny").load()
    else:
        pytest.skip("transformers is installed")
    assert set(models.BACKENDS) == {"whisper", "mms", "qwen3-asr", "omniasr-ctc", "omniasr-llm"}
    assert models.WhisperBackend("x").settings()["language"] == "ht"
    assert "max_new_tokens_rule" not in models.MMSBackend("x").settings()
    assert models.OmniASRLLMBackend("x").settings()["language"] == "ht"
    ctc = models.OmniASRCTCBackend("x").settings()
    assert ctc["language"] is None and "max_new_tokens_rule" not in ctc


def test_omniasr_needs_a_recent_transformers(monkeypatch):
    class Old:
        __version__ = "5.23.0"

    monkeypatch.setattr(models, "_transformers", lambda: Old)
    for backend in (models.OmniASRCTCBackend, models.OmniASRLLMBackend):
        with pytest.raises(ImportError, match=r"transformers>=5.24 \(installed: 5.23.0\)"):
            backend("x").load()


def test_omniasr_counts_gpus_and_refuses_to_spill_onto_the_cpu():
    used = models.OmniASRLLMBackend._gpus_used
    assert used({"a": 0, "b": 0}) == 1
    assert used({"a": 0, "b": 1}) == 2
    for place in ("cpu", "disk"):
        with pytest.raises(ValueError, match="does not fit"):
            used({"a": 0, "b": place})


def _tiny_omniasr(folder, kind):
    """A random, very small Omnilingual ASR checkpoint, so the real library code runs offline."""
    import transformers as tf
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import WordLevel

    extra = ["<extra_id_0>", "<extra_id_1>", "<|lang:auto|>", "<|lang:hat_latn|>"] if kind == "llm" else []
    vocab = {c: i for i, c in enumerate(["<s>", "<pad>", "</s>", "<unk>", *" abcdefghijklmnopqrstuvwxyzèò", *extra])}
    raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.Split("", "isolated"), decoders.Fuse()
    tokenizer = tf.PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
        additional_special_tokens=extra, padding_side="left")
    audio = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, conv_dim=[16] * 7,
                 num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
    ids = dict(bos_token_id=0, pad_token_id=1, eos_token_id=2)
    features = tf.OmniASRFeatureExtractor()
    if kind == "ctc":
        tf.OmniASRForCTC(tf.OmniASRCTCConfig(audio_config=audio, vocab_size=len(vocab), **ids)).save_pretrained(folder)
        tf.OmniASRCTCProcessor(features, tokenizer).save_pretrained(folder)
        return
    text = dict(model_type="llama", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=4, head_dim=8, vocab_size=len(vocab), **ids)
    config = tf.OmniASRConfig(audio_config=audio, text_config=text, audio_token_id=vocab["<extra_id_1>"], **ids)
    tf.OmniASRForConditionalGeneration(config).save_pretrained(folder)
    template = ("{%- for m in messages -%}{%- set ns = namespace(l='auto') -%}{%- for i in m['content'] -%}"
                "{%- if i['type'] == 'audio' -%}<extra_id_1>{%- elif i['type'] == 'language' -%}"
                "{%- set ns.l = i['language'] | lower -%}{%- endif -%}{%- endfor -%}"
                "<extra_id_0><|lang:{{ ns.l }}|><s>{%- endfor -%}")
    tf.OmniASRProcessor(features, tokenizer, chat_template=template).save_pretrained(folder)


@pytest.mark.parametrize("kind", ["ctc", "llm"])
def test_omniasr_backends_run_the_real_library_code(tmp_path, kind):
    """Skipped unless torch and transformers>=5.24 are installed (CI does not install them)."""
    tf = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    if not hasattr(tf, "OmniASRForCTC"):
        pytest.skip("transformers is older than 5.24")
    _tiny_omniasr(tmp_path / "model", kind)
    clips = []
    for i, seconds in enumerate((1.3, 2.1)):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(wav_bytes(seconds, 180 + 40 * i))
        clips.append(Clip(str(i), path, seconds))
    backend = models.BACKENDS[f"omniasr-{kind}"](str(tmp_path / "model"), device="cpu")
    backend.load()
    texts = [backend.transcribe([c])[0] for c in clips]
    assert all(isinstance(t, str) and "<" not in t for t in texts)
    assert backend.transcribe([clips[0]]) == [texts[0]]  # greedy decoding is repeatable
    if kind == "llm":
        assert all(len(t) <= max_new_tokens([c]) for t, c in zip(texts, clips))


# ---- evaluate + report ------------------------------------------------------------


def transcribe_and_score(dataset, tmp_path, model_id, name=None):
    folder = tmp_path / (name or model_id.replace("/", "-"))
    args = ["transcribe", str(dataset), "--backend", "fake", "--model-id", model_id, "--split", "test",
            "--output", str(folder / "pred")]
    assert main(args) == 0
    assert main(["evaluate", "--model", "precomputed", "--predictions", str(folder / "pred" / "predictions.jsonl"),
                 "--dataset", str(dataset), "--split", "test", "--allow-unreviewed", "--output", str(folder / "run")]) == 0
    return folder / "run"


def test_evaluate_reads_the_transcribe_identity_and_keeps_timing(dataset, tmp_path, fake_backend, capsys):
    run = transcribe_and_score(dataset, tmp_path, "fake/exact")
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["model"]["name"] == "fake/exact" and metrics["model"]["version"] == "unpinned"
    assert metrics["model"]["config"]["transcribe"]["backend"] == "fake"
    assert metrics["dataset"]["split"] == "test"
    assert {"timing.jsonl", "timing_summary.json", "transcribe.json"} <= {p.name for p in run.iterdir()}


def test_evaluate_refuses_predictions_made_on_another_dataset(dataset, tmp_path, fake_backend, capsys):
    folder = tmp_path / "x"
    assert main(["transcribe", str(dataset), "--backend", "fake", "--model-id", "fake/exact", "--split", "test",
                 "--output", str(folder / "pred")]) == 0
    dataset.write_text(dataset.read_text().replace("Bench corpus", "Bench corpus v2"))
    capsys.readouterr()
    assert main(["evaluate", "--model", "precomputed", "--predictions", str(folder / "pred" / "predictions.jsonl"),
                 "--dataset", str(dataset), "--split", "test", "--allow-unreviewed", "--output", str(folder / "run")]) == 1
    assert "made on a different dataset file" in capsys.readouterr().err


def test_report_scores_known_models_correctly(dataset, tmp_path, fake_backend):
    exact = score_run(transcribe_and_score(dataset, tmp_path, "fake/exact"))
    half = score_run(transcribe_and_score(dataset, tmp_path, "fake/drop-half"))
    nfd = score_run(transcribe_and_score(dataset, tmp_path, "fake/decomposed"))
    assert exact["wer"] == 0.0 and exact["cer"] == 0.0 and exact["wer_ci95"] == (0.0, 0.0)
    assert nfd["wer"] == 0.0  # accents in another Unicode form are not errors
    assert 0.3 < half["wer"] < 0.6 and half["errors"]["deletion_rate"] == half["wer"]
    low, high = half["wer_ci95"]
    assert low <= half["wer"] <= high
    assert half["outputs"] == {"answered": half["utterances"], "failed_or_abstained": 0, "empty": 0, "runaway": 0}
    assert exact["no_digit_subset"]["utterances"] + exact["digit_subset"]["utterances"] == exact["utterances"]
    assert set(exact["by_region"]) <= set(REGIONS) and set(exact["by_gender"]) <= {"female", "male"}


def test_report_separates_models_trained_on_cmu_and_refuses_mixed_datasets(dataset, tmp_path, fake_backend):
    clean = transcribe_and_score(dataset, tmp_path, "fake/exact")
    dirty = transcribe_and_score(dataset, tmp_path, "phatjmo/whisper-medium-hat", name="dirty")
    report = build_report([dirty, clean])
    assert [m["model"]["name"] for m in report["models"]] == ["fake/exact", "phatjmo/whisper-medium-hat"]
    md = render_markdown(report)
    assert "## Models trained on CMU data (not comparable)" in md
    assert md.index("fake/exact") < md.index("## Models trained on CMU") < md.index("phatjmo/whisper-medium-hat |")
    assert "have **not** been checked" in md

    other = tmp_path / "other"
    other_ds = make_dataset(other, speakers=6)
    FakeBackend.refs.update({t.task_id: t.reference.transcript for t in load_dataset(other_ds)})
    other_run = transcribe_and_score(other_ds, other, "fake/exact")
    with pytest.raises(ValueError, match="different datasets"):
        build_report([clean, other_run])


def test_paired_difference_known_values():
    ours = [EditCounts(1, 0, 0, 10), EditCounts(2, 0, 0, 10), EditCounts(0, 0, 0, 10)]
    worse = [EditCounts(3, 0, 0, 10), EditCounts(4, 0, 0, 10), EditCounts(2, 0, 0, 10)]
    speakers = ["a", "b", "c"]
    assert paired_wer_difference(ours, ours, speakers) == {"wer_difference": 0.0, "ci95": (0.0, 0.0)}
    # Every speaker improves by the same amount, so the paired interval has no width,
    # although the speakers themselves differ.
    assert paired_wer_difference(ours, worse, speakers) == {"wer_difference": -0.2, "ci95": (-0.2, -0.2)}
    assert paired_wer_difference(ours, worse, ["a"] * 3)["ci95"] is None
    with pytest.raises(ValueError, match="same utterances"):
        paired_wer_difference(ours, worse[:2], speakers)
    with pytest.raises(ValueError, match="same references"):
        paired_wer_difference(ours, [EditCounts(0, 0, 0, 9)] * 3, speakers)


def test_report_compares_with_a_baseline_only_when_asked(dataset, tmp_path, fake_backend, capsys):
    exact = transcribe_and_score(dataset, tmp_path, "fake/exact")
    half = transcribe_and_score(dataset, tmp_path, "fake/drop-half")
    dirty = transcribe_and_score(dataset, tmp_path, "phatjmo/whisper-medium-hat", name="dirty")
    plain = build_report([exact, half, dirty])
    assert "paired_comparison" not in plain and "Paired comparison" not in render_markdown(plain)

    report = build_report([exact, half, dirty], baseline="fake/exact")
    (row,) = report["paired_comparison"]["differences"]  # the CMU-trained model is left out
    assert row["model"] == "fake/drop-half" and row["wer_difference"] == score_run(half)["wer"]
    assert "| fake/drop-half | +" in render_markdown(report) and "| more errors |" in render_markdown(report)
    better = build_report([exact, half], baseline="fake/drop-half")
    assert "| fewer errors |" in render_markdown(better)

    capsys.readouterr()
    assert main(["asr-report", str(exact), "--baseline", "no/such", "--output", str(tmp_path / "r")]) == 1
    assert "expected one run of that model, found 0" in capsys.readouterr().err


def test_registry_dates_each_fact():
    assert model_facts("openai/whisper-tiny")["checked_on"] == "2026-11-21"
    omni = model_facts("hf-audio/omniasr-llm-7b-v2")
    assert (omni["license"], omni["trained_on_cmu"], omni["checked_on"]) == ("apache-2.0", "unknown", "2026-12-22")
    assert model_facts("techniquea2z/omniasr-ctc-1b-v2-kreyol")["trained_on_cmu"] == "yes"


def test_report_cli_writes_markdown_and_json(dataset, tmp_path, fake_backend, capsys):
    run = transcribe_and_score(dataset, tmp_path, "fake/drop-half")
    capsys.readouterr()
    assert main(["asr-report", str(run), "--output", str(tmp_path / "report")]) == 0
    assert "fake/drop-half: WER" in capsys.readouterr().out
    assert json.loads((tmp_path / "report" / "asr_report.json").read_text())["models"][0]["wer"] > 0
    assert (tmp_path / "report" / "asr_report.md").read_text().startswith("# ASR benchmark: ingest (test)")


def test_speaker_bootstrap_is_seeded_and_needs_two_speakers():
    counts = [EditCounts(1, 0, 0, 10), EditCounts(3, 0, 0, 10), EditCounts(0, 0, 0, 10), EditCounts(5, 0, 0, 10)]
    speakers = ["a", "a", "b", "c"]
    assert speaker_bootstrap(counts, speakers) == speaker_bootstrap(counts, speakers)
    low, high = speaker_bootstrap(counts, speakers)
    assert 0.0 <= low <= 0.225 <= high <= 0.5
    assert speaker_bootstrap(counts, ["a"] * 4) is None


def test_wilson_interval_known_values():
    assert wilson_interval(0, 50) == (0.0, 0.0714)  # exact upper bound 0.07135
    assert wilson_interval(5, 50) == (0.0435, 0.2136)
    assert wilson_interval(0, 0) is None


# ---- spot check -------------------------------------------------------------------


def test_sample_is_seeded_saved_and_checked(dataset, tmp_path):
    tasks = load_dataset(dataset)
    sample = make_sample(tasks, "test", 5, seed=3)
    assert sample == make_sample(tasks, "test", 5, seed=3) and sample != make_sample(tasks, "test", 5, seed=4)
    path = tmp_path / "sample.json"
    assert load_or_create_sample(path, tasks, "test", 5, 3) == sample == load_or_create_sample(path, tasks, "test", 5, 3)
    with pytest.raises(ValueError, match="other settings"):
        load_or_create_sample(path, tasks, "test", 6, 3)
    with pytest.raises(ValueError, match="has"):
        make_sample(tasks, "test", 10_000, 0)


def test_listen_records_decisions_and_the_report_measures_reference_errors(dataset, tmp_path):
    tasks = load_dataset(dataset)
    sample = make_sample(tasks, "test", 4, seed=0)
    decisions = tmp_path / "decisions.jsonl"
    answers = iter(["p", "a", "r", "speaker says 'lakay', not 'kay'", "s", "q"])
    out = io.StringIO()
    counts = listen(tasks, dataset, sample, decisions, "rebecca", ask=lambda _: next(answers), player=None, out=out)
    assert counts == {"approved": 1, "rejected": 1, "skipped": 1}
    lines = [json.loads(line) for line in decisions.read_text().splitlines()]
    assert [d["decision"] for d in lines] == ["approve", "reject"]
    assert lines[1]["reason"] == "listened: speaker says 'lakay', not 'kay'"
    assert lines[0]["level"] == "reviewed"  # not 'verified' unless asked
    assert "no audio player found" in out.getvalue()

    spot = spot_check_with(sample, decisions, dataset, tmp_path)
    assert (spot["checked"], spot["rejected"], spot["undecided"]) == (2, 1, 2)
    assert spot["reference_error_rate"] == 0.5

    # Already-decided clips are not asked again.
    answers = iter(["q"])
    listen(tasks, dataset, sample, decisions, "rebecca", ask=lambda _: next(answers), player=None, out=io.StringIO())


def spot_check_with(sample, decisions, dataset, tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    return spot_check(path, decisions, dataset)


def test_review_listen_cli_and_report_with_spot_check(dataset, tmp_path, fake_backend, monkeypatch, capsys):
    answers = iter(["a", "a", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    decisions, sample = tmp_path / "d.jsonl", tmp_path / "s.json"
    args = ["review", "listen", "--dataset", str(dataset), "--decisions", str(decisions), "--sample", str(sample),
            "--size", "4", "--reviewer", "rebecca", "--player", "true"]
    assert main(args) == 0
    assert "This session: 2 right, 0 wrong" in capsys.readouterr().out
    run = transcribe_and_score(dataset, tmp_path, "fake/exact")
    assert main(["asr-report", str(run), "--output", str(tmp_path / "r"), "--spot-check", str(sample),
                 "--decisions", str(decisions), "--spot-check-dataset", str(dataset)]) == 0
    md = (tmp_path / "r" / "asr_report.md").read_text()
    assert "listened to 2 randomly sampled clips" in md and "2 sampled clips are not decided yet" in md
    assert main(["asr-report", str(run), "--output", str(tmp_path / "r"), "--spot-check", str(sample)]) == 2
