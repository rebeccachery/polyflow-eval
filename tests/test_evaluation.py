import json

import pytest

from polyflow_eval.evaluation import (
    BaselineAdapter,
    CallableAdapter,
    EvalConfig,
    IncomparableRunsError,
    ModelAdapter,
    Normalization,
    PrecomputedAdapter,
    Prediction,
    UnreviewedDataError,
    compare_runs,
    load_run,
    run_evaluation,
    validate_output,
    write_run,
)
from polyflow_eval.schema import parse_task

from conftest import REPO_ROOT, mutate

ALLOW = EvalConfig(allow_unreviewed=True)
RULES = json.loads((REPO_ROOT / "configs" / "baseline_rules.json").read_text(encoding="utf-8"))
INFO = {"path": "test.jsonl", "sha256": "0" * 64}


@pytest.fixture
def tasks(record):
    """One task of each type, with known content."""
    asr = record("asr")
    asr["reference"]["transcript"] = "Mwen byen, mèsi anpil."
    return {"asr": parse_task(asr), "intent": parse_task(record("intent")), "pron": parse_task(record("pron"))}


def perfect(task):
    """A model that reads the answer off the task. Only for exercising the runner."""
    kind = task.task_type.value
    if kind == "speech_transcription":
        return {"transcript": task.reference.transcript}
    if kind == "intent_classification":
        return {"intent": task.reference.intent}
    labels = ["correct"] * len(task.input.target_text.split())
    for e in task.reference.errors:
        if e.error_type.value != "insertion":
            labels[e.word_index] = "mispronounced" if e.error_type.value == "mispronunciation" else "missing"
    return {"word_labels": labels}


def fixed(outputs):
    """Adapter answering from a dict of task_id -> output / Prediction / exception."""

    def fn(task):
        value = outputs[task.task_id]
        if isinstance(value, Exception):
            raise value
        return value

    return CallableAdapter("fixed", "v1", fn)


# ---- output validation -----------------------------------------------------


def test_validate_output_accepts_well_formed_outputs(tasks):
    for task in tasks.values():
        assert validate_output(task, perfect(task)) is None
    assert validate_output(tasks["asr"], {"transcript": ""}) is None  # an empty transcript is an answer


@pytest.mark.parametrize(
    "kind, output, expected",
    [
        ("asr", "bonjou", "must be a JSON object"),
        ("asr", {"text": "bonjou"}, 'expected {"transcript"'),
        ("asr", {"transcript": 5}, 'expected {"transcript"'),
        ("intent", {"intent": "book_flight"}, "is not one of the task's candidate_intents"),
        ("intent", {}, 'expected {"intent"'),
        ("pron", {"word_labels": ["correct"]}, "has 1 labels but the target has 4 words"),
        ("pron", {"word_labels": ["correct", "good", "correct", "correct"]}, "unknown word label(s): good"),
        ("pron", {"is_correct": True}, 'expected {"word_labels"'),
    ],
)
def test_validate_output_explains_what_is_wrong(tasks, kind, output, expected):
    assert expected in validate_output(tasks[kind], output)


# ---- baseline adapter ------------------------------------------------------


def test_baseline_defaults_are_trivial(tasks):
    baseline = BaselineAdapter()
    assert baseline.predict(tasks["intent"]).output == {"intent": "greeting"}  # first candidate
    assert baseline.predict(tasks["pron"]).output == {"word_labels": ["correct"] * 4}
    assert baseline.config["intent_strategy"] == "first_candidate"


def test_baseline_abstains_on_transcription_and_says_why(tasks):
    prediction = BaselineAdapter().predict(tasks["asr"])
    assert prediction.status == "abstained" and prediction.output is None
    assert prediction.detail == "the baseline has no speech recognizer, and this task has no audio"


def test_baseline_keyword_rules(tasks, record):
    baseline = BaselineAdapter(RULES["model"])
    assert baseline.predict(tasks["intent"]).output == {"intent": "ask_price"}  # "Konbyen sa koute?"

    def intent_task(text):
        rec = record("intent")
        rec["input"] = {"text": text, "candidate_intents": ["greeting", "ask_price", "ask_time"]}
        rec["reference"]["intent"] = "ask_time"
        return parse_task(rec)

    assert baseline.predict(intent_task("ki le li ye")).output == {"intent": "ask_time"}  # accents optional
    assert baseline.predict(intent_task("Mwen grangou.")).output == {"intent": "greeting"}  # no rule: first candidate
    assert baseline.predict(intent_task("Sa a se pripri.")).output == {"intent": "greeting"}  # "pri" only as a whole word
    # A matching rule whose label is not a candidate is skipped.
    assert baseline.predict(intent_task("Voye lajan an.")).output == {"intent": "greeting"}


def test_baseline_alignment_labels_each_target_word(record):
    rec = record("pron")
    rec["input"] = {"target_text": "Chen an kouri nan lari a", "attempt_text": "Chèn an tou kouri nan lari"}
    rec["reference"] = {
        "is_correct": False,
        "errors": [
            {"word_index": 0, "error_type": "mispronunciation", "expected": "Chen", "produced": "Chèn"},
            {"word_index": 2, "error_type": "insertion", "produced": "tou"},
            {"word_index": 5, "error_type": "omission", "expected": "a"},
        ],
    }
    task = parse_task(rec)
    labels = BaselineAdapter({"pronunciation_strategy": "align"}).predict(task).output["word_labels"]
    assert labels == ["mispronounced", "correct", "correct", "correct", "correct", "missing"]


def test_baseline_abstains_on_audio_only_pronunciation_tasks(record):
    rec = record("pron")
    rec["input"] = {"target_text": "Li gen ven an", "audio_uri": "audio/x.wav"}
    rec["reference"] = {"is_correct": True, "errors": []}
    prediction = BaselineAdapter({"pronunciation_strategy": "align"}).predict(parse_task(rec))
    assert prediction.status == "abstained" and "cannot process audio" in prediction.detail


def test_baseline_rejects_bad_settings():
    with pytest.raises(ValueError, match="unknown baseline setting: temperature"):
        BaselineAdapter({"temperature": 0.2})
    with pytest.raises(ValueError, match="intent_strategy must be one of"):
        BaselineAdapter({"intent_strategy": "guess"})
    with pytest.raises(ValueError, match="needs 'keyword_rules'"):
        BaselineAdapter({"intent_strategy": "keyword"})


def test_baseline_is_deterministic(pool):
    a = [BaselineAdapter(RULES["model"]).predict(t) for t in pool]
    b = [BaselineAdapter(RULES["model"]).predict(t) for t in pool]
    assert a == b


# ---- runner ----------------------------------------------------------------


def test_runner_refuses_unreviewed_data_by_default(tasks):
    with pytest.raises(UnreviewedDataError, match="3 of 3 tasks are unreviewed"):
        run_evaluation(list(tasks.values()), BaselineAdapter())


def test_runner_accepts_reviewed_data_without_the_flag(tasks):
    def approve(d):
        d["provenance"].update(review_status="human_reviewed", reviewed_by="rebecca", reviewed_at="2026-02-01")

    reviewed = [mutate(t, approve) for t in tasks.values()]
    run = run_evaluation(reviewed, BaselineAdapter())
    assert run.summary["dataset"]["contains_unreviewed"] is False
    assert not any("unreviewed" in c for c in run.summary["caveats"])


def test_runner_marks_results_on_unreviewed_data(tasks):
    run = run_evaluation(list(tasks.values()), BaselineAdapter(), ALLOW)
    assert run.summary["dataset"]["contains_unreviewed"] is True
    assert run.summary["dataset"]["by_review_status"] == {"unreviewed": 3}
    assert any("not benchmark results" in c for c in run.summary["caveats"])


def test_runner_scores_a_perfect_model_as_perfect(pool):
    run = run_evaluation(pool, CallableAdapter("oracle", "v1", perfect), ALLOW)
    metrics = run.summary["metrics"]
    assert run.summary["counts"] == {"tasks": len(pool), "ok": len(pool), "abstained": 0, "failed": 0}
    assert metrics["speech_transcription"]["wer"] == 0.0 and metrics["speech_transcription"]["cer"] == 0.0
    assert metrics["intent_classification"]["accuracy"] == 1.0 and metrics["intent_classification"]["macro_f1"] == 1.0
    assert metrics["pronunciation_evaluation"]["word_accuracy"] == 1.0


def test_runner_known_values_on_three_tasks(tasks):
    outputs = {
        tasks["asr"].task_id: {"transcript": "mwen byen mesi"},  # ref: mwen byen mèsi anpil -> 1 sub + 1 del of 4
        tasks["intent"].task_id: {"intent": "greeting"},  # ref: ask_price
        tasks["pron"].task_id: {"word_labels": ["correct", "correct", "mispronounced", "unclear"]},  # ref: c c m c
    }
    run = run_evaluation(list(tasks.values()), fixed(outputs), ALLOW)
    rows = {r["task_type"]: r["metrics"] for r in run.per_task}

    asr = rows["speech_transcription"]
    assert (asr["word_substitutions"], asr["word_deletions"], asr["word_insertions"], asr["reference_words"]) == (1, 1, 0, 4)
    assert asr["wer"] == 0.5
    assert asr["reference_chars"] == len("mwen byen mèsi anpil") and asr["cer"] == pytest.approx(7 / 20)

    assert rows["intent_classification"] == {"correct": False, "reference": "ask_price", "predicted": "greeting"}
    pron = rows["pronunciation_evaluation"]
    assert pron["word_accuracy"] == 0.75 and pron["predicted_missing_or_unclear"] == 1

    metrics = run.summary["metrics"]
    assert metrics["speech_transcription"]["wer"] == 0.5
    assert metrics["intent_classification"]["accuracy"] == 0.0
    assert metrics["pronunciation_evaluation"]["missing_or_unclear_rate"] == 0.25


def test_normalization_setting_changes_scores(tasks):
    outputs = {tasks["asr"].task_id: {"transcript": "mwen byen mesi anpil"}}
    strict = run_evaluation([tasks["asr"]], fixed(outputs), ALLOW)
    lenient = run_evaluation(
        [tasks["asr"]], fixed(outputs), EvalConfig(allow_unreviewed=True, normalization=Normalization(strip_diacritics=True))
    )
    assert strict.summary["metrics"]["speech_transcription"]["wer"] == 0.25
    assert lenient.summary["metrics"]["speech_transcription"]["wer"] == 0.0
    assert strict.summary["run_id"] != lenient.summary["run_id"]


def test_failures_are_recorded_and_counted_never_dropped(tasks):
    class Unreliable(ModelAdapter):
        name, version = "unreliable", "v0"

        def predict(self, task):
            kind = task.task_type.value
            if kind == "speech_transcription":
                raise TimeoutError("model did not respond")
            if kind == "intent_classification":
                return Prediction.ok({"intent": "book_flight"})  # not a candidate
            return {"word_labels": []}  # not a Prediction

    run = run_evaluation(list(tasks.values()), Unreliable(), ALLOW)
    assert len(run.predictions) == len(run.per_task) == 3  # one record per task
    assert run.summary["counts"] == {"tasks": 3, "ok": 0, "abstained": 0, "failed": 3}
    details = {p["task_type"]: (p["status"], p["detail"]) for p in run.predictions}
    assert details["speech_transcription"] == ("failed", "TimeoutError: model did not respond")
    assert details["intent_classification"][1].startswith("invalid output: intent 'book_flight' is not one of")
    assert details["pronunciation_evaluation"] == ("failed", "adapter returned dict, not a Prediction")

    metrics = run.summary["metrics"]
    assert metrics["speech_transcription"]["failure_rate"] == 1.0
    assert metrics["speech_transcription"]["wer"] == 1.0  # scored as an empty transcript
    assert metrics["speech_transcription"]["wer_answered_only"] is None
    assert metrics["intent_classification"]["accuracy"] == 0.0
    assert metrics["pronunciation_evaluation"]["word_accuracy"] == 0.0
    assert metrics["pronunciation_evaluation"]["missing_or_unclear_rate"] == 1.0


def test_abstentions_lower_headline_scores_but_not_answered_only_scores(record):
    def intent(task_id, label):
        rec = record("intent")
        rec.update(task_id=task_id)
        rec["reference"]["intent"] = label
        return parse_task(rec)

    a, b = intent("seed-a", "ask_price"), intent("seed-b", "greeting")
    outputs = {"seed-a": {"intent": "ask_price"}, "seed-b": Prediction.abstain("not sure")}
    metrics = run_evaluation([a, b], fixed(outputs), ALLOW).summary["metrics"]["intent_classification"]
    assert metrics["accuracy"] == 0.5 and metrics["accuracy_answered_only"] == 1.0
    assert metrics["abstention_rate"] == 0.5 and metrics["answered"] == 1 and metrics["abstained"] == 1


def test_baseline_run_on_generated_pool(pool):
    run = run_evaluation(pool, BaselineAdapter(), ALLOW)
    asr = run.summary["metrics"]["speech_transcription"]
    assert asr["abstention_rate"] == 1.0 and asr["answered"] == 0
    assert asr["tasks_without_audio"] == asr["tasks"]
    assert any("have no audio" in c for c in run.summary["caveats"])
    assert any("written attempt instead of audio" in c for c in run.summary["caveats"])
    assert set(run.summary["by_difficulty"]["intent_classification"]) <= {"easy", "medium", "hard"}


def test_task_type_filter(pool):
    config = EvalConfig.from_dict({"task_types": ["intent_classification"], "allow_unreviewed": True})
    run = run_evaluation(pool, BaselineAdapter(), config)
    assert list(run.summary["metrics"]) == ["intent_classification"]
    assert {p["task_type"] for p in run.predictions} == {"intent_classification"}


def test_eval_config_rejects_unknown_settings():
    with pytest.raises(ValueError, match="unknown config key: normalisation"):
        EvalConfig.from_dict({"normalisation": {}})
    with pytest.raises(ValueError, match="unknown normalization setting: strip_accents"):
        EvalConfig.from_dict({"normalization": {"strip_accents": True}})
    with pytest.raises(ValueError):
        EvalConfig.from_dict({"task_types": ["translation"]})


# ---- storage, versions, reproducibility ------------------------------------


def test_run_is_stored_and_reloads(pool, tmp_path):
    run = run_evaluation(pool, BaselineAdapter(RULES["model"]), ALLOW, INFO)
    out = write_run(run, tmp_path / "runs" / "r1")
    assert sorted(p.name for p in out.iterdir()) == ["metrics.json", "per_task_metrics.jsonl", "predictions.jsonl"]
    loaded = load_run(out)
    assert loaded.summary == run.summary
    assert loaded.predictions == run.predictions
    assert len(loaded.per_task) == len(pool)
    first = loaded.predictions[0]
    assert set(first) == {"task_id", "task_type", "status", "output", "detail"}


def test_run_records_model_config_and_dataset_versions(pool):
    from polyflow_eval.version import __version__

    summary = run_evaluation(pool, BaselineAdapter(RULES["model"], version="rules-v1"), ALLOW, INFO).summary
    assert summary["polyflow_eval_version"] == __version__
    assert summary["model"]["name"] == "baseline" and summary["model"]["version"] == "rules-v1"
    assert summary["model"]["config"]["intent_strategy"] == "keyword"
    assert summary["scoring"]["normalization"] == {"lowercase": True, "strip_punctuation": True, "strip_diacritics": False}
    assert summary["dataset"]["sha256"] == "0" * 64 and summary["dataset_sha256"] == "0" * 64


def test_same_inputs_give_byte_identical_files_and_run_id(pool, tmp_path):
    def run(name):
        result = run_evaluation(pool, BaselineAdapter(RULES["model"]), ALLOW, INFO)
        return write_run(result, tmp_path / name), result.summary["run_id"]

    (a, id_a), (b, id_b) = run("a"), run("b")
    assert id_a == id_b
    for name in ("predictions.jsonl", "per_task_metrics.jsonl", "metrics.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_run_id_changes_with_model_version_config_or_dataset(pool):
    def run_id(adapter, info=INFO):
        return run_evaluation(pool, adapter, ALLOW, info).summary["run_id"]

    base = run_id(BaselineAdapter())
    assert run_id(BaselineAdapter(version="other")) != base
    assert run_id(BaselineAdapter(RULES["model"])) != base
    assert run_id(BaselineAdapter(), {"path": "x", "sha256": "1" * 64}) != base


# ---- precomputed predictions -----------------------------------------------


def test_precomputed_adapter_scores_a_predictions_file(tasks, tmp_path):
    lines = [
        {"task_id": tasks["asr"].task_id, "output": {"transcript": "Mwen byen mèsi anpil"}},
        {"task_id": tasks["intent"].task_id, "status": "abstained", "detail": "low confidence"},
    ]  # nothing for the pronunciation task
    path = tmp_path / "preds.jsonl"
    path.write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in lines) + "\n", encoding="utf-8")

    adapter = PrecomputedAdapter(path, "my-model", "2026-01")
    run = run_evaluation(list(tasks.values()), adapter, ALLOW)
    by_type = {p["task_type"]: p for p in run.predictions}
    assert by_type["speech_transcription"]["status"] == "ok"
    assert by_type["intent_classification"]["status"] == "abstained"
    assert by_type["intent_classification"]["detail"] == "low confidence"
    assert by_type["pronunciation_evaluation"]["status"] == "failed"
    assert "no prediction for this task in preds.jsonl" in by_type["pronunciation_evaluation"]["detail"]
    assert run.summary["model"] == {"name": "my-model", "version": "2026-01", "config": {"predictions_file": "preds.jsonl"}}
    assert run.summary["metrics"]["speech_transcription"]["wer"] == 0.0


def test_precomputed_adapter_rejects_bad_files(tmp_path):
    path = tmp_path / "preds.jsonl"
    path.write_text('{"task_id": "a", "output": {}}\n{"task_id": "a", "output": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="more than one prediction for a"):
        PrecomputedAdapter(path, "m", "v")
    path.write_text('{"output": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1 has no task_id"):
        PrecomputedAdapter(path, "m", "v")
    with pytest.raises(ValueError, match="needs a name and a version"):
        PrecomputedAdapter(path, "m", "")


def test_callable_adapter_accepts_dict_prediction_or_none(tasks):
    task = tasks["intent"]
    assert CallableAdapter("m", "v", lambda t: {"intent": "greeting"}).predict(task).status == "ok"
    assert CallableAdapter("m", "v", lambda t: None).predict(task).status == "abstained"
    assert CallableAdapter("m", "v", lambda t: Prediction.failed("boom")).predict(task).status == "failed"


# ---- comparison ------------------------------------------------------------


def test_compare_two_configurations(pool):
    trivial = run_evaluation(pool, BaselineAdapter(version="trivial"), ALLOW, INFO)
    rules = run_evaluation(pool, BaselineAdapter(RULES["model"], version="rules"), ALLOW, INFO)
    comparison = compare_runs(trivial, rules)

    assert comparison["a"]["model"]["version"] == "trivial" and comparison["b"]["model"]["version"] == "rules"
    intent = comparison["task_types"]["intent_classification"]
    row = intent["metrics"]["accuracy"]
    assert row["a"] == trivial.summary["metrics"]["intent_classification"]["accuracy"]
    assert row["b"] == rules.summary["metrics"]["intent_classification"]["accuracy"]
    assert row["b_minus_a"] == pytest.approx(row["b"] - row["a"])
    head_to_head = intent["per_task"]
    assert head_to_head["b_better"] + head_to_head["a_better"] + head_to_head["same"] == intent["tasks"]
    # Per-task counts must agree with the accuracy difference.
    assert (head_to_head["b_better"] - head_to_head["a_better"]) / intent["tasks"] == pytest.approx(row["b_minus_a"])
    assert comparison["task_types"]["speech_transcription"]["per_task"]["same"] == comparison["task_types"]["speech_transcription"]["tasks"]
    assert any("No significance test" in c for c in comparison["caveats"])


def test_compare_run_with_itself_shows_no_difference(pool):
    run = run_evaluation(pool, BaselineAdapter(), ALLOW, INFO)
    for block in compare_runs(run, run)["task_types"].values():
        assert all(row["b_minus_a"] in (0, None) for row in block["metrics"].values())
        assert block["per_task"]["b_better"] == block["per_task"]["a_better"] == 0


def test_compare_lower_wer_counts_as_better(tasks):
    asr = tasks["asr"]
    worse = run_evaluation([asr], fixed({asr.task_id: {"transcript": "mwen"}}), ALLOW, INFO)
    better = run_evaluation([asr], fixed({asr.task_id: {"transcript": "mwen byen mèsi anpil"}}), ALLOW, INFO)
    block = compare_runs(worse, better)["task_types"]["speech_transcription"]
    assert block["per_task"] == {"score": "wer", "b_better": 1, "a_better": 0, "same": 0}
    assert block["metrics"]["wer"]["b_minus_a"] == -0.75


def test_compare_refuses_different_datasets_or_scoring(pool):
    base = run_evaluation(pool, BaselineAdapter(), ALLOW, INFO)
    fewer = run_evaluation(pool[:-1], BaselineAdapter(), ALLOW, INFO)
    other_file = run_evaluation(pool, BaselineAdapter(), ALLOW, {"path": "x", "sha256": "1" * 64})
    other_scoring = run_evaluation(
        pool, BaselineAdapter(), EvalConfig(allow_unreviewed=True, normalization=Normalization(strip_diacritics=True)), INFO
    )
    for other in (fewer, other_file):
        with pytest.raises(IncomparableRunsError, match="different datasets"):
            compare_runs(base, other)
    with pytest.raises(IncomparableRunsError, match="different scoring settings"):
        compare_runs(base, other_scoring)
