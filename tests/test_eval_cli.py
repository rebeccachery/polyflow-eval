import json

import pytest

from polyflow_eval.cli import main
from polyflow_eval.review import record_decision
from polyflow_eval.evaluation import load_run

from conftest import REPO_ROOT, SEED_PATH, dump

RULES = str(REPO_ROOT / "configs" / "baseline_rules.json")
TRIVIAL = str(REPO_ROOT / "configs" / "baseline_trivial.json")


@pytest.fixture
def mixed(pool):
    """Thirty generated tasks: ten of each task type."""
    picked = []
    for task_type in ("speech_transcription", "intent_classification", "pronunciation_evaluation"):
        picked += [t for t in pool if t.task_type.value == task_type][:10]
    return picked


@pytest.fixture
def dataset(tmp_path, mixed):
    return dump(mixed, tmp_path / "data.jsonl")


def evaluate(dataset, out, *extra):
    return main(["evaluate", "--model", "baseline", "--dataset", str(dataset), "--output", str(out), *extra])


def test_evaluate_refuses_unreviewed_data_and_writes_nothing(dataset, tmp_path, capsys):
    out = tmp_path / "run"
    assert evaluate(dataset, out) == 1
    assert "30 of 30 tasks are unreviewed" in capsys.readouterr().err
    assert not out.exists()


def test_evaluate_baseline_stores_predictions_and_metrics(dataset, tmp_path, capsys):
    out = tmp_path / "run"
    assert evaluate(dataset, out, "--allow-unreviewed") == 0
    run = load_run(out)
    assert len(run.predictions) == 30 and len(run.per_task) == 30
    assert run.summary["model"]["name"] == "baseline"
    stdout = capsys.readouterr().out
    assert "Predictions:" in stdout and "Caveats" in stdout and "not benchmark results" in stdout


def test_evaluate_on_an_approved_export_needs_no_flag(tmp_path, pool, capsys):
    """The intended path: validate -> review -> export --exclude-unreviewed -> evaluate."""
    data = dump(pool[:6], tmp_path / "data.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    for task in pool[:4]:
        record_decision(decisions, task, "approve", "test-reviewer")
    exported = tmp_path / "approved.jsonl"
    common = ["--seed-data", str(SEED_PATH), "--decisions", str(decisions)]
    assert main(["export", str(data), "--output", str(exported), "--exclude-unreviewed", *common]) == 0

    assert evaluate(exported, tmp_path / "run") == 0
    summary = load_run(tmp_path / "run").summary
    assert summary["dataset"]["tasks"] == 4
    assert summary["dataset"]["by_review_status"] == {"human_reviewed": 4}
    assert summary["dataset"]["contains_unreviewed"] is False


def test_evaluate_options(dataset, tmp_path):
    out = tmp_path / "run"
    code = evaluate(
        dataset, out, "--allow-unreviewed", "--config", RULES, "--model-version", "rules-v1",
        "--task-type", "intent_classification",
    )
    assert code == 0
    summary = load_run(out).summary
    assert summary["model"]["version"] == "rules-v1"
    assert summary["model"]["config"]["intent_strategy"] == "keyword"
    assert summary["scoring"]["task_types"] == ["intent_classification"]
    assert list(summary["metrics"]) == ["intent_classification"]
    assert summary["dataset"]["path"] == str(dataset) and len(summary["dataset"]["sha256"]) == 64


def test_evaluate_is_reproducible(dataset, tmp_path):
    evaluate(dataset, tmp_path / "a", "--allow-unreviewed", "--config", RULES)
    evaluate(dataset, tmp_path / "b", "--allow-unreviewed", "--config", RULES)
    for name in ("predictions.jsonl", "per_task_metrics.jsonl", "metrics.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_evaluate_precomputed_reports_failed_predictions(dataset, tmp_path, mixed, capsys):
    intent = next(t for t in mixed if t.task_type.value == "intent_classification")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps({"task_id": intent.task_id, "output": {"intent": intent.reference.intent}}) + "\n")
    out = tmp_path / "run"
    code = main([
        "evaluate", "--model", "precomputed", "--predictions", str(preds), "--model-name", "my-model",
        "--model-version", "2026-01", "--dataset", str(dataset), "--output", str(out), "--allow-unreviewed",
    ])
    assert code == 0
    run = load_run(out)
    assert run.summary["counts"] == {"tasks": 30, "ok": 1, "abstained": 0, "failed": 29}
    assert run.summary["model"]["name"] == "my-model" and run.summary["model"]["version"] == "2026-01"
    stdout = capsys.readouterr().out
    assert "Failed predictions (29), each counted as a wrong answer" in stdout
    assert "no prediction for this task in preds.jsonl" in stdout


def test_evaluate_setup_errors(dataset, tmp_path, capsys):
    assert main(["evaluate", "--model", "precomputed", "--dataset", str(dataset)]) == 2
    assert "needs --predictions FILE and --model-version" in capsys.readouterr().err
    assert main(["evaluate", "--model", "baseline", "--dataset", str(tmp_path / "nope.jsonl")]) == 2
    assert "dataset not found" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"model": {"intent_strategy": "guess"}}))
    assert evaluate(dataset, tmp_path / "run", "--config", str(bad)) == 2
    assert "intent_strategy must be one of" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["evaluate", "--model", "gpt"])


def test_compare_two_runs(dataset, tmp_path, capsys):
    evaluate(dataset, tmp_path / "a", "--allow-unreviewed", "--config", TRIVIAL, "--model-version", "trivial")
    evaluate(dataset, tmp_path / "b", "--allow-unreviewed", "--config", RULES, "--model-version", "rules")
    capsys.readouterr()
    saved = tmp_path / "out" / "comparison.json"
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--output", str(saved)]) == 0
    stdout = capsys.readouterr().out
    assert "A: baseline trivial" in stdout and "B: baseline rules" in stdout
    assert "B - A" in stdout and "No significance test" in stdout
    comparison = json.loads(saved.read_text(encoding="utf-8"))
    assert set(comparison["task_types"]) <= {"speech_transcription", "intent_classification", "pronunciation_evaluation"}


def test_compare_refuses_runs_on_different_data(dataset, tmp_path, mixed, capsys):
    other = dump(mixed[:20], tmp_path / "other.jsonl")
    evaluate(dataset, tmp_path / "a", "--allow-unreviewed")
    evaluate(other, tmp_path / "b", "--allow-unreviewed")
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 1
    assert "cannot be compared" in capsys.readouterr().err
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "missing")]) == 2
