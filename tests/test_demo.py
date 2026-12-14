"""The one-command demo, and the committed example report it produces."""

import pytest

from polyflow_eval.cli import main
from polyflow_eval.cli_report import DEMO_MARKER

from conftest import REPO_ROOT

EXAMPLE_REPORT = REPO_ROOT / "examples" / "demo_report.md"


@pytest.fixture
def in_repo(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)  # the demo uses repository-relative paths, like `make demo`


def test_demo_runs_end_to_end_and_matches_the_committed_example(in_repo, tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["demo", "--output", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert stdout.count("$ polyflow-eval ") == 7  # every step prints its equivalent command

    for path in (
        "synthetic/ht_synthetic_v0.jsonl", "validation/ht_synthetic_v0.validation.jsonl",
        "export/ht_synthetic_v0.jsonl", "runs/baseline-trivial/metrics.json",
        "runs/baseline-rules/predictions.jsonl", "comparison.json", "report.md", "report.json",
    ):
        assert (out / path).exists(), path
    assert not (out / "review" / "decisions.jsonl").exists()  # the demo records no review decisions

    generated = (out / "synthetic" / "ht_synthetic_v0.jsonl").read_bytes()
    assert generated == (REPO_ROOT / "data" / "synthetic" / "ht_synthetic_v0.jsonl").read_bytes()
    assert (out / "report.md").read_text(encoding="utf-8") == EXAMPLE_REPORT.read_text(encoding="utf-8"), (
        "examples/demo_report.md is out of date; run `make regenerate`"
    )


def test_demo_replaces_its_own_folder_but_never_another(in_repo, tmp_path, capsys):
    out = tmp_path / "demo"
    out.mkdir()
    (out / "keep.txt").write_text("not a demo folder")
    assert main(["demo", "--output", str(out)]) == 2
    assert "was not made by 'polyflow-eval demo'" in capsys.readouterr().err
    assert (out / "keep.txt").exists()

    fresh = tmp_path / "fresh"
    assert main(["demo", "--output", str(fresh)]) == 0
    (fresh / "stale.txt").write_text("from an earlier run")
    assert main(["demo", "--output", str(fresh)]) == 0
    assert (fresh / DEMO_MARKER).exists() and not (fresh / "stale.txt").exists()


def test_demo_explains_how_to_run_it_from_elsewhere(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["demo"]) == 2
    assert "run from the repository root" in capsys.readouterr().err


def test_example_report_states_it_is_not_a_benchmark_result():
    text = EXAMPLE_REPORT.read_text(encoding="utf-8")
    assert "These are not benchmark results." in text
    assert "no task has been reviewed" in text


def test_docs_example_report_excerpt_is_copied_verbatim():
    readme = (REPO_ROOT / "docs" / "pipeline.md").read_text(encoding="utf-8")
    excerpt = readme.split("<!-- example-report:start -->")[1].split("<!-- example-report:end -->")[0]
    report_lines = set(EXAMPLE_REPORT.read_text(encoding="utf-8").splitlines())
    copied = [line for line in excerpt.splitlines() if line.strip() and not line.startswith("From **")]
    assert len(copied) > 10
    missing = [line for line in copied if line not in report_lines]
    assert missing == [], "docs/pipeline.md excerpt differs from examples/demo_report.md; copy it again"
