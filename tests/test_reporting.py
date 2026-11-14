import json

import pytest

from polyflow_eval.cli import main
from polyflow_eval.evaluation import load_run
from polyflow_eval.reporting import ReportError, ReportInputs, gather, render_markdown, write_report
from polyflow_eval.review import record_decision

from conftest import REPO_ROOT, SEED_PATH, dump

RULES = str(REPO_ROOT / "configs" / "baseline_rules.json")
TRIVIAL = str(REPO_ROOT / "configs" / "baseline_trivial.json")


@pytest.fixture
def pipeline(tmp_path, pool):
    """A small pipeline run: 30 generated tasks, validated, exported, evaluated twice."""
    picked = []
    for task_type in ("speech_transcription", "intent_classification", "pronunciation_evaluation"):
        picked += [t for t in pool if t.task_type.value == task_type][:10]

    class P:
        generated = dump(picked, tmp_path / "gen.jsonl")
        validation = tmp_path / "val" / "gen.validation.jsonl"
        decisions = tmp_path / "decisions.jsonl"
        export = tmp_path / "export" / "gen.jsonl"
        run_a = tmp_path / "runs" / "a"
        run_b = tmp_path / "runs" / "b"
        tasks = picked
        report_dir = tmp_path / "report"

        def build(self, *, decisions=()):
            for task, decision in decisions:
                reason = "test reason" if decision == "reject" else ""
                record_decision(self.decisions, task, decision, "test-reviewer", reason)
            common = ["--seed-data", str(SEED_PATH), "--decisions", str(self.decisions)]
            assert main(["validate", str(self.generated), "--output", str(self.validation), *common]) in (0, 1)
            assert main(["export", str(self.generated), "--output", str(self.export), "--assign-splits", *common]) == 0
            for out, config, version in ((self.run_a, TRIVIAL, "trivial"), (self.run_b, RULES, "rules")):
                assert main([
                    "evaluate", "--model", "baseline", "--dataset", str(self.export), "--config", config,
                    "--model-version", version, "--output", str(out), "--allow-unreviewed",
                ]) == 0
            return self

        def inputs(self, **overrides):
            values = dict(
                runs=[self.run_a, self.run_b], dataset=self.export, generated=self.generated,
                seed_data=SEED_PATH, validation=self.validation, decisions=self.decisions,
            )
            values.update(overrides)
            return ReportInputs(**values)

    return P()


def test_report_numbers_come_from_the_run_files(pipeline):
    p = pipeline.build()
    data = gather(p.inputs(), p.report_dir)
    for path, run in zip((p.run_a, p.run_b), data["runs"]):
        summary = load_run(path).summary
        assert run["metrics"] == summary["metrics"]
        assert run["by_difficulty"] == summary["by_difficulty"]
        assert run["counts"] == summary["counts"]
        assert run["run_id"] == summary["run_id"]
    assert data["evaluated_dataset"]["tasks"] == 30
    assert data["evaluated_dataset"]["by_task_type"] == {
        "speech_transcription": 10, "intent_classification": 10, "pronunciation_evaluation": 10,
    }
    assert data["seed_dataset"]["tasks"] == 36

    markdown = render_markdown(data)
    intent_a = data["runs"][0]["metrics"]["intent_classification"]["accuracy"]
    intent_b = data["runs"][1]["metrics"]["intent_classification"]["accuracy"]
    assert f"| accuracy | {intent_a:.3f} | {intent_b:.3f} |" in markdown


def test_report_has_every_required_section(pipeline):
    p = pipeline.build()
    markdown = render_markdown(gather(p.inputs(), p.report_dir))
    for heading in (
        "## Summary", "## Datasets", "## Generation", "## Validation", "## Human review", "## Model runs",
        "## Metrics by task type", "## Metrics by difficulty", "## Model comparison",
        "## Representative failure cases", "## Limitations", "## Reproducibility",
    ):
        assert heading in markdown


def test_review_counts_reflect_recorded_decisions(pipeline):
    p = pipeline.build(decisions=[(pipeline.tasks[0], "approve"), (pipeline.tasks[1], "reject")])
    review = gather(p.inputs(), p.report_dir)["review"]
    assert review["decisions_recorded"] == 2
    assert (review["approved"], review["approved_reviewed"], review["approved_verified"]) == (1, 1, 0)
    assert review["rejected"] == 1 and review["undecided"] == 28
    assert sum(sum(row.values()) for row in review["by_verdict"].values()) == 30


def test_no_decisions_means_zero_approved_and_says_so(pipeline):
    p = pipeline.build()
    data = gather(p.inputs(), p.report_dir)
    assert data["review"]["approved"] == 0 and data["review"]["decisions_file"] is False
    markdown = render_markdown(data)
    assert "no task has been reviewed" in markdown
    assert "These are not benchmark results" in markdown
    assert any("No human review decision has been recorded" in item for item in data["limitations"])


def test_rejected_task_is_absent_from_the_evaluated_dataset(pipeline):
    rejected = pipeline.tasks[3]
    p = pipeline.build(decisions=[(rejected, "reject")])
    data = gather(p.inputs(), p.report_dir)
    assert data["evaluated_dataset"]["tasks"] == 29
    assert data["export"]["counts"]["excluded"] == {"rejected": 1}


def test_generation_and_validation_sections_read_the_manifest_and_results(pipeline, tmp_path, seed_tasks):
    from polyflow_eval.generation import GenerationPipeline, RuleBasedGenerator, write_outputs
    from polyflow_eval.generation.pipeline import file_sha256
    from conftest import GENERATED_ON

    result = GenerationPipeline(RuleBasedGenerator(seed=4, created_at=GENERATED_ON)).run(seed_tasks, count=30)
    write_outputs(result, pipeline.generated, {
        "generator": "rule_based", "seed": 4, "count": 30, "strategies": ["contraction"], "task_types": None,
        "created_at": "2026-01-15", "seed_data": str(SEED_PATH), "seed_data_sha256": file_sha256(SEED_PATH),
    })
    p = pipeline.build()
    data = gather(p.inputs(), p.report_dir)
    generated = data["generated_dataset"]
    assert generated["config"]["seed"] == 4 and generated["report"]["generated"] == 30
    assert generated["report"]["by_strategy"] == result.report.by_strategy
    validation = data["validation"]
    assert validation["tasks"] == 30
    assert validation["by_check"]["schema"] == {"passed": 30}
    assert data["warnings"] == []


def test_failure_cases_list_wrong_answers_worst_first_and_group_abstentions(pipeline):
    p = pipeline.build()
    data = gather(p.inputs(failure_cases=2), p.report_dir)
    trivial = data["runs"][0]["failure_cases"]

    asr = trivial["speech_transcription"]
    assert asr["abstained"] == asr["tasks"] == 10 and asr["wrong"] == 0
    assert len(asr["non_answer_groups"]) == 1 and asr["non_answer_groups"][0]["count"] == 10

    pron = trivial["pronunciation_evaluation"]
    scores = [case["score"] for case in pron["wrong_examples"]]
    assert len(scores) <= 2 and scores == sorted(scores)
    for case in pron["wrong_examples"]:
        assert case["prediction"] and case["reference"] != case["prediction"]

    intent = trivial["intent_classification"]
    for case in intent["wrong_examples"]:
        assert case["prediction"] != case["reference"]
    rules = data["runs"][1]["failure_cases"]
    assert rules["intent_classification"]["imperfect"] == 0


def test_limitations_are_derived_from_the_data(pipeline):
    p = pipeline.build()
    limitations = gather(p.inputs(), p.report_dir)["limitations"]
    text = "\n".join(limitations)
    assert "30 of 30 evaluated tasks are unreviewed" in text
    assert "36 of 36 seed tasks were drafted with LLM assistance" in text
    assert "speech_transcription was not evaluated" in text
    assert "baseline rules scores a perfect accuracy on intent_classification" in text
    assert "no significance test" in text


def test_notes_are_attributed_not_mixed_into_findings(pipeline):
    p = pipeline.build()
    markdown = render_markdown(gather(p.inputs(notes=["Labels are illustrative."]), p.report_dir))
    assert "Notes from whoever ran this report:\n\n- Labels are illustrative." in markdown


def test_single_run_report(pipeline):
    p = pipeline.build()
    data = gather(p.inputs(runs=[p.run_a]), p.report_dir)
    assert data["comparisons"] == []
    assert "Only one run was supplied." in render_markdown(data)


def test_report_refuses_runs_on_another_dataset(pipeline, tmp_path):
    p = pipeline.build()
    other = dump(p.tasks[:5], tmp_path / "other.jsonl")
    with pytest.raises(ReportError, match="different dataset"):
        gather(p.inputs(dataset=other), p.report_dir)


def test_incomparable_runs_are_reported_not_hidden(pipeline, tmp_path):
    p = pipeline.build()
    filtered = tmp_path / "runs" / "intent-only"
    assert main([
        "evaluate", "--model", "baseline", "--dataset", str(p.export), "--output", str(filtered),
        "--allow-unreviewed", "--task-type", "intent_classification",
    ]) == 0
    data = gather(p.inputs(runs=[p.run_a, filtered]), p.report_dir)
    assert data["comparisons"][0]["ok"] is False
    assert "not comparable" in render_markdown(data)


def test_stale_inputs_produce_warnings(pipeline, tmp_path):
    p = pipeline.build()
    text = p.generated.read_text(encoding="utf-8")
    p.generated.write_text("\n".join(text.splitlines()[:-1]) + "\n", encoding="utf-8")  # drop one task
    data = gather(p.inputs(), p.report_dir)
    assert any("different version of the generated dataset" in w for w in data["warnings"])
    assert any("was not made from the generated dataset" in w for w in data["warnings"])


def test_missing_optional_inputs_are_reported_as_missing(pipeline, tmp_path):
    p = pipeline.build()
    data = gather(p.inputs(generated=None, seed_data=None, validation=tmp_path / "nope.jsonl"), p.report_dir)
    assert data["review"] is None and "seed_dataset" not in data
    markdown = render_markdown(data)
    assert "No validation results were supplied." in markdown or "Validation results not found" in markdown
    assert "No generation manifest was supplied." in markdown


def test_report_files_are_deterministic_and_contain_no_absolute_paths(pipeline, tmp_path):
    p = pipeline.build()
    first_md, first_json = write_report(p.inputs(), p.report_dir / "a.md")
    second_md, _ = write_report(p.inputs(), p.report_dir / "b.md")
    assert first_md.read_bytes() == second_md.read_bytes()
    assert str(tmp_path) not in first_md.read_text(encoding="utf-8")
    assert json.loads(first_json.read_text(encoding="utf-8"))["evaluated_dataset"]["tasks"] == 30


def test_report_cli(pipeline, capsys):
    p = pipeline.build()
    output = p.report_dir / "report.md"
    code = main([
        "report", "--runs", str(p.run_a), str(p.run_b), "--dataset", str(p.export),
        "--generated", str(p.generated), "--seed-data", str(SEED_PATH), "--validation", str(p.validation),
        "--decisions", str(p.decisions), "--output", str(output), "--note", "hello",
    ])
    assert code == 0 and output.exists() and output.with_suffix(".json").exists()
    assert "- hello" in output.read_text(encoding="utf-8")


def test_report_cli_errors(pipeline, tmp_path, capsys):
    p = pipeline.build()
    other = dump(p.tasks[:5], tmp_path / "other.jsonl")
    assert main(["report", "--runs", str(p.run_a), "--dataset", str(other), "--output", str(tmp_path / "r.md")]) == 1
    assert "different dataset" in capsys.readouterr().err
