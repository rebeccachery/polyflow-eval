import builtins
import json

import pytest

from polyflow_eval.cli import main
from polyflow_eval.dataset import load_dataset
from polyflow_eval.review import load_decisions
from polyflow_eval.validation import load_results

from conftest import SEED_PATH, dump, mutate


@pytest.fixture
def workspace(tmp_path, pool):
    """A dataset of 12 generated tasks plus the paths the commands need."""

    class Workspace:
        dataset = dump(pool[:12], tmp_path / "data.jsonl")
        validation = tmp_path / "validation" / "data.validation.jsonl"
        decisions = tmp_path / "review" / "decisions.jsonl"
        export = tmp_path / "exports" / "data.jsonl"
        tasks = pool[:12]

        def common(self):
            return ["--seed-data", str(SEED_PATH), "--decisions", str(self.decisions)]

        def validate(self, *extra, dataset=None):
            return main(["validate", str(dataset or self.dataset), "--output", str(self.validation), *self.common(), *extra])

        def review(self, command, *extra):
            return main(["review", command, "--dataset", str(self.dataset), "--validation", str(self.validation), *self.common(), *extra])

        def do_export(self, *extra):
            return main(["export", str(self.dataset), "--output", str(self.export), *self.common(), *extra])

    return Workspace()


def flagged_ids(ws):
    by_task = {}
    for r in load_results(ws.validation):
        if r.status.value == "needs_review":
            by_task[r.task_id] = r
    return [t.task_id for t in ws.tasks if t.task_id in by_task]


# ---- validate --------------------------------------------------------------


def test_validate_saves_results_and_summary(workspace, capsys):
    assert workspace.validate() == 0
    results = load_results(workspace.validation)
    assert {r.task_id for r in results if r.check_name == "schema"} == {t.task_id for t in workspace.tasks}
    summary = json.loads(workspace.validation.with_name("data.validation.summary.json").read_text(encoding="utf-8"))
    assert summary["tasks"] == 12
    out = capsys.readouterr().out
    assert "Results by check" in out and "not a human review" in out


def test_validate_exits_1_and_prints_actionable_reasons(workspace, tmp_path, capsys):
    orphan = mutate(workspace.tasks[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=["seed-ht-asr-999"]))
    copy = mutate(workspace.tasks[1], lambda d: d.update(task_id="syn-copy"))
    broken = workspace.tasks[2].model_dump(mode="json")
    del broken["reference"]
    bad = dump([orphan, workspace.tasks[1], copy, json.dumps(broken)], tmp_path / "bad.jsonl")

    assert workspace.validate(dataset=bad) == 1
    out = capsys.readouterr().out
    assert f"{orphan.task_id}: [parent_exists] parent seed-ht-asr-999 is not in the seed data" in out
    assert f"syn-copy: [exact_duplicate] same input and reference as {workspace.tasks[1].task_id}" in out
    assert f"{broken['task_id']}: [schema] reference: Field required" in out


def test_validate_rules_are_configurable(workspace, tmp_path, capsys):
    assert workspace.validate("--disable", "semantic_review", "--near-duplicate-threshold", "0.95") == 0
    assert "(disabled)" in capsys.readouterr().out
    assert not [r for r in load_results(workspace.validation) if r.check_name == "semantic_review"]

    config = tmp_path / "rules.json"
    config.write_text(json.dumps({"disabled_checks": ["near_duplicate"], "severity_overrides": {"semantic_review": "info"}}))
    assert workspace.validate("--config", str(config)) == 0
    results = load_results(workspace.validation)
    assert not [r for r in results if r.check_name == "near_duplicate"]
    assert {r.severity.value for r in results if r.check_name == "semantic_review" and r.status.value == "needs_review"} == {"info"}


def test_validate_reports_bad_config_and_missing_files(workspace, tmp_path, capsys):
    config = tmp_path / "rules.json"
    config.write_text(json.dumps({"disabled_checks": ["spelling"]}))
    assert workspace.validate("--config", str(config)) == 2
    assert "unknown check: spelling" in capsys.readouterr().err
    assert workspace.validate(dataset=tmp_path / "nope.jsonl") == 2
    assert "dataset not found" in capsys.readouterr().err


def test_validate_can_run_without_seed_data(workspace, capsys):
    assert main(["validate", str(workspace.dataset), "--output", str(workspace.validation), "--no-seed-data", "--decisions", str(workspace.decisions)]) == 0
    assert "[skipped] parent_exists: no seed data supplied" in capsys.readouterr().out


# ---- review ----------------------------------------------------------------


def test_review_needs_validation_results_first(workspace, capsys):
    assert workspace.review("list") == 2
    assert "run 'polyflow-eval validate" in capsys.readouterr().err


def test_review_list_shows_flagged_tasks_with_parent_and_reason(workspace, capsys):
    workspace.validate()
    capsys.readouterr()
    assert workspace.review("list") == 0
    out = capsys.readouterr().out
    ids = flagged_ids(workspace)
    assert ids and f"{len(ids)} tasks with verdict 'needs_review'" in out
    assert all(task_id in out for task_id in ids)
    assert "parent   :" in out and "this task:" in out and "reference:" in out
    assert "[needs_review/warning] semantic_review:" in out


def test_review_show_one_task(workspace, capsys):
    workspace.validate()
    capsys.readouterr()
    assert workspace.review("show", workspace.tasks[0].task_id) == 0
    assert workspace.tasks[0].task_id in capsys.readouterr().out
    assert workspace.review("show", "syn-nope") == 1


def test_approve_and_reject_are_saved_and_survive_between_commands(workspace, capsys):
    workspace.validate()
    first, second = flagged_ids(workspace)[:2]
    assert workspace.review("approve", first, "--reviewer", "rebecca", "--reason", "Reads naturally.") == 0
    assert workspace.review("reject", second, "--reviewer", "rebecca", "--reason", "Odd word choice.") == 0

    saved = {d.task_id: d for d in load_decisions(workspace.decisions)}
    assert saved[first].decision == "approve" and saved[first].level == "reviewed"
    assert saved[second].decision == "reject" and saved[second].reason == "Odd word choice."

    capsys.readouterr()
    workspace.review("list")  # a new command run: decided tasks have left the queue
    out = capsys.readouterr().out
    assert first not in out and second not in out
    workspace.review("show", second)
    assert "decision: reject by rebecca" in capsys.readouterr().out
    workspace.review("status")
    assert "approved: 1   rejected: 1   undecided: 10" in capsys.readouterr().out


def test_reject_requires_a_reason_and_approve_a_reviewer(workspace):
    workspace.validate()
    task_id = workspace.tasks[0].task_id
    with pytest.raises(SystemExit):
        workspace.review("reject", task_id, "--reviewer", "rebecca")
    with pytest.raises(SystemExit):
        workspace.review("approve", task_id)
    assert load_decisions(workspace.decisions) == []


def test_verified_must_be_asked_for_explicitly(workspace):
    workspace.validate()
    a, b = workspace.tasks[0].task_id, workspace.tasks[1].task_id
    workspace.review("approve", a, "--reviewer", "rebecca")
    workspace.review("approve", b, "--reviewer", "rebecca", "--verified")
    levels = {d.task_id: d.level for d in load_decisions(workspace.decisions)}
    assert levels == {a: "reviewed", b: "verified"}


def test_a_task_that_failed_validation_cannot_be_approved(workspace, tmp_path, capsys):
    orphan = mutate(workspace.tasks[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=["seed-ht-asr-999"]))
    workspace.dataset = dump([orphan, workspace.tasks[1]], tmp_path / "bad.jsonl")
    assert workspace.validate() == 1
    capsys.readouterr()
    assert workspace.review("approve", orphan.task_id, "--reviewer", "rebecca") == 1
    assert "failed validation and cannot be approved" in capsys.readouterr().err
    assert workspace.review("reject", orphan.task_id, "--reviewer", "rebecca", "--reason", "No parent.") == 0


def test_interactive_review_saves_each_decision_as_it_is_made(workspace, monkeypatch, capsys):
    workspace.validate()
    ids = flagged_ids(workspace)
    assert len(ids) >= 3
    answers = iter(["a", "looks right", "x", "r", "", "wrong word", "s", "q"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))

    assert workspace.review("run", "--reviewer", "rebecca") == 0
    assert "Recorded 2 decision(s)." in capsys.readouterr().out
    saved = load_decisions(workspace.decisions)
    assert [(d.task_id, d.decision, d.reason) for d in saved] == [
        (ids[0], "approve", "looks right"),
        (ids[1], "reject", "wrong word"),
    ]


def test_interactive_review_stops_cleanly_at_end_of_input(workspace, monkeypatch):
    workspace.validate()

    def no_input(prompt=""):
        raise EOFError

    monkeypatch.setattr(builtins, "input", no_input)
    assert workspace.review("run", "--reviewer", "rebecca") == 0
    assert load_decisions(workspace.decisions) == []


# ---- export ----------------------------------------------------------------


def test_export_applies_decisions(workspace, capsys):
    workspace.validate()
    approve_id, reject_id = flagged_ids(workspace)[:2]
    workspace.review("approve", approve_id, "--reviewer", "rebecca")
    workspace.review("reject", reject_id, "--reviewer", "rebecca", "--reason", "Odd.")
    capsys.readouterr()

    assert workspace.do_export() == 0
    exported = {t.task_id: t for t in load_dataset(workspace.export)}
    assert len(exported) == 11 and reject_id not in exported
    assert exported[approve_id].provenance.review_status.value == "human_reviewed"
    assert exported[approve_id].provenance.reviewed_by == "rebecca"
    assert sum(t.provenance.review_status.value == "unreviewed" for t in exported.values()) == 10
    assert "excluded, rejected: 1" in capsys.readouterr().out

    assert workspace.do_export("--exclude-unreviewed") == 0
    assert [t.task_id for t in load_dataset(workspace.export)] == [approve_id]

    assert workspace.do_export("--include-rejected") == 0
    assert len(load_dataset(workspace.export)) == 12


def test_export_with_no_decisions_never_marks_anything_reviewed(workspace):
    assert workspace.do_export() == 0
    exported = load_dataset(workspace.export)
    assert len(exported) == 12
    assert {t.provenance.review_status.value for t in exported} == {"unreviewed"}
    assert workspace.do_export("--exclude-unreviewed") == 0
    assert workspace.export.read_text(encoding="utf-8") == ""


def test_export_assign_splits_and_result_revalidates(workspace, capsys):
    assert workspace.do_export("--assign-splits") == 0
    exported = load_dataset(workspace.export)
    assert all(t.split is not None for t in exported)
    assert "Exported by split" in capsys.readouterr().out
    manifest = json.loads(workspace.export.with_suffix(".export.json").read_text(encoding="utf-8"))
    assert manifest["post_export_failures"] == 0 and manifest["assign_splits"] is True
    # The exported file passes validation, including the split leakage check.
    assert main(["validate", str(workspace.export), "--output", str(workspace.validation), *workspace.common()]) == 0
    leakage = [r for r in load_results(workspace.validation) if r.check_name == "split_leakage"]
    assert len(leakage) == 12 and {r.status.value for r in leakage} == {"passed"}
