import json
from datetime import datetime, timezone

import pytest

from polyflow_eval.export import export_tasks, write_export
from polyflow_eval.dataset import load_dataset
from polyflow_eval.review import (
    apply_approval,
    content_hash,
    current_decision,
    latest_decisions,
    load_decisions,
    record_decision,
)
from polyflow_eval.schema import ReviewStatus
from polyflow_eval.splits import family_id
from polyflow_eval.validation import Status, task_verdicts, validate_tasks

from conftest import mutate

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def decisions_path(tmp_path):
    return tmp_path / "review" / "decisions.jsonl"


def latest(path):
    return latest_decisions(load_decisions(path))


# ---- decisions -------------------------------------------------------------


def test_decision_is_saved_with_reviewer_reason_time_and_content_hash(pool, decisions_path):
    record_decision(decisions_path, pool[0], "reject", "rebecca", "Sentence is not natural.", now=NOW)
    (saved,) = load_decisions(decisions_path)  # read back from disk
    assert saved.task_id == pool[0].task_id
    assert saved.decision == "reject" and saved.level is None
    assert saved.reviewer == "rebecca" and saved.reason == "Sentence is not natural."
    assert saved.decided_at == "2026-03-01T12:00:00+00:00"
    assert saved.content_sha256 == content_hash(pool[0])


def test_decisions_file_is_append_only_and_latest_wins(pool, decisions_path):
    record_decision(decisions_path, pool[0], "reject", "rebecca", "Not sure about this.", now=NOW)
    record_decision(decisions_path, pool[1], "approve", "rebecca", now=NOW)
    record_decision(decisions_path, pool[0], "approve", "rebecca", "Checked again, fine.", now=NOW)

    assert len(load_decisions(decisions_path)) == 3  # history kept
    assert len(decisions_path.read_text(encoding="utf-8").splitlines()) == 3
    assert current_decision(pool[0], latest(decisions_path)).decision == "approve"


def test_missing_decisions_file_means_no_decisions(tmp_path):
    assert load_decisions(tmp_path / "nope.jsonl") == []
    assert load_decisions(None) == []


def test_rejection_requires_a_reason_and_every_decision_a_reviewer(pool, decisions_path):
    with pytest.raises(ValueError, match="needs a reason"):
        record_decision(decisions_path, pool[0], "reject", "rebecca", "  ")
    with pytest.raises(ValueError, match="reviewer name is required"):
        record_decision(decisions_path, pool[0], "approve", " ")
    with pytest.raises(ValueError, match="must be 'approve' or 'reject'"):
        record_decision(decisions_path, pool[0], "maybe", "rebecca")
    assert not decisions_path.exists()  # nothing was written


def test_approval_is_reviewed_unless_verified_is_requested(pool, decisions_path):
    plain = record_decision(decisions_path, pool[0], "approve", "rebecca", now=NOW)
    strong = record_decision(decisions_path, pool[1], "approve", "rebecca", verified=True, now=NOW)
    assert plain.level == "reviewed" and plain.review_status is ReviewStatus.HUMAN_REVIEWED
    assert strong.level == "verified" and strong.review_status is ReviewStatus.HUMAN_VERIFIED
    with pytest.raises(ValueError, match="only applies to approvals"):
        record_decision(decisions_path, pool[2], "reject", "rebecca", "bad", verified=True)


def test_decision_stops_applying_when_the_task_content_changes(by_strategy, decisions_path):
    task = by_strategy["orthographic_noise"]
    record_decision(decisions_path, task, "approve", "rebecca", now=NOW)
    edited = mutate(task, lambda d: d["input"].update(text=d["input"]["text"] + " wi"))
    assert current_decision(task, latest(decisions_path)) is not None
    assert current_decision(edited, latest(decisions_path)) is None


def test_apply_approval_writes_the_reviewer_into_provenance(pool, decisions_path):
    decision = record_decision(decisions_path, pool[0], "approve", "rebecca", now=NOW)
    approved = apply_approval(pool[0], decision)
    assert approved.provenance.review_status is ReviewStatus.HUMAN_REVIEWED
    assert approved.provenance.reviewed_by == "rebecca"
    assert approved.provenance.reviewed_at.isoformat() == "2026-03-01"
    assert pool[0].provenance.review_status is ReviewStatus.UNREVIEWED  # original untouched
    assert content_hash(approved) == content_hash(pool[0])


# ---- export ----------------------------------------------------------------


@pytest.fixture
def reviewed_set(pool, seed_tasks, decisions_path):
    """Ten tasks: one fails validation, one rejected, two approved, six undecided."""
    tasks = list(pool[:10])
    tasks[0] = mutate(tasks[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=["seed-missing"]))
    record_decision(decisions_path, tasks[1], "reject", "rebecca", "Unnatural.", now=NOW)
    record_decision(decisions_path, tasks[2], "approve", "rebecca", now=NOW)
    record_decision(decisions_path, tasks[3], "approve", "rebecca", verified=True, now=NOW)
    decisions = latest(decisions_path)
    results, _ = validate_tasks(tasks, seeds=seed_tasks, decisions=decisions)
    return tasks, task_verdicts(results), decisions


def test_export_drops_failed_and_rejected_and_keeps_the_rest(reviewed_set):
    tasks, verdicts, decisions = reviewed_set
    result = export_tasks(tasks, verdicts, decisions)
    assert result.excluded == {tasks[0].task_id: "validation_failed", tasks[1].task_id: "rejected"}
    assert [t.task_id for t in result.tasks] == [t.task_id for t in tasks[2:]]
    assert result.counts["excluded"] == {"validation_failed": 1, "rejected": 1}
    assert result.counts["exported_by_review_status"] == {
        "human_reviewed": 1,
        "human_verified": 1,
        "unreviewed": 6,
    }


def test_export_can_exclude_unreviewed(reviewed_set):
    tasks, verdicts, decisions = reviewed_set
    result = export_tasks(tasks, verdicts, decisions, exclude_unreviewed=True)
    assert [t.task_id for t in result.tasks] == [tasks[2].task_id, tasks[3].task_id]
    assert result.counts["excluded"] == {"validation_failed": 1, "rejected": 1, "unreviewed": 6}
    assert all(t.provenance.reviewed_by == "rebecca" for t in result.tasks)


def test_export_can_include_rejected_but_never_validation_failures(reviewed_set):
    tasks, verdicts, decisions = reviewed_set
    result = export_tasks(tasks, verdicts, decisions, include_rejected=True)
    exported_ids = {t.task_id for t in result.tasks}
    assert tasks[1].task_id in exported_ids and tasks[0].task_id not in exported_ids
    rejected = next(t for t in result.tasks if t.task_id == tasks[1].task_id)
    assert rejected.provenance.review_status is ReviewStatus.UNREVIEWED


def test_export_without_decisions_marks_nothing_as_reviewed(pool, seed_tasks):
    results, _ = validate_tasks(pool, seeds=seed_tasks, decisions={})
    result = export_tasks(pool, task_verdicts(results), {})
    assert len(result.tasks) == len(pool)
    assert result.counts["exported_by_review_status"] == {"unreviewed": len(pool)}
    assert export_tasks(pool, task_verdicts(results), {}, exclude_unreviewed=True).tasks == []


def test_exported_review_claims_pass_validation_against_the_decisions(reviewed_set, seed_tasks, tmp_path):
    tasks, verdicts, decisions = reviewed_set
    out, manifest_path = write_export(export_tasks(tasks, verdicts, decisions), tmp_path / "exp" / "out.jsonl", {"dataset": "x"})
    exported = load_dataset(out, expected_source="synthetic")
    results, _ = validate_tasks(exported, seeds=seed_tasks, decisions=decisions)
    assert [r for r in results if r.status is Status.FAILED] == []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["counts"]["exported"] == 8 and len(manifest["excluded"]) == 2


def test_export_assigns_splits_by_family(pool, seed_tasks):
    known = {s.task_id: s for s in seed_tasks}
    results, _ = validate_tasks(pool, seeds=seed_tasks, decisions={})
    result = export_tasks(pool, task_verdicts(results), {}, known=known, split_salt="0")
    assert all(t.split is not None for t in result.tasks)
    splits_per_family = {}
    for t in result.tasks:
        splits_per_family.setdefault(family_id(t, known), set()).add(t.split)
    assert all(len(s) == 1 for s in splits_per_family.values())
    assert sum(result.counts["exported_by_split"].values()) == len(pool)
