"""Checks on the checked-in seed dataset itself."""

from collections import Counter

import pytest

from polyflow_eval.dataset import load_dataset
from polyflow_eval.schema import DataSource, Difficulty, ReviewStatus, TaskType

from conftest import SEED_PATH


@pytest.fixture(scope="module")
def seed():
    return load_dataset(SEED_PATH, expected_source="seed")


def test_seed_has_at_least_30_tasks(seed):
    assert len(seed) >= 30


def test_seed_task_ids_are_unique(seed):
    assert len({t.task_id for t in seed}) == len(seed)


def test_seed_is_haitian_creole(seed):
    assert {t.language for t in seed} == {"ht"}


def test_seed_covers_every_task_type_and_difficulty(seed):
    cells = Counter((t.task_type, t.difficulty) for t in seed)
    # Agent tasks have their own seed file (ht_agent_seed_v0.jsonl, see test_agent.py).
    for task_type in set(TaskType) - {TaskType.AGENT_TOOL_USE}:
        for difficulty in Difficulty:
            assert cells[(task_type, difficulty)] >= 1, (task_type, difficulty)


def test_seed_provenance_is_seed_only(seed):
    assert {t.provenance.source for t in seed} == {DataSource.SEED}
    assert all(t.provenance.generator is None for t in seed)


def test_seed_review_claims_are_backed_by_a_reviewer(seed):
    # The schema enforces this per record; this test states the dataset-level
    # guarantee: nothing is marked reviewed/verified without a named reviewer.
    for task in seed:
        if task.provenance.review_status is not ReviewStatus.UNREVIEWED:
            assert task.provenance.reviewed_by and task.provenance.reviewed_at


def test_seed_references_are_not_duplicated_within_a_task_type(seed):
    texts = Counter()
    for t in seed:
        if t.task_type is TaskType.SPEECH_TRANSCRIPTION:
            texts[("asr", t.reference.transcript)] += 1
        elif t.task_type is TaskType.INTENT_CLASSIFICATION:
            texts[("intent", t.input.text)] += 1
        else:
            texts[("pron", t.input.target_text, t.input.attempt_text)] += 1
    assert [key for key, count in texts.items() if count > 1] == []
