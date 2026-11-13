import copy
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = REPO_ROOT / "data" / "seed" / "ht_seed_v0.jsonl"

_PROVENANCE = {
    "source": "seed",
    "authoring": "human",
    "created_by": "test",
    "created_at": "2026-01-01",
    "review_status": "unreviewed",
}

_RECORDS = {
    "asr": {
        "task_id": "seed-test-asr-001",
        "task_type": "speech_transcription",
        "language": "ht",
        "input": {"audio_uri": None},
        "reference": {"transcript": "Bonjou, kijan ou ye?"},
        "difficulty": "easy",
        "metadata": {"domain": "greetings"},
        "provenance": _PROVENANCE,
    },
    "intent": {
        "task_id": "seed-test-intent-001",
        "task_type": "intent_classification",
        "language": "ht",
        "input": {"text": "Konbyen sa koute?", "candidate_intents": ["greeting", "ask_price"]},
        "reference": {"intent": "ask_price"},
        "difficulty": "medium",
        "metadata": {},
        "provenance": _PROVENANCE,
    },
    "pron": {
        "task_id": "seed-test-pron-001",
        "task_type": "pronunciation_evaluation",
        "language": "ht",
        "input": {"target_text": "Li gen ven an", "attempt_text": "Li gen vèn an"},
        "reference": {
            "is_correct": False,
            "errors": [
                {
                    "word_index": 2,
                    "error_type": "mispronunciation",
                    "expected": "ven",
                    "produced": "vèn",
                }
            ],
        },
        "difficulty": "hard",
        "metadata": {},
        "provenance": _PROVENANCE,
    },
}


@pytest.fixture
def record():
    """Factory returning a fresh, valid record dict: record("asr" | "intent" | "pron")."""

    def make(kind: str) -> dict:
        return copy.deepcopy(_RECORDS[kind])

    return make


@pytest.fixture
def write_jsonl(tmp_path):
    """Factory writing records (dicts or raw strings) to a temp JSONL file."""

    def write(records, name="data.jsonl") -> Path:
        path = tmp_path / name
        lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in records]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return write


# ---- helpers shared by the quality-control tests ---------------------------

from datetime import date  # noqa: E402

from polyflow_eval.dataset import load_dataset  # noqa: E402
from polyflow_eval.generation import RuleBasedGenerator  # noqa: E402
from polyflow_eval.schema import parse_task  # noqa: E402

GENERATED_ON = date(2026, 1, 15)


@pytest.fixture(scope="session")
def seed_tasks():
    return load_dataset(SEED_PATH, expected_source="seed")


@pytest.fixture(scope="session")
def pool(seed_tasks):
    """Every variation the rule-based generator can make from the seed set."""
    gen = RuleBasedGenerator(created_at=GENERATED_ON)
    return [task for seed in seed_tasks for task in gen.generate(seed, 1000)]


@pytest.fixture(scope="session")
def by_strategy(pool):
    """First generated task for each strategy name."""
    first = {}
    for task in pool:
        first.setdefault(task.provenance.generator.strategy, task)
    return first


def mutate(task, change):
    """Copy of a task with ``change(dict)`` applied, re-validated by the schema."""
    data = task.model_dump(mode="json")
    change(data)
    return parse_task(data)


def dump(tasks, path):
    """Write tasks (or raw strings) to a JSONL file and return the path."""
    lines = [t if isinstance(t, str) else json.dumps(t.model_dump(mode="json"), ensure_ascii=False) for t in tasks]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
