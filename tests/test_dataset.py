import pytest

from polyflow_eval.dataset import (
    DatasetValidationError,
    filter_tasks,
    load_dataset,
    summarize,
    validate_dataset,
)
from polyflow_eval.schema import Difficulty, TaskType


@pytest.fixture
def tasks(record, write_jsonl):
    return load_dataset(write_jsonl([record("asr"), record("intent"), record("pron")]))


# ---- loading ---------------------------------------------------------------


def test_load_valid_dataset(tasks):
    assert [t.task_id for t in tasks] == [
        "seed-test-asr-001",
        "seed-test-intent-001",
        "seed-test-pron-001",
    ]


def test_blank_lines_are_ignored(record, write_jsonl):
    path = write_jsonl([record("asr"), "", "   ", record("intent")])
    assert len(load_dataset(path)) == 2


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.jsonl")


def test_invalid_record_error_names_line_task_and_field(record, write_jsonl):
    bad = record("intent")
    bad["reference"]["intent"] = "Not A Label"
    path = write_jsonl([record("asr"), bad])

    with pytest.raises(DatasetValidationError) as excinfo:
        load_dataset(path)

    err = excinfo.value.errors[0]
    assert err.line == 2
    assert err.task_id == "seed-test-intent-001"
    assert err.field == "reference.intent"
    assert "line 2 (task_id=seed-test-intent-001): reference.intent:" in str(excinfo.value)


def test_all_errors_are_collected(record, write_jsonl):
    bad_asr = record("asr")
    del bad_asr["reference"]
    bad_asr["difficulty"] = "extreme"
    bad_intent = record("intent")
    bad_intent["language"] = "Kreyòl"

    _, errors = validate_dataset(write_jsonl([bad_asr, bad_intent]))

    assert {(e.line, e.field) for e in errors} == {
        (1, "reference"),
        (1, "difficulty"),
        (2, "language"),
    }


def test_invalid_json_line_reported(record, write_jsonl):
    _, errors = validate_dataset(write_jsonl([record("asr"), '{"task_id": "seed-x", ']))
    assert len(errors) == 1
    assert errors[0].line == 2
    assert "invalid JSON" in errors[0].message


def test_non_object_line_reported(write_jsonl):
    _, errors = validate_dataset(write_jsonl(["[1, 2, 3]"]))
    assert errors[0].message == "must be a JSON object"


def test_unknown_or_missing_task_type_is_readable(record, write_jsonl):
    unknown = record("asr")
    unknown["task_type"] = "translation"
    missing = record("intent")
    del missing["task_type"]

    _, errors = validate_dataset(write_jsonl([unknown, missing]))

    assert [e.field for e in errors] == ["task_type", "task_type"]
    assert errors[0].message.startswith("unknown task type 'translation'; expected one of:")
    assert "speech_transcription" in errors[0].message
    assert errors[1].message.startswith("missing or not a string")


def test_cross_field_error_is_readable(record, write_jsonl):
    bad = record("asr")
    bad["task_id"] = "syn-test-asr-001"
    _, errors = validate_dataset(write_jsonl([bad]))
    assert errors[0].field == "(record)"
    assert errors[0].message.startswith("task_id 'syn-test-asr-001' must start with 'seed-'")


def test_duplicate_task_ids_rejected(record, write_jsonl):
    path = write_jsonl([record("asr"), record("intent"), record("asr")])
    tasks, errors = validate_dataset(path)
    assert len(tasks) == 2
    assert len(errors) == 1
    assert errors[0].line == 3
    assert "duplicate task_id (first seen on line 1)" in errors[0].message


def test_expected_source_guard(record, write_jsonl):
    path = write_jsonl([record("asr")])
    assert len(load_dataset(path, expected_source="seed")) == 1
    with pytest.raises(ValueError, match="expected only 'synthetic' tasks"):
        load_dataset(path, expected_source="synthetic")


# ---- filtering -------------------------------------------------------------


def test_filter_by_task_type_string_or_enum(tasks):
    by_str = filter_tasks(tasks, task_type="intent_classification")
    by_enum = filter_tasks(tasks, task_type=TaskType.INTENT_CLASSIFICATION)
    assert [t.task_id for t in by_str] == ["seed-test-intent-001"]
    assert by_str == by_enum


def test_filter_accepts_multiple_values(tasks):
    result = filter_tasks(tasks, difficulty=["easy", Difficulty.HARD])
    assert {t.difficulty for t in result} == {Difficulty.EASY, Difficulty.HARD}


def test_filters_combine_with_and(tasks):
    assert filter_tasks(tasks, task_type="speech_transcription", difficulty="hard") == []
    assert len(filter_tasks(tasks, task_type="speech_transcription", difficulty="easy")) == 1


def test_filter_by_language_source_and_review_status(tasks):
    assert len(filter_tasks(tasks, language="ht")) == 3
    assert filter_tasks(tasks, language="fr") == []
    assert len(filter_tasks(tasks, source="seed", review_status="unreviewed")) == 3
    assert filter_tasks(tasks, source="synthetic") == []
    assert filter_tasks(tasks, review_status="human_verified") == []


def test_no_filters_returns_everything(tasks):
    assert filter_tasks(tasks) == tasks


def test_unknown_filter_value_raises(tasks):
    with pytest.raises(ValueError):
        filter_tasks(tasks, difficulty="impossible")


# ---- summary ---------------------------------------------------------------


def test_summarize_counts(tasks):
    summary = summarize(tasks)
    assert summary["total"] == 3
    assert summary["by_task_type"] == {
        "speech_transcription": 1,
        "intent_classification": 1,
        "pronunciation_evaluation": 1,
    }
    assert summary["by_difficulty"] == {"easy": 1, "medium": 1, "hard": 1}
    assert summary["by_task_type_and_difficulty"]["pronunciation_evaluation"] == {"hard": 1}
    assert summary["by_source"] == {"seed": 3}
    assert summary["by_review_status"] == {"unreviewed": 3}
    assert summary["audio"] == {"audio_based_tasks": 2, "with_audio": 0}


def test_summarize_empty():
    assert summarize([])["total"] == 0
