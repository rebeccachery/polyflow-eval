import json
import unicodedata

import pytest
from pydantic import ValidationError

from polyflow_eval.schema import (
    IntentClassificationTask,
    PronunciationEvaluationTask,
    SpeechTranscriptionTask,
    TaskType,
    parse_task,
    tokenize_words,
)


def assert_invalid(rec: dict, match: str) -> None:
    """The record must fail validation with a message containing ``match``."""
    with pytest.raises(ValidationError) as excinfo:
        parse_task(json.dumps(rec, ensure_ascii=False))
    assert match in str(excinfo.value)


# ---- valid records ---------------------------------------------------------


@pytest.mark.parametrize(
    "kind, cls, task_type",
    [
        ("asr", SpeechTranscriptionTask, TaskType.SPEECH_TRANSCRIPTION),
        ("intent", IntentClassificationTask, TaskType.INTENT_CLASSIFICATION),
        ("pron", PronunciationEvaluationTask, TaskType.PRONUNCIATION_EVALUATION),
    ],
)
def test_valid_record_parses_to_its_task_class(record, kind, cls, task_type):
    task = parse_task(json.dumps(record(kind), ensure_ascii=False))
    assert isinstance(task, cls)
    assert task.task_type is task_type


def test_parse_task_accepts_dict(record):
    assert parse_task(record("asr")).task_id == "seed-test-asr-001"


def test_json_round_trip(record):
    task = parse_task(record("pron"))
    assert parse_task(task.model_dump_json()) == task


# ---- envelope --------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["task_id", "task_type", "language", "input", "reference", "difficulty", "provenance"],
)
def test_required_field_missing(record, field):
    rec = record("asr")
    del rec[field]
    with pytest.raises(ValidationError):
        parse_task(json.dumps(rec))


def test_unknown_task_type_lists_valid_types(record):
    rec = record("asr")
    rec["task_type"] = "translation"
    assert_invalid(rec, "speech_transcription")


def test_unknown_top_level_field_rejected(record):
    rec = record("asr")
    rec["notes"] = "typo field"
    assert_invalid(rec, "Extra inputs are not permitted")


def test_invalid_difficulty(record):
    rec = record("asr")
    rec["difficulty"] = "impossible"
    assert_invalid(rec, "difficulty")


@pytest.mark.parametrize("bad_id", ["Seed-ASR-1", "seed asr 1", "seed_asr_1", "seed--asr", ""])
def test_malformed_task_id(record, bad_id):
    rec = record("asr")
    rec["task_id"] = bad_id
    assert_invalid(rec, "task_id")


@pytest.mark.parametrize("bad_lang", ["Haitian Creole", "HT", "h", ""])
def test_malformed_language(record, bad_lang):
    rec = record("asr")
    rec["language"] = bad_lang
    assert_invalid(rec, "language")


def test_metadata_rejects_nested_objects(record):
    rec = record("asr")
    rec["metadata"] = {"nested": {"a": 1}}
    assert_invalid(rec, "metadata")


def test_no_silent_type_coercion_from_json(record):
    rec = record("pron")
    rec["reference"]["errors"][0]["word_index"] = "2"
    assert_invalid(rec, "word_index")


# ---- text fields -----------------------------------------------------------


@pytest.mark.parametrize("bad_text", ["", "   ", " Bonjou", "Bonjou "])
def test_text_must_be_non_empty_and_trimmed(record, bad_text):
    rec = record("asr")
    rec["reference"]["transcript"] = bad_text
    assert_invalid(rec, "transcript")


def test_text_must_be_nfc_normalized(record):
    rec = record("asr")
    rec["reference"]["transcript"] = unicodedata.normalize("NFD", "Mèsi anpil")
    assert_invalid(rec, "NFC")


# ---- provenance ------------------------------------------------------------


def test_seed_id_must_use_seed_prefix(record):
    rec = record("asr")
    rec["task_id"] = "syn-test-asr-001"
    assert_invalid(rec, "must start with 'seed-'")


def test_synthetic_requires_generator(record):
    rec = record("asr")
    rec["task_id"] = "syn-test-asr-001"
    rec["provenance"]["source"] = "synthetic"
    assert_invalid(rec, "must record a 'generator'")


def test_synthetic_with_generator_is_valid(record):
    rec = record("asr")
    rec["task_id"] = "syn-test-asr-001"
    rec["provenance"].update(
        source="synthetic",
        authoring="programmatic",
        generator={
            "name": "template",
            "version": "0.1",
            "seed": 7,
            "parent_task_ids": ["seed-test-asr-001"],
        },
    )
    task = parse_task(json.dumps(rec))
    assert task.provenance.generator.parent_task_ids == ["seed-test-asr-001"]


def test_seed_must_not_have_generator(record):
    rec = record("asr")
    rec["provenance"]["generator"] = {"name": "template", "version": "0.1"}
    assert_invalid(rec, "must not have a 'generator'")


@pytest.mark.parametrize("status", ["human_reviewed", "human_verified"])
def test_reviewed_status_requires_reviewer(record, status):
    rec = record("asr")
    rec["provenance"]["review_status"] = status
    assert_invalid(rec, "requires 'reviewed_by' and 'reviewed_at'")


def test_reviewed_status_with_reviewer_is_valid(record):
    rec = record("asr")
    rec["provenance"].update(
        review_status="human_verified", reviewed_by="reviewer-1", reviewed_at="2026-02-01"
    )
    assert parse_task(json.dumps(rec)).provenance.reviewed_by == "reviewer-1"


def test_unreviewed_must_not_name_a_reviewer(record):
    rec = record("asr")
    rec["provenance"].update(reviewed_by="reviewer-1", reviewed_at="2026-02-01")
    assert_invalid(rec, "review_status is 'unreviewed'")


def test_review_cannot_predate_creation(record):
    rec = record("asr")
    rec["provenance"].update(
        review_status="human_reviewed", reviewed_by="reviewer-1", reviewed_at="2025-12-31"
    )
    assert_invalid(rec, "cannot be earlier")


def test_invalid_date(record):
    rec = record("asr")
    rec["provenance"]["created_at"] = "last Tuesday"
    assert_invalid(rec, "created_at")


# ---- speech_transcription --------------------------------------------------


def test_has_audio_reflects_audio_uri(record):
    rec = record("asr")
    assert parse_task(rec).has_audio is False
    rec["input"] = {"audio_uri": "audio/a.wav", "duration_seconds": 2.5}
    assert parse_task(rec).has_audio is True
    assert parse_task(record("intent")).has_audio is None


def test_duration_without_audio_rejected(record):
    rec = record("asr")
    rec["input"] = {"audio_uri": None, "duration_seconds": 2.5}
    assert_invalid(rec, "duration_seconds")


def test_wrong_reference_shape_for_task_type(record):
    rec = record("asr")
    rec["reference"] = {"intent": "greeting"}
    assert_invalid(rec, "transcript")


# ---- intent_classification -------------------------------------------------


def test_intent_reference_must_be_a_candidate(record):
    rec = record("intent")
    rec["reference"]["intent"] = "weather_query"
    assert_invalid(rec, "is not one of")


def test_intent_candidates_must_be_unique(record):
    rec = record("intent")
    rec["input"]["candidate_intents"] = ["ask_price", "ask_price"]
    assert_invalid(rec, "duplicates")


def test_intent_needs_at_least_two_candidates(record):
    rec = record("intent")
    rec["input"]["candidate_intents"] = ["ask_price"]
    assert_invalid(rec, "candidate_intents")


def test_intent_label_format(record):
    rec = record("intent")
    rec["input"]["candidate_intents"] = ["Ask Price", "greeting"]
    assert_invalid(rec, "candidate_intents")


# ---- pronunciation_evaluation ----------------------------------------------


def test_tokenize_words():
    assert tokenize_words("Bonjou, kijan ou ye?") == ["bonjou", "kijan", "ou", "ye"]


def test_pron_needs_attempt_text_or_audio(record):
    rec = record("pron")
    rec["input"] = {"target_text": "Li gen ven an"}
    assert_invalid(rec, "at least one of")


def test_pron_correct_flag_with_errors(record):
    rec = record("pron")
    rec["reference"]["is_correct"] = True
    assert_invalid(rec, "'is_correct' is true but 'errors' is not empty")


def test_pron_incorrect_flag_without_errors(record):
    rec = record("pron")
    rec["reference"]["errors"] = []
    assert_invalid(rec, "'is_correct' is false but 'errors' is empty")


def test_pron_error_index_out_of_range(record):
    rec = record("pron")
    rec["reference"]["errors"][0]["word_index"] = 9
    assert_invalid(rec, "out of range")


def test_pron_expected_must_match_target_word(record):
    rec = record("pron")
    rec["reference"]["errors"][0]["word_index"] = 1  # target word 1 is "gen", not "ven"
    assert_invalid(rec, "the target word there is 'gen'")


def test_pron_errors_must_explain_attempt(record):
    rec = record("pron")
    rec["input"]["attempt_text"] = "Li gen ven"  # says nothing about the dropped "an"
    assert_invalid(rec, "do not explain input.attempt_text")


def test_pron_correct_attempt_must_equal_target(record):
    rec = record("pron")
    rec["reference"] = {"is_correct": True, "errors": []}
    assert_invalid(rec, "do not explain input.attempt_text")


def test_pron_omission_and_insertion(record):
    rec = record("pron")
    rec["input"] = {"target_text": "Mwen pral lakay la", "attempt_text": "Mwen pral nan lakay"}
    rec["reference"]["errors"] = [
        {"word_index": 2, "error_type": "insertion", "produced": "nan"},
        {"word_index": 3, "error_type": "omission", "expected": "la"},
    ]
    assert len(parse_task(rec).reference.errors) == 2


@pytest.mark.parametrize(
    "error",
    [
        {"word_index": 2, "error_type": "mispronunciation", "expected": "ven"},
        {"word_index": 2, "error_type": "mispronunciation", "expected": "ven", "produced": "ven"},
        {"word_index": 2, "error_type": "omission", "expected": "ven", "produced": "vèn"},
        {"word_index": 2, "error_type": "insertion", "expected": "ven", "produced": "vèn"},
    ],
)
def test_pron_error_fields_must_match_error_type(record, error):
    rec = record("pron")
    rec["reference"]["errors"] = [error]
    with pytest.raises(ValidationError):
        parse_task(rec)


def test_pron_errors_must_be_ordered(record):
    rec = record("pron")
    rec["input"]["attempt_text"] = "Lu gen vèn an"
    rec["reference"]["errors"].append(
        {"word_index": 0, "error_type": "mispronunciation", "expected": "Li", "produced": "Lu"}
    )
    assert_invalid(rec, "ordered by 'word_index'")
