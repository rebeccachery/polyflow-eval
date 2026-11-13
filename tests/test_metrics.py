"""Metrics checked against small examples worked out by hand."""

import pytest

from polyflow_eval.evaluation.metrics import (
    DELETE,
    INSERT,
    MATCH,
    SUBSTITUTE,
    EditCounts,
    Normalization,
    align,
    char_edit_counts,
    char_error_rate,
    classification_report,
    edit_counts,
    reference_word_labels,
    word_edit_counts,
    word_error_rate,
    word_label_counts,
)
from polyflow_eval.schema import parse_task

REF = "the cat sat on the mat"


# ---- edit distance and alignment -------------------------------------------


@pytest.mark.parametrize(
    "hyp, subs, dels, ins",
    [
        (REF, 0, 0, 0),
        ("the cat sat on mat", 0, 1, 0),  # one word dropped
        ("the cat sits on the mat", 1, 0, 0),  # one word wrong
        ("oh the cat sat on the mat", 0, 0, 1),  # one word added
        ("oh the dog sat on mat", 1, 1, 1),  # one of each
        ("", 0, 6, 0),  # nothing recognized
    ],
)
def test_word_edit_counts_known_examples(hyp, subs, dels, ins):
    counts = word_edit_counts(REF, hyp)
    assert (counts.substitutions, counts.deletions, counts.insertions) == (subs, dels, ins)
    assert counts.reference_length == 6
    assert counts.rate == pytest.approx((subs + dels + ins) / 6)


def test_wer_values():
    assert word_error_rate(REF, REF) == 0.0
    assert word_error_rate(REF, "the cat sat on mat") == pytest.approx(1 / 6)
    assert word_error_rate(REF, "") == 1.0
    assert word_error_rate("a b c d", "a x c d e") == 0.5  # 1 substitution + 1 insertion over 4


def test_wer_can_exceed_one():
    assert word_error_rate("wi", "wi wi wi wi") == 3.0


def test_wer_is_not_symmetric():
    assert word_error_rate("a b", "a b c d") == 1.0  # 2 insertions / 2
    assert word_error_rate("a b c d", "a b") == 0.5  # 2 deletions / 4


def test_cer_known_examples():
    kitten = char_edit_counts("kitten", "sitting")  # the classic: 2 substitutions + 1 insertion
    assert (kitten.substitutions, kitten.deletions, kitten.insertions) == (2, 0, 1)
    assert char_error_rate("kitten", "sitting") == 0.5
    assert char_error_rate("abc", "abd") == pytest.approx(1 / 3)
    assert char_error_rate("abc", "") == 1.0


def test_cer_counts_single_spaces_as_characters():
    counts = char_edit_counts("a b", "ab")
    assert counts.reference_length == 3 and counts.deletions == 1
    assert char_edit_counts("a   b", "a b").errors == 0  # runs of spaces collapse first


def test_alignment_operations_in_order():
    ops = align(["a", "b", "c"], ["a", "x", "c", "d"])
    assert [op for op, _, _ in ops] == [MATCH, SUBSTITUTE, MATCH, INSERT]
    assert ops[1] == (SUBSTITUTE, 1, 1) and ops[3] == (INSERT, None, 3)
    assert [op for op, _, _ in align(["a", "b"], ["b"])] == [DELETE, MATCH]
    assert align([], []) == []


def test_edit_counts_on_empty_reference():
    counts = edit_counts([], ["a"])
    assert counts.insertions == 1 and counts.rate is None  # undefined, not zero


def test_corpus_level_rate_sums_errors_not_rates():
    short = word_edit_counts("a b", "a x")  # 1 error / 2 words = 0.5
    long = word_edit_counts("a b c d e f g h", "a b c d e f g h")  # 0 / 8
    total = short + long
    assert total == EditCounts(substitutions=1, reference_length=10)
    assert total.rate == 0.1  # not the mean of 0.5 and 0.0


# ---- normalization ---------------------------------------------------------


def test_default_normalization_ignores_case_and_punctuation():
    assert Normalization().apply("  Bonjou,  kijan ou ye?! ") == "bonjou kijan ou ye"
    assert word_error_rate("Bonjou, kijan ou ye?", "bonjou kijan ou ye") == 0.0
    assert char_error_rate("Bonjou, kijan ou ye?", "bonjou kijan ou ye") == 0.0


def test_accents_count_by_default_and_can_be_ignored():
    assert word_error_rate("Li pè", "Li pe") == 0.5
    assert char_error_rate("pè", "pe") == 0.5
    assert word_error_rate("Li pè", "Li pe", Normalization(strip_diacritics=True)) == 0.0


def test_normalization_can_be_switched_off():
    raw = Normalization(lowercase=False, strip_punctuation=False)
    assert word_error_rate("Bonjou, Mari.", "bonjou mari", raw) == 1.0
    assert word_error_rate("Bonjou, Mari.", "bonjou mari") == 0.0


def test_apostrophes_are_kept():
    assert Normalization().apply("M'ap vini.") == "m'ap vini"


# ---- classification --------------------------------------------------------


def test_classification_report_known_example():
    refs = ["a", "a", "a", "b", "b", "c"]
    preds = ["a", "a", "b", "b", "c", "c"]
    report = classification_report(list(zip(refs, preds)))

    assert report["accuracy"] == pytest.approx(4 / 6)
    a, b, c = (report["per_label"][k] for k in "abc")
    assert (a["precision"], a["recall"], a["f1"]) == pytest.approx((1.0, 2 / 3, 0.8))
    assert (b["precision"], b["recall"], b["f1"]) == pytest.approx((0.5, 0.5, 0.5))
    assert (c["precision"], c["recall"], c["f1"]) == pytest.approx((0.5, 1.0, 2 / 3))
    assert (a["support"], b["support"], c["support"]) == (3, 2, 1)
    assert (a["predicted"], b["predicted"], c["predicted"]) == (2, 2, 2)
    assert report["macro_precision"] == pytest.approx(2 / 3)
    assert report["macro_recall"] == pytest.approx((2 / 3 + 0.5 + 1.0) / 3)
    assert report["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)


def test_perfect_and_all_wrong_classification():
    perfect = classification_report([("a", "a"), ("b", "b")])
    assert perfect["accuracy"] == perfect["macro_precision"] == perfect["macro_recall"] == perfect["macro_f1"] == 1.0
    wrong = classification_report([("a", "b"), ("b", "a")])
    assert wrong["accuracy"] == wrong["macro_f1"] == 0.0


def test_constant_prediction_gives_low_macro_scores():
    # Always answering "a" on a balanced 4-label set: 25% accuracy, but macro
    # precision is only 0.25 / 4 because three labels are never predicted.
    report = classification_report([("a", "a"), ("b", "a"), ("c", "a"), ("d", "a")])
    assert report["accuracy"] == 0.25
    assert report["macro_recall"] == 0.25
    assert report["macro_precision"] == pytest.approx(0.0625)
    assert report["macro_f1"] == pytest.approx(0.1)  # F1 for "a" is 0.4, others 0
    assert report["undefined_precision"] == ["b", "c", "d"]


def test_missing_answer_counts_as_a_miss_not_as_a_prediction():
    report = classification_report([("a", "a"), ("b", None)])
    assert report["accuracy"] == 0.5
    assert report["per_label"]["b"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1, "predicted": 0}
    assert report["per_label"]["a"]["precision"] == 1.0
    assert report["labels"] == 2 and report["macro_recall"] == 0.5


def test_label_only_seen_in_predictions_is_included():
    report = classification_report([("a", "z"), ("a", "a")])
    assert report["per_label"]["z"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0, "predicted": 1}
    assert report["macro_precision"] == 0.5


def test_empty_classification_report():
    assert classification_report([])["accuracy"] == 0.0


# ---- pronunciation word labels ---------------------------------------------


def _pron_task(record, target, attempt, errors):
    rec = record("pron")
    rec["input"] = {"target_text": target, "attempt_text": attempt}
    rec["reference"] = {"is_correct": not errors, "errors": errors}
    return parse_task(rec)


def test_reference_word_labels_from_errors(record):
    task = _pron_task(
        record,
        "Chen an kouri nan lari a",
        "Chèn an tou kouri nan lari",
        [
            {"word_index": 0, "error_type": "mispronunciation", "expected": "Chen", "produced": "Chèn"},
            {"word_index": 2, "error_type": "insertion", "produced": "tou"},
            {"word_index": 5, "error_type": "omission", "expected": "a"},
        ],
    )
    # The inserted word has no target word, so it does not appear.
    assert reference_word_labels(task) == ["mispronounced", "correct", "correct", "correct", "correct", "missing"]


def test_word_label_counts_known_example():
    reference = ["correct", "mispronounced", "correct", "missing"]
    predicted = ["correct", "correct", "unclear", "missing"]
    counts = word_label_counts(reference, predicted)
    assert (counts.words, counts.matching) == (4, 2)
    assert counts.word_accuracy == 0.5
    assert counts.predicted_missing_or_unclear == 2 and counts.missing_or_unclear_rate == 0.5
    assert counts.reference_missing == 1


def test_no_answer_is_scored_as_all_words_unclear():
    counts = word_label_counts(["correct", "mispronounced"], None)
    assert counts.word_accuracy == 0.0 and counts.missing_or_unclear_rate == 1.0


def test_word_label_counts_add_up_across_tasks():
    total = word_label_counts(["correct"] * 2, ["correct"] * 2) + word_label_counts(["correct"] * 8, ["mispronounced"] * 8)
    assert total.word_accuracy == 0.2  # 2 of 10 words, not the mean of 1.0 and 0.0


def test_word_label_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        word_label_counts(["correct"], ["correct", "correct"])
