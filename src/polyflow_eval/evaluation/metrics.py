"""Evaluation metrics.

All functions here are pure: same inputs, same outputs, no randomness.

Conventions used throughout:

- Error rates are *corpus-level*: errors are summed over all tasks and divided
  by the summed reference length. This is the standard way to report WER and
  is not the same as averaging per-task rates.
- A task the model did not answer (abstained or failed) still counts. It is
  scored as an empty transcript, a wrong label, or all words "unclear".
  "Answered only" variants are reported separately by the runner.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Optional, Sequence

from polyflow_eval.schema import PronunciationEvaluationTask, tokenize_words
from polyflow_eval.text import strip_diacritics

# --------------------------------------------------------------------------
# Text normalization
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Normalization:
    """How text is cleaned before WER/CER.

    Accents are kept by default because they distinguish words in Haitian
    Creole (``pe`` / ``pè``). Apostrophes are always kept.
    """

    lowercase: bool = True
    strip_punctuation: bool = True
    strip_diacritics: bool = False

    def apply(self, text: str) -> str:
        # Models may write "è" as "e" + a combining accent; compare one form.
        text = unicodedata.normalize("NFC", text)
        if self.lowercase:
            text = text.lower()
        if self.strip_punctuation:
            text = "".join(ch if (ch.isalnum() or ch in " '") else " " for ch in text)
        if self.strip_diacritics:
            text = strip_diacritics(text)
        return " ".join(text.split())

    def to_dict(self) -> dict:
        return {
            "lowercase": self.lowercase,
            "strip_punctuation": self.strip_punctuation,
            "strip_diacritics": self.strip_diacritics,
        }


# --------------------------------------------------------------------------
# Edit distance with alignment
# --------------------------------------------------------------------------

MATCH, SUBSTITUTE, DELETE, INSERT = "match", "substitute", "delete", "insert"


def align(reference: Sequence, hypothesis: Sequence) -> list[tuple[str, Optional[int], Optional[int]]]:
    """Minimum-edit alignment of two sequences (Levenshtein).

    Returns operations ``(op, reference_index, hypothesis_index)`` in order.
    ``delete`` means a reference item is missing from the hypothesis;
    ``insert`` means the hypothesis has an extra item. When several
    alignments have the same cost, match/substitute is preferred, then
    delete, then insert, so the result is deterministic.
    """
    n, m = len(reference), len(hypothesis)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diagonal = cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])
            cost[i][j] = min(diagonal, cost[i - 1][j] + 1, cost[i][j - 1] + 1)

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            same = reference[i - 1] == hypothesis[j - 1]
            ops.append((MATCH if same else SUBSTITUTE, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append((DELETE, i - 1, None))
            i -= 1
        else:
            ops.append((INSERT, None, j - 1))
            j -= 1
    ops.reverse()
    return ops


@dataclass(frozen=True)
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_length: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> Optional[float]:
        """errors / reference length. None if the reference is empty.

        Can exceed 1.0 when the hypothesis has many insertions.
        """
        if self.reference_length == 0:
            return None
        return self.errors / self.reference_length

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_length + other.reference_length,
        )


def edit_counts(reference: Sequence, hypothesis: Sequence) -> EditCounts:
    ops = [op for op, _, _ in align(reference, hypothesis)]
    return EditCounts(
        substitutions=ops.count(SUBSTITUTE),
        deletions=ops.count(DELETE),
        insertions=ops.count(INSERT),
        reference_length=len(reference),
    )


def word_edit_counts(reference: str, hypothesis: str, normalization: Normalization = Normalization()) -> EditCounts:
    """Word-level counts for WER."""
    return edit_counts(normalization.apply(reference).split(), normalization.apply(hypothesis).split())


def char_edit_counts(reference: str, hypothesis: str, normalization: Normalization = Normalization()) -> EditCounts:
    """Character-level counts for CER. Single spaces between words count as characters."""
    return edit_counts(list(normalization.apply(reference)), list(normalization.apply(hypothesis)))


def word_error_rate(reference: str, hypothesis: str, normalization: Normalization = Normalization()) -> Optional[float]:
    return word_edit_counts(reference, hypothesis, normalization).rate


def char_error_rate(reference: str, hypothesis: str, normalization: Normalization = Normalization()) -> Optional[float]:
    return char_edit_counts(reference, hypothesis, normalization).rate


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def classification_report(pairs: Sequence[tuple[str, Optional[str]]]) -> dict:
    """Accuracy and per-label / macro precision, recall and F1.

    ``pairs`` is ``(reference_label, predicted_label)``; a prediction of
    ``None`` means the model gave no answer. It counts as a miss for the
    reference label (lowering recall and accuracy) and as a prediction for no
    label.

    Macro averages are unweighted means over every label that appears in the
    references or the predictions. A ratio with a zero denominator is 0.0;
    ``undefined_precision`` lists the labels where that happened because the
    label was never predicted.
    """
    labels = sorted({ref for ref, _ in pairs} | {pred for _, pred in pairs if pred is not None})
    per_label = {}
    for label in labels:
        tp = sum(1 for ref, pred in pairs if ref == label and pred == label)
        fp = sum(1 for ref, pred in pairs if ref != label and pred == label)
        fn = sum(1 for ref, pred in pairs if ref == label and pred != label)
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall) if precision + recall else 0.0,
            "support": tp + fn,
            "predicted": tp + fp,
        }
    count = len(labels)
    return {
        "accuracy": _ratio(sum(1 for ref, pred in pairs if ref == pred), len(pairs)),
        "macro_precision": sum(v["precision"] for v in per_label.values()) / count if count else 0.0,
        "macro_recall": sum(v["recall"] for v in per_label.values()) / count if count else 0.0,
        "macro_f1": sum(v["f1"] for v in per_label.values()) / count if count else 0.0,
        "labels": count,
        "undefined_precision": [label for label, v in per_label.items() if v["predicted"] == 0],
        "per_label": per_label,
    }


# --------------------------------------------------------------------------
# Pronunciation: word-level labels
# --------------------------------------------------------------------------

WORD_CORRECT = "correct"
WORD_MISPRONOUNCED = "mispronounced"
WORD_MISSING = "missing"
WORD_UNCLEAR = "unclear"  # the model could not judge this word
WORD_LABELS = (WORD_CORRECT, WORD_MISPRONOUNCED, WORD_MISSING, WORD_UNCLEAR)


def target_word_count(task: PronunciationEvaluationTask) -> int:
    return len(tokenize_words(task.input.target_text))


def reference_word_labels(task: PronunciationEvaluationTask) -> list[str]:
    """One label per target word, derived from the reference errors.

    Inserted words are not attached to any target word, so they do not appear
    here; word-level metrics do not measure insertion detection.
    """
    labels = [WORD_CORRECT] * target_word_count(task)
    for error in task.reference.errors:
        kind = error.error_type.value
        if kind == "mispronunciation":
            labels[error.word_index] = WORD_MISPRONOUNCED
        elif kind == "omission":
            labels[error.word_index] = WORD_MISSING
    return labels


@dataclass(frozen=True)
class WordLabelCounts:
    words: int = 0
    matching: int = 0  # predicted label equals reference label
    predicted_missing_or_unclear: int = 0
    reference_missing: int = 0

    def __add__(self, other: "WordLabelCounts") -> "WordLabelCounts":
        return WordLabelCounts(
            self.words + other.words,
            self.matching + other.matching,
            self.predicted_missing_or_unclear + other.predicted_missing_or_unclear,
            self.reference_missing + other.reference_missing,
        )

    @property
    def word_accuracy(self) -> Optional[float]:
        return self.matching / self.words if self.words else None

    @property
    def missing_or_unclear_rate(self) -> Optional[float]:
        return self.predicted_missing_or_unclear / self.words if self.words else None


def word_label_counts(reference: Sequence[str], predicted: Optional[Sequence[str]]) -> WordLabelCounts:
    """Compare predicted word labels with reference labels.

    ``predicted=None`` (no answer) is treated as every word being "unclear".
    "unclear" never matches a reference label.
    """
    if predicted is None:
        predicted = [WORD_UNCLEAR] * len(reference)
    if len(predicted) != len(reference):
        raise ValueError("predicted and reference labels must have the same length")
    return WordLabelCounts(
        words=len(reference),
        matching=sum(1 for r, p in zip(reference, predicted) if r == p),
        predicted_missing_or_unclear=sum(1 for p in predicted if p in (WORD_MISSING, WORD_UNCLEAR)),
        reference_missing=sum(1 for r in reference if r == WORD_MISSING),
    )
