"""Text normalization helpers shared by generation and validation."""

from __future__ import annotations

import unicodedata


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", kept)


def lowercase_no_punctuation(text: str) -> str:
    kept = "".join(ch if (ch.isalnum() or ch in " '") else " " for ch in text.lower())
    return " ".join(kept.split())


def normalize_for_comparison(text: str) -> str:
    """Lowercase, no punctuation, no accents, single spaces."""
    return strip_diacritics(lowercase_no_punctuation(text))
