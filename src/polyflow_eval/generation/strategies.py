"""Rule-based generation strategies.

A strategy lists every variation it can make of a seed task. Listing is
deterministic and uses no randomness; the generator decides which to keep.
Each strategy states a ``claim`` about its output. Claims are expectations
that a human reviewer still has to confirm.
"""

from __future__ import annotations

import re

from polyflow_eval.generation.base import (
    REFERENCE_RECOMPUTED,
    SAME_LABEL_EXPECTED,
    SAME_MEANING_EXPECTED,
    Variation,
    get_text,
    text_change,
)
from polyflow_eval.generation.lexicon import (
    DETERMINER_FORMS,
    GREETING_OPENERS,
    LEXICON,
    POLITENESS_PREFIXES,
    POLITENESS_SUFFIXES,
    SHORT_TO_FULL,
)
from polyflow_eval.text import lowercase_no_punctuation as _lowercase_no_punctuation
from polyflow_eval.text import strip_diacritics as _strip_diacritics
from polyflow_eval.schema import (
    BaseTask,
    Difficulty,
    IntentClassificationTask,
    PronunciationEvaluationTask,
)


class Strategy:
    name: str = ""
    claim: str = ""

    def applies_to(self, task: BaseTask) -> bool:
        raise NotImplementedError

    def variations(self, task: BaseTask) -> list[Variation]:
        raise NotImplementedError


def _word(pattern: str) -> str:
    """Regex matching ``pattern`` as whole word(s)."""
    return rf"(?<![\w']){re.escape(pattern)}(?![\w'])"


# --------------------------------------------------------------------------
# contraction: full <-> short pronoun and marker forms
# --------------------------------------------------------------------------

_NASAL_ENDINGS = ("an", "en", "on")
_VOWELS = "aeiouèò"


class ContractionStrategy(Strategy):
    """Swap full and short forms, e.g. ``n ap ale`` <-> ``nou ap ale``."""

    name = "contraction"
    claim = SAME_MEANING_EXPECTED

    def applies_to(self, task):
        return get_text(task) is not None and task.language in SHORT_TO_FULL

    def variations(self, task):
        text = get_text(task)
        out = []
        expanded = self._expand(text, SHORT_TO_FULL[task.language])
        if expanded != text:
            out.append(Variation(text_change(task, expanded), {"operation": "expand_short_forms"}))
        if task.language == "ht":
            contracted = self._contract_mwen(text)
            if contracted != text:
                out.append(Variation(text_change(task, contracted), {"operation": "contract_mwen"}))
        return out

    @staticmethod
    def _expand(text: str, short_to_full: dict[str, str]) -> str:
        letters = "".join(short_to_full)
        pattern = rf"(?<![\w'])([{letters}{letters.upper()}])(?![\w'])"

        def repl(match: re.Match) -> str:
            short = match.group(1)
            full = short_to_full[short.lower()]
            return full.capitalize() if short.isupper() else full

        return re.sub(pattern, repl, text)

    @staticmethod
    def _contract_mwen(text: str) -> str:
        # Sentence-initial subject: "Mwen bezwen ..." -> "M bezwen ..."
        text = re.sub(r"^Mwen(?= \w)", "M", text)

        # After a word ending in a vowel sound: "manman mwen" -> "manman m"
        def repl(match: re.Match) -> str:
            prev = match.group(1).lower()
            if prev[-1] in _VOWELS or prev.endswith(_NASAL_ENDINGS):
                return f"{match.group(1)} m"
            return match.group(0)

        return re.sub(r"(\w+) mwen(?![\w'])", repl, text)


# --------------------------------------------------------------------------
# politeness_frame: template around a question
# --------------------------------------------------------------------------


class PolitenessFrameStrategy(Strategy):
    """Wrap a single question in a polite frame, e.g. ``..., souple?``."""

    name = "politeness_frame"
    claim = SAME_MEANING_EXPECTED

    def applies_to(self, task):
        text = get_text(task)
        if text is None or task.language not in POLITENESS_SUFFIXES:
            return False
        if text.lower().startswith(GREETING_OPENERS.get(task.language, ())):
            return False
        return text.endswith("?") and sum(text.count(c) for c in "?.!") == 1

    def variations(self, task):
        text = get_text(task)
        lang = task.language
        frames = POLITENESS_SUFFIXES[lang] + POLITENESS_PREFIXES.get(lang, ())
        if any(re.search(_word(f), text, re.IGNORECASE) for f in frames):
            return []  # already has a politeness marker

        out = []
        for frame in POLITENESS_SUFFIXES[lang]:
            new_text = f"{text[:-1]}, {frame}?"
            out.append(Variation(text_change(task, new_text), {"frame": f"…, {frame}?"}))

        names = LEXICON.get(lang, {}).get("person_name")
        first_word = re.match(r"\w+", text)
        starts_with_name = bool(names and first_word and first_word.group(0) in names.members)
        if not starts_with_name:
            for frame in POLITENESS_PREFIXES.get(lang, ()):
                new_text = f"{frame}, {text[0].lower()}{text[1:]}"
                out.append(Variation(text_change(task, new_text), {"frame": f"{frame}, …"}))
        return out


# --------------------------------------------------------------------------
# orthographic_noise: informal typing, raises difficulty one level
# --------------------------------------------------------------------------

_HARDER = {Difficulty.EASY: Difficulty.MEDIUM, Difficulty.MEDIUM: Difficulty.HARD}


class OrthographicNoiseStrategy(Strategy):
    """Rewrite intent text the way people informally type it.

    Difficulty is raised one level on the assumption that noisier input is
    harder. That assumption has not been measured.
    """

    name = "orthographic_noise"
    claim = SAME_MEANING_EXPECTED
    _operations = (
        ("lowercase_no_punctuation", _lowercase_no_punctuation),
        ("no_diacritics", _strip_diacritics),
        ("lowercase_no_punctuation_no_diacritics", lambda t: _strip_diacritics(_lowercase_no_punctuation(t))),
    )

    def applies_to(self, task):
        return isinstance(task, IntentClassificationTask)

    def variations(self, task):
        text = task.input.text
        new_difficulty = _HARDER.get(task.difficulty, task.difficulty)
        out = []
        for operation, func in self._operations:
            new_text = func(text)
            if not new_text or new_text == text:
                continue
            changes = text_change(task, new_text)
            changes["difficulty"] = new_difficulty.value
            params = {
                "operation": operation,
                "difficulty_from": task.difficulty.value,
                "difficulty_to": new_difficulty.value,
            }
            out.append(Variation(changes, params))
        return out


# --------------------------------------------------------------------------
# lexical_substitution: swap one word for another of the same category
# --------------------------------------------------------------------------


class LexicalSubstitutionStrategy(Strategy):
    """Replace one word or phrase with another from the same lexicon group.

    The meaning changes on purpose. For intent tasks the label is expected to
    stay the same because the replacement is the same kind of thing.
    """

    name = "lexical_substitution"
    claim = SAME_LABEL_EXPECTED

    def applies_to(self, task):
        return get_text(task) is not None and task.language in LEXICON

    def variations(self, task):
        text = get_text(task)
        determiners = DETERMINER_FORMS.get(task.language, frozenset())
        out = []
        for group_name, group in LEXICON[task.language].items():
            for member in group.members:
                # Match the listed form, or its capitalized form at sentence start.
                for form in dict.fromkeys((member, member[0].upper() + member[1:])):
                    for match in re.finditer(_word(form), text):
                        if group.bare_noun and self._next_word(text, match.end()) in determiners:
                            continue
                        for alt in group.members:
                            if alt == member or re.search(_word(alt), text, re.IGNORECASE):
                                continue
                            replacement = alt[0].upper() + alt[1:] if form != member else alt
                            new_text = text[: match.start()] + replacement + text[match.end() :]
                            params = {"group": group_name, "replaced": form, "with": replacement}
                            out.append(Variation(text_change(task, new_text), params))
        return out

    @staticmethod
    def _next_word(text: str, pos: int) -> str:
        match = re.match(r"\s+(\w+)", text[pos:])
        return match.group(1).lower() if match else ""


# --------------------------------------------------------------------------
# Pronunciation strategies: change the attempt and recompute the reference
# --------------------------------------------------------------------------


def _split_punctuation(token: str) -> tuple[str, str, str]:
    match = re.match(r"^(\W*)(.*?)(\W*)$", token)
    return match.group(1), match.group(2), match.group(3)


def _error_sort_key(error: dict) -> tuple[int, int]:
    # An insertion at position i comes before an error on word i itself.
    return (error["word_index"], 0 if error["error_type"] == "insertion" else 1)


def render_attempt(target_text: str, errors: list[dict]) -> str:
    """Write out the attempt that results from applying ``errors`` to the target."""
    words = target_text.split()
    on_word = {e["word_index"]: e for e in errors if e["error_type"] != "insertion"}
    inserted: dict[int, list[str]] = {}
    for e in errors:
        if e["error_type"] == "insertion":
            inserted.setdefault(e["word_index"], []).append(e["produced"])

    out: list[str] = []
    for i, word in enumerate(words):
        out.extend(inserted.get(i, []))
        error = on_word.get(i)
        if error is None:
            out.append(word)
        elif error["error_type"] == "mispronunciation":
            lead, _, trail = _split_punctuation(word)
            out.append(f"{lead}{error['produced']}{trail}")
        # omission: the word is left out
    out.extend(inserted.get(len(words), []))
    return " ".join(out)


def _pron_changes(task: PronunciationEvaluationTask, errors: list[dict]) -> dict:
    errors = sorted(errors, key=_error_sort_key)
    return {
        "input": {
            "target_text": task.input.target_text,
            "attempt_text": render_attempt(task.input.target_text, errors),
            "audio_uri": None,  # a different attempt: the parent's audio no longer applies
        },
        "reference": {"is_correct": not errors, "errors": errors},
    }


def _errors_as_dicts(task: PronunciationEvaluationTask) -> list[dict]:
    return [e.model_dump(mode="json", exclude_none=True) for e in task.reference.errors]


class ErrorRemovalStrategy(Strategy):
    """Correct the learner's attempt: all errors at once, or one at a time."""

    name = "error_removal"
    claim = REFERENCE_RECOMPUTED

    def applies_to(self, task):
        return (
            isinstance(task, PronunciationEvaluationTask)
            and task.input.attempt_text is not None
            and bool(task.reference.errors)
        )

    def variations(self, task):
        errors = _errors_as_dicts(task)
        out = [Variation(_pron_changes(task, []), {"removed": "all", "errors_left": 0})]
        if len(errors) > 1:
            for i, removed in enumerate(errors):
                remaining = errors[:i] + errors[i + 1 :]
                params = {
                    "removed": f"{removed['error_type']} at word {removed['word_index']}",
                    "errors_left": len(remaining),
                }
                out.append(Variation(_pron_changes(task, remaining), params))
        return out


def _ending(old: str, new: str):
    return lambda w: w[: -len(old)] + new if w.lower().endswith(old) else None


def _first(old: str, new: str):
    return lambda w: w.replace(old, new, 1) if old in w else None


# Vowel confusions used to simulate a learner error. They are plausible
# English-speaker errors, not a validated model of learner speech.
VOWEL_CONFUSIONS = {
    "ht": (
        ("denasalize_en", _ending("en", "èn")),
        ("denasalize_on", _ending("on", "òn")),
        ("denasalize_an", _ending("an", "àn")),
        ("ou_as_o", _first("ou", "o")),
        ("open_o_as_closed", _first("ò", "o")),
        ("open_e_as_closed", _first("è", "e")),
    )
}


class ErrorInjectionStrategy(Strategy):
    """Add one simulated vowel error to a word the learner had said correctly."""

    name = "error_injection"
    claim = REFERENCE_RECOMPUTED

    def applies_to(self, task):
        return (
            isinstance(task, PronunciationEvaluationTask)
            and task.input.attempt_text is not None
            and task.language in VOWEL_CONFUSIONS
        )

    def variations(self, task):
        errors = _errors_as_dicts(task)
        taken = {e["word_index"] for e in errors if e["error_type"] != "insertion"}
        skip = DETERMINER_FORMS.get(task.language, frozenset())
        out = []
        for i, token in enumerate(task.input.target_text.split()):
            _, word, _ = _split_punctuation(token)
            if i in taken or len(word) < 3 or word.lower() in skip:
                continue
            for rule_name, rule in VOWEL_CONFUSIONS[task.language]:
                produced = rule(word)
                if produced is None or produced == word:
                    continue
                new_error = {
                    "word_index": i,
                    "error_type": "mispronunciation",
                    "expected": word,
                    "produced": produced,
                }
                params = {"confusion": rule_name, "word_index": i, "errors_total": len(errors) + 1}
                out.append(Variation(_pron_changes(task, errors + [new_error]), params))
        return out


# Canonical order. The generator always applies strategies in this order, so
# the order they are named in a config or on the command line does not matter.
ALL_STRATEGIES: tuple[Strategy, ...] = (
    ContractionStrategy(),
    PolitenessFrameStrategy(),
    OrthographicNoiseStrategy(),
    LexicalSubstitutionStrategy(),
    ErrorRemovalStrategy(),
    ErrorInjectionStrategy(),
)
STRATEGY_NAMES: tuple[str, ...] = tuple(s.name for s in ALL_STRATEGIES)
