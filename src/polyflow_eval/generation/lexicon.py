"""Small curated word lists used by the rule-based strategies.

Keyed by language tag so other languages can be added. These lists were
drafted with LLM assistance and have not been reviewed by a native speaker.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WordGroup:
    """Interchangeable words or phrases of the same category.

    All members must have the same number of words, so substitution never
    shifts word positions. ``bare_noun`` marks common nouns listed without a
    determiner: Haitian Creole determiners (a/an/la/lan/nan) change form with
    the preceding word, so such a noun is not substituted when one follows it.
    """

    members: tuple[str, ...]
    bare_noun: bool = False


LEXICON: dict[str, dict[str, WordGroup]] = {
    "ht": {
        "person_name": WordGroup(("Mari", "Jan", "Woz", "Pòl", "Jozèf")),
        "family_member": WordGroup(
            ("manman", "papa", "sè", "frè", "tonton", "matant"), bare_noun=True
        ),
        "staple_food": WordGroup(("diri", "mayi", "pwa"), bare_noun=True),
        "fruit": WordGroup(("mango", "zaboka", "zoranj", "sitwon"), bare_noun=True),
        # Places are listed with their determiner so its form is always right,
        # and split by kind so a swap stays plausible (no buying rice at church).
        "shop": WordGroup(("mache a", "boutik la", "makèt la")),
        "public_place": WordGroup(("lopital la", "lekòl la", "legliz la", "famasi a")),
        "small_number": WordGroup(("de", "twa", "kat", "senk")),
        "time_of_day": WordGroup(("maten", "apremidi", "swa")),
    }
}

# Words that are (or look like) determiners / very common function words.
DETERMINER_FORMS: dict[str, frozenset[str]] = {
    "ht": frozenset({"a", "an", "la", "lan", "nan", "yo"}),
}

# Short pronoun and marker forms and their full forms.
SHORT_TO_FULL: dict[str, dict[str, str]] = {
    "ht": {"m": "mwen", "w": "ou", "l": "li", "n": "nou", "y": "yo", "t": "te", "k": "ki"},
}

POLITENESS_SUFFIXES: dict[str, tuple[str, ...]] = {
    "ht": ("souple", "tanpri", "silvouplè"),
}
POLITENESS_PREFIXES: dict[str, tuple[str, ...]] = {
    "ht": ("Eskize m",),
}

# Agent requests: how a tool argument is written in the request when that is
# not simply the value itself ("tomorrow" is written "demen").
AGENT_SLOT_SURFACES: dict[str, dict[str, dict[str, str]]] = {
    "ht": {"day": {"today": "jodi a", "tomorrow": "demen"}},
}
# The only arguments the slot_substitution strategy swaps, and the amounts it tries.
AGENT_SLOTS: tuple[str, ...] = ("city", "day", "recipient", "amount")
AGENT_AMOUNTS: tuple[int, ...] = (20, 50, 100, 250, 500, 1000, 2000)

# Openers that a politeness frame does not fit ("Hello, how are you, please?").
GREETING_OPENERS: dict[str, tuple[str, ...]] = {
    "ht": ("bonjou", "bonswa", "alo", "sak pase"),
}
