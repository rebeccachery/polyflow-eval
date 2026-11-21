"""Train/dev/test assignment with no shared speakers and no shared sentences.

Read-speech corpora often have the same sentence read by several people,
and the same person reading many sentences. A random split then puts a test
speaker's voice, or a test sentence's text, into training, and test scores
come out better than they should (leakage).

Method, in two steps:

1. **Speakers.** All utterances of one speaker go to one split. Speakers are
   put in a fixed pseudo-random order (a hash of their ID and ``salt``) and
   assigned to test until test reaches its target size, then to dev, then
   the rest to train. A speaker only goes to test or dev if it fits within
   110% of that split's target, so one speaker with many recordings cannot
   fill a held-out split alone; such speakers go to train. Items marked
   ``held_out_ok=False`` (for example non-native speakers) also go to train. Utterances with no speaker ID are grouped by sentence
   instead, so their speakers are *not* guaranteed to be separate; the
   report says how many such utterances there are.
2. **Sentences.** If a sentence still occurs in more than one split, it is
   kept only in the most held-out one (test, then dev, then train) and its
   utterances in the other splits are dropped. Test is never reduced to fix
   an overlap; train is.

Sentences are compared after lowercasing and removing punctuation and
accents, so "Bonjou!" and "bonjou" count as the same sentence.

When every speaker reads the same prompts, step 2 removes almost all of
train. ``drop_shared_sentences=False`` skips it: speakers stay separate, but
the same sentence may then appear in train and test (a model can learn the
prompt texts), and the report counts how often.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from polyflow_eval.schema import Split
from polyflow_eval.text import normalize_for_comparison

DEFAULT_RATIOS = {Split.TRAIN: 0.8, Split.DEV: 0.1, Split.TEST: 0.1}
# Most held-out first: an overlap is resolved in favour of the earlier split.
PRIORITY = (Split.TEST, Split.DEV, Split.TRAIN)


@dataclass(frozen=True)
class SplitItem:
    item_id: str
    text: str
    speaker_id: Optional[str] = None
    held_out_ok: bool = True  # False: may only be used for training


OVERFILL = 1.1  # a held-out split may exceed its target by at most 10%


@dataclass
class SplitResult:
    assignment: dict[str, Split]  # kept items only
    dropped: dict[str, str]  # item_id -> reason
    report: dict = field(default_factory=dict)


def sentence_key(text: str) -> str:
    return normalize_for_comparison(text)


def parse_ratios(value: str) -> dict[Split, float]:
    """``"0.8,0.1,0.1"`` (train, dev, test) -> ratios."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3:
        raise ValueError("ratios must be three numbers: train,dev,test")
    numbers = [float(p) for p in parts]
    if any(n < 0 for n in numbers) or sum(numbers) <= 0:
        raise ValueError("ratios must be non-negative and not all zero")
    return dict(zip((Split.TRAIN, Split.DEV, Split.TEST), numbers))


def _order_key(salt: str, group: str) -> str:
    return hashlib.sha256(f"{salt}:{group}".encode("utf-8")).hexdigest()


def assign_splits(
    items: Sequence[SplitItem],
    ratios: Mapping[Split, float] = DEFAULT_RATIOS,
    salt: str = "0",
    drop_shared_sentences: bool = True,
) -> SplitResult:
    ids = [item.item_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("item IDs must be unique")
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("ratios must not all be zero")

    # Step 1: groups (speakers, or sentences for items with no speaker).
    groups: dict[str, list[SplitItem]] = defaultdict(list)
    for item in items:
        key = f"speaker:{item.speaker_id}" if item.speaker_id else f"sentence:{sentence_key(item.text)}"
        groups[key].append(item)
    targets = {s: round(len(items) * ratios.get(s, 0.0) / total) for s in (Split.TEST, Split.DEV)}
    counts: Counter = Counter()
    group_split: dict[str, Split] = {}
    for key in sorted(groups, key=lambda k: _order_key(salt, k)):
        members = groups[key]
        size = len(members)
        chosen = Split.TRAIN
        if all(item.held_out_ok for item in members):
            chosen = next(
                (s for s in (Split.TEST, Split.DEV)
                 if counts[s] < targets[s] and counts[s] + size <= targets[s] * OVERFILL),
                Split.TRAIN,
            )
        group_split[key] = chosen
        counts[chosen] += size
    first = {item.item_id: group_split[key] for key, members in groups.items() for item in members}

    # Step 2: remove sentence overlap, keeping each sentence in its most held-out split.
    splits_of_sentence: dict[str, set[Split]] = defaultdict(set)
    for item in items:
        splits_of_sentence[sentence_key(item.text)].add(first[item.item_id])
    assignment: dict[str, Split] = {}
    dropped: dict[str, str] = {}
    for item in items:
        mine = first[item.item_id]
        keep = next(s for s in PRIORITY if s in splits_of_sentence[sentence_key(item.text)])
        if keep is mine or not drop_shared_sentences:
            assignment[item.item_id] = mine
        else:
            dropped[item.item_id] = f"sentence also in {keep.value}; removed from {mine.value}"

    report = _report(items, first, assignment, dropped, ratios, salt)
    report["shared_sentences"] = "removed" if drop_shared_sentences else "allowed (--allow-shared-sentences)"
    if not drop_shared_sentences:
        report["method"] = "speaker groups in hashed order; sentences may be shared between splits"
    return SplitResult(assignment, dropped, report)


def check_disjoint(items: Sequence[SplitItem], assignment: Mapping[str, Split]) -> dict:
    """Count speakers and sentences that occur in more than one split."""
    speaker_splits: dict[str, set] = defaultdict(set)
    sentence_splits: dict[str, set] = defaultdict(set)
    for item in items:
        split = assignment.get(item.item_id)
        if split is None:
            continue
        if item.speaker_id:
            speaker_splits[item.speaker_id].add(split)
        sentence_splits[sentence_key(item.text)].add(split)
    return {
        "speakers_in_several_splits": sum(1 for s in speaker_splits.values() if len(s) > 1),
        "sentences_in_several_splits": sum(1 for s in sentence_splits.values() if len(s) > 1),
    }


def _report(items, first, assignment, dropped, ratios, salt) -> dict:
    kept = [i for i in items if i.item_id in assignment]
    without_speaker = sum(1 for i in items if not i.speaker_id)
    if not items:
        speaker_status = "no items"
    elif without_speaker == 0:
        speaker_status = "guaranteed: every utterance has a speaker ID"
    elif without_speaker == len(items):
        speaker_status = "not guaranteed: no utterance has a speaker ID"
    else:
        speaker_status = f"not guaranteed for {without_speaker} of {len(items)} utterances, which have no speaker ID"
    by_split = {s.value: sum(1 for i in kept if assignment[i.item_id] is s) for s in (Split.TRAIN, Split.DEV, Split.TEST)}
    return {
        "method": "speaker groups in hashed order, then sentence-overlap removal (test > dev > train)",
        "ratios": {s.value: ratios.get(s, 0.0) for s in (Split.TRAIN, Split.DEV, Split.TEST)},
        "salt": salt,
        "items": len(items),
        "kept": len(kept),
        "before_overlap_removal": {s.value: sum(1 for v in first.values() if v is s) for s in (Split.TRAIN, Split.DEV, Split.TEST)},
        "by_split": by_split,
        "dropped_for_sentence_overlap": dict(Counter(first[i].value for i in dropped)),
        "speakers": {
            s.value: len({i.speaker_id for i in kept if i.speaker_id and assignment[i.item_id] is s})
            for s in (Split.TRAIN, Split.DEV, Split.TEST)
        },
        "items_without_speaker_id": without_speaker,
        "train_only_items": sum(1 for i in items if not i.held_out_ok),
        "held_out_rule": f"a speaker goes to test/dev only if it fits within {OVERFILL:.0%} of the target",
        "speaker_disjoint": speaker_status,
        **check_disjoint(items, assignment),
    }
