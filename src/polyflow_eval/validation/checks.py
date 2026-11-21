"""Dataset-level validation checks.

Each check looks at every schema-valid task and returns one or more
``ValidationResult`` per task. The schema check itself lives in ``runner.py``
because it works on raw lines.

What these checks can establish is structural: a record is well-formed, is
not a copy, has a real parent, and its recorded edit is the edit that was
actually made. They cannot establish that a sentence is natural Haitian
Creole or that a label is right; ``semantic_review`` routes those to a person.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Mapping, Optional

from polyflow_eval.agent.environment import ENVIRONMENTS, replay
from polyflow_eval.generation.base import content_key, get_text
from polyflow_eval.generation.lexicon import (
    LEXICON,
    POLITENESS_PREFIXES,
    POLITENESS_SUFFIXES,
    SHORT_TO_FULL,
)
from polyflow_eval.generation.pipeline import file_sha256, manifest_path_for
from polyflow_eval.generation.strategies import ContractionStrategy
from polyflow_eval.review import APPROVE, Decision, current_decision
from polyflow_eval.schema import (
    AgentToolUseTask,
    AuthoringMethod,
    BaseTask,
    DataSource,
    IntentClassificationTask,
    PronunciationEvaluationTask,
    ReviewStatus,
    SpeechTranscriptionTask,
)
from polyflow_eval.splits import family_id
from polyflow_eval.text import normalize_for_comparison
from polyflow_eval.validation.results import DATASET_LEVEL, Severity, Status, ValidationResult

# Check name -> severity used when the check finds a problem.
DEFAULT_SEVERITY: dict[str, Severity] = {
    "schema": Severity.ERROR,
    "unique_task_id": Severity.ERROR,
    "exact_duplicate": Severity.ERROR,
    "near_duplicate": Severity.WARNING,
    "provenance": Severity.ERROR,
    "review_claim": Severity.ERROR,
    "parent_exists": Severity.ERROR,
    "split_leakage": Severity.ERROR,
    "task_specific": Severity.ERROR,
    "reference_consistency": Severity.ERROR,
    "semantic_review": Severity.WARNING,
    "dataset_manifest": Severity.WARNING,
}
CHECK_NAMES: tuple[str, ...] = tuple(DEFAULT_SEVERITY)

# Letters of the standard orthography per language, used to flag stray characters.
ALPHABETS: dict[str, str] = {"ht": "abcdefghijklmnopqrstuvwxyzèòà"}
_ALLOWED_PUNCTUATION = " .,!?;:'\"-()…«»“”’"


@dataclass(frozen=True)
class ValidationConfig:
    """Which checks run and how strict they are."""

    disabled_checks: frozenset = frozenset()
    near_duplicate_threshold: float = 0.9
    severity_overrides: Mapping[str, Severity] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.disabled_checks) - set(CHECK_NAMES)
        unknown |= set(self.severity_overrides) - set(CHECK_NAMES)
        if unknown:
            raise ValueError(
                f"unknown check: {', '.join(sorted(unknown))}; "
                f"expected one of: {', '.join(CHECK_NAMES)}"
            )
        if "schema" in self.disabled_checks:
            raise ValueError("the 'schema' check cannot be disabled")
        if not 0 < self.near_duplicate_threshold <= 1:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")

    @classmethod
    def from_dict(cls, data: dict) -> "ValidationConfig":
        allowed = {"disabled_checks", "near_duplicate_threshold", "severity_overrides"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown config key: {', '.join(sorted(unknown))}")
        return cls(
            disabled_checks=frozenset(data.get("disabled_checks", ())),
            near_duplicate_threshold=float(data.get("near_duplicate_threshold", 0.9)),
            severity_overrides={
                name: Severity(value) for name, value in data.get("severity_overrides", {}).items()
            },
        )

    @classmethod
    def from_file(cls, path) -> "ValidationConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return {
            "disabled_checks": sorted(self.disabled_checks),
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "severity_overrides": {k: v.value for k, v in sorted(self.severity_overrides.items())},
        }

    def severity(self, check: str, default: Optional[Severity] = None) -> Severity:
        return self.severity_overrides.get(check, default or DEFAULT_SEVERITY[check])


@dataclass
class Context:
    """Everything a check may look at."""

    tasks: list[BaseTask]
    config: ValidationConfig
    seeds: Optional[dict[str, BaseTask]] = None  # None: no seed data supplied
    decisions: Optional[dict[str, Decision]] = None  # None: no decisions file supplied
    dataset_path: Optional[Path] = None
    seed_path: Optional[Path] = None
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dataset_ids = {t.task_id for t in self.tasks}
        # Seed tasks that are not themselves part of the dataset being validated.
        self.other_seeds = [
            s for s in (self.seeds or {}).values() if s.task_id not in self.dataset_ids
        ]
        self.known: dict[str, BaseTask] = {**(self.seeds or {}), **{t.task_id: t for t in self.tasks}}

    def parent_of(self, task: BaseTask) -> Optional[BaseTask]:
        generator = task.provenance.generator
        if generator is None or not generator.parent_task_ids:
            return None
        return self.known.get(generator.parent_task_ids[0])

    def passed(self, task: BaseTask, check: str, reason: str, **metadata) -> ValidationResult:
        return ValidationResult(task.task_id, check, Status.PASSED, Severity.INFO, reason, metadata)

    def problem(
        self,
        task_id: str,
        check: str,
        status: Status,
        reason: str,
        severity: Optional[Severity] = None,
        **metadata,
    ) -> ValidationResult:
        return ValidationResult(
            task_id, check, status, self.config.severity(check, severity), reason, metadata
        )


def _is_synthetic(task: BaseTask) -> bool:
    return task.provenance.source is DataSource.SYNTHETIC


def recording_hash(task: BaseTask) -> Optional[str]:
    """Hash of a transcription task's real audio, or None (no audio, or another type)."""
    if isinstance(task, SpeechTranscriptionTask):
        return task.input.audio_sha256
    return None


def speaker_id(task: BaseTask) -> Optional[str]:
    speaker = getattr(task.input, "speaker", None) if isinstance(task, SpeechTranscriptionTask) else None
    return speaker.speaker_id if speaker else None


def comparison_text(task: BaseTask) -> str:
    """Normalized text used to compare two tasks of the same type."""
    if isinstance(task, PronunciationEvaluationTask):
        attempt = task.input.attempt_text or ""
        return f"{normalize_for_comparison(task.input.target_text)} | {normalize_for_comparison(attempt)}"
    return normalize_for_comparison(get_text(task) or "")


# --------------------------------------------------------------------------
# IDs and duplicates
# --------------------------------------------------------------------------


def check_unique_task_id(ctx: Context) -> list[ValidationResult]:
    name = "unique_task_id"
    first_seen: dict[str, int] = {}
    results = []
    for position, task in enumerate(ctx.tasks, start=1):
        if task.task_id in first_seen:
            reason = f"task_id already used by record {first_seen[task.task_id]} in this dataset"
            results.append(ctx.problem(task.task_id, name, Status.FAILED, reason, record=position))
        else:
            first_seen[task.task_id] = position
            results.append(ctx.passed(task, name, "task_id is unique in this dataset"))
    return results


def check_exact_duplicate(ctx: Context) -> list[ValidationResult]:
    name = "exact_duplicate"
    seen = {content_key(s): s.task_id for s in ctx.other_seeds}
    results = []
    for task in ctx.tasks:
        key = content_key(task)
        if key in seen:
            reason = f"same input and reference as {seen[key]}"
            results.append(
                ctx.problem(task.task_id, name, Status.FAILED, reason, duplicate_of=seen[key])
            )
        else:
            seen[key] = task.task_id
            results.append(ctx.passed(task, name, "no other task has the same input and reference"))
    return results


def check_near_duplicate(ctx: Context) -> list[ValidationResult]:
    """Flag tasks very similar to a task from a different seed family.

    Variants of the same seed are near-copies by design, so they are counted
    (``ctx.notes``) but not flagged; ``split_leakage`` keeps them together.

    Two different recordings of the same sentence (transcription tasks with
    different ``audio_sha256``) are not duplicates: they are only flagged when
    they are in different splits, where a model could learn the sentence.
    """
    name = "near_duplicate"
    threshold = ctx.config.near_duplicate_threshold
    earlier: list[tuple[BaseTask, str, str]] = [
        (s, family_id(s, ctx.known), comparison_text(s)) for s in ctx.other_seeds
    ]
    within_family_pairs = 0
    other_recording_pairs = 0
    results = []
    for task in ctx.tasks:
        family, text = family_id(task, ctx.known), comparison_text(task)
        recording = recording_hash(task)
        best: Optional[tuple[float, BaseTask]] = None
        for other, other_family, other_text in earlier:
            if other.task_type is not task.task_type or other.task_id == task.task_id:
                continue
            other_recording = recording_hash(other)
            separate_recordings = recording is not None and other_recording is not None and recording != other_recording
            if separate_recordings and (task.split is None or other.split is None or task.split is other.split):
                if text == other_text:
                    other_recording_pairs += 1
                continue
            matcher = SequenceMatcher(None, text, other_text, autojunk=False)
            if matcher.real_quick_ratio() < threshold or matcher.quick_ratio() < threshold:
                continue
            ratio = matcher.ratio()
            if ratio < threshold:
                continue
            if other_family == family:
                within_family_pairs += 1
            elif best is None or ratio > best[0]:
                best = (ratio, other)
        earlier.append((task, family, text))

        if best is None:
            results.append(
                ctx.passed(task, name, f"no task from another seed family is >= {threshold} similar")
            )
            continue
        ratio, other = best
        if recording_hash(task) is not None and recording_hash(other) is not None:
            reason = (
                f"transcript is {ratio:.2f} similar to {other.task_id}, a different recording in "
                f"another split ({task.split.value} vs {other.split.value}); a model can learn the sentence text"
            )
        else:
            reason = (
                f"text is {ratio:.2f} similar to {other.task_id}, which comes from a "
                "different seed; decide whether both should be kept"
            )
        if recording_hash(task) is None and task.split and other.split and task.split is not other.split:
            reason += f" (they are in different splits: {task.split.value} vs {other.split.value})"
        results.append(
            ctx.problem(
                task.task_id,
                name,
                Status.NEEDS_REVIEW,
                reason,
                similar_to=other.task_id,
                similarity=round(ratio, 3),
                threshold=threshold,
            )
        )
    ctx.notes["near_duplicate_pairs_within_family"] = within_family_pairs
    if other_recording_pairs:
        ctx.notes["same_sentence_other_recording_same_split_pairs"] = other_recording_pairs
    return results


# --------------------------------------------------------------------------
# Provenance, review claims, parents
# --------------------------------------------------------------------------


def check_provenance(ctx: Context) -> list[ValidationResult]:
    name = "provenance"
    results = []
    for task in ctx.tasks:
        if not _is_synthetic(task):
            results.append(ctx.passed(task, name, "seed task: provenance fields are present"))
            continue
        generator = task.provenance.generator
        problems = []
        if not generator.parent_task_ids:
            problems.append("no parent task is recorded (generator.parent_task_ids is empty)")
        if generator.strategy is None:
            problems.append("no generation strategy is recorded (generator.strategy)")
        if problems:
            results.extend(ctx.problem(task.task_id, name, Status.FAILED, p) for p in problems)
        else:
            results.append(
                ctx.passed(task, name, "generator, version, strategy and parent are recorded")
            )
    return results


def check_review_claim(ctx: Context) -> list[ValidationResult]:
    """A task may only say it was reviewed if a recorded approval backs it."""
    name = "review_claim"
    results = []
    for task in ctx.tasks:
        prov = task.provenance
        if prov.review_status is ReviewStatus.UNREVIEWED:
            results.append(ctx.passed(task, name, "makes no review claim (unreviewed)"))
            continue
        claim = f"claims '{prov.review_status.value}' by {prov.reviewed_by}"
        if ctx.decisions is None:
            reason = f"{claim}, but no decisions file was supplied to confirm it"
            results.append(
                ctx.problem(task.task_id, name, Status.NEEDS_REVIEW, reason, Severity.WARNING)
            )
            continue
        decision = current_decision(task, ctx.decisions)
        backed = (
            decision is not None
            and decision.decision == APPROVE
            and decision.reviewer == prov.reviewed_by
            and decision.review_status is prov.review_status
        )
        if backed:
            results.append(
                ctx.passed(task, name, f"{claim}; backed by a recorded approval", decided_at=decision.decided_at)
            )
        else:
            reason = (
                f"{claim}, but the decisions file has no matching approval of this "
                "exact content at that level by that reviewer"
            )
            results.append(ctx.problem(task.task_id, name, Status.FAILED, reason))
    return results


def check_parent_exists(ctx: Context) -> list[ValidationResult]:
    name = "parent_exists"
    if ctx.seeds is None:
        return [
            ctx.problem(
                DATASET_LEVEL, name, Status.SKIPPED, "no seed data supplied", Severity.INFO
            )
        ]
    results = []
    for task in ctx.tasks:
        if not _is_synthetic(task):
            results.append(ctx.passed(task, name, "seed task: has no parent"))
            continue
        problems = []
        for parent_id in task.provenance.generator.parent_task_ids:
            parent = ctx.seeds.get(parent_id)
            if parent is None:
                problems.append((f"parent {parent_id} is not in the seed data", parent_id))
            elif parent.task_type is not task.task_type:
                problems.append(
                    (f"parent {parent_id} is a {parent.task_type.value} task, not {task.task_type.value}", parent_id)
                )
            elif parent.language != task.language:
                problems.append(
                    (f"parent {parent_id} is in language '{parent.language}', not '{task.language}'", parent_id)
                )
        if problems:
            results.extend(
                ctx.problem(task.task_id, name, Status.FAILED, reason, parent=pid)
                for reason, pid in problems
            )
        elif task.provenance.generator.parent_task_ids:
            results.append(ctx.passed(task, name, "parent exists in the seed data with the same type and language"))
        # A synthetic task with no parents is reported by the provenance check.
    return results


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


def check_split_leakage(ctx: Context) -> list[ValidationResult]:
    name = "split_leakage"
    everything = ctx.tasks + ctx.other_seeds
    if not any(t.split for t in everything):
        return [
            ctx.problem(
                DATASET_LEVEL, name, Status.SKIPPED, "no task has a split assigned", Severity.INFO
            )
        ]
    family_splits: dict[str, set] = {}
    speaker_splits: dict[str, set] = {}
    for t in everything:
        if t.split:
            family_splits.setdefault(family_id(t, ctx.known), set()).add(t.split.value)
            if speaker_id(t):
                speaker_splits.setdefault(speaker_id(t), set()).add(t.split.value)

    results = []
    for task in ctx.tasks:
        family = family_id(task, ctx.known)
        splits = sorted(family_splits.get(family, ()))
        if task.split is None:
            reason = "no split assigned, but other tasks have one"
            results.append(
                ctx.problem(task.task_id, name, Status.NEEDS_REVIEW, reason, Severity.WARNING)
            )
        elif speaker_id(task) and len(speaker_splits[speaker_id(task)]) > 1:
            shared = sorted(speaker_splits[speaker_id(task)])
            reason = f"speaker {speaker_id(task)} appears in more than one split ({', '.join(shared)})"
            results.append(
                ctx.problem(task.task_id, name, Status.FAILED, reason, speaker=speaker_id(task), splits=shared)
            )
        elif len(splits) > 1:
            reason = (
                f"seed family {family} appears in more than one split "
                f"({', '.join(splits)}); its near-copies would leak between them"
            )
            results.append(
                ctx.problem(task.task_id, name, Status.FAILED, reason, family=family, splits=splits)
            )
        else:
            results.append(ctx.passed(task, name, f"all tasks of seed family {family} are in '{splits[0]}'"))
    return results


# --------------------------------------------------------------------------
# Task-specific checks
# --------------------------------------------------------------------------


def _text_fields(task: BaseTask) -> dict[str, str]:
    if isinstance(task, SpeechTranscriptionTask):
        return {"reference.transcript": task.reference.transcript}
    if isinstance(task, IntentClassificationTask):
        return {"input.text": task.input.text}
    if isinstance(task, PronunciationEvaluationTask):
        fields = {"input.target_text": task.input.target_text}
        if task.input.attempt_text:
            fields["input.attempt_text"] = task.input.attempt_text
        return fields
    if isinstance(task, AgentToolUseTask):
        return {"input.user_request": task.input.user_request}
    return {}


def _agent_environment_problems(task: AgentToolUseTask) -> list[str]:
    environment = ENVIRONMENTS.get(task.input.environment)
    if environment is None:
        return [f"unknown environment '{task.input.environment}'; known: {', '.join(sorted(ENVIRONMENTS))}"]
    missing = [name for name in task.input.available_tools if name not in environment.tools]
    if missing:
        return [f"environment '{environment.name}' has no tool named: {', '.join(missing)}"]
    return []


def check_task_specific(ctx: Context) -> list[ValidationResult]:
    name = "task_specific"
    results = []
    for task in ctx.tasks:
        found: list[ValidationResult] = []
        alphabet = ALPHABETS.get(task.language)
        for field_name, text in _text_fields(task).items():
            if isinstance(task, SpeechTranscriptionTask) and re.search(r"\d", text):
                reason = (
                    f"{field_name} contains digits; spell numbers out so word-level "
                    "scoring has one right answer"
                )
                found.append(
                    ctx.problem(task.task_id, name, Status.NEEDS_REVIEW, reason, Severity.WARNING, field=field_name)
                )
            if alphabet:
                stray = sorted(
                    {ch for ch in text.lower() if ch not in alphabet + _ALLOWED_PUNCTUATION and not ch.isdigit()}
                )
                if stray:
                    reason = (
                        f"{field_name} contains characters outside the standard "
                        f"'{task.language}' alphabet: {' '.join(stray)}"
                    )
                    found.append(
                        ctx.problem(
                            task.task_id, name, Status.NEEDS_REVIEW, reason, Severity.WARNING,
                            field=field_name, characters=stray,
                        )
                    )

        if isinstance(task, AgentToolUseTask):
            for reason in _agent_environment_problems(task):
                found.append(ctx.problem(task.task_id, name, Status.FAILED, reason))

        parent = ctx.parent_of(task) if _is_synthetic(task) else None
        if parent is not None and parent.task_type is task.task_type:
            audio = getattr(task.input, "audio_uri", None)
            if audio is not None and audio == getattr(parent.input, "audio_uri", None):
                reason = "audio_uri is copied from the parent, but the content was changed, so the audio no longer matches"
                found.append(ctx.problem(task.task_id, name, Status.FAILED, reason, audio_uri=audio))
            if isinstance(task, IntentClassificationTask):
                if task.input.candidate_intents != parent.input.candidate_intents:
                    reason = "candidate_intents differ from the parent's; a variation must keep the same label set"
                    found.append(ctx.problem(task.task_id, name, Status.FAILED, reason))
            if isinstance(task, PronunciationEvaluationTask):
                if task.input.target_text != parent.input.target_text:
                    reason = "target_text differs from the parent's; pronunciation variations only change the attempt"
                    found.append(ctx.problem(task.task_id, name, Status.FAILED, reason))
            if isinstance(task, AgentToolUseTask):
                same = (
                    task.input.environment == parent.input.environment
                    and task.input.available_tools == parent.input.available_tools
                )
                if not same:
                    reason = "environment or available_tools differ from the parent's; a variation must keep the same tools"
                    found.append(ctx.problem(task.task_id, name, Status.FAILED, reason))

        results.extend(found or [ctx.passed(task, name, "no task-specific problem found")])
    return results


# --------------------------------------------------------------------------
# Reference consistency: does the recorded edit match what was done?
# --------------------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    return normalize_for_comparison(text).split()


def _verify_orthographic_noise(task, parent) -> Optional[str]:
    if normalize_for_comparison(get_text(task)) != normalize_for_comparison(get_text(parent)):
        return "text differs from the parent by more than case, punctuation and accents"
    return None


def _verify_contraction(task, parent) -> Optional[str]:
    short_to_full = SHORT_TO_FULL.get(task.language)
    if short_to_full is None:
        return f"no short-form list for language '{task.language}'"
    expand = lambda t: normalize_for_comparison(ContractionStrategy._expand(get_text(t), short_to_full))
    if expand(task) != expand(parent):
        return "text differs from the parent by more than full/short forms"
    return None


def _verify_politeness_frame(task, parent) -> Optional[str]:
    words, base = _tokens(get_text(task)), _tokens(get_text(parent))
    lang = task.language
    for frame in POLITENESS_SUFFIXES.get(lang, ()):
        if words == base + _tokens(frame):
            return None
    for frame in POLITENESS_PREFIXES.get(lang, ()):
        if words == _tokens(frame) + base:
            return None
    return "text is not the parent plus one known politeness frame"


def _verify_lexical_substitution(task, parent) -> Optional[str]:
    params = task.provenance.generator.params
    old, new, group = params.get("replaced"), params.get("with"), params.get("group")
    if not isinstance(old, str) or not isinstance(new, str):
        return "the replaced/with words are not recorded"
    members = LEXICON.get(task.language, {}).get(group)
    if members is None or not {old.lower(), new.lower()} <= {m.lower() for m in members.members}:
        return f"'{old}' and '{new}' are not both in lexicon group '{group}'"
    parent_text, text = get_text(parent), get_text(task)
    for match in re.finditer(re.escape(old), parent_text):
        if parent_text[: match.start()] + new + parent_text[match.end() :] == text:
            return None
    return f"text is not the parent with one '{old}' replaced by '{new}'"


def _error_set(task) -> set:
    return {(e.word_index, e.error_type.value, e.expected, e.produced) for e in task.reference.errors}


def _verify_error_removal(task, parent) -> Optional[str]:
    mine, theirs = _error_set(task), _error_set(parent)
    if not mine < theirs:
        return "errors are not a strict subset of the parent's errors"
    return None


def _verify_error_injection(task, parent) -> Optional[str]:
    mine, theirs = _error_set(task), _error_set(parent)
    if not (theirs < mine and len(mine) == len(theirs) + 1):
        return "errors are not the parent's errors plus exactly one new error"
    return None


def _verify_slot_substitution(task, parent) -> Optional[str]:
    params = task.provenance.generator.params
    slot, old, new = params.get("slot"), params.get("replaced"), params.get("with")
    if not all(isinstance(v, str) for v in (slot, old, new)):
        return "the slot and the replaced/with values are not recorded"
    parent_text, text = get_text(parent), get_text(task)
    if not any(
        parent_text[: m.start()] + new + parent_text[m.end() :] == text
        for m in re.finditer(re.escape(old), parent_text)
    ):
        return f"the request is not the parent's with one '{old}' replaced by '{new}'"
    mine, theirs = task.reference.tool_calls, parent.reference.tool_calls
    if [c.tool for c in mine] != [c.tool for c in theirs]:
        return "the reference calls different tools than the parent's reference"
    changed = sorted(
        {key for a, b in zip(mine, theirs) for key in set(a.arguments) | set(b.arguments)
         if a.arguments.get(key) != b.arguments.get(key)}
    )
    if changed != [slot]:
        return f"the reference arguments that changed are {changed or 'none'}, not only '{slot}'"
    return None


def _agent_reference_problems(task: AgentToolUseTask) -> list[tuple[Status, str]]:
    """Replay the reference calls in the simulated environment.

    This is what makes an agent reference checkable by machine: the calls must
    run without error, and every value the answer must state has to be
    something those calls actually return.
    """
    if _agent_environment_problems(task):
        return [(Status.SKIPPED, "the environment or its tools are unknown (see task_specific), so the reference cannot be replayed")]
    session = replay(task.input.environment, task.input.available_tools, task.reference.tool_calls)
    problems = []
    for index, record in enumerate(session.records):
        if not record.result.ok:
            reason = f"reference call {index} ({record.tool}) does not run: {record.result.error}"
            problems.append((Status.FAILED, reason))
    returned = {value for _, _, value in session.result_values()}
    for value in task.reference.answer_must_include:
        if value not in returned:
            reason = f"answer_must_include value '{value}' is not returned by any reference call"
            problems.append((Status.FAILED, reason))
    if task.reference.tool_calls and not task.reference.answer_must_include:
        reason = "the reference calls tools but names no value the answer must state, so the final answer cannot be checked"
        problems.append((Status.NEEDS_REVIEW, reason))
    return problems


VERIFIERS: dict[str, Callable] = {
    "slot_substitution": _verify_slot_substitution,
    "orthographic_noise": _verify_orthographic_noise,
    "contraction": _verify_contraction,
    "politeness_frame": _verify_politeness_frame,
    "lexical_substitution": _verify_lexical_substitution,
    "error_removal": _verify_error_removal,
    "error_injection": _verify_error_injection,
}


def check_reference_consistency(ctx: Context) -> list[ValidationResult]:
    name = "reference_consistency"

    # Same intent text, different labels: at least one reference is wrong.
    labels_by_text: dict[str, dict[str, list[str]]] = {}
    for t in ctx.tasks + ctx.other_seeds:
        if isinstance(t, IntentClassificationTask):
            by_label = labels_by_text.setdefault(comparison_text(t), {})
            by_label.setdefault(t.reference.intent, []).append(t.task_id)

    results = []
    for task in ctx.tasks:
        found: list[ValidationResult] = []
        if isinstance(task, IntentClassificationTask):
            by_label = labels_by_text[comparison_text(task)]
            if len(by_label) > 1:
                others = sorted(i for label, ids in by_label.items() if label != task.reference.intent for i in ids)
                reason = (
                    f"the same text is labelled '{task.reference.intent}' here but "
                    f"differently in {', '.join(others)}"
                )
                found.append(ctx.problem(task.task_id, name, Status.FAILED, reason, conflicts_with=others))

        seed_ok = "seed task: consistent at schema level; nothing to compare against"
        if isinstance(task, AgentToolUseTask):
            for status, reason in _agent_reference_problems(task):
                severity = Severity.ERROR if status is Status.FAILED else Severity.INFO if status is Status.SKIPPED else Severity.WARNING
                found.append(ctx.problem(task.task_id, name, status, reason, severity))
            seed_ok = "seed task: the reference calls run in the simulated environment and return every required answer value"

        if not _is_synthetic(task):
            results.extend(found or [ctx.passed(task, name, seed_ok)])
            continue

        parent = ctx.parent_of(task)
        if parent is None or parent.task_type is not task.task_type:
            results.extend(found)
            results.append(
                ctx.problem(
                    task.task_id, name, Status.SKIPPED,
                    "parent not available, so the edit cannot be checked", Severity.INFO,
                )
            )
            continue

        if isinstance(task, IntentClassificationTask) and task.reference.intent != parent.reference.intent:
            reason = (
                f"intent '{task.reference.intent}' differs from the parent's "
                f"'{parent.reference.intent}'; variations must keep the parent's label"
            )
            found.append(ctx.problem(task.task_id, name, Status.FAILED, reason))

        strategy = task.provenance.generator.strategy
        if (
            isinstance(task, AgentToolUseTask)
            and strategy != "slot_substitution"
            and task.reference != parent.reference
        ):
            reason = "the reference differs from the parent's, but this strategy only rewords the request"
            found.append(ctx.problem(task.task_id, name, Status.FAILED, reason, strategy=strategy))
        verifier = VERIFIERS.get(strategy)
        if verifier is None:
            reason = f"no rule exists to check edits made by strategy '{strategy}'"
            found.append(
                ctx.problem(task.task_id, name, Status.NEEDS_REVIEW, reason, Severity.WARNING, strategy=strategy)
            )
        else:
            mismatch = verifier(task, parent)
            if mismatch:
                reason = f"recorded strategy is '{strategy}' but {mismatch}"
                found.append(ctx.problem(task.task_id, name, Status.FAILED, reason, strategy=strategy))

        results.extend(
            found
            or [ctx.passed(task, name, f"the change from the parent is exactly what '{strategy}' records", strategy=strategy)]
        )
    return results


# --------------------------------------------------------------------------
# Semantic review: what a machine cannot judge
# --------------------------------------------------------------------------


def check_semantic_review(ctx: Context) -> list[ValidationResult]:
    name = "semantic_review"
    results = []
    for task in ctx.tasks:
        prov = task.provenance
        if prov.review_status is not ReviewStatus.UNREVIEWED:
            results.append(ctx.passed(task, name, "already carries a review status (see review_claim)"))
            continue

        reason = None
        if prov.authoring is AuthoringMethod.LLM_ASSISTED:
            reason = "text was drafted with LLM assistance and no person has checked it"
        elif _is_synthetic(task):
            params = prov.generator.params
            claim = params.get("claim")
            if prov.generator.strategy == "error_injection":
                reason = "the added pronunciation error is simulated; a person should confirm it is realistic"
            elif prov.generator.strategy == "slot_substitution":
                reason = "a value in the request was swapped and the reference recomputed; a person should confirm the request still reads naturally"
            elif claim == "same_label_expected":
                reason = "a word was swapped, changing the meaning; a person should confirm the sentence is natural and the reference still fits"
            elif claim not in ("same_meaning_expected", "reference_recomputed"):
                reason = "the generator recorded no recognised claim about this edit"

        if reason:
            results.append(
                ctx.problem(
                    task.task_id, name, Status.NEEDS_REVIEW, reason,
                    strategy=prov.generator.strategy if prov.generator else None,
                )
            )
        else:
            results.append(
                ctx.passed(task, name, "low-risk edit; not prioritised for review (still unreviewed)")
            )
    return results


# --------------------------------------------------------------------------
# Dataset-level: is the synthetic file still in sync with its seeds?
# --------------------------------------------------------------------------


def check_dataset_manifest(ctx: Context) -> list[ValidationResult]:
    name = "dataset_manifest"
    skipped = lambda why: [ctx.problem(DATASET_LEVEL, name, Status.SKIPPED, why, Severity.INFO)]
    if ctx.dataset_path is None:
        return skipped("dataset was not read from a file")
    manifest_path = manifest_path_for(ctx.dataset_path)
    if not manifest_path.exists():
        return skipped(f"no manifest ({manifest_path.name}) next to the dataset")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    if manifest.get("output_sha256") != file_sha256(ctx.dataset_path):
        problems.append("the dataset file has changed since its manifest was written")
    recorded = manifest.get("config", {}).get("seed_data_sha256")
    # Only generated datasets record seed data; an ingested corpus has none.
    if ctx.seed_path is not None and recorded is not None and recorded != file_sha256(ctx.seed_path):
        problems.append("the seed data has changed since this dataset was generated; regenerate it")
    if problems:
        return [
            ctx.problem(DATASET_LEVEL, name, Status.NEEDS_REVIEW, p, manifest=str(manifest_path))
            for p in problems
        ]
    return [
        ValidationResult(
            DATASET_LEVEL, name, Status.PASSED, Severity.INFO,
            "dataset and seed data match the hashes in the manifest", {"manifest": str(manifest_path)},
        )
    ]


# Run order. "schema" is handled by the runner before these.
CHECKS: dict[str, Callable[[Context], list[ValidationResult]]] = {
    "unique_task_id": check_unique_task_id,
    "exact_duplicate": check_exact_duplicate,
    "near_duplicate": check_near_duplicate,
    "provenance": check_provenance,
    "review_claim": check_review_claim,
    "parent_exists": check_parent_exists,
    "split_leakage": check_split_leakage,
    "task_specific": check_task_specific,
    "reference_consistency": check_reference_consistency,
    "semantic_review": check_semantic_review,
    "dataset_manifest": check_dataset_manifest,
}
