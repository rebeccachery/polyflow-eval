import json

import pytest

from polyflow_eval.generation import GenerationPipeline, RuleBasedGenerator, write_outputs
from polyflow_eval.review import record_decision, latest_decisions, load_decisions
from polyflow_eval.schema import ReviewStatus, Split, parse_task
from polyflow_eval.splits import assign_splits, family_id
from polyflow_eval.validation import (
    CHECK_NAMES,
    DATASET_LEVEL,
    Severity,
    Status,
    ValidationConfig,
    load_results,
    run_validation,
    save_results,
    task_verdicts,
    validate_tasks,
)

from conftest import GENERATED_ON, SEED_PATH, dump, mutate


def check(tasks, seed_tasks, name, **kwargs):
    """Results of one check, keyed by task_id (list per task)."""
    results, _ = validate_tasks(tasks, seeds=seed_tasks, **kwargs)
    out = {}
    for r in results:
        if r.check_name == name:
            out.setdefault(r.task_id, []).append(r)
    return out


def only(results_for_task):
    assert len(results_for_task) == 1, results_for_task
    return results_for_task[0]


def reviewed(task, status="human_verified", by="reviewer-1"):
    def change(d):
        d["provenance"].update(review_status=status, reviewed_by=by, reviewed_at="2026-02-01")

    return mutate(task, change)


# ---- result format and config ----------------------------------------------


def test_every_result_has_the_required_fields(pool, seed_tasks):
    results, _ = validate_tasks(pool[:5], seeds=seed_tasks)
    assert results
    for r in results:
        assert set(r.to_dict()) == {"task_id", "check_name", "status", "severity", "reason", "metadata"}
        assert r.task_id and r.reason
        assert r.check_name in CHECK_NAMES
        assert isinstance(r.status, Status) and isinstance(r.severity, Severity)


def test_generated_pool_has_no_failures_and_flags_only_semantic_review(pool, seed_tasks):
    results, _ = validate_tasks(pool, seeds=seed_tasks)
    assert [r for r in results if r.status is Status.FAILED] == []
    flagged = {r.check_name for r in results if r.status is Status.NEEDS_REVIEW}
    assert flagged == {"semantic_review"}


def test_verdict_is_the_worst_status(pool, seed_tasks):
    bad = mutate(pool[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=[]))
    results, _ = validate_tasks([bad, pool[1]], seeds=seed_tasks)
    verdicts = task_verdicts(results)
    assert verdicts[bad.task_id] is Status.FAILED
    assert verdicts[pool[1].task_id] in (Status.PASSED, Status.NEEDS_REVIEW)
    assert DATASET_LEVEL not in verdicts


def test_config_rejects_unknown_checks_and_keys():
    with pytest.raises(ValueError, match="unknown check: spelling"):
        ValidationConfig(disabled_checks=frozenset({"spelling"}))
    with pytest.raises(ValueError, match="cannot be disabled"):
        ValidationConfig(disabled_checks=frozenset({"schema"}))
    with pytest.raises(ValueError, match="unknown config key: treshold"):
        ValidationConfig.from_dict({"treshold": 0.5})
    with pytest.raises(ValueError, match="near_duplicate_threshold"):
        ValidationConfig(near_duplicate_threshold=1.5)


def test_config_can_disable_a_check_and_override_severity(pool, seed_tasks):
    config = ValidationConfig.from_dict(
        {"disabled_checks": ["near_duplicate"], "severity_overrides": {"semantic_review": "info"}}
    )
    results, _ = validate_tasks(pool, seeds=seed_tasks, config=config)
    assert not [r for r in results if r.check_name == "near_duplicate"]
    flagged = [r for r in results if r.check_name == "semantic_review" and r.status is Status.NEEDS_REVIEW]
    assert flagged and all(r.severity is Severity.INFO for r in flagged)


# ---- schema / malformed fields ---------------------------------------------


def test_schema_failures_name_line_field_and_reason(pool, tmp_path):
    good = pool[0]
    missing = good.model_dump(mode="json")
    del missing["reference"]
    wrong_type = pool[1].model_dump(mode="json")
    wrong_type["difficulty"] = "extreme"
    no_id = pool[2].model_dump(mode="json")
    del no_id["task_id"]
    path = dump([good, json.dumps(missing), json.dumps(wrong_type), "{not json", json.dumps(no_id)], tmp_path / "d.jsonl")

    run = run_validation(path)
    schema = [r for r in run.results if r.check_name == "schema"]
    failed = {(r.task_id, r.metadata["line"], r.metadata["field"]) for r in schema if r.status is Status.FAILED}
    assert (missing["task_id"], 2, "reference") in failed
    assert (wrong_type["task_id"], 3, "difficulty") in failed
    assert ("(line 4)", 4, "(record)") in failed
    assert ("(line 5)", 5, "task_id") in failed
    assert all(r.severity is Severity.ERROR for r in schema if r.status is Status.FAILED)
    assert "Input should be 'easy', 'medium' or 'hard'" in next(r.reason for r in schema if r.metadata.get("field") == "difficulty")
    assert [t.task_id for t in run.tasks] == [good.task_id]  # only the valid record goes on
    assert run.has_failures


# ---- duplicates ------------------------------------------------------------


def test_duplicate_task_id_is_flagged_on_the_second_occurrence(pool, seed_tasks):
    results = check([pool[0], pool[1], pool[0]], seed_tasks, "unique_task_id")
    statuses = [r.status for r in results[pool[0].task_id]]
    assert statuses == [Status.PASSED, Status.FAILED]


def test_exact_duplicate_within_dataset(pool, seed_tasks):
    copy = mutate(pool[0], lambda d: d.update(task_id="syn-copy-of-first"))
    results = check([pool[0], copy], seed_tasks, "exact_duplicate")
    assert only(results[pool[0].task_id]).status is Status.PASSED
    dup = only(results["syn-copy-of-first"])
    assert dup.status is Status.FAILED and dup.severity is Severity.ERROR
    assert dup.metadata["duplicate_of"] == pool[0].task_id


def test_exact_duplicate_of_a_seed_task(pool, seed_tasks):
    parent = seed_tasks[1]
    child = next(t for t in pool if t.provenance.generator.parent_task_ids == [parent.task_id])
    same_as_seed = mutate(child, lambda d: d.update(input=parent.input.model_dump(mode="json"), reference=parent.reference.model_dump(mode="json")))
    dup = only(check([same_as_seed], seed_tasks, "exact_duplicate")[same_as_seed.task_id])
    assert dup.status is Status.FAILED and dup.metadata["duplicate_of"] == parent.task_id


def test_validating_the_seed_file_against_itself_finds_no_duplicates(seed_tasks):
    results = check(seed_tasks, seed_tasks, "exact_duplicate")
    assert all(only(rs).status is Status.PASSED for rs in results.values())


def _intent_seed(record, task_id, text, intent="ask_price"):
    rec = record("intent")
    rec.update(task_id=task_id)
    rec["input"]["text"] = text
    rec["reference"]["intent"] = intent
    return parse_task(rec)


def test_near_duplicate_across_seed_families_needs_review(record):
    a = _intent_seed(record, "seed-a", "Konbyen sa koute?")
    b = _intent_seed(record, "seed-b", "Konbyen sa koute la?")
    c = _intent_seed(record, "seed-c", "Ki kote lopital la ye?")
    results = check([a, b, c], None, "near_duplicate")
    flagged = only(results["seed-b"])
    assert flagged.status is Status.NEEDS_REVIEW and flagged.severity is Severity.WARNING
    assert flagged.metadata["similar_to"] == "seed-a" and flagged.metadata["similarity"] >= 0.9
    assert only(results["seed-a"]).status is Status.PASSED
    assert only(results["seed-c"]).status is Status.PASSED


def test_near_duplicate_ignores_case_punctuation_and_accents(record):
    a = _intent_seed(record, "seed-a", "Èske lapli ap tonbe?")
    b = _intent_seed(record, "seed-b", "eske lapli ap tonbe")
    assert only(check([a, b], None, "near_duplicate")["seed-b"]).metadata["similarity"] == 1.0


def test_near_duplicate_threshold_is_configurable(record):
    a = _intent_seed(record, "seed-a", "Konbyen sa koute?")
    b = _intent_seed(record, "seed-b", "Konbyen sa koute la?")
    strict = ValidationConfig(near_duplicate_threshold=0.99)
    assert only(check([a, b], None, "near_duplicate", config=strict)["seed-b"]).status is Status.PASSED


def test_near_duplicate_does_not_flag_variants_of_the_same_seed(pool, seed_tasks):
    results, notes = validate_tasks(pool, seeds=seed_tasks)
    assert not [r for r in results if r.check_name == "near_duplicate" and r.status is not Status.PASSED]
    assert notes["near_duplicate_pairs_within_family"] > 0  # counted, not flagged


def test_near_duplicate_compares_only_within_a_task_type(record):
    intent = _intent_seed(record, "seed-a", "Bonjou, kijan ou ye?")
    asr = parse_task(record("asr"))  # transcript "Bonjou, kijan ou ye?"
    results = check([intent, asr], None, "near_duplicate")
    assert all(only(rs).status is Status.PASSED for rs in results.values())


# ---- provenance, review claims, parents ------------------------------------


def test_synthetic_task_without_parent_fails_provenance(pool, seed_tasks):
    bad = mutate(pool[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=[]))
    result = only(check([bad], seed_tasks, "provenance")[bad.task_id])
    assert result.status is Status.FAILED and "no parent task is recorded" in result.reason


def test_synthetic_task_without_strategy_fails_provenance(pool, seed_tasks):
    bad = mutate(pool[0], lambda d: d["provenance"]["generator"].update(strategy=None))
    result = only(check([bad], seed_tasks, "provenance")[bad.task_id])
    assert result.status is Status.FAILED and "no generation strategy" in result.reason


def test_review_claim_without_decisions_file_needs_review(pool, seed_tasks):
    claimed = reviewed(pool[0])
    result = only(check([claimed], seed_tasks, "review_claim")[claimed.task_id])
    assert result.status is Status.NEEDS_REVIEW and "no decisions file" in result.reason


def test_review_claim_without_matching_decision_fails(pool, seed_tasks):
    claimed = reviewed(pool[0])
    result = only(check([claimed], seed_tasks, "review_claim", decisions={})[claimed.task_id])
    assert result.status is Status.FAILED and result.severity is Severity.ERROR
    assert "claims 'human_verified' by reviewer-1" in result.reason


def test_review_claim_backed_by_a_recorded_approval_passes(pool, seed_tasks, tmp_path):
    path = tmp_path / "decisions.jsonl"
    record_decision(path, pool[0], "approve", "reviewer-1", verified=True)
    decisions = latest_decisions(load_decisions(path))
    ok = reviewed(pool[0], "human_verified", "reviewer-1")
    assert only(check([ok], seed_tasks, "review_claim", decisions=decisions)[ok.task_id]).status is Status.PASSED

    wrong_person = reviewed(pool[0], "human_verified", "someone-else")
    wrong_level = reviewed(pool[0], "human_reviewed", "reviewer-1")
    for bad in (wrong_person, wrong_level):
        assert only(check([bad], seed_tasks, "review_claim", decisions=decisions)[bad.task_id]).status is Status.FAILED


def test_review_claim_fails_if_content_changed_after_the_decision(by_strategy, seed_tasks, tmp_path):
    task = by_strategy["contraction"]
    path = tmp_path / "decisions.jsonl"
    record_decision(path, task, "approve", "reviewer-1")
    decisions = latest_decisions(load_decisions(path))

    def edit(d):
        d["provenance"].update(review_status="human_reviewed", reviewed_by="reviewer-1", reviewed_at="2026-02-01")
        key = "transcript" if "transcript" in d["reference"] else None
        if key:
            d["reference"]["transcript"] += " Wi."
        else:
            d["input"]["text"] += " Wi."

    edited = mutate(task, edit)
    assert only(check([edited], seed_tasks, "review_claim", decisions=decisions)[edited.task_id]).status is Status.FAILED


def test_unreviewed_tasks_make_no_claim(pool, seed_tasks):
    results = check(pool, seed_tasks, "review_claim", decisions={})
    assert all(only(rs).status is Status.PASSED for rs in results.values())


def test_missing_parent_fails(pool, seed_tasks):
    orphan = mutate(pool[0], lambda d: d["provenance"]["generator"].update(parent_task_ids=["seed-ht-asr-999"]))
    result = only(check([orphan], seed_tasks, "parent_exists")[orphan.task_id])
    assert result.status is Status.FAILED
    assert result.reason == "parent seed-ht-asr-999 is not in the seed data"
    assert result.metadata["parent"] == "seed-ht-asr-999"


def test_parent_of_a_different_task_type_fails(by_strategy, seed_tasks):
    intent_seed = next(s for s in seed_tasks if s.task_type.value == "intent_classification")
    asr_variant = next(t for t in [by_strategy["contraction"], by_strategy["lexical_substitution"]] if t.task_type.value == "speech_transcription")
    bad = mutate(asr_variant, lambda d: d["provenance"]["generator"].update(parent_task_ids=[intent_seed.task_id]))
    result = only(check([bad], seed_tasks, "parent_exists")[bad.task_id])
    assert result.status is Status.FAILED and "is a intent_classification task" in result.reason


def test_parent_check_is_skipped_without_seed_data(pool):
    results = check(pool[:3], None, "parent_exists")
    assert list(results) == [DATASET_LEVEL]
    assert only(results[DATASET_LEVEL]).status is Status.SKIPPED


# ---- split leakage ---------------------------------------------------------


def with_split(task, split):
    return task.model_copy(update={"split": Split(split)})


def test_split_check_is_skipped_when_no_splits_are_assigned(pool, seed_tasks):
    results = check(pool[:5], seed_tasks, "split_leakage")
    assert only(results[DATASET_LEVEL]).status is Status.SKIPPED


def test_seed_family_in_two_splits_is_leakage(pool, seed_tasks):
    parent_id = "seed-ht-asr-004"  # has several variations
    siblings = [t for t in pool if t.provenance.generator.parent_task_ids == [parent_id]][:2]
    other = next(t for t in pool if t.provenance.generator.parent_task_ids != [parent_id])
    tasks = [with_split(siblings[0], "train"), with_split(siblings[1], "test"), with_split(other, "train")]
    results = check(tasks, seed_tasks, "split_leakage")
    for sibling in siblings:
        r = only(results[sibling.task_id])
        assert r.status is Status.FAILED and r.severity is Severity.ERROR
        assert r.metadata == {"family": parent_id, "splits": ["test", "train"]}
    assert only(results[other.task_id]).status is Status.PASSED


def test_seed_and_its_variant_in_different_splits_is_leakage(pool, seed_tasks):
    child = pool[0]
    parent_id = child.provenance.generator.parent_task_ids[0]
    seeds = [with_split(s, "train") if s.task_id == parent_id else s for s in seed_tasks]
    result = only(check([with_split(child, "test")], seeds, "split_leakage")[child.task_id])
    assert result.status is Status.FAILED


def test_unassigned_task_among_assigned_ones_needs_review(pool, seed_tasks):
    results = check([with_split(pool[0], "train"), pool[-1]], seed_tasks, "split_leakage")
    assert only(results[pool[-1].task_id]).status is Status.NEEDS_REVIEW


def test_family_based_assignment_has_no_leakage_and_is_deterministic(pool, seed_tasks):
    known = {s.task_id: s for s in seed_tasks}
    assigned = assign_splits(pool, known, salt="7")
    assert [t.split for t in assigned] == [t.split for t in assign_splits(pool, known, salt="7")]
    assert len({t.split for t in assigned}) > 1
    by_family = {}
    for t in assigned:
        by_family.setdefault(family_id(t, known), set()).add(t.split)
    assert all(len(splits) == 1 for splits in by_family.values())
    results = check(assigned, seed_tasks, "split_leakage")
    assert all(only(rs).status is Status.PASSED for rs in results.values())


# ---- task-specific ---------------------------------------------------------


def test_characters_outside_the_alphabet_need_review(record, seed_tasks):
    rec = record("asr")
    rec["reference"]["transcript"] = "Mwen renmen café ñ"
    task = parse_task(rec)
    result = only(check([task], seed_tasks, "task_specific")[task.task_id])
    assert result.status is Status.NEEDS_REVIEW and result.severity is Severity.WARNING
    assert result.metadata["characters"] == ["é", "ñ"]
    assert result.metadata["field"] == "reference.transcript"


def test_digits_in_a_transcript_need_review(record, seed_tasks):
    rec = record("asr")
    rec["reference"]["transcript"] = "Li koute 250 goud."
    task = parse_task(rec)
    result = only(check([task], seed_tasks, "task_specific")[task.task_id])
    assert result.status is Status.NEEDS_REVIEW and "digits" in result.reason


def test_seed_and_generated_text_use_only_the_expected_alphabet(pool, seed_tasks):
    for tasks in (seed_tasks, pool):
        results = check(tasks, seed_tasks, "task_specific")
        assert all(only(rs).status is Status.PASSED for rs in results.values())


def test_audio_copied_from_parent_fails(record):
    rec = record("asr")
    rec["input"] = {"audio_uri": "audio/a.wav", "duration_seconds": 1.0}
    rec["reference"]["transcript"] = "Mwen rele Mari."
    seed = parse_task(rec)
    child = RuleBasedGenerator(created_at=GENERATED_ON).generate(seed, 1)[0]
    stale_audio = mutate(child, lambda d: d.update(input={"audio_uri": "audio/a.wav", "duration_seconds": 1.0}))
    result = only(check([stale_audio], [seed], "task_specific")[stale_audio.task_id])
    assert result.status is Status.FAILED and "audio no longer matches" in result.reason


def test_changed_candidate_intents_fail(pool, seed_tasks):
    intent = next(t for t in pool if t.task_type.value == "intent_classification")
    bad = mutate(intent, lambda d: d["input"]["candidate_intents"].append("book_flight"))
    result = only(check([bad], seed_tasks, "task_specific")[bad.task_id])
    assert result.status is Status.FAILED and "candidate_intents differ" in result.reason


def test_changed_pronunciation_target_fails(by_strategy, seed_tasks):
    def change(d):
        d["input"].update(target_text="Bonjou", attempt_text="Bonjou")
        d["reference"] = {"is_correct": True, "errors": []}

    bad = mutate(by_strategy["error_removal"], change)
    reasons = [r.reason for r in check([bad], seed_tasks, "task_specific")[bad.task_id]]
    assert any("target_text differs" in r for r in reasons)


# ---- reference consistency -------------------------------------------------


def test_label_changed_from_parent_fails(pool, seed_tasks):
    intent = next(t for t in pool if t.task_type.value == "intent_classification" and t.reference.intent != "greeting")
    bad = mutate(intent, lambda d: d["reference"].update(intent="greeting"))
    reasons = [r.reason for r in check([bad], seed_tasks, "reference_consistency")[bad.task_id] if r.status is Status.FAILED]
    assert any("differs from the parent's" in r for r in reasons)


def test_same_text_with_conflicting_labels_fails(record):
    a = _intent_seed(record, "seed-a", "Konbyen sa koute?", "ask_price")
    b = _intent_seed(record, "seed-b", "konbyen sa koute", "greeting")
    results = check([a, b], None, "reference_consistency")
    for task_id, other in (("seed-a", "seed-b"), ("seed-b", "seed-a")):
        r = only(results[task_id])
        assert r.status is Status.FAILED and r.metadata["conflicts_with"] == [other]


@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("orthographic_noise", "more than case, punctuation and accents"),
        ("contraction", "more than full/short forms"),
        ("politeness_frame", "not the parent plus one known politeness frame"),
        ("lexical_substitution", "is not the parent with one"),
    ],
)
def test_edit_that_does_not_match_its_recorded_strategy_fails(by_strategy, seed_tasks, strategy, expected):
    def change(d):
        if "transcript" in d["reference"]:
            d["reference"]["transcript"] += " Mwen grangou."
        else:
            d["input"]["text"] += " Mwen grangou."

    bad = mutate(by_strategy[strategy], change)
    failed = [r for r in check([bad], seed_tasks, "reference_consistency")[bad.task_id] if r.status is Status.FAILED]
    assert failed and expected in failed[0].reason and failed[0].metadata["strategy"] == strategy


def test_pronunciation_edit_that_does_not_match_its_strategy_fails(by_strategy, seed_tasks):
    removal = by_strategy["error_removal"]
    relabelled = mutate(removal, lambda d: d["provenance"]["generator"].update(strategy="error_injection"))
    failed = [r for r in check([relabelled], seed_tasks, "reference_consistency")[relabelled.task_id] if r.status is Status.FAILED]
    assert failed and "plus exactly one new error" in failed[0].reason


def test_unknown_strategy_needs_review(pool, seed_tasks):
    odd = mutate(pool[0], lambda d: d["provenance"]["generator"].update(strategy="llm_paraphrase"))
    result = only(check([odd], seed_tasks, "reference_consistency")[odd.task_id])
    assert result.status is Status.NEEDS_REVIEW and "no rule exists" in result.reason


def test_edit_check_is_skipped_when_the_parent_is_unavailable(pool):
    result = only(check([pool[0]], None, "reference_consistency")[pool[0].task_id])
    assert result.status is Status.SKIPPED


# ---- semantic review -------------------------------------------------------


def test_semantic_review_flags_what_a_machine_cannot_judge(by_strategy, seed_tasks):
    results = check(list(by_strategy.values()), seed_tasks, "semantic_review")
    status = {name: only(results[task.task_id]).status for name, task in by_strategy.items()}
    assert status == {
        "contraction": Status.PASSED,
        "politeness_frame": Status.PASSED,
        "orthographic_noise": Status.PASSED,
        "error_removal": Status.PASSED,
        "lexical_substitution": Status.NEEDS_REVIEW,
        "error_injection": Status.NEEDS_REVIEW,
    }


def test_semantic_review_flags_llm_drafted_text(seed_tasks):
    results = check(seed_tasks, seed_tasks, "semantic_review")  # the seed set is LLM-drafted
    assert all(only(rs).status is Status.NEEDS_REVIEW for rs in results.values())


# ---- dataset manifest ------------------------------------------------------


def _generated_file(seed_tasks, tmp_path, seed_path=SEED_PATH):
    from polyflow_eval.generation.pipeline import file_sha256

    result = GenerationPipeline(RuleBasedGenerator(created_at=GENERATED_ON)).run(seed_tasks, count=10)
    out, _ = write_outputs(result, tmp_path / "syn.jsonl", {"seed_data_sha256": file_sha256(seed_path)})
    return out


def test_manifest_check_passes_when_nothing_changed(seed_tasks, tmp_path):
    run = run_validation(_generated_file(seed_tasks, tmp_path), SEED_PATH)
    result = only([r for r in run.results if r.check_name == "dataset_manifest"])
    assert result.status is Status.PASSED and result.task_id == DATASET_LEVEL


def test_manifest_check_flags_changed_seed_data(seed_tasks, tmp_path):
    out = _generated_file(seed_tasks, tmp_path)
    changed_seed = tmp_path / "seed.jsonl"
    changed_seed.write_text(SEED_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    run = run_validation(out, changed_seed)
    result = only([r for r in run.results if r.check_name == "dataset_manifest"])
    assert result.status is Status.NEEDS_REVIEW and "seed data has changed" in result.reason


def test_manifest_check_is_skipped_without_a_manifest(pool, tmp_path):
    run = run_validation(dump(pool[:3], tmp_path / "plain.jsonl"), SEED_PATH)
    assert only([r for r in run.results if r.check_name == "dataset_manifest"]).status is Status.SKIPPED


# ---- saving ----------------------------------------------------------------


def test_results_are_saved_and_reload_identically(pool, tmp_path):
    run = run_validation(dump(pool[:10], tmp_path / "d.jsonl"), SEED_PATH)
    results_path, summary_path = save_results(run.results, tmp_path / "out" / "d.validation.jsonl", run.info)
    assert load_results(results_path) == run.results
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_path.name == "d.validation.summary.json"
    assert summary["tasks"] == 10
    assert sum(summary["task_verdicts"].values()) == 10
    assert summary["by_check"]["schema"] == {"passed": 10}
    assert len(summary["dataset_sha256"]) == 64
    assert "not mean" in summary["note"]


# ---- nothing is ever automatically human-verified --------------------------


def test_generators_never_claim_review(pool):
    assert {t.provenance.review_status for t in pool} == {ReviewStatus.UNREVIEWED}
    assert all(t.provenance.reviewed_by is None for t in pool)
