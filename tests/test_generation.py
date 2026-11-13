import json
from datetime import date

import pytest

from polyflow_eval.dataset import load_dataset
from polyflow_eval.generation import (
    STRATEGY_NAMES,
    GenerationPipeline,
    LLMGenerator,
    RuleBasedGenerator,
    content_key,
    write_outputs,
)
from polyflow_eval.generation.strategies import (
    ContractionStrategy,
    ErrorInjectionStrategy,
    ErrorRemovalStrategy,
    LexicalSubstitutionStrategy,
    OrthographicNoiseStrategy,
    PolitenessFrameStrategy,
    render_attempt,
)
from polyflow_eval.schema import (
    AuthoringMethod,
    DataSource,
    ReviewStatus,
    TaskType,
    parse_task,
)

from conftest import SEED_PATH

DAY = date(2026, 1, 15)


@pytest.fixture(scope="module")
def seeds():
    return load_dataset(SEED_PATH, expected_source="seed")


@pytest.fixture
def make(record):
    """Build a seed task of a given kind with its main text replaced."""

    def build(kind: str, text: str = None, **overrides):
        rec = record(kind)
        if text is not None:
            if kind == "asr":
                rec["reference"]["transcript"] = text
            elif kind == "intent":
                rec["input"]["text"] = text
        rec.update(overrides)
        return parse_task(rec)

    return build


def texts(strategy, task):
    """Main text of each variation a strategy proposes."""
    out = []
    for v in strategy.variations(task):
        changes = v.changes
        out.append(
            changes["reference"]["transcript"] if "reference" in changes else changes["input"]["text"]
        )
    return out


# ---- strategies ------------------------------------------------------------


def test_contraction_expands_short_forms(make):
    task = make("asr", "Doktè a di m pou m bwè dlo, epi n ap ale.")
    assert "Doktè a di mwen pou mwen bwè dlo, epi nou ap ale." in texts(ContractionStrategy(), task)


def test_contraction_contracts_mwen_only_where_rules_allow(make):
    strategy = ContractionStrategy()
    assert texts(strategy, make("asr", "Mwen rele Mari.")) == ["M rele Mari."]
    # after a vowel-final word -> contracted; after a consonant-final word -> kept
    assert texts(strategy, make("asr", "Li wè manman mwen.")) == ["Li wè manman m."]
    assert texts(strategy, make("asr", "Li wè pitit mwen.")) == []


def test_contraction_does_not_touch_letters_inside_words(make):
    assert texts(ContractionStrategy(), make("asr", "Timoun yo pral lekòl.")) == []


def test_politeness_frame_wraps_single_questions(make):
    out = texts(PolitenessFrameStrategy(), make("intent", "Ki lè li ye?"))
    assert "Ki lè li ye, souple?" in out
    assert "Eskize m, ki lè li ye?" in out


@pytest.mark.parametrize(
    "text",
    [
        "Mwen byen, mèsi.",  # not a question
        "Sak pase? Sa k ap fèt?",  # more than one sentence
        "Ou ka repete sa souple?",  # already polite
        "Bonjou, kijan ou ye?",  # greeting
    ],
)
def test_politeness_frame_skips_unsuitable_text(make, text):
    task = make("intent", text)
    strategy = PolitenessFrameStrategy()
    assert not strategy.applies_to(task) or strategy.variations(task) == []


def test_politeness_prefix_keeps_capital_on_names(make):
    out = texts(PolitenessFrameStrategy(), make("intent", "Mari la?"))
    assert not any(t.startswith("Eskize m") for t in out)


def test_orthographic_noise_raises_difficulty_and_records_it(make):
    task = make("intent", "Ki kote lopital la ye, mèsi?", difficulty="easy")
    variations = OrthographicNoiseStrategy().variations(task)
    assert {v.changes["input"]["text"] for v in variations} == {
        "ki kote lopital la ye mèsi",
        "Ki kote lopital la ye, mesi?",
        "ki kote lopital la ye mesi",
    }
    for v in variations:
        assert v.changes["difficulty"] == "medium"
        assert v.params["difficulty_from"] == "easy" and v.params["difficulty_to"] == "medium"


def test_orthographic_noise_only_for_intent(make):
    assert not OrthographicNoiseStrategy().applies_to(make("asr"))


def test_lexical_substitution_swaps_within_group(make):
    out = texts(LexicalSubstitutionStrategy(), make("intent", "Ki kote lopital la ye?"))
    assert "Ki kote legliz la ye?" in out
    assert "Ki kote mache a ye?" not in out  # different group (shop)
    assert all(t.endswith(" ye?") for t in out)


def test_lexical_substitution_skips_noun_followed_by_determiner(make):
    # "bannann nan": the determiner form depends on the noun, so leave it alone.
    out = texts(LexicalSubstitutionStrategy(), make("asr", "Mango a bon, men diri bon tou."))
    assert out and all(t.startswith("Mango a") for t in out)
    assert "Mango a bon, men mayi bon tou." in out


def test_lexical_substitution_never_duplicates_a_word_already_present(make):
    out = texts(LexicalSubstitutionStrategy(), make("asr", "Mwen achte diri ak pwa."))
    assert "Mwen achte pwa ak pwa." not in out
    assert "Mwen achte mayi ak pwa." in out


def test_lexical_substitution_preserves_sentence_initial_capital(make):
    out = texts(LexicalSubstitutionStrategy(), make("asr", "Manman mwen la."))
    assert "Papa mwen la." in out


def test_render_attempt_applies_all_error_types():
    errors = [
        {"word_index": 0, "error_type": "mispronunciation", "expected": "Chen", "produced": "Chèn"},
        {"word_index": 2, "error_type": "insertion", "produced": "nan"},
        {"word_index": 3, "error_type": "omission", "expected": "a"},
    ]
    assert render_attempt("Chen an kouri a.", errors) == "Chèn an nan kouri"


def test_error_removal_recomputes_reference(make):
    task = make("pron")
    (variation,) = ErrorRemovalStrategy().variations(task)
    assert variation.changes["input"]["attempt_text"] == "Li gen ven an"
    assert variation.changes["reference"] == {"is_correct": True, "errors": []}


def test_error_removal_not_applicable_to_correct_attempts(make, record):
    rec = record("pron")
    rec["input"]["attempt_text"] = rec["input"]["target_text"]
    rec["reference"] = {"is_correct": True, "errors": []}
    assert not ErrorRemovalStrategy().applies_to(parse_task(rec))


def test_error_injection_adds_one_error_on_an_untouched_word(make):
    task = make("pron")  # "Li gen ven an", existing error on word 2
    variations = ErrorInjectionStrategy().variations(task)
    assert variations
    for v in variations:
        errors = v.changes["reference"]["errors"]
        assert len(errors) == 2
        assert v.changes["reference"]["is_correct"] is False
        assert v.params["word_index"] != 2
    attempts = {v.changes["input"]["attempt_text"] for v in variations}
    assert "Li gèn vèn an" in attempts


# ---- RuleBasedGenerator ----------------------------------------------------


def all_variations(seeds, **kwargs):
    gen = RuleBasedGenerator(created_at=DAY, **kwargs)
    return [(seed, task) for seed in seeds for task in gen.generate(seed, 1000)]


def test_generated_tasks_are_marked_synthetic_with_full_provenance(seeds):
    pairs = all_variations(seeds, seed=3)
    assert len(pairs) >= 100
    for seed, task in pairs:
        prov = task.provenance
        assert task.task_id.startswith("syn-") and not task.task_id.startswith("seed-")
        assert prov.source is DataSource.SYNTHETIC
        assert prov.authoring is AuthoringMethod.PROGRAMMATIC
        assert prov.review_status is ReviewStatus.UNREVIEWED
        assert prov.reviewed_by is None
        assert prov.created_at == DAY
        assert prov.generator.name == "rule_based"
        assert prov.generator.seed == 3
        assert prov.generator.parent_task_ids == [seed.task_id]
        assert prov.generator.strategy in STRATEGY_NAMES
        assert prov.generator.params["claim"] in {
            "same_meaning_expected",
            "same_label_expected",
            "reference_recomputed",
        }


def test_generated_tasks_keep_type_and_language_and_differ_from_parent(seeds):
    for seed, task in all_variations(seeds):
        assert task.task_type is seed.task_type
        assert task.language == seed.language
        assert content_key(task) != content_key(seed)


def test_generated_tasks_pass_strict_schema_validation(seeds):
    for _, task in all_variations(seeds):
        assert parse_task(task.model_dump_json()) == task


def test_generated_ids_are_unique_and_content_derived(seeds):
    tasks = [task for _, task in all_variations(seeds)]
    assert len({t.task_id for t in tasks}) == len(tasks)
    # Same content under a different random seed keeps the same ID.
    other = {t.task_id for _, t in all_variations(seeds, seed=99)}
    assert {t.task_id for t in tasks} == other


def test_intent_label_and_candidates_are_never_changed(seeds):
    for seed, task in all_variations(seeds):
        if task.task_type is TaskType.INTENT_CLASSIFICATION:
            assert task.reference == seed.reference
            assert task.input.candidate_intents == seed.input.candidate_intents


def test_pronunciation_target_is_never_changed(seeds):
    for seed, task in all_variations(seeds):
        if task.task_type is TaskType.PRONUNCIATION_EVALUATION:
            assert task.input.target_text == seed.input.target_text


def test_num_variations_is_an_upper_bound(seeds):
    gen = RuleBasedGenerator(created_at=DAY)
    for seed in seeds:
        assert len(gen.generate(seed, 2)) <= 2
    assert gen.generate(seeds[0], 0) == []


def test_same_seed_gives_identical_output(seeds):
    def run():
        gen = RuleBasedGenerator(seed=7, created_at=DAY)
        return [t.model_dump_json() for s in seeds for t in gen.generate(s, 2)]

    assert run() == run()


def test_different_seed_changes_the_selection(seeds):
    def run(seed):
        gen = RuleBasedGenerator(seed=seed, created_at=DAY)
        return [t.task_id for s in seeds for t in gen.generate(s, 1)]

    assert run(1) != run(2)


def test_result_for_a_seed_task_does_not_depend_on_other_tasks(seeds):
    target = seeds[4]
    alone = RuleBasedGenerator(seed=5, created_at=DAY).generate(target, 3)
    gen = RuleBasedGenerator(seed=5, created_at=DAY)
    for other in seeds[:4]:
        gen.generate(other, 3)
    assert gen.generate(target, 3) == alone


def test_strategy_selection_and_order_independence(seeds):
    gen = RuleBasedGenerator(strategies=["lexical_substitution", "contraction"], created_at=DAY)
    assert gen.strategy_names == ["contraction", "lexical_substitution"]
    used = {t.provenance.generator.strategy for s in seeds for t in gen.generate(s, 1000)}
    assert used == {"contraction", "lexical_substitution"}


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="unknown strategy: back_translation"):
        RuleBasedGenerator(strategies=["back_translation"])


def test_variation_of_a_task_with_audio_drops_the_audio(make, record):
    rec = record("asr")
    rec["reference"]["transcript"] = "Mwen rele Mari."
    rec["input"] = {"audio_uri": "audio/a.wav", "duration_seconds": 1.5}
    tasks = RuleBasedGenerator(created_at=DAY).generate(parse_task(rec), 10)
    assert tasks
    assert all(t.input.audio_uri is None and t.input.duration_seconds is None for t in tasks)


# ---- GenerationPipeline ----------------------------------------------------


def run_pipeline(seeds, count=100, seed=0, **kwargs):
    gen = RuleBasedGenerator(seed=seed, created_at=DAY, strategies=kwargs.pop("strategies", None))
    return GenerationPipeline(gen).run(seeds, count=count, **kwargs)


def test_pipeline_generates_100_tasks_from_the_seed_set(seeds):
    result = run_pipeline(seeds, count=100)
    assert len(result.tasks) == 100
    assert result.report.generated == 100 and result.report.shortfall == 0
    assert sum(result.report.by_strategy.values()) == 100
    assert sum(result.report.by_task_type.values()) == 100


def test_pipeline_output_has_unique_ids_and_no_duplicate_content(seeds):
    result = run_pipeline(seeds, count=100)
    ids = [t.task_id for t in result.tasks]
    assert len(set(ids)) == 100
    assert not set(ids) & {s.task_id for s in seeds}
    keys = [content_key(t) for t in result.tasks] + [content_key(s) for s in seeds]
    assert len(set(keys)) == len(keys)


def test_pipeline_every_task_has_a_parent_in_the_seed_set(seeds):
    seed_ids = {s.task_id for s in seeds}
    for task in run_pipeline(seeds, count=100).tasks:
        (parent,) = task.provenance.generator.parent_task_ids
        assert parent in seed_ids


def test_pipeline_spreads_output_across_seeds(seeds):
    result = run_pipeline(seeds, count=30)
    parents = [t.provenance.generator.parent_task_ids[0] for t in result.tasks]
    assert len(set(parents)) == 30  # one each before any seed gets a second


def test_pipeline_is_reproducible(seeds):
    first = [t.model_dump_json() for t in run_pipeline(seeds, seed=11).tasks]
    second = [t.model_dump_json() for t in run_pipeline(seeds, seed=11).tasks]
    assert first == second
    assert first != [t.model_dump_json() for t in run_pipeline(seeds, seed=12).tasks]


def test_pipeline_task_type_filter(seeds):
    result = run_pipeline(seeds, count=10, task_types=["pronunciation_evaluation"])
    assert {t.task_type for t in result.tasks} == {TaskType.PRONUNCIATION_EVALUATION}


def test_pipeline_reports_shortfall_instead_of_padding(seeds):
    result = run_pipeline(seeds, count=10_000)
    assert 100 <= result.report.generated < 10_000
    assert result.report.shortfall == 10_000 - result.report.generated
    assert len(result.tasks) == result.report.generated


def test_pipeline_rejects_non_seed_input(seeds):
    synthetic = run_pipeline(seeds, count=1).tasks
    with pytest.raises(ValueError, match="only seed tasks"):
        run_pipeline(seeds + synthetic, count=1)


def test_pipeline_rejects_non_positive_count(seeds):
    with pytest.raises(ValueError, match="positive"):
        run_pipeline(seeds, count=0)


def test_pipeline_fails_loudly_on_a_generator_that_breaks_the_contract(seeds):
    class WrongParent(RuleBasedGenerator):
        def generate(self, seed_task, num_variations):
            return super().generate(seeds[3], num_variations)  # ignores the seed it was given

    with pytest.raises(ValueError, match="parent_task_ids must be"):
        GenerationPipeline(WrongParent(created_at=DAY)).run(seeds[:1], count=1)


def test_write_outputs_round_trips_and_writes_manifest(seeds, tmp_path):
    result = run_pipeline(seeds, count=20)
    out, manifest_path = write_outputs(result, tmp_path / "syn" / "out.jsonl", {"seed": 0})

    assert load_dataset(out, expected_source="synthetic") == result.tasks
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_path.name == "out.manifest.json"
    assert manifest["config"] == {"seed": 0}
    assert manifest["report"]["generated"] == 20
    assert len(manifest["output_sha256"]) == 64
    assert "unreviewed" in manifest["note"]


def test_write_outputs_is_byte_identical_across_runs(seeds, tmp_path):
    a, _ = write_outputs(run_pipeline(seeds), tmp_path / "a.jsonl", {})
    b, _ = write_outputs(run_pipeline(seeds), tmp_path / "b.jsonl", {})
    assert a.read_bytes() == b.read_bytes()


# ---- LLMGenerator (interface only; uses a fake client) ---------------------


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def test_llm_generator_builds_llm_assisted_unreviewed_tasks(make):
    seed = make("intent", "Konbyen sa koute?")
    client = FakeClient(json.dumps(["Ki pri sa a?", "  Sa koute konbyen?  ", "Konbyen sa koute?"]))
    tasks = LLMGenerator(client, model_name="fake-model", created_at=DAY).generate(seed, 5)

    assert [t.input.text for t in tasks] == ["Ki pri sa a?", "Sa koute konbyen?"]  # copy of seed dropped
    assert "Konbyen sa koute?" in client.prompts[0]
    for task in tasks:
        assert task.task_id.startswith("syn-")
        assert task.reference == seed.reference
        assert task.provenance.authoring is AuthoringMethod.LLM_ASSISTED
        assert task.provenance.review_status is ReviewStatus.UNREVIEWED
        assert task.provenance.generator.name == "llm"
        assert task.provenance.generator.strategy == "llm_paraphrase"
        assert task.provenance.generator.params["model"] == "fake-model"
        assert task.provenance.generator.parent_task_ids == [seed.task_id]


@pytest.mark.parametrize("reply", ["not json", '{"a": 1}', "[1, 2]"])
def test_llm_generator_discards_unusable_output(make, reply):
    gen = LLMGenerator(FakeClient(reply), model_name="fake-model")
    assert gen.generate(make("intent"), 3) == []
    assert len(gen.rejected) == 1 and "unusable model output" in gen.rejected[0].reason


def test_llm_generator_discards_invalid_rewrites(make):
    gen = LLMGenerator(FakeClient(json.dumps(["", "Ki pri sa a?"])), model_name="fake-model")
    tasks = gen.generate(make("intent"), 3)
    assert [t.input.text for t in tasks] == ["Ki pri sa a?"]
    assert len(gen.rejected) == 1


def test_llm_generator_requires_a_client_and_skips_pronunciation(make):
    with pytest.raises(ValueError, match="no LLM provider is bundled"):
        LLMGenerator(None, model_name="x")
    client = FakeClient("[]")
    assert LLMGenerator(client, model_name="x").generate(make("pron"), 3) == []
    assert client.prompts == []


def test_llm_generator_works_in_the_pipeline(make):
    seed = make("intent", "Konbyen sa koute?")
    gen = LLMGenerator(FakeClient(json.dumps(["Ki pri sa a?"])), model_name="fake-model")
    result = GenerationPipeline(gen).run([seed], count=5)
    assert result.report.generated == 1 and result.report.shortfall == 4
