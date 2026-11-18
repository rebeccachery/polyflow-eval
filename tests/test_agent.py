"""Agent evaluation extension: schema, simulated tools, generation, validation, scoring, runner."""

import copy
import json
from datetime import date

import pytest
from pydantic import ValidationError

from polyflow_eval.agent.adapters import AgentAdapter
from polyflow_eval.agent.baseline import BaselineAgent
from polyflow_eval.agent.environment import (
    HT_EVERYDAY_V0,
    INVALID_ARGUMENTS,
    TOOL_ERROR,
    TOOL_NOT_AVAILABLE,
    UNKNOWN_TOOL,
    CallLimitReached,
    ToolSession,
    replay,
)
from polyflow_eval.agent.judging import JUDGED_FILE, RUBRIC, Judge, judge_run, write_judgments
from polyflow_eval.agent.scoring import answer_contains, score_agent_task
from polyflow_eval.cli import main
from polyflow_eval.dataset import load_dataset
from polyflow_eval.evaluation import (
    BaselineAdapter,
    EvalConfig,
    PrecomputedAdapter,
    compare_runs,
    run_evaluation,
    write_run,
)
from polyflow_eval.generation import GenerationPipeline, RuleBasedGenerator
from polyflow_eval.generation.strategies import LexicalSubstitutionStrategy, SlotSubstitutionStrategy
from polyflow_eval.schema import AgentToolUseTask, TaskType, parse_task
from polyflow_eval.validation import Status, validate_tasks

from conftest import REPO_ROOT, SEED_PATH

AGENT_SEED_PATH = REPO_ROOT / "data" / "seed" / "ht_agent_seed_v0.jsonl"
EXAMPLE_REPORT = REPO_ROOT / "examples" / "agent_demo_report.md"
TOOLS = ["get_weather", "convert_currency", "get_balance", "send_money"]
ALLOW = EvalConfig(allow_unreviewed=True)


def agent_record(request="Ki tan l ap fè Okap demen?", calls=None, must=("lapli",), task_id="seed-test-agent-001"):
    if calls is None:
        calls = [{"tool": "get_weather", "arguments": {"city": "Okap", "day": "tomorrow"}}]
    return {
        "task_id": task_id,
        "task_type": "agent_tool_use",
        "language": "ht",
        "input": {"user_request": request, "environment": "ht_everyday_v0", "available_tools": list(TOOLS)},
        "reference": {"tool_calls": calls, "answer_must_include": list(must)},
        "difficulty": "easy",
        "metadata": {},
        "provenance": {
            "source": "seed", "authoring": "human", "created_by": "test",
            "created_at": "2026-01-01", "review_status": "unreviewed",
        },
    }


WEATHER = parse_task(agent_record())
SEND = parse_task(agent_record(
    "Voye 500 goud bay Mari.",
    [{"tool": "send_money", "arguments": {"recipient": "Mari", "amount": 500}}],
    ("500", "Mari"), "seed-test-agent-002",
))
GREETING = parse_task(agent_record("Bonjou! Kijan ou ye?", [], (), "seed-test-agent-003"))


class Scripted(AgentAdapter):
    """An agent that makes fixed calls and gives a fixed answer."""

    name, version = "scripted", "test"

    def __init__(self, calls=(), answer="", error=None):
        self.calls, self.answer, self.error = list(calls), answer, error

    def respond(self, request, call_tool):
        for tool, arguments in self.calls:
            call_tool(tool, arguments)
        if self.error:
            raise self.error
        return self.answer


def score(task, calls=(), answer="", error=None):
    prediction = Scripted(calls, answer, error).predict(task)
    return score_agent_task(task, prediction.status, prediction.output), prediction


@pytest.fixture(scope="module")
def agent_seeds():
    return load_dataset(AGENT_SEED_PATH, expected_source="seed")


@pytest.fixture(scope="module")
def generated(agent_seeds):
    generator = RuleBasedGenerator(seed=0, created_at=date(2026, 11, 16))
    return GenerationPipeline(generator).run(agent_seeds, count=60).tasks


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def test_agent_task_is_one_of_the_task_types():
    assert isinstance(WEATHER, AgentToolUseTask)
    assert WEATHER.task_type is TaskType.AGENT_TOOL_USE
    assert WEATHER.has_audio is None


def test_reference_may_only_call_available_tools():
    record = agent_record()
    record["input"]["available_tools"] = ["get_balance"]
    with pytest.raises(ValidationError, match="not one of input.available_tools"):
        parse_task(record)


@pytest.mark.parametrize("change", [
    lambda r: r["input"].update(available_tools=["get_weather", "get_weather"]),
    lambda r: r["input"].update(available_tools=[]),
    lambda r: r["input"].update(user_request=" "),
    lambda r: r["reference"].update(answer_must_include=["lapli", "lapli"]),
    lambda r: r["reference"]["tool_calls"][0].update(extra="x"),
    lambda r: r["input"].update(state={"balance": 1}),
])
def test_malformed_agent_tasks_are_rejected(change):
    record = agent_record()
    change(record)
    with pytest.raises(ValidationError):
        parse_task(record)


def test_argument_types_survive_strict_json_parsing():
    record = agent_record()
    record["reference"]["tool_calls"][0]["arguments"] = {"a": 500, "b": True, "c": "x", "d": 1.5}
    arguments = parse_task(json.dumps(record)).reference.tool_calls[0].arguments
    assert [type(v) for v in arguments.values()] == [int, bool, str, float]


# --------------------------------------------------------------------------
# Simulated environment
# --------------------------------------------------------------------------


def test_tools_return_fixed_results_and_sessions_do_not_share_state():
    first, second = ToolSession(HT_EVERYDAY_V0), ToolSession(HT_EVERYDAY_V0)
    sent = first.call("send_money", {"recipient": "Mari", "amount": 500})
    assert sent.ok and sent.data["balance_after"] == 11500
    assert first.call("get_balance").data["balance"] == 11500
    assert second.call("get_balance").data["balance"] == 12000  # untouched by the other session
    assert HT_EVERYDAY_V0.initial_state["account"] == {"balance": 12000, "transfers": []}

    weather = second.call("get_weather", {"city": "Okap", "day": "tomorrow"})
    assert weather.data == {"city": "Okap", "day": "tomorrow", "condition": "lapli", "temperature_c": 28}
    assert second.call("convert_currency", {"amount": 50, "from_currency": "USD", "to_currency": "HTG"}).data["amount"] == 6500
    assert second.call("convert_currency", {"amount": 2600, "from_currency": "HTG", "to_currency": "USD"}).data["amount"] == 20


def test_replaying_the_same_calls_gives_the_same_results_and_state():
    calls = [
        {"tool": "send_money", "arguments": {"recipient": "Jan", "amount": 250}},
        {"tool": "get_balance", "arguments": {}},
        {"tool": "get_weather", "arguments": {"city": "Nowhere", "day": "today"}},
    ]
    a, b = replay("ht_everyday_v0", TOOLS, calls), replay("ht_everyday_v0", TOOLS, calls)
    assert a.state == b.state
    assert [r.result for r in a.records] == [r.result for r in b.records]


@pytest.mark.parametrize("tool, arguments, kind", [
    ("get_time", {}, UNKNOWN_TOOL),
    ("get_weather", {"city": "Okap"}, INVALID_ARGUMENTS),  # missing argument
    ("get_weather", {"city": "Okap", "day": "today", "unit": "c"}, INVALID_ARGUMENTS),  # unknown argument
    ("get_weather", {"city": "Port-au-Prince", "day": "today"}, INVALID_ARGUMENTS),  # not an allowed value
    ("send_money", {"recipient": "Mari", "amount": "500"}, INVALID_ARGUMENTS),  # wrong type
    ("send_money", {"recipient": "Mari", "amount": 500.0}, INVALID_ARGUMENTS),  # a float is not an integer
    ("send_money", {"recipient": "Mari", "amount": True}, INVALID_ARGUMENTS),  # nor is a boolean
    ("send_money", {"recipient": "Mari", "amount": 0}, INVALID_ARGUMENTS),  # below the minimum
    ("get_balance", "everything", INVALID_ARGUMENTS),  # arguments must be an object
    ("send_money", {"recipient": "Mari", "amount": 50000}, TOOL_ERROR),  # more than the balance
    ("convert_currency", {"amount": 5, "from_currency": "USD", "to_currency": "USD"}, TOOL_ERROR),
])
def test_calls_that_cannot_run_return_an_error_and_change_nothing(tool, arguments, kind):
    session = ToolSession(HT_EVERYDAY_V0)
    result = session.call(tool, arguments)
    assert not result.ok and result.error_kind == kind and result.error
    assert session.state == HT_EVERYDAY_V0.initial_state
    assert len(session.records) == 1  # rejected calls are logged too


def test_a_tool_not_offered_for_the_task_cannot_be_called():
    session = ToolSession(HT_EVERYDAY_V0, available_tools=["get_weather"])
    assert session.call("send_money", {"recipient": "Mari", "amount": 5}).error_kind == TOOL_NOT_AVAILABLE
    assert [t["name"] for t in session.describe_tools()] == ["get_weather"]


def test_the_call_limit_stops_a_runaway_agent():
    session = ToolSession(HT_EVERYDAY_V0, max_calls=2)
    session.call("get_balance")
    session.call("get_balance")
    with pytest.raises(CallLimitReached):
        session.call("get_balance")


def test_tool_descriptions_say_what_arguments_are_allowed():
    described = {t["name"]: t for t in ToolSession(HT_EVERYDAY_V0).describe_tools()}
    weather = described["get_weather"]["parameters"]
    assert weather["required"] == ["city", "day"]
    assert weather["properties"]["day"]["enum"] == ["today", "tomorrow"]
    assert described["send_money"]["parameters"]["properties"]["amount"] == {
        "type": "integer", "description": "Amount in gourdes (HTG).", "minimum": 1,
    }


# --------------------------------------------------------------------------
# Seed data, generation and validation (the existing pipeline)
# --------------------------------------------------------------------------


def test_agent_seed_set_is_small_varied_and_marked_unreviewed(agent_seeds):
    assert 10 <= len(agent_seeds) <= 30
    assert {t.task_type for t in agent_seeds} == {TaskType.AGENT_TOOL_USE}
    assert {t.difficulty.value for t in agent_seeds} == {"easy", "medium", "hard"}
    assert {len(t.reference.tool_calls) for t in agent_seeds} == {0, 1, 2}  # no tool, one tool, two steps
    assert {c.tool for t in agent_seeds for c in t.reference.tool_calls} == set(TOOLS)
    assert {(t.provenance.authoring.value, t.provenance.review_status.value) for t in agent_seeds} == {
        ("llm_assisted", "unreviewed")
    }


def test_agent_seeds_pass_the_existing_validation_checks(agent_seeds):
    results, _ = validate_tasks(agent_seeds, seeds=agent_seeds)
    assert [r for r in results if r.status is Status.FAILED] == []
    consistency = [r for r in results if r.check_name == "reference_consistency"]
    assert len(consistency) == len(agent_seeds) and all(r.status is Status.PASSED for r in consistency)
    # LLM-drafted and unreviewed, so every one is routed to a person.
    assert sum(1 for r in results if r.check_name == "semantic_review" and r.status is Status.NEEDS_REVIEW) == len(agent_seeds)


def test_generation_from_agent_seeds_is_reproducible(agent_seeds, generated):
    again = GenerationPipeline(RuleBasedGenerator(seed=0, created_at=date(2026, 11, 16))).run(agent_seeds, count=60).tasks
    assert [t.model_dump_json() for t in again] == [t.model_dump_json() for t in generated]
    assert len(generated) == 60
    strategies = {t.provenance.generator.strategy for t in generated}
    assert strategies == {"contraction", "politeness_frame", "slot_substitution"}
    assert all(t.provenance.review_status.value == "unreviewed" for t in generated)


def test_slot_substitution_recomputes_the_reference_in_the_simulator():
    variations = SlotSubstitutionStrategy().variations(WEATHER)
    by_swap = {(v.params["slot"], v.params["with"]): v.changes for v in variations}
    assert set(by_swap) == {
        ("city", "Pòtoprens"), ("city", "Jakmèl"), ("city", "Gonayiv"), ("city", "Okay"), ("day", "jodi a"),
    }
    jakmel = by_swap[("city", "Jakmèl")]
    assert jakmel["input"]["user_request"] == "Ki tan l ap fè Jakmèl demen?"
    assert jakmel["reference"] == {
        "tool_calls": [{"tool": "get_weather", "arguments": {"city": "Jakmèl", "day": "tomorrow"}}],
        "answer_must_include": ["nyaj"],  # Jakmèl tomorrow, not the parent's "lapli"
    }
    today = by_swap[("day", "jodi a")]
    assert today["input"]["user_request"] == "Ki tan l ap fè Okap jodi a?"
    assert today["reference"]["tool_calls"][0]["arguments"] == {"city": "Okap", "day": "today"}

    sends = SlotSubstitutionStrategy().variations(SEND)
    to_jan = next(v.changes for v in sends if v.params["with"] == "Jan")
    assert to_jan["reference"]["answer_must_include"] == ["500", "Jan"]
    assert next(v.changes for v in sends if v.params["with"] == "250")["reference"]["answer_must_include"] == ["250", "Mari"]


def test_slot_substitution_skips_what_it_cannot_recompute(agent_seeds):
    strategy = SlotSubstitutionStrategy()
    multi_step = next(t for t in agent_seeds if len(t.reference.tool_calls) == 2)
    assert not strategy.applies_to(multi_step)  # a later argument depends on an earlier result
    assert not strategy.applies_to(GREETING)

    in_words = next(t for t in agent_seeds if t.metadata.get("scenario") == "number_in_words")
    assert {v.params["slot"] for v in strategy.variations(in_words)} == {"recipient"}  # "senk san" is left alone

    # 2600 HTG is 20 USD; other amounts give fractions and are left out.
    to_usd = parse_task(agent_record(
        "Mwen gen 2600 goud. Konbyen dola ameriken sa fè?",
        [{"tool": "convert_currency", "arguments": {"amount": 2600, "from_currency": "HTG", "to_currency": "USD"}}],
        ("20",),
    ))
    assert strategy.variations(to_usd) == []


def test_word_swapping_strategy_leaves_agent_requests_alone():
    # "Mari" is in the word lists; swapping it would leave the reference pointing at the wrong contact.
    assert not LexicalSubstitutionStrategy().applies_to(SEND)


def test_generated_agent_tasks_pass_the_existing_validation_checks(agent_seeds, generated):
    results, _ = validate_tasks(generated, seeds=agent_seeds)
    assert [r for r in results if r.status is Status.FAILED] == []
    by_check = {}
    for r in results:
        by_check.setdefault(r.check_name, []).append(r.status)
    assert all(s is Status.PASSED for s in by_check["reference_consistency"])
    assert all(s is Status.PASSED for s in by_check["task_specific"])
    swapped = {t.task_id for t in generated if t.provenance.generator.strategy == "slot_substitution"}
    flagged = {r.task_id for r in results if r.check_name == "semantic_review" and r.status is Status.NEEDS_REVIEW}
    assert flagged == swapped  # a changed request goes to a person; a reworded one does not


def _failures(tasks, seeds, check):
    results, _ = validate_tasks(tasks, seeds=seeds)
    return [r.reason for r in results if r.check_name == check and r.status is Status.FAILED]


def _edited(task, **changes):
    data = task.model_dump(mode="json")
    for path, value in changes.items():
        section, key = path.split("__")
        data[section][key] = value
    return parse_task(data)


def test_validation_catches_a_reference_that_does_not_run_or_cannot_be_checked(agent_seeds):
    bad_city = _edited(WEATHER, reference__tool_calls=[{"tool": "get_weather", "arguments": {"city": "Miami", "day": "today"}}])
    assert "does not run" in _failures([bad_city], [], "reference_consistency")[0]

    wrong_value = _edited(WEATHER, reference__answer_must_include=["solèy"])
    assert "'solèy' is not returned by any reference call" in _failures([wrong_value], [], "reference_consistency")[0]

    unknown = _edited(WEATHER, input__environment="mars_v9")
    assert "unknown environment 'mars_v9'" in _failures([unknown], [], "task_specific")[0]

    no_such_tool = _edited(GREETING, input__available_tools=["get_weather", "book_flight"])
    assert "no tool named: book_flight" in _failures([no_such_tool], [], "task_specific")[0]

    results, _ = validate_tasks([_edited(WEATHER, reference__answer_must_include=[])], seeds=[])
    assert any(r.status is Status.NEEDS_REVIEW and "cannot be checked" in r.reason for r in results)


def test_validation_catches_a_variation_whose_reference_no_longer_matches_its_edit(agent_seeds, generated):
    swapped = next(t for t in generated if t.provenance.generator.params.get("slot") == "city")
    parent = next(s for s in agent_seeds if s.task_id == swapped.provenance.generator.parent_task_ids[0])
    stale = _edited(swapped, reference__tool_calls=parent.model_dump(mode="json")["reference"]["tool_calls"],
                    reference__answer_must_include=parent.model_dump(mode="json")["reference"]["answer_must_include"])
    assert "recorded strategy is 'slot_substitution'" in _failures([stale], agent_seeds, "reference_consistency")[0]

    reworded = next(t for t in generated if t.provenance.generator.strategy == "politeness_frame"
                    and t.reference.tool_calls and t.reference.tool_calls[0].tool == "get_weather")
    drifted = _edited(reworded, reference__answer_must_include=[])
    assert any("only rewords the request" in r for r in _failures([drifted], agent_seeds, "reference_consistency"))


# --------------------------------------------------------------------------
# Deterministic scoring
# --------------------------------------------------------------------------

OKAP = ("get_weather", {"city": "Okap", "day": "tomorrow"})
SEND_MARI = ("send_money", {"recipient": "Mari", "amount": 500})


def test_a_correct_episode_passes_every_check():
    row, prediction = score(WEATHER, [OKAP], "Demen ap gen lapli Okap.")
    assert prediction.output == {
        "tool_calls": [{"tool": "get_weather", "arguments": {"city": "Okap", "day": "tomorrow"}}],
        "final_answer": "Demen ap gen lapli Okap.",
    }
    assert row["task_completed"] and row["failures"] == []
    assert (row["tool_selection_correct"], row["tool_arguments_correct"], row["final_state_correct"], row["final_answer_correct"]) == (True,) * 4
    assert (row["tool_calls"], row["invalid_tool_calls"], row["unnecessary_tool_calls"]) == (1, 0, 0)


@pytest.mark.parametrize("task, calls, answer, failures, flags", [
    # (selection, arguments, state, answer)
    (WEATHER, [], "Lapli.", ["missing_tool_call"], (False, False, True, True)),
    (WEATHER, [("get_balance", {})], "Lapli.", ["missing_tool_call", "wrong_tool"], (False, False, True, True)),
    (WEATHER, [("get_weather", {"city": "Jakmèl", "day": "tomorrow"})], "Nyaj.", ["wrong_arguments", "answer_missing_value"], (True, False, True, False)),
    (WEATHER, [OKAP], "", ["no_final_answer"], (True, True, True, False)),
    (WEATHER, [OKAP], "Mwen pa konnen.", ["answer_missing_value"], (True, True, True, False)),
    (SEND, [("send_money", {"recipient": "Mari", "amount": 50})], "Mwen voye 500 goud bay Mari.", ["wrong_arguments", "wrong_final_state"], (True, False, False, True)),
    (SEND, [], "Mwen voye 500 goud bay Mari.", ["missing_tool_call", "wrong_final_state"], (False, False, False, True)),
    (SEND, [SEND_MARI, SEND_MARI], "Mwen voye 500 goud bay Mari.", ["unnecessary_tool_call", "wrong_final_state"], (True, True, False, True)),
    (GREETING, [("get_balance", {})], "Bonjou!", ["wrong_tool", "unnecessary_tool_call"], (False, None, True, True)),
    (GREETING, [SEND_MARI], "Bonjou!", ["wrong_tool", "unnecessary_tool_call", "wrong_final_state"], (False, None, False, True)),
])
def test_each_kind_of_failure_is_detected_and_recorded(task, calls, answer, failures, flags):
    row, _ = score(task, calls, answer)
    assert row["failures"] == failures
    assert (row["tool_selection_correct"], row["tool_arguments_correct"], row["final_state_correct"], row["final_answer_correct"]) == flags
    assert row["task_completed"] is False


def test_invalid_and_unnecessary_calls_are_counted_without_failing_a_finished_task():
    bad = ("get_weather", {"city": "Cap-Haïtien", "day": "tomorrow"})
    row, _ = score(WEATHER, [bad, OKAP], "Lapli.")
    assert row["task_completed"] and row["invalid_tool_calls"] == 1 and row["failures"] == ["invalid_tool_call"]
    assert [(c["ok"], c["error_kind"]) for c in row["calls"]] == [(False, "invalid_arguments"), (True, None)]

    row, _ = score(WEATHER, [OKAP, OKAP], "Lapli.")  # a harmless repeated lookup
    assert row["task_completed"] and row["unnecessary_tool_calls"] == 1 and row["failures"] == ["unnecessary_tool_call"]

    row, _ = score(GREETING, [], "Bonjou! Mwen byen.")
    assert row["task_completed"] and row["tool_arguments_correct"] is None


def test_a_call_with_the_right_values_but_the_wrong_type_does_not_count():
    row, _ = score(SEND, [("send_money", {"recipient": "Mari", "amount": 500.0})], "Mwen voye 500 goud bay Mari.")
    assert row["tool_arguments_correct"] is False and row["invalid_tool_calls"] == 1 and not row["task_completed"]


def test_an_agent_that_crashes_fails_the_task_but_its_calls_are_kept():
    row, prediction = score(SEND, [SEND_MARI], "ignored", error=RuntimeError("model timed out"))
    assert prediction.status == "failed" and prediction.detail == "RuntimeError: model timed out"
    assert prediction.output["tool_calls"] == [{"tool": "send_money", "arguments": {"recipient": "Mari", "amount": 500}}]
    assert row["failures"] == ["not_answered"] and row["tool_calls"] == 1
    assert not any(row[k] for k in ("task_completed", "tool_selection_correct", "tool_arguments_correct", "final_state_correct", "final_answer_correct"))


def test_an_agent_that_loops_is_stopped_and_recorded_as_failed():
    row, prediction = score(WEATHER, [("get_balance", {})] * 9, "Lapli.")
    assert prediction.status == "failed" and "more than 5 tool calls" in prediction.detail
    assert row["tool_calls"] == 5 and row["failures"] == ["not_answered"]


def test_agent_only_sees_the_request_and_the_tools():
    seen = {}

    class Nosy(AgentAdapter):
        name, version = "nosy", "test"

        def respond(self, request, call_tool):
            seen.update(vars(request))
            return 42  # not text

    prediction = Nosy().predict(SEND)
    assert set(seen) == {"task_id", "language", "user_request", "tools"}
    assert "balance_after" not in json.dumps(seen) and "answer_must_include" not in json.dumps(seen)
    assert prediction.status == "failed" and "not text" in prediction.detail
    assert Nosy().predict(load_dataset(SEED_PATH)[0]).status == "abstained"  # not an agent task


@pytest.mark.parametrize("answer, value, expected", [
    ("Demen: lapli, 28 degre.", "28", True),
    ("Li pral fè 128 degre.", "28", False),
    ("Li pral fè 28.5 degre.", "28", False),
    ("Li pral fè 28,5 degre.", "28", False),
    ("Sa fè 6,500 goud.", "6500", True),
    ("Sa fè 6 500 goud.", "6500", True),
    ("Sa fè 6.500 goud.", "6500", True),
    ("Ou gen 12000 goud.", "12000", True),
    ("Ou gen 112000 goud.", "12000", False),
    ("Tan an: SOLEY!", "solèy", True),
    ("Mwen voye l bay Marie.", "Mari", False),
    ("Mwen voye l bay Mari.", "Mari", True),
    ("", "Mari", False),
])
def test_answer_check_matches_whole_numbers_and_whole_words(answer, value, expected):
    assert answer_contains(answer, value) is expected


# --------------------------------------------------------------------------
# Runner integration, baselines and reproducibility
# --------------------------------------------------------------------------


def test_keyword_agent_handles_plain_requests_and_fails_the_hard_ones(agent_seeds):
    run = run_evaluation(agent_seeds, BaselineAgent({"strategy": "keyword"}), ALLOW)
    failed = {r["task_id"]: r["metrics"]["failures"] for r in run.per_task if r["metrics"]["failures"]}
    hard = {t.task_id for t in agent_seeds if t.difficulty.value == "hard"}
    assert set(failed) == hard and len(hard) == 3
    scenario = {t.metadata["scenario"]: failed[t.task_id] for t in agent_seeds if t.task_id in failed}
    assert scenario["number_in_words"] == ["missing_tool_call", "wrong_final_state", "answer_missing_value"]
    assert scenario["negated_distractor"] == ["missing_tool_call", "answer_missing_value"]
    # It sends 20 gourdes instead of converting 20 dollars first: a wrong transfer, caught by the state check.
    assert scenario["multi_step"] == ["missing_tool_call", "wrong_arguments", "wrong_final_state", "answer_missing_value"]

    metrics = run.summary["metrics"]["agent_tool_use"]
    assert metrics["tasks"] == 14 and metrics["tasks_with_any_failure"] == 3
    assert metrics["task_completion_rate"] == round(11 / 14, 6)
    assert metrics["tasks_needing_a_tool"] == 11 and metrics["tasks_with_checkable_answer"] == 11
    assert metrics["failure_counts"] == {
        "missing_tool_call": 3, "wrong_arguments": 1, "wrong_final_state": 2, "answer_missing_value": 3,
    }
    assert any("deterministic checks only" in c for c in run.summary["caveats"])
    assert any("simulated tools (ht_everyday_v0)" in c for c in run.summary["caveats"])


def test_agent_that_does_nothing_completes_only_the_no_tool_tasks(agent_seeds):
    run = run_evaluation(agent_seeds, BaselineAgent({"strategy": "no_tools"}), ALLOW)
    completed = {r["task_id"] for r in run.per_task if r["metrics"]["task_completed"]}
    assert completed == {t.task_id for t in agent_seeds if not t.reference.tool_calls}
    metrics = run.summary["metrics"]["agent_tool_use"]
    assert metrics["tool_argument_accuracy"] == 0.0 and metrics["tool_calls"] == 0


def test_agent_runs_are_reproducible_down_to_the_bytes(agent_seeds, tmp_path):
    info = {"path": "seed.jsonl", "sha256": "abc"}
    folders = []
    for name in ("first", "second"):
        run = run_evaluation(agent_seeds, BaselineAgent({"strategy": "keyword"}), ALLOW, info)
        folders.append(write_run(run, tmp_path / name))
    for file_name in ("predictions.jsonl", "per_task_metrics.jsonl", "metrics.json"):
        assert (folders[0] / file_name).read_bytes() == (folders[1] / file_name).read_bytes()
    other = run_evaluation(agent_seeds, BaselineAgent({"strategy": "no_tools"}), ALLOW, info)
    assert other.summary["run_id"] != run.summary["run_id"]  # the agent's settings are part of the run's identity


def test_speech_and_agent_tasks_can_share_a_dataset_without_affecting_each_other(agent_seeds):
    speech = load_dataset(SEED_PATH)
    speech_only = run_evaluation(speech, BaselineAdapter(), ALLOW)
    mixed = run_evaluation(speech + agent_seeds, BaselineAdapter(), ALLOW)
    for task_type in ("speech_transcription", "intent_classification", "pronunciation_evaluation"):
        assert mixed.summary["metrics"][task_type] == speech_only.summary["metrics"][task_type]
    agent = mixed.summary["metrics"]["agent_tool_use"]
    assert agent["abstained"] == 14 and agent["task_completion_rate"] == 0.0  # the speech baseline has no agent

    by_agent = run_evaluation(speech + agent_seeds, BaselineAgent({"strategy": "keyword"}), ALLOW)
    assert by_agent.summary["metrics"]["intent_classification"]["abstained"] == 12


def test_two_agent_runs_can_be_compared(agent_seeds):
    a = run_evaluation(agent_seeds, BaselineAgent({"strategy": "no_tools"}, version="trivial"), ALLOW)
    b = run_evaluation(agent_seeds, BaselineAgent({"strategy": "keyword"}, version="rules"), ALLOW)
    block = compare_runs(a, b)["task_types"]["agent_tool_use"]
    assert block["per_task"] == {"score": "task_completed", "b_better": 8, "a_better": 0, "same": 6}
    assert block["metrics"]["task_completion_rate"]["b_minus_a"] == pytest.approx(8 / 14, abs=1e-5)


def test_agent_runs_made_elsewhere_are_scored_by_replaying_their_calls(tmp_path):
    lines = [
        {"task_id": WEATHER.task_id, "output": {"tool_calls": [{"tool": "get_weather", "arguments": {"city": "Okap", "day": "tomorrow"}}], "final_answer": "Lapli."}},
        {"task_id": SEND.task_id, "output": {"tool_calls": [{"tool": "send_money", "arguments": {"recipient": "Mari", "amount": 5000}}], "final_answer": "Mwen voye 500 goud bay Mari."}},
        {"task_id": GREETING.task_id, "output": {"tool_calls": "none", "final_answer": "Bonjou!"}},
    ]
    path = tmp_path / "trajectories.jsonl"
    path.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n", encoding="utf-8")
    run = run_evaluation([WEATHER, SEND, GREETING], PrecomputedAdapter(path, "external-agent", "v1"), ALLOW)
    rows = {r["task_id"]: r for r in run.per_task}
    assert rows[WEATHER.task_id]["metrics"]["task_completed"]
    assert rows[SEND.task_id]["metrics"]["failures"] == ["wrong_arguments", "wrong_final_state"]
    assert rows[GREETING.task_id]["status"] == "failed"  # malformed output
    assert "invalid output" in next(p["detail"] for p in run.predictions if p["task_id"] == GREETING.task_id)


@pytest.mark.parametrize("config, message", [
    ({"strategy": "llm"}, "strategy must be one of"),
    ({"temperature": 0}, "unknown agent-baseline setting"),
    ({"max_tool_calls": 0}, "max_tool_calls must be a positive integer"),
])
def test_baseline_agent_rejects_unknown_settings(config, message):
    with pytest.raises(ValueError, match=message):
        BaselineAgent(config)


# --------------------------------------------------------------------------
# Judged checks stay separate
# --------------------------------------------------------------------------


class StubJudge(Judge):
    name, version = "stub", "1"

    def __init__(self, verdict="pass"):
        self.verdict = verdict

    def judge(self, task, tool_calls, final_answer):
        return {"answer_in_request_language": {"verdict": self.verdict, "reason": "looks like Creole"}}


def test_judged_checks_are_stored_apart_and_never_change_the_deterministic_scores(agent_seeds, tmp_path):
    run = run_evaluation(agent_seeds, BaselineAgent({"strategy": "keyword"}), ALLOW)
    out = write_run(run, tmp_path / "run")
    before = (out / "metrics.json").read_bytes(), (out / "per_task_metrics.jsonl").read_bytes()

    rows = judge_run(agent_seeds, run.predictions, StubJudge("fail"))
    path = write_judgments(rows, out)

    assert path.name == JUDGED_FILE
    assert ((out / "metrics.json").read_bytes(), (out / "per_task_metrics.jsonl").read_bytes()) == before
    assert len(rows) == len(agent_seeds) * len(RUBRIC)
    assert {r["check_kind"] for r in rows} == {"judged"} and {r["judge"]["name"] for r in rows} == {"stub"}
    verdicts = {r["criterion"]: r["verdict"] for r in rows if r["task_id"] == agent_seeds[0].task_id}
    assert verdicts == {
        "answer_in_request_language": "fail",
        "natural_and_appropriate": "not_judged",
        "no_unsupported_claims": "not_judged",
    }
    assert "judged" not in json.dumps(run.summary["metrics"])

    with pytest.raises(ValueError, match="expected one of pass, fail, unsure"):
        judge_run(agent_seeds, run.predictions, StubJudge("great"))


# --------------------------------------------------------------------------
# Command line and the one-command agent demo
# --------------------------------------------------------------------------


@pytest.fixture
def in_repo(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)


def test_cli_runs_generate_validate_review_and_evaluate_on_agent_tasks(in_repo, tmp_path, capsys):
    dataset = tmp_path / "agent.jsonl"
    common = ["--seed-data", str(AGENT_SEED_PATH)]
    assert main(["generate", "--count", "20", "--created-at", "2026-11-16", "--task-type", "agent_tool_use",
                 "--output", str(dataset), *common]) == 0
    assert main(["validate", str(dataset), "--output", str(tmp_path / "validation.jsonl"), *common]) == 0
    assert main(["inspect", str(dataset), "--task-type", "agent_tool_use"]) == 0
    capsys.readouterr()

    task_id = next(t.task_id for t in load_dataset(dataset) if t.provenance.generator.strategy == "slot_substitution")
    assert main(["review", "show", task_id, "--dataset", str(dataset), "--validation", str(tmp_path / "validation.jsonl"), *common]) == 0
    assert "answer must state:" in capsys.readouterr().out

    run_dir = tmp_path / "run"
    args = ["evaluate", "--model", "agent-baseline", "--dataset", str(dataset), "--config", "configs/agent_rules.json", "--output", str(run_dir)]
    assert main(args) == 1  # unreviewed data is refused, as for speech tasks
    assert "unreviewed" in capsys.readouterr().err
    assert main([*args, "--allow-unreviewed"]) == 0
    out = capsys.readouterr().out
    assert "task_completion_rate" in out and "tool_argument_accuracy" in out
    assert json.loads((run_dir / "metrics.json").read_text())["model"]["config"] == {"max_tool_calls": 5, "strategy": "keyword"}


def test_agent_demo_runs_end_to_end_twice_and_matches_the_committed_example(in_repo, tmp_path, capsys):
    out = tmp_path / "demo-agent"
    snapshots = []
    for _ in range(2):  # the second run replaces the first; every file must come out the same
        assert main(["demo", "--config", "configs/agent_demo.json", "--output", str(out)]) == 0
        snapshots.append({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()})
    assert capsys.readouterr().out.count("$ polyflow-eval ") == 14  # seven steps, each run

    assert {
        "synthetic/ht_agent_synthetic_v0.jsonl", "validation/ht_agent_synthetic_v0.validation.jsonl",
        "export/ht_agent_synthetic_v0.jsonl", "runs/agent-baseline-trivial/predictions.jsonl",
        "runs/agent-baseline-rules/per_task_metrics.jsonl", "comparison.json", "report.md", "report.json",
    } <= set(snapshots[0])
    assert snapshots[0] == snapshots[1]

    report = (out / "report.md").read_text(encoding="utf-8")
    assert report == EXAMPLE_REPORT.read_text(encoding="utf-8"), (
        "examples/agent_demo_report.md is out of date; run `make regenerate`"
    )
    assert "These are not benchmark results." in report and "deterministic checks only" in report
    assert "not completed: missing_tool_call" in report  # failure cases are shown with their codes


def test_a_task_naming_an_unknown_environment_is_recorded_not_crashed_on():
    data = WEATHER.model_dump(mode="json")
    data["input"]["environment"] = "mars_v9"
    run = run_evaluation([parse_task(data)], BaselineAgent({"strategy": "keyword"}), ALLOW)
    assert run.predictions[0]["status"] == "failed" and "unknown environment 'mars_v9'" in run.predictions[0]["detail"]
    assert run.per_task[0]["metrics"]["failures"] == ["unknown_environment"]
    assert run.summary["metrics"]["agent_tool_use"]["task_completion_rate"] == 0.0
