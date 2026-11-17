"""Deterministic checks on what an agent did in one task.

Every check here is a rule applied to the agent's recorded tool calls and its
final answer. None of them involves a model or a person, so the same output
always gets the same score. Subjective checks (is the answer natural, polite,
free of unsupported claims?) are kept out of this module on purpose; see
``polyflow_eval.agent.judging``.

How an agent's output is scored
-------------------------------
The recorded calls are *replayed* in a fresh simulated environment. The
scorer therefore decides for itself which calls were valid and what state
they left behind; it does not trust results reported by the agent.

Per task:

- ``tool_selection_correct``: the agent called every tool the reference calls,
  and no other tool. For a task that needs no tool: it called none.
- ``tool_arguments_correct``: for every reference call, the agent made that
  same call with exactly the reference arguments, and it ran. ``None`` when
  the reference has no call.
- ``final_state_correct``: the environment ends in the state the reference
  calls leave it in. Catches a transfer of the wrong amount, or a second,
  unwanted transfer.
- ``final_answer_correct``: the answer is not empty and states every value in
  ``reference.answer_must_include``.
- ``task_completed``: all of the above hold (arguments may be ``None``).
- ``invalid_tool_calls``: calls the environment rejected (unknown or
  unavailable tool, bad arguments, or refused by the tool).
- ``unnecessary_tool_calls``: successful calls beyond the number the
  reference needs.

Invalid and unnecessary calls are counted but do not by themselves fail a
task: an agent that corrects a bad call and then finishes has completed it.
An unnecessary call that changes the state does fail it, through
``final_state_correct``.

A task the agent did not answer (it abstained, raised an error, or hit the
call limit) fails every check. Its calls are still replayed and counted.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

from polyflow_eval.agent.environment import ENVIRONMENTS, replay
from polyflow_eval.schema import AgentToolUseTask
from polyflow_eval.text import normalize_for_comparison

STATUS_OK = "ok"  # same value as evaluation.adapters.STATUS_OK

# Failure codes stored per task and counted per run.
NOT_ANSWERED = "not_answered"
MISSING_TOOL_CALL = "missing_tool_call"
WRONG_TOOL = "wrong_tool"
WRONG_ARGUMENTS = "wrong_arguments"
INVALID_TOOL_CALL = "invalid_tool_call"
UNNECESSARY_TOOL_CALL = "unnecessary_tool_call"
WRONG_FINAL_STATE = "wrong_final_state"
NO_FINAL_ANSWER = "no_final_answer"
ANSWER_MISSING_VALUE = "answer_missing_value"
UNKNOWN_ENVIRONMENT = "unknown_environment"
FAILURE_CODES = (
    NOT_ANSWERED, MISSING_TOOL_CALL, WRONG_TOOL, WRONG_ARGUMENTS, INVALID_TOOL_CALL,
    UNNECESSARY_TOOL_CALL, WRONG_FINAL_STATE, NO_FINAL_ANSWER, ANSWER_MISSING_VALUE,
    UNKNOWN_ENVIRONMENT,
)


def validate_agent_output(output) -> Optional[str]:
    """Why ``output`` is not a usable agent output, or None if it is."""
    expected = 'expected {"tool_calls": [{"tool": "<name>", "arguments": {...}}, ...], "final_answer": "<text>"}'
    if not isinstance(output, dict) or set(output) != {"tool_calls", "final_answer"}:
        return expected
    if not isinstance(output["final_answer"], str) or not isinstance(output["tool_calls"], list):
        return expected
    for call in output["tool_calls"]:
        if (
            not isinstance(call, dict)
            or set(call) != {"tool", "arguments"}
            or not isinstance(call["tool"], str)
            or not isinstance(call["arguments"], dict)
        ):
            return expected
    return None


_NUMBER = re.compile(r"\d+(\.\d+)?")
# A separator between digit groups: "12 000", "12,000", "12.000".
_THOUSANDS = re.compile(r"(?<=\d)[ ,.  '](?=\d{3}(?!\d))")


def answer_contains(answer: str, value: str) -> bool:
    """Does ``answer`` state ``value``?

    A number must appear as a number of its own (``28`` is not found in
    ``128`` or ``28.5``), with or without thousands separators. Any other
    value must appear as whole words, ignoring case, punctuation and accents.
    """
    if _NUMBER.fullmatch(value):
        text = _THOUSANDS.sub("", answer)
        return re.search(rf"(?<![\d.,]){re.escape(value)}(?!\d|[.,]\d)", text) is not None
    return f" {normalize_for_comparison(value)} " in f" {normalize_for_comparison(answer)} "


def _empty_row(task: AgentToolUseTask, failures: list[str]) -> dict:
    has_calls = bool(task.reference.tool_calls)
    return {
        "task_completed": False,
        "tool_selection_correct": False,
        "tool_arguments_correct": False if has_calls else None,
        "final_state_correct": False,
        "final_answer_correct": False,
        "tool_calls": 0,
        "reference_tool_calls": len(task.reference.tool_calls),
        "invalid_tool_calls": 0,
        "unnecessary_tool_calls": 0,
        "answer_values_required": len(task.reference.answer_must_include),
        "answer_values_missing": list(task.reference.answer_must_include),
        "failures": failures,
        "calls": [],
    }


def score_agent_task(task: AgentToolUseTask, status: str, output: Optional[dict]) -> dict:
    """Per-task deterministic checks. See the module docstring for definitions."""
    if task.input.environment not in ENVIRONMENTS:
        return _empty_row(task, [UNKNOWN_ENVIRONMENT])

    usable = validate_agent_output(output) is None
    agent_calls = output["tool_calls"] if usable else []
    final_answer = output["final_answer"] if usable else ""
    tools = task.input.available_tools
    session = replay(task.input.environment, tools, agent_calls)
    expected = replay(task.input.environment, tools, task.reference.tool_calls)
    records = session.records
    reference = task.reference.tool_calls

    invalid = sum(1 for r in records if not r.result.ok)
    call_counts = {
        "tool_calls": len(records),
        "invalid_tool_calls": invalid,
        "unnecessary_tool_calls": max(0, len(records) - invalid - len(reference)),
        "calls": [
            {"tool": r.tool, "arguments": r.arguments, "ok": r.result.ok, "error_kind": r.result.error_kind}
            for r in records
        ],
    }
    if status != STATUS_OK:
        return {**_empty_row(task, [NOT_ANSWERED]), **call_counts}

    # Pair each reference call with one of the agent's calls: first the calls
    # that match exactly (and ran), then calls to the same tool.
    free = list(range(len(records)))
    exact = same_tool = 0
    unpaired = []
    for ref in reference:
        index = next(
            (i for i in free if records[i].tool == ref.tool and records[i].result.ok
             and records[i].arguments == dict(ref.arguments)),
            None,
        )
        if index is None:
            unpaired.append(ref)
        else:
            free.remove(index)
            exact += 1
    for ref in unpaired:
        index = next((i for i in free if records[i].tool == ref.tool), None)
        if index is not None:
            free.remove(index)
            same_tool += 1

    reference_tools = {ref.tool for ref in reference}
    called_other_tool = any(r.tool not in reference_tools for r in records)
    all_tools_called = exact + same_tool == len(reference)
    selection = all_tools_called and not called_other_tool
    arguments = (exact == len(reference)) if reference else None
    final_state = session.state == expected.state
    missing = [v for v in task.reference.answer_must_include if not answer_contains(final_answer, v)]
    has_answer = bool(final_answer.strip())
    final_answer_ok = has_answer and not missing

    failures = []
    if not all_tools_called:
        failures.append(MISSING_TOOL_CALL)
    if called_other_tool:
        failures.append(WRONG_TOOL)
    if same_tool:
        failures.append(WRONG_ARGUMENTS)
    if invalid:
        failures.append(INVALID_TOOL_CALL)
    if call_counts["unnecessary_tool_calls"]:
        failures.append(UNNECESSARY_TOOL_CALL)
    if not final_state:
        failures.append(WRONG_FINAL_STATE)
    if not has_answer:
        failures.append(NO_FINAL_ANSWER)
    elif missing:
        failures.append(ANSWER_MISSING_VALUE)

    return {
        "task_completed": selection and arguments is not False and final_state and final_answer_ok,
        "tool_selection_correct": selection,
        "tool_arguments_correct": arguments,
        "final_state_correct": final_state,
        "final_answer_correct": final_answer_ok,
        **call_counts,
        "reference_tool_calls": len(reference),
        "answer_values_required": len(task.reference.answer_must_include),
        "answer_values_missing": missing,
        "failures": failures,
    }


def aggregate_agent(rows: list[dict]) -> dict:
    """Aggregate per-task rows (each ``{"status": ..., "metrics": {...}}``)."""
    metrics = [r["metrics"] for r in rows]

    def rate(key: str, subset=None) -> Optional[float]:
        subset = metrics if subset is None else subset
        return sum(1 for m in subset if m[key]) / len(subset) if subset else None

    with_calls = [m for m in metrics if m["reference_tool_calls"] > 0]
    answered = [r["metrics"] for r in rows if r["status"] == STATUS_OK]
    failure_counts = Counter(code for m in metrics for code in m["failures"])
    return {
        "task_completion_rate": rate("task_completed"),
        "tool_selection_accuracy": rate("tool_selection_correct"),
        # Only tasks whose reference calls a tool have arguments to get right.
        "tool_argument_accuracy": rate("tool_arguments_correct", with_calls),
        "final_state_accuracy": rate("final_state_correct"),
        "final_answer_accuracy": rate("final_answer_correct"),
        "task_completion_rate_answered_only": rate("task_completed", answered),
        "tasks_needing_a_tool": len(with_calls),
        "tasks_with_checkable_answer": sum(1 for m in metrics if m["answer_values_required"] > 0),
        "tool_calls": sum(m["tool_calls"] for m in metrics),
        "reference_tool_calls": sum(m["reference_tool_calls"] for m in metrics),
        "invalid_tool_calls": sum(m["invalid_tool_calls"] for m in metrics),
        "unnecessary_tool_calls": sum(m["unnecessary_tool_calls"] for m in metrics),
        "tasks_with_invalid_tool_calls": sum(1 for m in metrics if m["invalid_tool_calls"]),
        "tasks_with_unnecessary_tool_calls": sum(1 for m in metrics if m["unnecessary_tool_calls"]),
        "tasks_with_any_failure": sum(1 for m in metrics if m["failures"]),
        # Tasks per failure code; one task can have several.
        "failure_counts": {code: failure_counts[code] for code in FAILURE_CODES if failure_counts[code]},
    }
