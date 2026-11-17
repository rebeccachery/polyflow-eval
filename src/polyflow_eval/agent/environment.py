"""Simulated tool environment for agent tasks.

An *environment* is a named set of tools plus a starting state. A *session*
is one episode in it: a private copy of the state and a log of every call.

Everything here is deterministic. Tools read and change only the session's
state; nothing touches the network, the clock or a random number generator.
So the same calls always give the same results and the same final state,
which is what lets the generator compute references, the validator re-check
them, and the scorer replay an agent's calls after the fact.

The data in ``ht_everyday_v0`` (weather, exchange rate, balance, contacts) is
invented. It is a fixture, not a description of the world.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

STRING = "string"
INTEGER = "integer"

# Why a call did not succeed.
UNKNOWN_TOOL = "unknown_tool"  # no such tool in this environment
TOOL_NOT_AVAILABLE = "tool_not_available"  # exists, but was not offered for this task
INVALID_ARGUMENTS = "invalid_arguments"  # arguments do not match the tool's parameters
TOOL_ERROR = "tool_error"  # well-formed call that the tool refused (e.g. not enough money)


class ToolError(Exception):
    """Raised by a tool to refuse a well-formed call."""


class CallLimitReached(RuntimeError):
    """Raised when an agent tries to make more calls than the session allows."""


@dataclass(frozen=True)
class Parameter:
    name: str
    type: str  # STRING or INTEGER
    description: str
    choices: Optional[tuple] = None  # allowed values, if the set is closed
    minimum: Optional[int] = None  # for integers


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: tuple[Parameter, ...]
    handler: Callable[[dict, dict], dict]  # (state, arguments) -> result data
    changes_state: bool = False

    def describe(self) -> dict:
        """What an agent is told about this tool (JSON-Schema style)."""
        properties = {}
        for p in self.parameters:
            prop: dict = {"type": p.type, "description": p.description}
            if p.choices is not None:
                prop["enum"] = list(p.choices)
            if p.minimum is not None:
                prop["minimum"] = p.minimum
            properties[p.name] = prop
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [p.name for p in self.parameters],
                "additionalProperties": False,
            },
        }

    def check_arguments(self, arguments) -> Optional[str]:
        """Why ``arguments`` are not valid for this tool, or None if they are."""
        if not isinstance(arguments, dict):
            return "arguments must be a JSON object"
        known = {p.name for p in self.parameters}
        unknown = sorted(set(arguments) - known)
        if unknown:
            return f"unknown argument(s): {', '.join(unknown)}"
        for p in self.parameters:
            if p.name not in arguments:
                return f"missing argument '{p.name}'"
            value = arguments[p.name]
            if p.type == INTEGER:
                # bool is a subclass of int in Python; it is not a number here.
                if isinstance(value, bool) or not isinstance(value, int):
                    return f"argument '{p.name}' must be an integer"
                if p.minimum is not None and value < p.minimum:
                    return f"argument '{p.name}' must be at least {p.minimum}"
            elif not isinstance(value, str):
                return f"argument '{p.name}' must be a string"
            if p.choices is not None and value not in p.choices:
                return f"argument '{p.name}' must be one of: {', '.join(map(str, p.choices))}"
        return None


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: Optional[dict] = None
    error_kind: Optional[str] = None
    error: str = ""

    def to_dict(self) -> dict:
        if self.ok:
            return {"ok": True, "data": self.data}
        return {"ok": False, "error_kind": self.error_kind, "error": self.error}


@dataclass(frozen=True)
class CallRecord:
    tool: str
    arguments: dict
    result: ToolResult


@dataclass(frozen=True)
class Environment:
    name: str
    description: str
    tools: dict[str, ToolSpec]
    initial_state: dict = field(default_factory=dict)


class ToolSession:
    """One episode in an environment."""

    def __init__(
        self,
        environment: Environment,
        available_tools: Optional[Sequence[str]] = None,
        max_calls: Optional[int] = None,
    ) -> None:
        self.environment = environment
        self.available_tools = (
            list(available_tools) if available_tools is not None else list(environment.tools)
        )
        self.max_calls = max_calls
        self.state: dict = copy.deepcopy(environment.initial_state)
        self.records: list[CallRecord] = []

    def describe_tools(self) -> list[dict]:
        tools = self.environment.tools
        return [tools[name].describe() for name in self.available_tools if name in tools]

    def call(self, tool: str, arguments: Optional[dict] = None) -> ToolResult:
        """Run one tool call, record it, and return its result.

        A call that cannot run returns a result with ``ok=False``; it does
        not raise. The only exception is ``CallLimitReached``.
        """
        if self.max_calls is not None and len(self.records) >= self.max_calls:
            raise CallLimitReached(f"the agent made more than {self.max_calls} tool calls")
        arguments = {} if arguments is None else arguments
        result = self._run(tool, arguments)
        logged = copy.deepcopy(arguments) if isinstance(arguments, dict) else arguments
        self.records.append(CallRecord(str(tool), logged, result))
        return result

    def _run(self, tool, arguments) -> ToolResult:
        spec = self.environment.tools.get(tool) if isinstance(tool, str) else None
        if spec is None:
            return ToolResult(False, None, UNKNOWN_TOOL, f"there is no tool named '{tool}'")
        if tool not in self.available_tools:
            return ToolResult(False, None, TOOL_NOT_AVAILABLE, f"tool '{tool}' is not available for this task")
        problem = spec.check_arguments(arguments)
        if problem:
            return ToolResult(False, None, INVALID_ARGUMENTS, problem)
        try:
            return ToolResult(True, spec.handler(self.state, dict(arguments)))
        except ToolError as exc:
            return ToolResult(False, None, TOOL_ERROR, str(exc))

    def result_values(self) -> list[tuple[int, str, str]]:
        """Every value the successful calls returned: (call index, field, written form)."""
        return [
            (index, name, format_value(value))
            for index, record in enumerate(self.records)
            if record.result.ok
            for name, value in record.result.data.items()
        ]


def format_value(value) -> str:
    """How a result value is written when it must appear in an answer."""
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.2f}"
    return str(value)


# --------------------------------------------------------------------------
# ht_everyday_v0: weather, money and a small account
# --------------------------------------------------------------------------

CITIES = ("Pòtoprens", "Okap", "Jakmèl", "Gonayiv", "Okay")
DAYS = ("today", "tomorrow")
CURRENCIES = ("HTG", "USD")
CONTACTS = ("Mari", "Jan", "Woz", "Pòl", "Jozèf")

# Invented values. Every temperature is different, so a temperature answer
# for the wrong city or day cannot be right by accident.
_WEATHER = {
    "Pòtoprens": {"today": ("solèy", 34), "tomorrow": ("lapli", 31)},
    "Okap": {"today": ("nyaj", 30), "tomorrow": ("lapli", 28)},
    "Jakmèl": {"today": ("solèy", 32), "tomorrow": ("nyaj", 29)},
    "Gonayiv": {"today": ("solèy", 35), "tomorrow": ("solèy", 36)},
    "Okay": {"today": ("lapli", 27), "tomorrow": ("nyaj", 33)},
}
_HTG_PER_USD = 130  # invented, fixed


def _get_weather(state: dict, args: dict) -> dict:
    condition, temperature = state["weather"][args["city"]][args["day"]]
    return {"city": args["city"], "day": args["day"], "condition": condition, "temperature_c": temperature}


def _convert_currency(state: dict, args: dict) -> dict:
    source, target, amount = args["from_currency"], args["to_currency"], args["amount"]
    if source == target:
        raise ToolError("from_currency and to_currency are the same")
    rate = state["htg_per_usd"]
    converted = amount * rate if source == "USD" else round(amount / rate, 2)
    if isinstance(converted, float) and converted.is_integer():
        converted = int(converted)
    return {"amount": converted, "currency": target}


def _get_balance(state: dict, args: dict) -> dict:
    return {"balance": state["account"]["balance"], "currency": "HTG"}


def _send_money(state: dict, args: dict) -> dict:
    account = state["account"]
    if args["amount"] > account["balance"]:
        raise ToolError(f"not enough money: the balance is {account['balance']} HTG")
    account["balance"] -= args["amount"]
    account["transfers"].append({"recipient": args["recipient"], "amount": args["amount"]})
    return {
        "status": "sent",
        "recipient": args["recipient"],
        "amount": args["amount"],
        "currency": "HTG",
        "balance_after": account["balance"],
    }


HT_EVERYDAY_V0 = Environment(
    name="ht_everyday_v0",
    description="Weather, currency conversion and a small money account. All values are invented.",
    tools={
        spec.name: spec
        for spec in (
            ToolSpec(
                "get_weather",
                "Weather forecast for a city in Haiti.",
                (
                    Parameter("city", STRING, "City name.", CITIES),
                    Parameter("day", STRING, "Which day.", DAYS),
                ),
                _get_weather,
            ),
            ToolSpec(
                "convert_currency",
                "Convert an amount between Haitian gourdes (HTG) and US dollars (USD).",
                (
                    Parameter("amount", INTEGER, "Amount in from_currency.", minimum=1),
                    Parameter("from_currency", STRING, "Currency to convert from.", CURRENCIES),
                    Parameter("to_currency", STRING, "Currency to convert to.", CURRENCIES),
                ),
                _convert_currency,
            ),
            ToolSpec(
                "get_balance",
                "The user's account balance in gourdes (HTG).",
                (),
                _get_balance,
            ),
            ToolSpec(
                "send_money",
                "Send gourdes (HTG) from the user's account to one of their contacts.",
                (
                    Parameter("recipient", STRING, "Contact to send to.", CONTACTS),
                    Parameter("amount", INTEGER, "Amount in gourdes (HTG).", minimum=1),
                ),
                _send_money,
                changes_state=True,
            ),
        )
    },
    initial_state={
        "weather": _WEATHER,
        "htg_per_usd": _HTG_PER_USD,
        "account": {"balance": 12000, "transfers": []},
    },
)

ENVIRONMENTS: dict[str, Environment] = {HT_EVERYDAY_V0.name: HT_EVERYDAY_V0}


def get_environment(name: str) -> Environment:
    try:
        return ENVIRONMENTS[name]
    except KeyError:
        raise KeyError(f"unknown environment '{name}'; known: {', '.join(sorted(ENVIRONMENTS))}") from None


def replay(environment: str, available_tools: Sequence[str], calls: Sequence) -> ToolSession:
    """Run ``calls`` in a fresh session and return it (results, log, final state).

    Each call is a ``schema.ToolCall`` or a ``{"tool": ..., "arguments": ...}`` dict.
    """
    session = ToolSession(get_environment(environment), available_tools)
    for call in calls:
        if isinstance(call, dict):
            session.call(call.get("tool"), call.get("arguments"))
        else:
            session.call(call.tool, dict(call.arguments))
    return session
