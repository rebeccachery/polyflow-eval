"""Rule-based baseline agents. Reference points, not models.

- ``no_tools``: never calls a tool and always gives the same reply. It shows
  what the scores look like for an agent that does nothing useful.
- ``keyword``: picks a tool from keywords in the request and fills the
  arguments with simple pattern matching.

The keyword rules and the reply templates were written by the same author as
the seed requests, with LLM assistance, and no native speaker has reviewed
them. They fit this data unusually well; scores from them say nothing about
real-world performance.
"""

from __future__ import annotations

from typing import Optional

from polyflow_eval.agent.adapters import AgentAdapter, AgentRequest, CallTool
from polyflow_eval.text import normalize_for_comparison
from polyflow_eval.version import __version__

STRATEGIES = ("no_tools", "keyword")

# Keywords are compared after lowercasing and removing punctuation and accents.
SEND_WORDS = ("voye",)
WEATHER_WORDS = ("tan", "tanperati", "lapli", "meteyo")
BALANCE_WORDS = ("kont", "balans", "kob")
CURRENCY_WORDS = {"goud": "HTG", "dola": "USD"}
DAY_WORDS = {"today": "jodi a", "tomorrow": "demen"}

NO_TOOLS_REPLY = "Mwen pa ka fè sa."
GREETING_REPLY = "Bonjou! Kijan mwen ka ede w?"
NOT_UNDERSTOOD_REPLY = "Mwen pa konprann demann sa a."


class BaselineAgent(AgentAdapter):
    name = "agent-baseline"
    version = __version__

    def __init__(self, config: Optional[dict] = None, version: Optional[str] = None) -> None:
        config = dict(config or {})
        unknown = set(config) - {"strategy", "max_tool_calls"}
        if unknown:
            raise ValueError(f"unknown agent-baseline setting: {', '.join(sorted(unknown))}")
        self.strategy = config.get("strategy", "no_tools")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
        self.max_tool_calls = config.get("max_tool_calls", self.max_tool_calls)
        if isinstance(self.max_tool_calls, bool) or not isinstance(self.max_tool_calls, int) or self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        if version:
            self.version = version

    @property
    def config(self) -> dict:
        return {"strategy": self.strategy, "max_tool_calls": self.max_tool_calls}

    def respond(self, request: AgentRequest, call_tool: CallTool) -> Optional[str]:
        if self.strategy == "no_tools":
            return NO_TOOLS_REPLY

        words = normalize_for_comparison(request.user_request).split()
        text = f" {' '.join(words)} "
        tools = {tool["name"]: tool for tool in request.tools}

        def mentions(*keywords: str) -> bool:
            return any(f" {keyword} " in text for keyword in keywords)

        def named_choice(tool: str, parameter: str) -> Optional[str]:
            """The first allowed value of a parameter that the request names."""
            for value in tools[tool]["parameters"]["properties"][parameter].get("enum", []):
                if f" {normalize_for_comparison(value)} " in text:
                    return value
            return None

        # Amounts are only read when written in digits.
        number_at = next((i for i, word in enumerate(words) if word.isdigit()), None)
        amount = int(words[number_at]) if number_at is not None else None

        if "send_money" in tools and mentions(*SEND_WORDS):
            recipient = named_choice("send_money", "recipient")
            if recipient is None or amount is None:
                return NOT_UNDERSTOOD_REPLY
            result = call_tool("send_money", {"recipient": recipient, "amount": amount})
            if not result.ok:
                return f"Mwen pa t kapab voye lajan an: {result.error}"
            return f"Mwen voye {amount} goud bay {recipient}. Ou rete {result.data['balance_after']} goud."

        if "convert_currency" in tools and amount is not None and all(mentions(w) for w in CURRENCY_WORDS):
            # The currency named right after the number is the one to convert from.
            source = next((CURRENCY_WORDS[w] for w in words[number_at + 1 :] if w in CURRENCY_WORDS), "HTG")
            target = "USD" if source == "HTG" else "HTG"
            result = call_tool(
                "convert_currency", {"amount": amount, "from_currency": source, "to_currency": target}
            )
            if not result.ok:
                return f"Mwen pa t kapab fè kalkil la: {result.error}"
            return f"{amount} {source} fè {result.data['amount']} {target}."

        if "get_weather" in tools and mentions(*WEATHER_WORDS):
            city = named_choice("get_weather", "city")
            if city is None:
                return NOT_UNDERSTOOD_REPLY
            day = "tomorrow" if mentions(DAY_WORDS["tomorrow"]) else "today"
            result = call_tool("get_weather", {"city": city, "day": day})
            if not result.ok:
                return f"Mwen pa t kapab jwenn tan an: {result.error}"
            data = result.data
            return f"{city}, {DAY_WORDS[day]}: {data['condition']}, {data['temperature_c']} degre."

        if "get_balance" in tools and mentions(*BALANCE_WORDS):
            result = call_tool("get_balance", {})
            if not result.ok:
                return f"Mwen pa t kapab wè kont lan: {result.error}"
            return f"Ou gen {result.data['balance']} goud sou kont ou."

        return GREETING_REPLY

