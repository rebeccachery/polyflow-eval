"""Agent adapters: the interface between an agent and the evaluation runner.

To evaluate an agent, subclass :class:`AgentAdapter` and implement
``respond``. It receives the user's request and the tool descriptions, may
call tools, and returns its final answer as text::

    class MyAgent(AgentAdapter):
        name, version = "my-agent", "2026-11-16"

        def respond(self, request, call_tool):
            result = call_tool("get_weather", {"city": "Okap", "day": "tomorrow"})
            return f"... {result.data['condition']} ..." if result.ok else "..."

An LLM-backed agent fits the same shape: pass ``request.tools`` to the model
as its tool definitions and forward each tool call it makes to ``call_tool``.
Nothing in this module calls a network service.

``AgentAdapter`` is a ``ModelAdapter``, so the existing runner, result files,
run comparison and report work for agents unchanged. The adapter never sees
the task's reference, and it does not report its own tool calls: they are
recorded by the environment.

Output format (``Prediction.output``)::

    {"tool_calls": [{"tool": "<name>", "arguments": {...}}, ...], "final_answer": "<text>"}

Agent runs made elsewhere can be scored from a file in that format with the
existing ``PrecomputedAdapter``; the scorer replays the calls itself.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

from polyflow_eval.agent.environment import ToolResult, ToolSession, get_environment
from polyflow_eval.evaluation.adapters import STATUS_FAILED, ModelAdapter, Prediction
from polyflow_eval.schema import AgentToolUseTask, BaseTask

DEFAULT_MAX_TOOL_CALLS = 5

CallTool = Callable[[str, Optional[dict]], ToolResult]


@dataclass(frozen=True)
class AgentRequest:
    """Everything an agent is given. It does not include the reference."""

    task_id: str
    language: str
    user_request: str
    tools: list  # tool descriptions, see ToolSpec.describe()


def _trajectory(session: ToolSession, final_answer: str) -> dict:
    return {
        "tool_calls": [{"tool": r.tool, "arguments": r.arguments} for r in session.records],
        "final_answer": final_answer,
    }


class AgentAdapter(ModelAdapter):
    """An agent under evaluation."""

    name = "agent"
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS

    @property
    def config(self) -> dict:
        return {"max_tool_calls": self.max_tool_calls}

    @abstractmethod
    def respond(self, request: AgentRequest, call_tool: CallTool) -> Optional[str]:
        """Handle one request and return the final answer.

        ``call_tool(name, arguments)`` runs a tool and returns a
        ``ToolResult`` (``ok``, ``data``, ``error_kind``, ``error``). Return
        ``None`` or ``""`` for no answer. Exceptions are recorded as a failed
        episode; the calls made before the exception are kept.
        """

    def predict(self, task: BaseTask) -> Prediction:
        """Run one episode in a fresh simulated environment."""
        if not isinstance(task, AgentToolUseTask):
            return Prediction.abstain(f"{self.name} only handles agent_tool_use tasks")
        session = ToolSession(
            get_environment(task.input.environment), task.input.available_tools, self.max_tool_calls
        )
        request = AgentRequest(task.task_id, task.language, task.input.user_request, session.describe_tools())
        try:
            answer = self.respond(request, session.call)
        except Exception as exc:  # keep what the agent did before it failed
            return Prediction(STATUS_FAILED, _trajectory(session, ""), f"{type(exc).__name__}: {exc}")
        if answer is not None and not isinstance(answer, str):
            detail = f"respond returned {type(answer).__name__}, not text"
            return Prediction(STATUS_FAILED, _trajectory(session, ""), detail)
        return Prediction.ok(_trajectory(session, answer or ""))
