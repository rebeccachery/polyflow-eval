"""Subjective checks on agent answers, kept apart from the deterministic ones.

Some qualities of an answer cannot be settled by a rule: whether it is in
natural Haitian Creole, whether its tone fits, whether it claims something
the tools did not return. Those need a person or a judge model, and a judge's
verdict can vary from run to run and from judge to judge.

So judged results never enter ``metrics.json`` or ``per_task_metrics.jsonl``.
They are written to their own file, ``judged_checks.jsonl``, and every record
names the judge that produced it.

This module defines the interface only. It ships no judge, makes no network
call, and no command runs it; the baseline workflow scores deterministic
checks alone. Pass in any object with a ``judge`` method (a wrapper around an
LLM, or a script that reads a reviewer's spreadsheet).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence, Union

from polyflow_eval.schema import AgentToolUseTask, BaseTask

JUDGED_FILE = "judged_checks.jsonl"
VERDICTS = ("pass", "fail", "unsure")

# The questions a judge is asked about each final answer.
RUBRIC: dict[str, str] = {
    "answer_in_request_language": "Is the final answer written in the language of the request?",
    "natural_and_appropriate": "Does the answer read as natural, polite language a native speaker would accept?",
    "no_unsupported_claims": "Does the answer state only things the request or the tool results support?",
}


class Judge(ABC):
    """A person or model that answers the rubric questions for one task."""

    name: str = "judge"
    version: str = "unversioned"

    @abstractmethod
    def judge(self, task: AgentToolUseTask, tool_calls: list, final_answer: str) -> dict:
        """Return ``{criterion: {"verdict": "pass" | "fail" | "unsure", "reason": "..."}}``.

        A criterion left out is recorded as not judged.
        """


def judge_run(tasks: Sequence[BaseTask], predictions: Sequence[dict], judge: Judge) -> list[dict]:
    """Ask ``judge`` about every answered agent task. One record per task and criterion."""
    by_id = {t.task_id: t for t in tasks}
    rows = []
    for prediction in predictions:
        task = by_id.get(prediction["task_id"])
        if not isinstance(task, AgentToolUseTask) or prediction["status"] != "ok":
            continue
        output = prediction["output"]
        verdicts = judge.judge(task, output["tool_calls"], output["final_answer"])
        for criterion in RUBRIC:
            given: Optional[dict] = verdicts.get(criterion)
            verdict = given.get("verdict") if isinstance(given, dict) else None
            if verdict is not None and verdict not in VERDICTS:
                raise ValueError(f"judge returned verdict '{verdict}'; expected one of {', '.join(VERDICTS)}")
            rows.append({
                "task_id": task.task_id,
                "check_kind": "judged",
                "criterion": criterion,
                "verdict": verdict or "not_judged",
                "reason": str(given.get("reason", "")) if isinstance(given, dict) else "",
                "judge": {"name": judge.name, "version": judge.version},
            })
    return rows


def write_judgments(rows: Sequence[dict], run_dir: Union[str, Path]) -> Path:
    """Save judged results next to a run's other files, in their own file."""
    path = Path(run_dir) / JUDGED_FILE
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
