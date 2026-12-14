# Agent evaluation extension

An optional extension showing that the same pipeline evaluates tool-using agents, not only speech and language models. An agent gets a request in Haitian Creole, has to pick a tool, call it with valid arguments, and give a correct answer. The tools are simulated, so it runs locally with no network and no API key.

```bash
make agent-demo   # generate → validate → export → evaluate two agents → compare → demo-agent/report.md
```

The unedited result is [`examples/agent_demo_report.md`](../examples/agent_demo_report.md). Like the speech demo, it is not a benchmark result: all 14 seed requests were drafted with LLM assistance and none has been reviewed.

## A task

```json
{
  "task_id": "seed-ht-agent-001",
  "task_type": "agent_tool_use",
  "language": "ht",
  "input": {
    "user_request": "Ki tan l ap fè Okap demen?",
    "environment": "ht_everyday_v0",
    "available_tools": ["get_weather", "convert_currency", "get_balance", "send_money"]
  },
  "reference": {
    "tool_calls": [{"tool": "get_weather", "arguments": {"city": "Okap", "day": "tomorrow"}}],
    "answer_must_include": ["lapli"]
  },
  "difficulty": "easy",
  "metadata": {"domain": "weather", "scenario": "single_tool"},
  "provenance": {"source": "seed", "authoring": "llm_assisted", "created_by": "…", "created_at": "2026-11-16", "review_status": "unreviewed"}
}
```

An empty `tool_calls` list means the right behaviour is to answer without calling anything (a greeting). `data/seed/ht_agent_seed_v0.jsonl` has 14 requests: 8 that need one tool, 3 that need none, and 3 written to be hard (an amount in words, a negated request, a request that needs two calls in order).

## What was reused and what was added

| Stage | Reused as it was | Added for agents |
|---|---|---|
| Schema | Envelope, provenance, ID rules, strict parsing | `AgentToolUseTask` in the task union (`schema.py`) |
| Generation | `GenerationPipeline`, `RuleBasedGenerator`, manifests, content-hashed IDs; the `contraction` and `politeness_frame` strategies apply unchanged | `slot_substitution`: swap a city, day, contact or amount, then run the new call in the simulator to get the new reference |
| Validation | All 12 checks run on agent tasks; duplicates, provenance, parents and split leakage needed no change | `reference_consistency` replays each reference in the simulator; `task_specific` checks the environment and tools exist |
| Review, export, splits | Unchanged | A few lines so `review show` prints an agent reference |
| Evaluation | `run_evaluation`, the unreviewed-data gate, run folders, run IDs, `compare`, `PrecomputedAdapter` | `AgentAdapter` (a `ModelAdapter`), the simulated environment, deterministic scoring |
| Report | Same report, same sections | An agent column and agent failure cases |

The simulator is what makes this cheap. Because the tools are deterministic, one piece of code serves three stages: the generator runs a call to get a reference, the validator re-runs it to confirm the reference, and the scorer replays an agent's calls to judge them.

## Simulated environment

`agent/environment.py` defines `ht_everyday_v0`: four tools over a small fixed state.

| Tool | Arguments | Effect |
|---|---|---|
| `get_weather` | `city` (5 cities), `day` (`today`, `tomorrow`) | reads the forecast |
| `convert_currency` | `amount`, `from_currency`, `to_currency` (`HTG`, `USD`) | converts at a fixed rate |
| `get_balance` | none | reads the account balance |
| `send_money` | `recipient` (5 contacts), `amount` | **changes state**: debits the account and records the transfer |

A call the environment cannot run returns an error with a kind (`unknown_tool`, `tool_not_available`, `invalid_arguments`, `tool_error`); it never raises and never changes state. Each episode gets its own copy of the state. Every value (weather, the 130 HTG/USD rate, the 12,000 HTG balance) is invented.

## Agent adapter

```python
from polyflow_eval.agent.adapters import AgentAdapter

class MyAgent(AgentAdapter):
    name, version = "my-agent", "2026-11-16"

    def respond(self, request, call_tool):
        # request.user_request, request.language, request.tools (JSON-Schema style)
        result = call_tool("get_weather", {"city": "Okap", "day": "tomorrow"})
        return f"Demen: {result.data['condition']}." if result.ok else "…"
```

An LLM-backed agent has the same shape: pass `request.tools` to the model and forward each tool call it makes to `call_tool`. The agent never sees the reference, and it does not report its own calls: the environment records them. An episode stops after 5 calls. Agent runs produced elsewhere can be scored from a JSONL file with `--model precomputed`.

Two rule-based agents ship as reference points (`--model agent-baseline`): `no_tools` never calls anything, and `keyword` picks a tool from keywords and fills arguments by pattern matching.

## Checks

**Deterministic** (`agent/scoring.py`). The scorer replays the recorded calls in a fresh environment, so it decides validity and final state itself.

| Check | Passes when |
|---|---|
| `tool_selection_correct` | the agent called every tool the reference calls and no other tool (none, if none is needed) |
| `tool_arguments_correct` | each reference call was made with exactly the reference arguments, and it ran; n/a when no tool is needed |
| `final_state_correct` | the environment ends in the state the reference calls leave it in |
| `final_answer_correct` | the answer is not empty and states every value in `answer_must_include` |
| `task_completed` | all four hold |
| `invalid_tool_calls` | count of calls the environment rejected |
| `unnecessary_tool_calls` | count of successful calls beyond what the reference needs |

Invalid and unnecessary calls are counted but do not fail a task by themselves: an agent that corrects a bad call and finishes has completed it. An unnecessary call that moves money does fail it, through the state check. Each task's row in `per_task_metrics.jsonl` lists its failure codes (`missing_tool_call`, `wrong_tool`, `wrong_arguments`, `invalid_tool_call`, `unnecessary_tool_call`, `wrong_final_state`, `no_final_answer`, `answer_missing_value`, `not_answered`) and every call with its outcome; `metrics.json` counts tasks per code.

**Judged** (`agent/judging.py`). Whether an answer is in natural Haitian Creole, fits in tone, or claims something the tools did not return cannot be settled by a rule. A `Judge` interface and a three-question rubric are defined; results go to a separate `judged_checks.jsonl` that names the judge, and never into `metrics.json`. No judge ships and no command runs one, so every agent number in this repository is deterministic.

## Demo results

From `examples/agent_demo_report.md`: 60 unreviewed synthetic tasks, two rule-based agents.

| | `no_tools` | `keyword` |
|---|---|---|
| Task completion | 0.083 | 0.883 |
| Tool selection | 0.083 | 0.883 |
| Tool arguments (55 tasks that need a tool) | 0.000 | 0.873 |
| Final state | 0.683 | 0.917 |
| Final answer | 0.083 | 0.883 |
| Invalid / unnecessary calls | 0 / 0 | 0 / 0 |
| Tasks with a recorded failure | 55 | 7 |

The `keyword` agent completes every easy and medium task and none of the 7 hard ones. That is by construction: the hard seeds were written to be beyond keyword matching, and the rules were written by the same author as the requests. The one informative case is the two-step request: asked to send the equivalent of 20 US dollars, the agent sends 20 gourdes. Its answer looks plausible; the state check is what catches it. `no_tools` scores 0.683 on final state because most tasks only read data, so doing nothing leaves the state correct; read that metric together with the others.

## Limitations of the extension

- **The environment is a toy.** Four tools, one fixed state, no latency, no partial failures, no ambiguous results. Scores say nothing about behaviour with real services.
- **Requests are unreviewed.** All 14 seeds are LLM drafts. Slot swaps (`Okap` → `Jakmèl`) are routed to review because a swapped request may read oddly.
- **One reference trajectory per task.** A different but valid route (asking a clarifying question, a different call order) is scored as wrong. Only one seed needs more than one call, and none needs a clarification or a refusal.
- **The answer check looks for required values, not for wrong ones.** An answer that lists several weather conditions passes if the right one is among them. Numbers are matched as whole numbers. The 5 no-tool tasks in the demo only check that the answer is not empty.
- **No judged checks were run.** Language, naturalness and unsupported claims are unmeasured.
- **Baselines are rule-based.** No LLM agent has been run. The `keyword` agent only reads amounts written in digits and ignores negation.
- **Slot substitution covers single-call tasks only**, and only four argument names. It skips conversions that do not give a whole number.
- **Single turn.** No conversation history, no user follow-ups.
- **The call limit is not sandboxing.** Agents run in-process and are trusted not to reach into the environment.
