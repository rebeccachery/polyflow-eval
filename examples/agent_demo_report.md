# polyflow-eval benchmark report

## Summary

> **These are not benchmark results.** 60 of 60 evaluated tasks have not been reviewed by a person. The numbers describe how the models behave on unchecked data. See [Limitations](#limitations).

|  | Value |
| --- | --- |
| Evaluated tasks | 60 |
| Seed tasks | 14 |
| Generated tasks | 60 of 60 requested |
| Human review | 0 approved, 0 rejected, 31 flagged and waiting, 60 undecided in total |
| Validation verdicts | needs_review 31, passed 29 |
| Model runs | agent-baseline trivial, agent-baseline rules |

## Datasets

| Dataset | File | Tasks | Agent | Review status |
| --- | --- | --- | --- | --- |
| Seed | `data/seed/ht_agent_seed_v0.jsonl` | 14 | 14 | unreviewed 14 |
| Generated | `synthetic/ht_agent_synthetic_v0.jsonl` | 60 | 60 | unreviewed 60 |
| Evaluated | `export/ht_agent_synthetic_v0.jsonl` | 60 | 60 | unreviewed 60 |

Evaluated tasks by task type and difficulty:

| Task type | easy | medium | hard | total |
| --- | --- | --- | --- | --- |
| agent_tool_use | 34 | 19 | 7 | 60 |

Splits: dev 12, test 8, train 40.
Export: 60 of 60 tasks kept; excluded: none. Unreviewed tasks kept; splits assigned by seed family. Validation re-run on the exported tasks (including split leakage): 0 failure(s).

## Generation

| Setting | Value |
| --- | --- |
| Generator | rule_based |
| Random seed | 0 |
| Requested / generated | 60 / 60 |
| Strategies | contraction, politeness_frame, orthographic_noise, lexical_substitution, error_removal, error_injection, slot_substitution |
| Task types | agent_tool_use |
| created_at | 2026-11-16 |
| Seed data | data/seed/ht_agent_seed_v0.jsonl (sha256 22629a5d27f8…) |
| Seed tasks used | 12 of 14 |
| Seeds with no variation | seed-ht-agent-012, seed-ht-agent-013 |
| Dropped as duplicates / invalid | 0 / 0 |

| Strategy | Tasks |
| --- | --- |
| contraction | 10 |
| politeness_frame | 19 |
| slot_substitution | 31 |

## Validation

60 tasks validated from `validation/ht_agent_synthetic_v0.validation.jsonl`. Verdicts: needs_review 31, passed 29. A task's verdict is its worst check result; `passed` means no automatic check objected, not that the task is correct.

| Check | passed | needs_review | failed | skipped |
| --- | --- | --- | --- | --- |
| schema | 60 | 0 | 0 | 0 |
| unique_task_id | 60 | 0 | 0 | 0 |
| exact_duplicate | 60 | 0 | 0 | 0 |
| near_duplicate | 59 | 1 | 0 | 0 |
| provenance | 60 | 0 | 0 | 0 |
| review_claim | 60 | 0 | 0 | 0 |
| parent_exists | 60 | 0 | 0 | 0 |
| split_leakage | 0 | 0 | 0 | 1 |
| task_specific | 60 | 0 | 0 | 0 |
| reference_consistency | 60 | 0 | 0 | 0 |
| semantic_review | 29 | 31 | 0 | 0 |
| dataset_manifest | 1 | 0 | 0 | 0 |

63 pairs of tasks from the same seed are near-copies. This is expected for variations; they are kept in the same split rather than flagged.
- `split_leakage` (skipped): no task has a split assigned

## Human review

No decisions file exists at `review/decisions.jsonl`: no task has been reviewed.

|  | Tasks |
| --- | --- |
| Approved (human_reviewed) | 0 |
| Approved (human_verified) | 0 |
| Rejected | 0 |
| Flagged by validation, no decision yet | 31 |
| No decision yet (all) | 60 |

| Validation verdict | Approved | Rejected | Undecided |
| --- | --- | --- | --- |
| needs_review | 0 | 0 | 31 |
| passed | 0 | 0 | 29 |

## Model runs

| Run | Run ID | Tasks | Answered | Abstained | Failed | Agent task completion ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| agent-baseline trivial | `8efd2e1a4907` | 60 | 60 | 0 | 0 | 0.083 |
| agent-baseline rules | `5865dd208214` | 60 | 60 | 0 | 0 | 0.883 |

Unanswered tasks count against the model: an abstained or failed task is scored as an agent task with every check failed.

- **agent-baseline trivial** (`runs/agent-baseline-trivial`): model settings `{"max_tool_calls": 5, "strategy": "no_tools"}`
- **agent-baseline rules** (`runs/agent-baseline-rules`): model settings `{"max_tool_calls": 5, "strategy": "keyword"}`

Scoring settings: `{"normalization": {"lowercase": true, "strip_diacritics": false, "strip_punctuation": true}, "task_types": ["agent_tool_use"]}`

## Metrics by task type

### agent_tool_use (60 tasks)

| Metric | agent-baseline trivial | agent-baseline rules |
| --- | --- | --- |
| task_completion_rate | 0.083 | 0.883 |
| tool_selection_accuracy | 0.083 | 0.883 |
| tool_argument_accuracy | 0.000 | 0.873 |
| final_state_accuracy | 0.683 | 0.917 |
| final_answer_accuracy | 0.083 | 0.883 |
| tool_calls | 0 | 49 |
| invalid_tool_calls | 0 | 0 |
| unnecessary_tool_calls | 0 | 0 |
| tasks_with_any_failure | 55 | 7 |
| abstention_rate | 0.000 | 0.000 |
| failure_rate | 0.000 | 0.000 |
| answered / abstained / failed | 60 / 0 / 0 | 60 / 0 / 0 |

## Metrics by difficulty

Primary metric per task type and difficulty level (n = tasks).

**agent_tool_use: task_completion_rate**

| Difficulty | n | agent-baseline trivial | agent-baseline rules |
| --- | --- | --- | --- |
| easy | 34 | 0.000 | 1.000 |
| medium | 19 | 0.263 | 1.000 |
| hard | 7 | 0.000 | 0.000 |

## Model comparison

A = agent-baseline trivial (8efd2e1a4907), B = agent-baseline rules (5865dd208214). Differences are B minus A.

| Task type | Metric | A | B | B − A |
| --- | --- | --- | --- | --- |
| agent_tool_use | task_completion_rate | 0.083 | 0.883 | +0.800 |
| agent_tool_use | tool_selection_accuracy | 0.083 | 0.883 | +0.800 |
| agent_tool_use | tool_argument_accuracy | 0.000 | 0.873 | +0.873 |
| agent_tool_use | final_state_accuracy | 0.683 | 0.917 | +0.233 |
| agent_tool_use | final_answer_accuracy | 0.083 | 0.883 | +0.800 |
| agent_tool_use | invalid_tool_calls | 0 | 0 | +0.000 |
| agent_tool_use | unnecessary_tool_calls | 0 | 0 | +0.000 |
| agent_tool_use | abstention_rate | 0.000 | 0.000 | +0.000 |
| agent_tool_use | failure_rate | 0.000 | 0.000 | +0.000 |

Per-task head-to-head:

| Task type | Per-task score | B better | A better | Same |
| --- | --- | --- | --- | --- |
| agent_tool_use | task_completed | 48 | 0 | 12 |

## Representative failure cases

Tasks each run did not score perfectly on. Wrong answers are listed worst first; tasks the model did not answer are grouped by the reason it gave.

### agent-baseline trivial

**agent_tool_use**: 55 of 60 not perfect (55 wrong, 0 abstained, 0 failed)

- `syn-ht-agent-001-contraction-19c7c8fa` (easy, not completed: missing_tool_call, answer_missing_value)
  - input: Ki tan li ap fè Okap demen?
  - reference: calls: get_weather(city="Okap", day="tomorrow"); answer must state: lapli
  - prediction: calls: none; answer: Mwen pa ka fè sa.
- `syn-ht-agent-001-politeness-frame-49d713bf` (easy, not completed: missing_tool_call, answer_missing_value)
  - input: Eskize m, ki tan l ap fè Okap demen?
  - reference: calls: get_weather(city="Okap", day="tomorrow"); answer must state: lapli
  - prediction: calls: none; answer: Mwen pa ka fè sa.
- `syn-ht-agent-001-slot-substitution-b1952054` (easy, not completed: missing_tool_call, answer_missing_value)
  - input: Ki tan l ap fè Okap jodi a?
  - reference: calls: get_weather(city="Okap", day="today"); answer must state: nyaj
  - prediction: calls: none; answer: Mwen pa ka fè sa.
- … and 52 more wrong answers

### agent-baseline rules

**agent_tool_use**: 7 of 60 not perfect (7 wrong, 0 abstained, 0 failed)

- `syn-ht-agent-009-slot-substitution-be456095` (hard, not completed: missing_tool_call, wrong_final_state, answer_missing_value)
  - input: Voye senk san goud bay Mari.
  - reference: calls: send_money(recipient="Mari", amount=500); answer must state: 500, Mari
  - prediction: calls: none; answer: Mwen pa konprann demann sa a.
- `syn-ht-agent-009-slot-substitution-6a528598` (hard, not completed: missing_tool_call, wrong_final_state, answer_missing_value)
  - input: Voye senk san goud bay Jozèf.
  - reference: calls: send_money(recipient="Jozèf", amount=500); answer must state: 500, Jozèf
  - prediction: calls: none; answer: Mwen pa konprann demann sa a.
- `syn-ht-agent-009-slot-substitution-f479e9d8` (hard, not completed: missing_tool_call, wrong_final_state, answer_missing_value)
  - input: Voye senk san goud bay Jan.
  - reference: calls: send_money(recipient="Jan", amount=500); answer must state: 500, Jan
  - prediction: calls: none; answer: Mwen pa konprann demann sa a.
- … and 4 more wrong answers

## Limitations

- 60 of 60 evaluated tasks are unreviewed. Their references may be wrong, so the scores above are not benchmark results.
- No human review decision has been recorded for any generated task.
- 14 of 14 seed tasks were drafted with LLM assistance; every generated task inherits their content.
- Agent tasks ran against simulated tools with invented data. The scores say nothing about behaviour with real services.
- Agent scores come from deterministic checks only: which tools were called, with which arguments, the resulting state, and whether the answer states the required values. No model-judged or human-judged check (language, naturalness, unsupported claims) was run.
- 5 of 60 agent tasks name no value the answer must state; on them the final answer is only checked for not being empty.
- Only 60 agent_tool_use tasks were evaluated; small differences between runs are noise.
- Run comparisons use no significance test.
- Automatic validation is structural. It does not check whether a sentence is natural Haitian Creole, whether a label is right, or whether a simulated error is realistic.

Notes from whoever ran this report:

- The tools, the weather, the exchange rate and the account are invented. Nothing here calls a real service.
- The 'rules' agent's keyword rules and reply templates were written by the same author as the seed requests, so they fit this data unusually well.
- The three 'hard' seed requests (a number written in words, a negated request, a two-step request) were written to be beyond a keyword agent. Its failures on them are by design, not a discovery.

## Reproducibility

| Input | File | Fingerprint |
| --- | --- | --- |
| Seed data | `data/seed/ht_agent_seed_v0.jsonl` | `22629a5d27f8e26c…` |
| Generated data | `synthetic/ht_agent_synthetic_v0.jsonl` | `b35ee93f9c141ef1…` |
| Evaluated data | `export/ht_agent_synthetic_v0.jsonl` | `e2fa84b166aac0f1…` |
| Run: agent-baseline trivial | `runs/agent-baseline-trivial` | run ID `8efd2e1a4907` |
| Run: agent-baseline rules | `runs/agent-baseline-rules` | run ID `5865dd208214` |

Report written by polyflow-eval 0.5.0. Run IDs are hashes of the model name, version and settings, the scoring settings, the dataset and the package version; the same inputs give the same run ID and the same files. This report contains no timestamps.
