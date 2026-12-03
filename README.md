# polyflow-eval

A reproducible pipeline for building, checking and running evaluation datasets, with Haitian Creole speech and language tasks as the first domain. It turns a small set of seed tasks into synthetic variations, validates them, routes uncertain items to human review, scores models against the approved data, and writes a benchmark report. Everything runs locally with no API keys.

It comes out of Polyflow, a speech and language platform for under-resourced languages, starting with Haitian Creole.

> **Read this first.** There are two kinds of data here.
>
> - **Real speech (the ASR benchmark).** Seven speech recognition models have been run on 680 real recordings from the CMU Haitian Creole corpus. The [v0 results](#results-cmu_ht_v0-v0-2026-12-03) give word error rates with confidence intervals and list the known limitations. The references are the corpus's own transcripts; 50 of them were checked by ear.
> - **Synthetic text tasks (the pipeline demo).** The 36 seed tasks were drafted with LLM assistance and no human has reviewed them, and the only models run on them are two rule-based baselines. The [example report](#11-example-report) shows exactly what that means for the numbers. [What is simulated or illustrative](#what-is-simulated-or-illustrative) lists every such part.

## Contents

1. [Project overview](#1-project-overview)
2. [Why this problem matters](#2-why-this-problem-matters)
3. [Architecture](#3-architecture)
4. [Dataset schema](#4-dataset-schema)
5. [Generation pipeline](#5-generation-pipeline)
6. [Validation and review](#6-validation-and-review)
7. [Evaluation methodology](#7-evaluation-methodology)
8. [Metrics](#8-metrics)
9. [Quickstart](#9-quickstart)
10. [Example commands](#10-example-commands)
11. [Example report](#11-example-report)
12. [Limitations](#12-limitations)
13. [Future directions](#13-future-directions)
14. [Extension: agent evaluation](#14-extension-agent-evaluation)
15. [Real-audio ASR benchmark](#15-real-audio-asr-benchmark)

## 1. Project overview

| Stage | Command | What it produces |
|---|---|---|
| Schema | — | Typed task records (Pydantic) for three speech and language task types, plus one [agent task type](#14-extension-agent-evaluation), with provenance on every record |
| Generate | `polyflow-eval generate` | Synthetic variations of seed tasks, plus a manifest that reproduces them |
| Validate | `polyflow-eval validate` | One result per task per check: `passed`, `failed`, `needs_review` or `skipped` |
| Review | `polyflow-eval review` | Approve/reject decisions in an append-only file |
| Export | `polyflow-eval export` | A filtered dataset, with splits assigned by seed family |
| Evaluate | `polyflow-eval evaluate` | Every prediction, per-task scores and aggregate metrics for one model |
| Compare | `polyflow-eval compare` | Metric differences and per-task head-to-head between two runs |
| Report | `polyflow-eval report` | A Markdown and JSON report built only from the files above |
| Demo | `make demo` | All of the above on the bundled data, in one command |

Task types in the initial domain:

- **speech_transcription**: transcribe a Haitian Creole utterance.
- **intent_classification**: pick what a speaker wants from a fixed list of labels.
- **pronunciation_evaluation**: judge, word by word, whether a learner said a target sentence correctly.

## 2. Why this problem matters

Most speech and language benchmarks are built for a handful of high-resource languages. For a language like Haitian Creole there is little labelled evaluation data, so teams either do without measurement or generate test data synthetically.

Synthetic data is how evaluation scales, but it fails quietly. A generator can change a sentence's meaning while keeping its label. A variant of a training example can end up in the test set. A file can say "verified" when nobody checked it. Each of these makes a model look better than it is, and none of them is visible in a headline score.

This project is built around those failure modes. Every task records where it came from and how far it has been checked. Validation reports what it can and cannot establish. Human review decisions are tied to the exact content reviewed. Evaluation refuses unreviewed data unless told otherwise, never drops a task the model failed on, and writes results that can be reproduced byte for byte. The same machinery is meant to carry over to other domains, including agent tasks.

## 3. Architecture

```mermaid
flowchart TB
    subgraph prep["1 · Build the dataset"]
        direction LR
        seed[("Seed tasks")] --> gen["generate"] --> syn[("Synthetic tasks<br/>+ manifest")]
        syn --> val["validate<br/>12 checks"] --> rev["review<br/>approve / reject"]
        rev --> exp["export<br/>filter + splits"]
        syn --> exp
    end
    subgraph evalstage["2 · Evaluate models"]
        direction LR
        ds[("Evaluation dataset")] --> run["evaluate"]
        adapters["Model adapters<br/>baseline · precomputed · callable"] --> run
        run --> runs[("Run folders<br/>predictions · scores · metrics")] --> cmp["compare"]
    end
    subgraph reportstage["3 · Report"]
        direction LR
        rep["report"] --> md[/"report.md + report.json"/]
    end
    exp --> ds
    runs --> rep
    prep -. "manifest, validation results, decisions" .-> rep
```

| Package module | Responsibility |
|---|---|
| `schema.py` | Task models, enums and record-level validation rules |
| `dataset.py` | Load, filter and summarize JSONL datasets |
| `generation/` | `TaskGenerator` interface, rule strategies, word lists, `RuleBasedGenerator`, `LLMGenerator` (interface only), `GenerationPipeline` |
| `validation/` | The dataset-level checks, their configuration, and saved results |
| `review.py`, `export.py`, `splits.py` | Review decisions, filtered export, family-based splits |
| `evaluation/` | `ModelAdapter` and adapters, metrics, runner, run comparison |
| `agent/` | Optional agent extension: simulated tool environment, `AgentAdapter`, deterministic scoring, judged-check interface (see [section 14](#14-extension-agent-evaluation)) |
| `reporting.py` | Builds the report from saved files |
| `cli.py`, `cli_qc.py`, `cli_eval.py`, `cli_report.py` | The `polyflow-eval` command |

Each stage reads and writes plain files (JSONL or JSON), so any stage can be inspected, re-run on its own, or replaced.

## 4. Dataset schema

A dataset is a JSONL file with one task per line. Every task shares the same envelope:

| Field | Description |
|---|---|
| `task_id` | Lowercase slug, unique within a dataset. Starts with `seed-` or `syn-`, which must match `provenance.source`. |
| `task_type` | `speech_transcription`, `intent_classification` or `pronunciation_evaluation` (or `agent_tool_use`, see [section 14](#14-extension-agent-evaluation)); decides the shape of `input` and `reference`. |
| `language` | Language tag, e.g. `ht`. |
| `input` / `reference` | What the model is given, and the expected answer. Typed per task type (below). |
| `difficulty` | `easy`, `medium` or `hard`. |
| `metadata` | Free-form flat key/value pairs. |
| `provenance` | Where the task came from and how far it has been checked. |
| `split` | Optional: `train`, `dev` or `test`. |

| Task type | `input` | `reference` |
|---|---|---|
| `speech_transcription` | `audio_uri` (null until recorded), `duration_seconds` | `transcript` |
| `intent_classification` | `text`, `candidate_intents` | `intent`, which must be one of the candidates |
| `pronunciation_evaluation` | `target_text`, plus `attempt_text` and/or `audio_uri` | `is_correct`, and word-level `errors` that must reproduce the attempt from the target |

Provenance keeps three things separate, because they vary independently:

| Field | Values |
|---|---|
| `source` | `seed` (curated and checked in) or `synthetic` (made by a generator) |
| `authoring` | `human`, `llm_assisted` or `programmatic` |
| `review_status` | `unreviewed`, `human_reviewed` or `human_verified`; anything but `unreviewed` requires `reviewed_by` and `reviewed_at` |
| `generator` | Required for synthetic tasks: name, version, random seed, parent task IDs, strategy, and exactly what was changed |

A real record from the seed file:

```json
{"task_id": "seed-ht-intent-002", "task_type": "intent_classification", "language": "ht",
 "input": {"text": "Konbyen sa koute?", "candidate_intents": ["greeting", "ask_price", "ask_directions", "ask_time", "request_medical_help", "request_repetition", "send_money", "weather_query"]},
 "reference": {"intent": "ask_price"}, "difficulty": "easy", "metadata": {"phrasing": "direct"},
 "provenance": {"source": "seed", "authoring": "llm_assisted", "created_by": "claude (LLM draft, Sprint 1)", "created_at": "2026-11-10", "review_status": "unreviewed"}}
```

Validation is strict: unknown fields, untrimmed or non-NFC text (important for Creole accents), and type coercion (`"2"` for `2`) are all rejected, with the line, task ID and field in the message. To add a task type, such as an agent task, define its input and reference models and a `BaseTask` subclass, then add it to the `EvalTask` union in `schema.py`. Loading, filtering, validation and the CLI work on the shared envelope.

## 5. Generation pipeline

`polyflow-eval generate` applies hand-written rules to each seed task:

| Strategy | Applies to | Example | What it claims |
|---|---|---|---|
| `contraction` | transcription, intent | `n ap ale` ↔ `nou ap ale` | same meaning expected |
| `politeness_frame` | single questions | `Ki lè li ye?` → `Ki lè li ye, souple?` | same meaning expected |
| `orthographic_noise` | intent | lowercase, no punctuation, no accents; difficulty +1 | same meaning expected |
| `lexical_substitution` | transcription, intent | `manman mwen` → `sè mwen` | meaning changes, same label expected |
| `error_removal` | pronunciation | correct one or all of the learner's errors; reference recomputed | reference recomputed |
| `error_injection` | pronunciation | add one simulated vowel error; reference recomputed | reference recomputed |

- **Claims are expectations, not guarantees.** Every generated task is written as `unreviewed`, and the claim is recorded so a reviewer knows what to check.
- **Reproducible.** Randomness is derived from `(seed, parent task ID)`, task IDs are derived from content, and a manifest records the configuration and hashes of the seed and output files. The same inputs give a byte-identical file; a test regenerates the committed synthetic set and fails if it drifts.
- **Never padded.** The 36 seeds and the six strategies that apply to them yield 121 distinct variations in total. Asking for more reports a shortfall rather than inventing duplicates.
- **Optional LLM generator.** `LLMGenerator` takes any client object with a `complete(prompt)` method. No provider is bundled and the CLI doesn't use it.

## 6. Validation and review

`polyflow-eval validate` writes one result per task per check, each with `task_id`, `check_name`, `status`, `severity`, `reason` and `metadata`. A task's verdict is its worst result.

| Check | Catches | Result |
|---|---|---|
| `schema` | invalid JSON, missing or malformed fields | failed |
| `unique_task_id`, `exact_duplicate` | repeated IDs; same input and reference as another task or a seed | failed |
| `near_duplicate` | text ≥ 0.9 similar to a task from a *different* seed | needs_review |
| `provenance`, `parent_exists` | no parent or strategy recorded; parent missing or of another type | failed |
| `review_claim` | claims review with no matching recorded approval | failed |
| `split_leakage` | one seed family spread across train/dev/test | failed |
| `task_specific` | stray characters or digits in transcripts (needs_review); audio copied from the parent, changed label set (failed) | mixed |
| `reference_consistency` | label changed from the parent; same text with two labels; edit not what its strategy records | failed |
| `semantic_review` | edits a machine can't judge: word swaps, simulated errors, LLM-drafted text | needs_review |
| `dataset_manifest` | seed data or dataset changed since generation | needs_review |

Rules are configurable (`--disable`, `--near-duplicate-threshold`, or a JSON `--config`).

**Review** (`polyflow-eval review list | show | approve | reject | run | status`) shows each flagged task next to its parent with the reasons it was flagged. Decisions go to an append-only file with the reviewer, reason, time and a hash of the task content; the latest decision wins and editing a task invalidates its decision. Approving records `human_reviewed`; `human_verified` is recorded only with `--verified`. A task that failed validation can't be approved.

**Export** always drops validation failures, drops rejected tasks by default, can keep only approved tasks (`--exclude-unreviewed`), stamps approvals into provenance, and assigns splits by seed family so a seed and its variants never straddle splits.

## 7. Evaluation methodology

A model plugs in through one interface:

```python
class ModelAdapter:
    def predict(self, task) -> Prediction: ...   # Prediction.ok(output) | .abstain(reason) | .failed(error)
```

| Adapter | Use |
|---|---|
| `BaselineAdapter` | Deterministic rules, no network. Intent: first candidate, or keyword rules. Pronunciation: every word "correct", or word alignment of target and written attempt. Transcription: abstains (no recognizer). |
| `PrecomputedAdapter` (`--model precomputed`) | Scores a JSONL file of outputs produced by any model elsewhere. |
| `CallableAdapter` / your own subclass | Wraps a Python function or a live model. |

The runner:

1. **Refuses unreviewed data by default.** `--allow-unreviewed` overrides this, and the results are marked as not benchmark results.
2. **Never drops a task.** An exception, a missing prediction or malformed output becomes a `failed` record with the error text.
3. **Counts non-answers against the model.** An abstained or failed task is scored as an empty transcript, a wrong label, or every word `unclear`; `*_answered_only` metrics are stored alongside.
4. **Identifies each run by its inputs.** The run ID hashes the model name, version and settings, the scoring settings, the dataset and the package version. There are no timestamps, so the same inputs give identical files.

`compare` refuses runs made on different tasks or scoring settings and reports differences without a significance test.

## 8. Metrics

| Task | Metric | Definition |
|---|---|---|
| Transcription | WER | (substitutions + deletions + insertions) / reference words, summed over all tasks |
| | CER | the same, over characters (single spaces count) |
| Intent | Accuracy | correct / all tasks |
| | Precision, recall, F1 | per label, macro-averaged over labels seen in references or predictions; 0 where undefined |
| Pronunciation | Word-level correctness | target words whose predicted label (`correct`, `mispronounced`, `missing`, `unclear`) equals the reference label / all target words |
| | Missing/unclear rate | words labelled `missing` or `unclear` / all target words |
| All | Abstention rate, failure rate | tasks declined, or that errored / all tasks |

Transcripts are lowercased and stripped of punctuation before WER/CER; accents are kept because they distinguish Creole words (`pe` / `pè`). The metrics are tested against hand-worked examples (`tests/test_metrics.py`), including the classic `kitten`/`sitting` edit distance and a constant-prediction case for macro scores.

## 9. Quickstart

Requires Python 3.10+ and `make`. CI runs `make check`, `make test`, `make demo` and `make agent-demo` on Python 3.10, 3.11, 3.12 and 3.13.

```bash
git clone https://github.com/rebeccachery/polyflow-eval.git
cd polyflow-eval
make install      # creates .venv and installs the package with pytest
make test         # runs the test suite
make demo         # runs the whole pipeline and writes demo/report.md
```

Without `make`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
polyflow-eval demo
```

The demo prints each equivalent command as it runs. It generates 100 tasks from the seeds, validates them, exports them with splits, evaluates two baseline configurations, compares them and writes the report. It records no review decisions, so the report shows zero approved tasks. Run it from the repository root.

## 10. Example commands

```bash
# Inspect and validate
polyflow-eval inspect data/seed/ht_seed_v0.jsonl --task-type intent_classification --show 2
polyflow-eval validate data/synthetic/ht_synthetic_v0.jsonl

# Generate (this reproduces the committed synthetic file exactly)
polyflow-eval generate --count 100 --seed 0 --created-at 2026-11-10

# Review flagged tasks, then export only approved ones
polyflow-eval review list
polyflow-eval review run --reviewer YOUR_NAME
polyflow-eval review approve TASK_ID --reviewer YOUR_NAME --reason "Reads naturally."
polyflow-eval export --exclude-unreviewed --assign-splits

# Evaluate and compare
polyflow-eval evaluate --model baseline --config configs/baseline_rules.json --model-version rules \
    --dataset data/exports/ht_synthetic_v0.jsonl --output runs/rules
polyflow-eval evaluate --model precomputed --predictions my_model_outputs.jsonl \
    --model-name my-model --model-version 2026-11 --dataset data/exports/ht_synthetic_v0.jsonl --output runs/mine
polyflow-eval compare runs/rules runs/mine

# Report
polyflow-eval report --runs runs/rules runs/mine --output reports/report.md
```

`make help` lists the other targets: `check` (validate the committed data), `regenerate` (rebuild the committed generated files after changing seeds, rules or the version) and `clean`.

## 11. Example report

[`examples/demo_report.md`](examples/demo_report.md) is the unedited output of `make demo`; a test regenerates it and fails if it changes. Excerpts, copied verbatim:

<!-- example-report:start -->
From **Model runs**:

| Run | Run ID | Tasks | Answered | Abstained | Failed | Transcription WER ↓ | Intent accuracy ↑ | Pronunciation word accuracy ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline trivial | `06fdfe8d6f49` | 100 | 67 | 33 | 0 | 1.000 | 0.116 | 0.804 |
| baseline rules | `6eb46cc4bae0` | 100 | 67 | 33 | 0 | 1.000 | 1.000 | 1.000 |

From **Model comparison** (A = trivial, B = rules):

| Task type | Per-task score | B better | A better | Same |
| --- | --- | --- | --- | --- |
| speech_transcription | wer | 0 | 0 | 33 |
| intent_classification | correct | 38 | 0 | 5 |
| pronunciation_evaluation | word_accuracy | 15 | 0 | 9 |

From **Representative failure cases** (baseline trivial):

**intent_classification**: 38 of 43 not perfect (38 wrong, 0 abstained, 0 failed)

- `syn-ht-intent-002-politeness-frame-52c20728` (easy, wrong)
  - input: Eskize m, konbyen sa koute?
  - reference: ask_price
  - prediction: greeting
- `syn-ht-intent-002-orthographic-noise-545ccf56` (medium, wrong)
  - input: konbyen sa koute
  - reference: ask_price
  - prediction: greeting
- `syn-ht-intent-002-politeness-frame-fad59236` (easy, wrong)
  - input: Konbyen sa koute, tanpri?
  - reference: ask_price
  - prediction: greeting
- … and 35 more wrong answers

From **Limitations** (first five of thirteen items):

- 100 of 100 evaluated tasks are unreviewed. Their references may be wrong, so the scores above are not benchmark results.
- No human review decision has been recorded for any generated task.
- 36 of 36 seed tasks were drafted with LLM assistance; every generated task inherits their content.
- None of the 57 audio-based tasks has audio, so no speech model can be evaluated on them.
- 24 pronunciation tasks give a written attempt instead of a recording. Scores on them measure text comparison, not listening.
<!-- example-report:end -->

The `rules` baseline's perfect intent and pronunciation scores are a finding about the dataset, not the baseline. Eight keyword rules solve the intent task. The pronunciation references were made by editing text, and the baseline recovers them by comparing text. No transcription task was answered, because there is no audio.

## 12. Limitations

### What is simulated or illustrative

| Part | Status |
|---|---|
| Seed sentences (36) | Drafted with LLM assistance; not reviewed by a Haitian Creole speaker. Marked `llm_assisted` / `unreviewed`. |
| Synthetic tasks (100) | Produced by rules from the seeds; unreviewed. Some variants are grammatical but odd. |
| Word lists for substitutions (`generation/lexicon.py`) | LLM-drafted; unreviewed. |
| Intent labels (8) | Illustrative, not a Polyflow product taxonomy. |
| Pronunciation attempts | Written renderings of what a learner might say, not recordings. Injected errors are simulated vowel confusions, not observed learner errors. |
| Audio | None. All transcription tasks have `audio_uri: null`. |
| Difficulty labels | The author's judgment, not calibrated against model or human performance. |
| Baseline models | Rule-based reference points, not trained models. The keyword rules were written for these sentences. |
| Human review | None recorded. The review workflow is implemented and tested, but no decisions exist. |

### Other limitations

- Validation is structural: it can't tell whether a sentence is natural, a label is right, or a simulated error is realistic. That is what review is for.
- Near-duplicate detection compares characters, so paraphrases with different wording are missed.
- With 24 to 43 tasks per type and no significance test, small differences between runs are noise.
- Pronunciation metrics are word-level and don't measure whether inserted words are detected.
- Reviewer identity is a typed name, not an authenticated account.
- The generator stamps the package version into every synthetic task, so a version bump requires `make regenerate`.

## 13. Future directions

- **Real data:** record audio for the transcription and pronunciation tasks, import existing Polyflow recordings with consent recorded, and replace the illustrative intent labels with Polyflow's own.
- **Human review at scale:** native-speaker review of every seed and flagged task, multiple reviewers per item, and agreement statistics in the report.
- **Harder, independent items:** intent examples written by people other than the rule author, and pronunciation tasks built from real learner audio.
- **Real model adapters:** a local open-source speech recognizer and an optional LLM, each behind `ModelAdapter`, with nothing required for the baseline workflow.
- **Statistics:** bootstrap confidence intervals and paired significance tests in `compare` and the report.
- **Agent evaluation:** a minimal version exists ([section 14](#14-extension-agent-evaluation)). Next: an LLM agent behind `AgentAdapter`, a judge behind `Judge` with its agreement against human reviewers measured, more multi-step tasks, tasks where the right move is to ask or refuse, and more than one accepted trajectory per task.
- **Smaller fixes:** give the generator its own version number so package releases don't force regeneration; semantic near-duplicate detection.

## 14. Extension: agent evaluation

An optional extension showing that the same pipeline evaluates tool-using agents, not only speech and language models. An agent gets a request in Haitian Creole, has to pick a tool, call it with valid arguments, and give a correct answer. The tools are simulated, so it runs locally with no network and no API key.

```bash
make agent-demo   # generate → validate → export → evaluate two agents → compare → demo-agent/report.md
```

The unedited result is [`examples/agent_demo_report.md`](examples/agent_demo_report.md). Like the speech demo, it is not a benchmark result: all 14 seed requests were drafted with LLM assistance and none has been reviewed.

### A task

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

### What was reused and what was added

| Stage | Reused as it was | Added for agents |
|---|---|---|
| Schema | Envelope, provenance, ID rules, strict parsing | `AgentToolUseTask` in the task union (`schema.py`) |
| Generation | `GenerationPipeline`, `RuleBasedGenerator`, manifests, content-hashed IDs; the `contraction` and `politeness_frame` strategies apply unchanged | `slot_substitution`: swap a city, day, contact or amount, then run the new call in the simulator to get the new reference |
| Validation | All 12 checks run on agent tasks; duplicates, provenance, parents and split leakage needed no change | `reference_consistency` replays each reference in the simulator; `task_specific` checks the environment and tools exist |
| Review, export, splits | Unchanged | A few lines so `review show` prints an agent reference |
| Evaluation | `run_evaluation`, the unreviewed-data gate, run folders, run IDs, `compare`, `PrecomputedAdapter` | `AgentAdapter` (a `ModelAdapter`), the simulated environment, deterministic scoring |
| Report | Same report, same sections | An agent column and agent failure cases |

The simulator is what makes this cheap. Because the tools are deterministic, one piece of code serves three stages: the generator runs a call to get a reference, the validator re-runs it to confirm the reference, and the scorer replays an agent's calls to judge them.

### Simulated environment

`agent/environment.py` defines `ht_everyday_v0`: four tools over a small fixed state.

| Tool | Arguments | Effect |
|---|---|---|
| `get_weather` | `city` (5 cities), `day` (`today`, `tomorrow`) | reads the forecast |
| `convert_currency` | `amount`, `from_currency`, `to_currency` (`HTG`, `USD`) | converts at a fixed rate |
| `get_balance` | none | reads the account balance |
| `send_money` | `recipient` (5 contacts), `amount` | **changes state**: debits the account and records the transfer |

A call the environment cannot run returns an error with a kind (`unknown_tool`, `tool_not_available`, `invalid_arguments`, `tool_error`); it never raises and never changes state. Each episode gets its own copy of the state. Every value (weather, the 130 HTG/USD rate, the 12,000 HTG balance) is invented.

### Agent adapter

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

### Checks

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

### Demo results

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

### Limitations of the extension

- **The environment is a toy.** Four tools, one fixed state, no latency, no partial failures, no ambiguous results. Scores say nothing about behaviour with real services.
- **Requests are unreviewed.** All 14 seeds are LLM drafts. Slot swaps (`Okap` → `Jakmèl`) are routed to review because a swapped request may read oddly.
- **One reference trajectory per task.** A different but valid route (asking a clarifying question, a different call order) is scored as wrong. Only one seed needs more than one call, and none needs a clarification or a refusal.
- **The answer check looks for required values, not for wrong ones.** An answer that lists several weather conditions passes if the right one is among them. Numbers are matched as whole numbers. The 5 no-tool tasks in the demo only check that the answer is not empty.
- **No judged checks were run.** Language, naturalness and unsupported claims are unmeasured.
- **Baselines are rule-based.** No LLM agent has been run. The `keyword` agent only reads amounts written in digits and ignores negation.
- **Slot substitution covers single-call tasks only**, and only four argument names. It skips conversions that do not give a whole number.
- **Single turn.** No conversation history, no user follow-ups.
- **The call limit is not sandboxing.** Agents run in-process and are trusted not to reach into the environment.

## 15. Real-audio ASR benchmark

This section adds real recordings and a Haitian Creole ASR benchmark built on them. The first results (v0, on the CMU test split) are [below](#results-cmu_ht_v0-v0-2026-12-03). The task files derived from the corpus are committed, but the audio is not (it is rebuilt from the pinned corpus revision).

### Scope changes (decided 2026-11-18)

Two of this project's original rules are relaxed for the ASR work only:

- **Training is allowed, narrowly.** "Do not train a new model" no longer applies to one planned job: a LoRA fine-tune of Whisper-small. Training code will live in its own module and optional extra. The benchmark, tests, demos and CI will never need it.
- **Publishing to Hugging Face is allowed as a separate, deliberate step.** A model card, adapter and demo Space may be pushed with an explicit command. Nothing in the demos, tests or CI uploads anything or needs a login, and a clone still runs offline.

The rest still holds: no paid APIs, no web dashboard, no fabricated results.

### Data plan

| Use | Data | Status |
|---|---|---|
| Train and dev | [CMU Haitian Creole speech corpus](https://huggingface.co/datasets/phatjmo/cmu_haitian) (2010, read speech) | Ingested as `cmu_ht_v0` (4,485 tasks); test split benchmarked (v0) |
| Final test | Polyflow's own recordings (private) | Being transcribed; ingest not built yet |

Polyflow recordings will never be committed, published, or used to train the published model. Reports show aggregate numbers only.

### What `ingest-asr` does

`polyflow-eval ingest-asr cmu` turns the corpus into `speech_transcription` tasks with real audio:

1. **Cleans transcripts** (Unicode NFC, single spaces) and drops empty ones.
2. **Drops exact duplicate audio** (by SHA-256 of the original file).
3. **Converts audio** to 16 kHz mono 16-bit WAV. Audio that is already in that format is rewritten with the standard library; anything else needs [ffmpeg](https://ffmpeg.org) (`brew install ffmpeg`).
4. **Flags clips** that are under 0.5 s, over 30 s (Whisper's window), nearly silent, or clipped. Flagged clips are kept, so someone can look at them.
5. **Rebuilds train/dev/test** so no speaker and no sentence appears in two splits (see `asr/splitting.py`):
   - All of one speaker's utterances go to one split.
   - A sentence left in several splits is kept only in the most held-out one. Train is trimmed; test never is.
6. **Writes** `tasks.jsonl`, `tasks.manifest.json` (counts, hashes, settings, ffmpeg version), `dropped.jsonl` (every utterance left out, and why) and `LICENSE-CMU.txt`. Audio goes to `audio/`, which is git-ignored.

Running it twice with the same input and settings gives identical files. `polyflow-eval validate` works on the output. Use `--no-seed-data` for corpus data, since the seed sentences are unrelated to it. Validation confirms the task file still matches its manifest. It fails if a speaker ID is in more than one split, and flags a sentence read in more than one split.

```bash
pip install -e ".[asr]"   # pyarrow, numpy, huggingface_hub
hf download phatjmo/cmu_haitian --repo-type dataset \
    --revision da8aec66f8ecb3dc78944503a1e57b8b4d87e6f5 --local-dir data/cache/cmu_haitian

# 1. Look first: file names, speaker codes, how often sentences repeat. Writes nothing.
polyflow-eval ingest-asr cmu --inspect

# 2. Ingest (add --limit 50 for a quick trial)
polyflow-eval ingest-asr cmu --created-at 2026-11-18
polyflow-eval inspect data/external/cmu_ht_v0/tasks.jsonl
polyflow-eval validate data/external/cmu_ht_v0/tasks.jsonl --no-seed-data
```

`evaluate --timing` also records how long each prediction took (`timing.jsonl`, `timing_summary.json`, with the machine it ran on). Timings are kept out of `metrics.json` and the run ID, because they change every run.

### Things to know about the CMU corpus

- **License.** The Hugging Face mirror is tagged MIT, but the data comes with CMU's own license. It allows use and redistribution, but the copyright notice must be kept, changes must be marked, and published work must acknowledge the source. Every task lists the changes made in `provenance.corpus.modifications`, and the license is copied next to the data.
- **Speakers.** `--inspect` on the real corpus found four file-naming styles: initials + gender/region code (`BEMW`, `bemw`), the same plus a prompt number (`AAFM1165`, `BCMN0000`), code first (`FMAA000101`, the same person as `AAFM...`), and no speaker at all (`new-AA01`, about 260 files).
  - `--speaker-pattern initials` (recommended) uses the two-letter initials as the speaker ID in every style. `BEMW`, `bemw` and `be` all become `cmu-be`. Two people who share initials get merged. That is the safe direction: it can only limit how the split is drawn, never put one person in two splits.
  - `prefix` (the whole part before `_`) would split one person into many IDs here, so it is not safe for CMU.
  - The gender/region code is stored as `speaker.group`, never as a speaker ID.
  - `--unknown-speakers drop` leaves out utterances with no speaker, so every kept utterance is kept apart by speaker. With the default `keep`, the manifest says speakers are not guaranteed separate.
- **Non-Haitian speakers.** The corpus also has speakers from Martinique, Guadeloupe, Réunion and France, plus an undocumented region code `X`. `--held-out-speakers haitian` keeps them (and anyone without a Haitian region code) in train only.
- **Large speakers.** A speaker only goes to dev or test if it fits within 110% of that split's target. One speaker has about 800 recordings and would otherwise fill test alone.
- `--inspect` takes the same options and shows a `split_preview`: utterances, hours and speakers per split, before any audio is converted.
- **Shared prompts.** Most sentences are read by 2 to 6 people, so keeping sentences apart removes part of train (about a quarter in the first preview). `--allow-shared-sentences` keeps speakers apart but lets sentences repeat. The manifest records that choice and counts the shared sentences.
- **References are unreviewed.** They are the corpus's transcripts, not checked against the audio by Polyflow (`review_status: unreviewed`, `authoring: human`).
- **Digits.** Some transcripts write numbers as digits ("15 sektanm"). `validate` flags them, and the manifest counts them per split. How they are scored is described under [Results](#results-cmu_ht_v0-v0-2026-12-03).
- **Contamination.** Public Haitian Whisper fine-tunes were trained on this corpus, so they may have seen any of it.
- **Difficulty** for corpus utterances is only their word count (`metadata.difficulty_basis`), not a judgment of how hard they are.

### Benchmark workflow (Sprint 7)

Running a model and scoring it are separate steps. Models can run on a GPU elsewhere (Colab), while every number is computed on your own machine from saved files.

```bash
# 1. Once, on your machine: remove rejected clips and commit the result (Colab uses this exact file).
polyflow-eval export data/external/cmu_ht_v0/tasks.jsonl --no-seed-data \
    --decisions data/review/cmu_ht_v0.decisions.jsonl --output data/exports/cmu_ht_v0.jsonl

# 2. Run models: notebooks/asr_benchmark_colab.ipynb (or locally, with pip install -e ".[asr-models]"):
polyflow-eval transcribe data/exports/cmu_ht_v0.jsonl --backend whisper --model-id openai/whisper-small \
    --split test --output runs/asr/whisper-small

# 3. Score each model, then build the table.
polyflow-eval evaluate --model precomputed --predictions runs/asr/whisper-small/predictions.jsonl \
    --dataset data/exports/cmu_ht_v0.jsonl --split test --allow-unreviewed --output runs/asr/whisper-small/run
polyflow-eval asr-report runs/asr/*/run --output reports/asr

# 4. Optional: check 50 random test references by ear, then add the result to the report.
polyflow-eval review listen --dataset data/external/cmu_ht_v0/tasks.jsonl \
    --decisions data/review/cmu_ht_v0.decisions.jsonl --reviewer <your-name>
polyflow-eval asr-report runs/asr/*/run --output reports/asr --spot-check data/review/cmu_ht_v0.spot_check.json \
    --decisions data/review/cmu_ht_v0.decisions.jsonl --spot-check-dataset data/external/cmu_ht_v0/tasks.jsonl
```

- **`transcribe`** saves a transcript after every clip, so re-running the same command resumes. It records the model's resolved commit, decoding settings, hardware and library versions (`transcribe.json`), and the time per clip (`timing.jsonl`). It refuses to resume with different settings, or if the model's commit changed. Backends: `whisper` (language forced to Haitian Creole), `mms` (`hat` adapter), `qwen3-asr`. Output length is capped by clip length to stop runaway repetition.
- **`evaluate`** reads `transcribe.json` for the model's name and version. It copies the timing files into the run, and refuses predictions made on a different dataset file.
- **`asr-report`** recomputes everything from the runs:
  - WER and CER with 95% intervals from a **speaker bootstrap**: speakers are resampled, because test has only 15 speaker IDs.
  - WER with accents ignored.
  - WER on utterances without digits in the reference.
  - WER by region and by gender.
  - Failed, empty and runaway outputs, and the share of substitutions, deletions and insertions.
  - Median and p90 latency, real-time factor and hardware.

  Models whose cards list CMU recordings in training are shown in a separate, not-comparable section (`asr/registry.py`). Unreviewed references are labelled.
- **`review listen`** plays a seeded random sample of clips and records "right" or "wrong" as normal review decisions. The report turns them into a reference error rate with a Wilson 95% interval.
- `export` now rewrites relative audio paths, so an exported dataset still finds its audio.

### Results: cmu_ht_v0 v0 (2026-12-03)

The full report, with breakdowns by region and gender, output problems and latency, is [`reports/asr/cmu_ht_v0/asr_report.md`](reports/asr/cmu_ht_v0/asr_report.md). The numbers below are copied from it.

**Setup.**
- Test split of `cmu_ht_v0`: 680 utterances, 1.79 hours, 15 speaker IDs (16 people; see the limitations below).
- Every model ran on a Tesla T4 in Colab, with greedy decoding and one clip at a time. Each model's exact commit is recorded in its `transcribe.json`.
- Scoring was done locally. Text is lowercased and punctuation removed before comparison; accents are kept.

| Model | License | WER % [95% CI] | CER % [95% CI] | WER, 607 utterances without digits |
|---|---|---|---|---|
| facebook/mms-1b-all | CC-BY-NC-4.0 (non-commercial) | 15.5 [14.0, 17.5] | 4.6 [3.6, 6.1] | 14.5 |
| openai/whisper-large-v3-turbo | MIT | 51.8 [49.1, 55.1] | 15.1 [13.2, 17.2] | 51.6 |
| openai/whisper-large-v3 | Apache-2.0 | 52.1 [50.3, 53.7] | 14.8 [13.5, 16.2] | 52.2 |
| openai/whisper-small | Apache-2.0 | 86.1 [82.6, 90.4] | 32.4 [28.7, 36.4] | 86.3 |
| openai/whisper-tiny | Apache-2.0 | 112.0 [105.2, 120.3] | 60.5 [51.9, 70.4] | 112.3 |

Two further models, `phatjmo/whisper-medium-hat` (0.1% WER) and `jsbeaudry/Oswald-ASR-0.6-V2` (4.6%), were trained on CMU recordings. They are reported separately and are **not comparable**: whisper-medium-hat reproduces the test references exactly, including capital letters and punctuation.

**Reading the table.**
- WER above 100% means the model wrote more wrong words than the reference contains. whisper-tiny produced 24 runaway outputs, each more than twice as long as its reference.
- Whisper writes Haitian Creole with French-style spelling and splits words differently ("mette" for "mete", "kon sa" for "konsa"). Ignoring accents lowers its WER by about 7 points.
- Whisper large-v3 and large-v3-turbo are statistically tied. Turbo is about 3.3 times faster on the same GPU (real-time factor 0.037 vs 0.123).

**How digits are scored.** Headline WER is computed on all 680 test utterances as written. 73 references contain digits ("187 tan", "19 mas"). Models that spell numbers out are penalized on these; MMS outputs no digits at all. WER on the 607 utterances without digits is reported alongside it and differs by at most 1.0 point for any model. Converting numbers to words before scoring is planned for v1.

**Reference quality.** The references are the corpus's own transcripts. A reviewer listened to 50 randomly chosen test clips (seed 0) and found no wrong references: 0% wrong, with a 95% interval of 0–7.1% (Wilson).

**Known limitations of v0.**
- **Four test clips appear to stop partway through the sentence.** On each, MMS and Whisper large-v3 stop at the same point. They are `ext-cmuht-00e47ef6f9f820f2`, `ext-cmuht-17927a1248b4c9f9`, `ext-cmuht-59de5ed6722c1e87` and `ext-cmuht-f225d4a0c044ffb5`. They hold 84 of the 12,908 reference words, so they add at most about 0.6 points to any model's WER. They are kept in v0 and will be reviewed for v1.
- **Two people share one speaker ID.** `cmu-ew` is a woman from the East (20 clips) and a man from the West (50 clips) with the same initials. The split is still speaker-disjoint, because merging keeps both in one split. But the bootstrap treats them as one speaker, so the intervals are slightly off, and the region and gender tables count 16 speakers. The speaker ID will include the gender/region code in v1.
- **A lot of Bible text.** At least 181 of the 680 references (27%) are Bible verses; this count is a keyword match on words such as Seyè, Bondye and Izrayèl, so it is a lower bound. MMS was trained largely on recordings of Bible readings, so part of its lead may come from the text domain rather than from general Haitian Creole speech.
- **Read speech from 2010, with 15 test speaker IDs.** This says little about conversational or noisy speech. Polyflow's own held-out recordings are the next test set.
- **Contamination.** Only the two models above say they were trained on CMU data. The training data of the other models was not checked clip by clip.

## Repository layout

```
configs/            evaluation and demo configs
data/seed/          hand-curated seed tasks (speech and language; agent)
data/synthetic/     generated tasks and their manifest
data/validation/    saved validation results for the synthetic set
data/cache/         downloaded corpora (git-ignored)
data/external/      ingested corpora; audio/ inside is git-ignored
examples/           the committed demo reports (speech; agent)
notebooks/          Colab notebook that runs ASR models (scoring stays local)
src/polyflow_eval/  the package (see Architecture)
tests/              unit and end-to-end tests
Makefile            install, test, demo, agent-demo, check, regenerate, clean
```

Generated folders (`demo/`, `demo-agent/`, `runs/`, `reports/`, `data/exports/`, `data/review/`) are created on demand; the first four are git-ignored.
