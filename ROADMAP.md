# Roadmap

## Done

- **Pipeline:** typed task schema with provenance, seed tasks, rule-based generation, 12 validation checks, human review, export, evaluation, run comparison, reports and one-command demos. CI runs on Python 3.10–3.13.
- **Agent extension:** a simulated tool environment, deterministic scoring and an interface for judged checks ([docs](docs/agent-evaluation.md)).
- **Real-audio ingest:** the CMU Haitian Creole corpus becomes `cmu_ht_v0`, 4,485 tasks split so that no speaker or sentence appears in more than one split. 12 silent clips were rejected by listening.
- **ASR benchmark v0:** 7 open models on the 680-clip test split, with speaker-bootstrap confidence intervals and a 50-clip reference check ([results](docs/asr-benchmark.md#results-cmu_ht_v0-v0-2026-12-03)). `make rescore` reproduces the report from the committed transcripts.

## Next: cmu_ht_v0 → v1

Each of these changes the test set, so the models will be re-run.

1. Review the four test clips that appear cut off, and record the remaining rejected clip.
2. Make speaker IDs include the gender/region code, so two people who share initials stay separate.
3. Convert numbers to words before scoring, with a Haitian Creole number-to-words converter checked by a native speaker.
4. Count the Bible text exactly (by source, not by keyword), and report WER with and without it.
5. Flag all-zero audio automatically.

## Planned

- **A held-out, conversational test set.** CMU is read speech from 2010, and some public models were trained on it. The next test set is Polyflow's own recordings, collected with consent. It is never committed, published or used for training, and only aggregate numbers are reported.
- **Native-speaker review of the text tasks:** the 36 seed tasks and 14 agent seeds, plus a second reviewer on a sample to measure agreement.
- **Real model adapters** for the text and agent tasks: an LLM agent behind `AgentAdapter`, and a judge whose agreement with human reviewers is measured.
- **Statistics in `compare`:** bootstrap confidence intervals for the text tasks.
- **A second language**, once the Haitian Creole process has been repeated end to end.
