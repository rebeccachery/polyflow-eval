# polyflow-eval benchmark report

## Summary

> **These are not benchmark results.** 100 of 100 evaluated tasks have not been reviewed by a person. The numbers describe how the models behave on unchecked data. See [Limitations](#limitations).

|  | Value |
| --- | --- |
| Evaluated tasks | 100 |
| Seed tasks | 36 |
| Generated tasks | 100 of 100 requested |
| Human review | 0 approved, 0 rejected, 36 flagged and waiting, 100 undecided in total |
| Validation verdicts | needs_review 36, passed 64 |
| Model runs | baseline trivial, baseline rules |

## Datasets

| Dataset | File | Tasks | Transcription | Intent | Pronunciation | Review status |
| --- | --- | --- | --- | --- | --- | --- |
| Seed | `data/seed/ht_seed_v0.jsonl` | 36 | 12 | 12 | 12 | unreviewed 36 |
| Generated | `synthetic/ht_synthetic_v0.jsonl` | 100 | 33 | 43 | 24 | unreviewed 100 |
| Evaluated | `export/ht_synthetic_v0.jsonl` | 100 | 33 | 43 | 24 | unreviewed 100 |

Evaluated tasks by task type and difficulty:

| Task type | easy | medium | hard | total |
| --- | --- | --- | --- | --- |
| speech_transcription | 9 | 14 | 10 | 33 |
| intent_classification | 8 | 12 | 23 | 43 |
| pronunciation_evaluation | 4 | 8 | 12 | 24 |

Splits: dev 17, test 15, train 68. Audio: 0 of 57 audio-based tasks have a recording.
Export: 100 of 100 tasks kept; excluded: none. Unreviewed tasks kept; splits assigned by seed family. Validation re-run on the exported tasks (including split leakage): 0 failure(s).

## Generation

| Setting | Value |
| --- | --- |
| Generator | rule_based |
| Random seed | 0 |
| Requested / generated | 100 / 100 |
| Strategies | contraction, politeness_frame, orthographic_noise, lexical_substitution, error_removal, error_injection, slot_substitution |
| Task types | all |
| created_at | 2026-11-10 |
| Seed data | data/seed/ht_seed_v0.jsonl (sha256 8d7ed582bb40…) |
| Seed tasks used | 35 of 36 |
| Seeds with no variation | seed-ht-asr-001 |
| Dropped as duplicates / invalid | 0 / 0 |

| Strategy | Tasks |
| --- | --- |
| contraction | 14 |
| error_injection | 11 |
| error_removal | 13 |
| lexical_substitution | 25 |
| orthographic_noise | 20 |
| politeness_frame | 17 |

## Validation

100 tasks validated from `validation/ht_synthetic_v0.validation.jsonl`. Verdicts: needs_review 36, passed 64. A task's verdict is its worst check result; `passed` means no automatic check objected, not that the task is correct.

| Check | passed | needs_review | failed | skipped |
| --- | --- | --- | --- | --- |
| schema | 100 | 0 | 0 | 0 |
| unique_task_id | 100 | 0 | 0 | 0 |
| exact_duplicate | 100 | 0 | 0 | 0 |
| near_duplicate | 100 | 0 | 0 | 0 |
| provenance | 100 | 0 | 0 | 0 |
| review_claim | 100 | 0 | 0 | 0 |
| parent_exists | 100 | 0 | 0 | 0 |
| split_leakage | 0 | 0 | 0 | 1 |
| task_specific | 100 | 0 | 0 | 0 |
| reference_consistency | 100 | 0 | 0 | 0 |
| semantic_review | 64 | 36 | 0 | 0 |
| dataset_manifest | 1 | 0 | 0 | 0 |

130 pairs of tasks from the same seed are near-copies. This is expected for variations; they are kept in the same split rather than flagged.
- `split_leakage` (skipped): no task has a split assigned

## Human review

No decisions file exists at `review/decisions.jsonl`: no task has been reviewed.

|  | Tasks |
| --- | --- |
| Approved (human_reviewed) | 0 |
| Approved (human_verified) | 0 |
| Rejected | 0 |
| Flagged by validation, no decision yet | 36 |
| No decision yet (all) | 100 |

| Validation verdict | Approved | Rejected | Undecided |
| --- | --- | --- | --- |
| needs_review | 0 | 0 | 36 |
| passed | 0 | 0 | 64 |

## Model runs

| Run | Run ID | Tasks | Answered | Abstained | Failed | Transcription WER ↓ | Intent accuracy ↑ | Pronunciation word accuracy ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline trivial | `06fdfe8d6f49` | 100 | 67 | 33 | 0 | 1.000 | 0.116 | 0.804 |
| baseline rules | `6eb46cc4bae0` | 100 | 67 | 33 | 0 | 1.000 | 1.000 | 1.000 |

Unanswered tasks count against the model: an abstained or failed task is scored as an empty transcript, a wrong label, or every word `unclear`.

- **baseline trivial** (`runs/baseline-trivial`): model settings `{"intent_strategy": "first_candidate", "keyword_rules": {}, "pronunciation_strategy": "always_correct"}`
- **baseline rules** (`runs/baseline-rules`): model settings `{"intent_strategy": "keyword", "keyword_rules": {"ask_directions": ["ki kote", "rive", "chemen"], "ask_price": ["konbyen", "pri", "koute"], "ask_time": ["ki lè…`

Scoring settings: `{"normalization": {"lowercase": true, "strip_diacritics": false, "strip_punctuation": true}, "task_types": null}`

## Metrics by task type

### speech_transcription (33 tasks)

| Metric | baseline trivial | baseline rules |
| --- | --- | --- |
| wer | 1.000 | 1.000 |
| cer | 1.000 | 1.000 |
| wer_answered_only | n/a | n/a |
| cer_answered_only | n/a | n/a |
| abstention_rate | 1.000 | 1.000 |
| failure_rate | 0.000 | 0.000 |
| answered / abstained / failed | 0 / 33 / 0 | 0 / 33 / 0 |

### intent_classification (43 tasks)

| Metric | baseline trivial | baseline rules |
| --- | --- | --- |
| accuracy | 0.116 | 1.000 |
| macro_precision | 0.015 | 1.000 |
| macro_recall | 0.125 | 1.000 |
| macro_f1 | 0.026 | 1.000 |
| accuracy_answered_only | 0.116 | 1.000 |
| abstention_rate | 0.000 | 0.000 |
| failure_rate | 0.000 | 0.000 |
| answered / abstained / failed | 43 / 0 / 0 | 43 / 0 / 0 |

### pronunciation_evaluation (24 tasks)

| Metric | baseline trivial | baseline rules |
| --- | --- | --- |
| word_accuracy | 0.804 | 1.000 |
| missing_or_unclear_rate | 0.000 | 0.020 |
| reference_missing_rate | 0.020 | 0.020 |
| word_accuracy_answered_only | 0.804 | 1.000 |
| abstention_rate | 0.000 | 0.000 |
| failure_rate | 0.000 | 0.000 |
| answered / abstained / failed | 24 / 0 / 0 | 24 / 0 / 0 |

## Metrics by difficulty

Primary metric per task type and difficulty level (n = tasks).

**speech_transcription: wer**

| Difficulty | n | baseline trivial | baseline rules |
| --- | --- | --- | --- |
| easy | 9 | 1.000 | 1.000 |
| medium | 14 | 1.000 | 1.000 |
| hard | 10 | 1.000 | 1.000 |

**intent_classification: accuracy**

| Difficulty | n | baseline trivial | baseline rules |
| --- | --- | --- | --- |
| easy | 8 | 0.000 | 1.000 |
| medium | 12 | 0.083 | 1.000 |
| hard | 23 | 0.174 | 1.000 |

**pronunciation_evaluation: word_accuracy**

| Difficulty | n | baseline trivial | baseline rules |
| --- | --- | --- | --- |
| easy | 4 | 0.750 | 1.000 |
| medium | 8 | 0.708 | 1.000 |
| hard | 12 | 0.838 | 1.000 |

## Model comparison

A = baseline trivial (06fdfe8d6f49), B = baseline rules (6eb46cc4bae0). Differences are B minus A.

| Task type | Metric | A | B | B − A |
| --- | --- | --- | --- | --- |
| speech_transcription | wer | 1.000 | 1.000 | +0.000 |
| speech_transcription | cer | 1.000 | 1.000 | +0.000 |
| speech_transcription | abstention_rate | 1.000 | 1.000 | +0.000 |
| speech_transcription | failure_rate | 0.000 | 0.000 | +0.000 |
| intent_classification | accuracy | 0.116 | 1.000 | +0.884 |
| intent_classification | macro_precision | 0.015 | 1.000 | +0.985 |
| intent_classification | macro_recall | 0.125 | 1.000 | +0.875 |
| intent_classification | macro_f1 | 0.026 | 1.000 | +0.974 |
| intent_classification | abstention_rate | 0.000 | 0.000 | +0.000 |
| intent_classification | failure_rate | 0.000 | 0.000 | +0.000 |
| pronunciation_evaluation | word_accuracy | 0.804 | 1.000 | +0.196 |
| pronunciation_evaluation | missing_or_unclear_rate | 0.000 | 0.020 | +0.020 |
| pronunciation_evaluation | abstention_rate | 0.000 | 0.000 | +0.000 |
| pronunciation_evaluation | failure_rate | 0.000 | 0.000 | +0.000 |

Per-task head-to-head:

| Task type | Per-task score | B better | A better | Same |
| --- | --- | --- | --- | --- |
| speech_transcription | wer | 0 | 0 | 33 |
| intent_classification | correct | 38 | 0 | 5 |
| pronunciation_evaluation | word_accuracy | 15 | 0 | 9 |

## Representative failure cases

Tasks each run did not score perfectly on. Wrong answers are listed worst first; tasks the model did not answer are grouped by the reason it gave.

### baseline trivial

**speech_transcription**: 33 of 33 not perfect (0 wrong, 33 abstained, 0 failed)

- 33 task(s) abstained: "the baseline has no speech recognizer, and this task has no audio". Example:
  - `syn-ht-asr-002-contraction-a6fc7d87` (easy, wer 1.000)
    - input: (no audio)
    - reference: M byen, mèsi.
    - prediction: (abstained: the baseline has no speech recognizer, and this task has no audio)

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

**pronunciation_evaluation**: 15 of 24 not perfect (15 wrong, 0 abstained, 0 failed)

- `syn-ht-pron-002-error-injection-20666dbb` (easy, word_accuracy 0.000)
  - input: target: bon / attempt: bòn
  - reference: mispronounced
  - prediction: correct
- `syn-ht-pron-007-error-injection-aae7f39c` (medium, word_accuracy 0.333)
  - input: target: Bò lanmè a / attempt: Bo lanme a
  - reference: mispronounced mispronounced correct
  - prediction: correct correct correct
- `syn-ht-pron-005-error-injection-6cf3a602` (medium, word_accuracy 0.500)
  - input: target: Mwen grangou / attempt: Mwen grango
  - reference: correct mispronounced
  - prediction: correct correct
- … and 12 more wrong answers

### baseline rules

**speech_transcription**: 33 of 33 not perfect (0 wrong, 33 abstained, 0 failed)

- 33 task(s) abstained: "the baseline has no speech recognizer, and this task has no audio". Example:
  - `syn-ht-asr-002-contraction-a6fc7d87` (easy, wer 1.000)
    - input: (no audio)
    - reference: M byen, mèsi.
    - prediction: (abstained: the baseline has no speech recognizer, and this task has no audio)

**intent_classification**: 0 of 43 not perfect (0 wrong, 0 abstained, 0 failed)

- none

**pronunciation_evaluation**: 0 of 24 not perfect (0 wrong, 0 abstained, 0 failed)

- none

## Limitations

- 100 of 100 evaluated tasks are unreviewed. Their references may be wrong, so the scores above are not benchmark results.
- No human review decision has been recorded for any generated task.
- 36 of 36 seed tasks were drafted with LLM assistance; every generated task inherits their content.
- None of the 57 audio-based tasks has audio, so no speech model can be evaluated on them.
- 24 pronunciation tasks give a written attempt instead of a recording. Scores on them measure text comparison, not listening.
- Only 43 intent_classification tasks were evaluated; small differences between runs are noise.
- Only 24 pronunciation_evaluation tasks were evaluated; small differences between runs are noise.
- Only 33 speech_transcription tasks were evaluated; small differences between runs are noise.
- speech_transcription was not evaluated: no run answered any of its tasks.
- baseline rules scores a perfect accuracy on intent_classification. The set cannot tell it apart from a better model on this task.
- baseline rules scores a perfect word_accuracy on pronunciation_evaluation. The set cannot tell it apart from a better model on this task.
- Run comparisons use no significance test.
- Automatic validation is structural. It does not check whether a sentence is natural Haitian Creole, whether a label is right, or whether a simulated error is realistic.

Notes from whoever ran this report:

- The eight intent labels are illustrative. They are not a Polyflow product taxonomy.
- The keyword rules in configs/baseline_rules.json were written by the same author as the seed sentences, so they fit this data unusually well.
- Pronunciation references were produced by editing text; the 'rules' baseline recovers them by comparing text.

## Reproducibility

| Input | File | Fingerprint |
| --- | --- | --- |
| Seed data | `data/seed/ht_seed_v0.jsonl` | `8d7ed582bb40855c…` |
| Generated data | `synthetic/ht_synthetic_v0.jsonl` | `65c5e06112823441…` |
| Evaluated data | `export/ht_synthetic_v0.jsonl` | `5e7b0cf3392b4edb…` |
| Run: baseline trivial | `runs/baseline-trivial` | run ID `06fdfe8d6f49` |
| Run: baseline rules | `runs/baseline-rules` | run ID `6eb46cc4bae0` |

Report written by polyflow-eval 0.5.0. Run IDs are hashes of the model name, version and settings, the scoring settings, the dataset and the package version; the same inputs give the same run ID and the same files. This report contains no timestamps.
