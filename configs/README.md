# Evaluation configs

Pass one with `polyflow-eval evaluate --config <file>`.

| Key | Meaning |
|---|---|
| `normalization` | Text cleaning before WER/CER: `lowercase`, `strip_punctuation`, `strip_diacritics`. |
| `task_types` | Optional list of task types to evaluate. Default: all. |
| `allow_unreviewed` | Allow tasks no human has reviewed. Default: false. |
| `model` | Settings for the model adapter. For `--model baseline`: `intent_strategy`, `pronunciation_strategy`, `keyword_rules`. |

- `baseline_trivial.json`: always the first candidate intent; every word "correct".
- `baseline_rules.json`: keyword rules for intent; word alignment for pronunciation.
- `agent_trivial.json`, `agent_rules.json`: settings for `--model agent-baseline` (see docs/agent-evaluation.md).
  `model.strategy` is `no_tools` or `keyword`; `model.max_tool_calls` defaults to 5.
- `agent_demo.json`: what `make agent-demo` runs. Same keys as `demo.json`, plus `dataset_name`
  (the file name used inside the demo folder) and `model` (the adapter passed to `evaluate --model`).
- `demo.json`: what `polyflow-eval demo` (and `make demo`) runs: generation settings, export options, the two baseline configs above, and notes printed in the report. It sets `allow_unreviewed`, because no task has been reviewed yet.

The keyword rules were written for the current illustrative intent labels by
the same author who drafted the seed sentences, so they fit this data
unusually well. Scores from them say nothing about real-world performance.
