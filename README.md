# polyflow-eval

[![CI](https://github.com/rebeccachery/polyflow-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/rebeccachery/polyflow-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Reproducible evaluation for speech and language AI in under-resourced languages, starting with Haitian Creole.**

Most speech benchmarks cover a handful of high-resource languages. Haitian Creole has more than 10 million speakers but little labelled evaluation data, so it is hard to know how well any speech model works on it. `polyflow-eval` is a Python toolkit for building evaluation datasets you can trust, then scoring models against them. It comes out of Polyflow, a speech and language platform for under-resourced languages.

It has two parts:

1. **A Haitian Creole ASR benchmark** on 680 real recordings, covering 7 open speech recognition models.
2. **The pipeline behind it**, which generates, validates, reviews, exports, evaluates and reports. It tracks where every task came from and how far it has been checked, so unreviewed or leaked data can't quietly inflate a score.

Everything runs locally with no API keys.

## Results: Haitian Creole speech recognition (v0)

The test split of the [CMU Haitian Creole corpus](https://huggingface.co/datasets/phatjmo/cmu_haitian): 680 utterances, 1.79 hours of read speech, and 15 speaker IDs. Speakers and sentences don't overlap with the train and dev splits. Each model ran on a T4 GPU with greedy decoding, and everything was scored locally.

| Model | License | WER % [95% CI] | CER % [95% CI] |
|---|---|---|---|
| facebook/mms-1b-all | CC-BY-NC-4.0 (non-commercial) | **15.5** [14.0, 17.5] | **4.6** [3.6, 6.1] |
| openai/whisper-large-v3-turbo | MIT | 51.8 [49.1, 55.1] | 15.1 [13.2, 17.2] |
| openai/whisper-large-v3 | Apache-2.0 | 52.1 [50.3, 53.7] | 14.8 [13.5, 16.2] |
| openai/whisper-small | Apache-2.0 | 86.1 [82.6, 90.4] | 32.4 [28.7, 36.4] |
| openai/whisper-tiny | Apache-2.0 | 112.0 [105.2, 120.3] | 60.5 [51.9, 70.4] |

Confidence intervals come from a speaker bootstrap: speakers are resampled, not utterances. Text is lowercased and punctuation removed before scoring; accents are kept.

**What it shows**
- **The strongest open model we tested can't be used commercially.** MMS gets a third of Whisper's error rate, but its license is non-commercial. Meta's newer Omnilingual ASR (Apache-2.0) also supports Haitian Creole and has not been tested here yet.
- **Whisper large-v3 and large-v3-turbo are statistically tied**, and turbo is about 3.3× faster on the same GPU.
- **Much of Whisper's error is spelling.** It writes Haitian Creole with French-style spelling ("mette" for "mete") and splits words differently. Ignoring accents alone lowers its WER by about 7 points.
- **Two public models score 0.1% and 4.6% WER, but their model cards list CMU recordings in training.** They are reported separately as not comparable. A benchmark that didn't check this would rank them first.

**How far to trust it.** The references are the corpus's own transcripts. A listener checked 50 randomly chosen ones and found none wrong (95% interval 0–7.1%). The corpus is read speech from 2010, and at least 27% of the test references are Bible verses, which may favour MMS. These numbers say little about conversational or noisy speech. The [full write-up](docs/asr-benchmark.md#results-cmu_ht_v0-v0-2026-12-03) lists every known limitation, and the [full report](reports/asr/cmu_ht_v0/asr_report.md) breaks results down by region, gender, error type and latency.

## Quickstart

Requires Python 3.10+ and `make`.

```bash
git clone https://github.com/rebeccachery/polyflow-eval.git
cd polyflow-eval
make install     # creates .venv and installs the package with pytest
make test        # about 500 tests, ~20 s
make rescore     # rebuilds the ASR results table from the committed transcripts: no GPU, no audio
make demo        # runs the whole pipeline on the bundled synthetic tasks → demo/report.md
```

`make rescore` scores every model's saved transcripts again and checks that the result is byte-identical to the committed report. CI runs it on every push. To run the models yourself, use the [Colab notebook](notebooks/asr_benchmark_colab.ipynb).

## How it works

```mermaid
flowchart TB
    subgraph prep["1 · Build the dataset"]
        direction LR
        seed[("Seed tasks<br/>or a speech corpus")] --> gen["generate / ingest-asr"] --> syn[("Tasks<br/>+ manifest")]
        syn --> val["validate<br/>12 checks"] --> rev["review<br/>approve / reject"]
        rev --> exp["export<br/>filter + splits"]
        syn --> exp
    end
    subgraph evalstage["2 · Evaluate models"]
        direction LR
        ds[("Evaluation dataset")] --> run["evaluate"]
        adapters["Model adapters<br/>baseline · precomputed · callable · http"] --> run
        run --> runs[("Run folders<br/>predictions · scores · metrics")] --> cmp["compare"]
    end
    subgraph reportstage["3 · Report"]
        direction LR
        rep["report / asr-report"] --> md[/"report.md + report.json"/]
    end
    exp --> ds
    runs --> rep
    prep -. "manifest, validation results, decisions" .-> rep
```

Each stage reads and writes plain JSONL or JSON, so any step can be inspected, re-run or replaced. These design decisions guard against the ways synthetic and scraped evaluation data fail quietly:

- **Provenance on every task.** Each task records its source (seed, synthetic or external), how it was authored (human, LLM-assisted or programmatic), and its review status (unreviewed, human-reviewed or human-verified). A file can't claim to be reviewed unless a matching review decision exists.
- **Leakage checks.** Splits are assigned by seed family for synthetic data, and by speaker and sentence for speech. Validation fails any dataset where a family crosses splits.
- **Review is tied to content.** Decisions go to an append-only log with a hash of the reviewed content. Editing a task invalidates its approval.
- **The model is charged for every failure.** Evaluation refuses unreviewed data unless told otherwise. It never drops a task the model failed on, and it counts abstentions and errors as wrong.
- **Reproducible down to the byte.** Run IDs hash the model, settings, dataset and package version. The same inputs produce identical files.

The [pipeline docs](docs/pipeline.md) cover the schema, generation strategies, every validation check, the evaluation rules and the metrics.

## Documentation

| | |
|---|---|
| [ASR benchmark](docs/asr-benchmark.md) | Corpus ingest, speaker- and sentence-disjoint splits, the benchmark workflow, full results and limitations |
| [Pipeline](docs/pipeline.md) | Schema, generation, validation, review, evaluation, metrics, the example report and its limitations |
| [Served models](docs/served-models.md) | Scoring a speech model deployed behind an HTTP endpoint (polyflow-inference) with `--model http` |
| [Agent evaluation](docs/agent-evaluation.md) | Extension that scores tool-using agents on Haitian Creole requests in a simulated environment |
| [Data](data/README.md) | Every committed data file: what it is, how it was made and how far it has been checked |
| [Roadmap](ROADMAP.md) | What's done and what's next |

## Real data vs. synthetic data

The repository holds two kinds of data, and the code keeps them apart:

- **Real speech** (`cmu_ht_v0`): CMU recordings and their transcripts. 12 silent clips were rejected by listening, and 50 references were checked by ear. The audio isn't committed; `ingest-asr` rebuilds it from a pinned corpus revision and checks the result byte for byte.
- **Synthetic text and agent tasks**: 36 speech and language seeds and 14 agent seeds, drafted with LLM assistance, plus rule-generated variations. No Haitian Creole speaker has reviewed them yet, and every file says so. They exist to demonstrate and test the pipeline. Scores on them are explicitly labelled as not benchmark results.

## Repository layout

```
src/polyflow_eval/    the package: schema, generation, validation, review, evaluation, asr, agent, reporting, CLI
tests/                unit and end-to-end tests
data/seed/            seed tasks (LLM-drafted, unreviewed; see data/README.md)
data/synthetic/       generated tasks and their manifest
data/external/        ingested corpora; the audio/ folder inside is git-ignored
data/exports/         exported evaluation datasets
data/validation/      saved validation results
data/review/          review decisions and the reference spot check
runs/asr/             committed model transcripts for the ASR benchmark
reports/asr/          the committed ASR benchmark report
examples/             committed demo reports (speech/language and agent)
configs/              evaluation and demo configs
notebooks/            Colab/Kaggle notebook that runs the ASR models
docs/                 detailed documentation
```

Folders that commands create on demand (`build/`, `demo/`, `demo-agent/`, and new folders under `runs/` and `reports/`) are git-ignored.

## Acknowledgments

The ASR benchmark uses the **CMU Haitian Creole Speech Recognition and Synthesis Databases V0.1** (Language Technologies Institute, Carnegie Mellon University, 2010), obtained through [phatjmo/cmu_haitian](https://huggingface.co/datasets/phatjmo/cmu_haitian). Changes made to it are listed in [`LICENSE-CMU.txt`](data/external/cmu_ht_v0/LICENSE-CMU.txt) and the [dataset manifest](data/external/cmu_ht_v0/tasks.manifest.json).

## License

Code: [MIT](LICENSE). Data derived from the CMU corpus stays under [CMU's terms](data/external/cmu_ht_v0/LICENSE-CMU.txt).
