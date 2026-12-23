# Haitian Creole ASR benchmark

A speech recognition benchmark for Haitian Creole, built on real recordings. The first results (v0, on the CMU test split) are [below](#results-cmu_ht_v0-v0-2026-12-03). The task files derived from the corpus are committed, but the audio is not (it is rebuilt from the pinned corpus revision).

## Data plan

| Use | Data | Status |
|---|---|---|
| Train and dev | [CMU Haitian Creole speech corpus](https://huggingface.co/datasets/phatjmo/cmu_haitian) (2010, read speech) | Ingested as `cmu_ht_v0` (4,485 tasks); test split benchmarked (v0) |
| Final test | Polyflow's own recordings (private) | Being transcribed; ingest not built yet |

Polyflow recordings will never be committed, published, or used to train the published model. Reports show aggregate numbers only.

## What `ingest-asr` does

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

## Things to know about the CMU corpus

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

## Benchmark workflow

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
polyflow-eval asr-report runs/asr/*/run --output reports/asr --baseline facebook/mms-1b-all

# 4. Optional: check 50 random test references by ear, then add the result to the report.
polyflow-eval review listen --dataset data/external/cmu_ht_v0/tasks.jsonl \
    --decisions data/review/cmu_ht_v0.decisions.jsonl --reviewer <your-name>
polyflow-eval asr-report runs/asr/*/run --output reports/asr --spot-check data/review/cmu_ht_v0.spot_check.json \
    --decisions data/review/cmu_ht_v0.decisions.jsonl --spot-check-dataset data/external/cmu_ht_v0/tasks.jsonl
```

- **`transcribe`** saves a transcript after every clip, so re-running the same command resumes. It records the model's resolved commit, decoding settings, hardware and library versions (`transcribe.json`), and the time per clip (`timing.jsonl`). It refuses to resume with different settings, or if the model's commit changed. Backends: `whisper` (language forced to Haitian Creole), `mms` (`hat` adapter), `qwen3-asr`, `omniasr-ctc` (no language hint; the model takes none) and `omniasr-llm` (language set to Haitian Creole; needs transformers 5.24 or later). Output length is capped by clip length to stop runaway repetition.
- **`evaluate`** reads `transcribe.json` for the model's name and version. It copies the timing files into the run, and refuses predictions made on a different dataset file.
- **`asr-report`** recomputes everything from the runs:
  - WER and CER with 95% intervals from a **speaker bootstrap**: speakers are resampled, because test has only 15 speaker IDs.
  - WER with accents ignored.
  - WER on utterances without digits in the reference.
  - WER by region and by gender.
  - Failed, empty and runaway outputs, and the share of substitutions, deletions and insertions.
  - With `--baseline MODEL`: each model's WER minus the baseline's, with a paired interval that resamples the same speakers for both. This can separate two models whose own intervals overlap. Models trained on CMU are left out.
  - Median and p90 latency, real-time factor and hardware.

  Models whose cards list CMU recordings in training are shown in a separate, not-comparable section (`asr/registry.py`). Unreviewed references are labelled.
- **`review listen`** plays a seeded random sample of clips and records "right" or "wrong" as normal review decisions. The report turns them into a reference error rate with a Wilson 95% interval.
- **Adding a model to the published table.** Run the [notebook](../notebooks/asr_benchmark_colab.ipynb), copy the model's folder into `runs/asr/cmu_ht_v0/transcripts/`, then run `make asr-report`. `runs/` is git-ignored, so add the new folder with `git add -f`. `make rescore` checks that the committed report matches the committed transcripts.
- `export` now rewrites relative audio paths, so an exported dataset still finds its audio.

## Results: cmu_ht_v0 v0 (2026-12-03)

The full report, with breakdowns by region and gender, output problems and latency, is [`reports/asr/cmu_ht_v0/asr_report.md`](../reports/asr/cmu_ht_v0/asr_report.md). The numbers below are copied from it.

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
- **Contamination.** Only the two models above say they were trained on CMU data. The training data of the other models was not checked clip by clip. The four cut-off clips give a partial check: their references contain words that are not in the audio. whisper-medium-hat writes the missing ending on all four, which it could only know from the transcripts. MMS and Whisper large-v3 stop where the audio stops. Passing this check does not prove a model is clean: Oswald-ASR-0.6-V2 was trained on CMU and does not reproduce the endings.
- **Not run: `techniquea2z/omniasr-ctc-1b-v2-kreyol`.** This Haitian Creole fine-tune of Omnilingual ASR was trained on 8.9 hours of CMU recordings, and its test split may differ from ours, so its score here would not be comparable.
