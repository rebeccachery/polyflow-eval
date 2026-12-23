# ASR benchmark: cmu_ht_v0 (test)

680 utterances, 1.794 h, 15 speakers. References: 680 unreviewed.

> References are the corpus's own transcripts and have **not** been checked against the audio by a person, except for the spot check below. These are not human-verified results.

## Results

| Model | Params | License | WER % [95% CI] | CER % [95% CI] | WER no accents | WER no-digit utts | Median / p90 s | RTF | Hardware |
|---|---|---|---|---|---|---|---|---|---|
| facebook/mms-1b-all | 965M | cc-by-nc-4.0 (non-commercial) | 15.5 [14.0, 17.5] | 4.6 [3.6, 6.1] | 14.5 | 14.5 (607) | 0.32 / 0.48 | 0.038 | Tesla T4 |
| openai/whisper-large-v3-turbo | 809M | mit | 51.8 [49.1, 55.1] | 15.1 [13.2, 17.2] | 45.1 | 51.6 (607) | 0.35 / 0.41 | 0.037 | Tesla T4 |
| openai/whisper-large-v3 | 1.54B | apache-2.0 | 52.1 [50.3, 53.7] | 14.8 [13.5, 16.2] | 44.8 | 52.2 (607) | 1.20 / 1.50 | 0.123 | Tesla T4 |
| openai/whisper-small | 242M | apache-2.0 | 86.1 [82.6, 90.4] | 32.4 [28.7, 36.4] | 82.6 | 86.3 (607) | 0.48 / 0.63 | 0.052 | Tesla T4 |
| openai/whisper-tiny | 38M | apache-2.0 | 112.0 [105.2, 120.3] | 60.5 [51.9, 70.4] | 110.6 | 112.3 (607) | 0.22 / 0.33 | 0.027 | Tesla T4 |

## Models trained on CMU data (not comparable)

Their model cards list CMU Haitian Creole recordings in training, so they may have heard these test clips. Shown for completeness only.

| Model | Params | License | WER % [95% CI] | CER % [95% CI] | WER no accents | WER no-digit utts | Median / p90 s | RTF | Hardware |
|---|---|---|---|---|---|---|---|---|---|
| phatjmo/whisper-medium-hat | 764M | apache-2.0 | 0.1 [0.0, 0.4] | 0.1 [0.0, 0.4] | 0.1 | 0.1 (607) | 0.95 / 1.20 | 0.098 | Tesla T4 |
| jsbeaudry/Oswald-ASR-0.6-V2 | 0.6B (per name) | apache-2.0 | 4.6 [3.4, 6.5] | 2.0 [1.1, 3.5] | 4.4 | 4.4 (607) | 1.90 / 2.43 | 0.203 | Tesla T4 |

## Paired comparison with facebook/mms-1b-all

WER of each model minus WER of facebook/mms-1b-all, in points, on the same clips. Negative means fewer errors. The interval resamples the same speakers for both models; if it includes 0, this test set does not separate the two.

| Model | WER difference [95% CI] | Reading |
|---|---|---|
| openai/whisper-large-v3-turbo | +36.3 [+34.2, +38.9] | more errors |
| openai/whisper-large-v3 | +36.6 [+34.9, +37.7] | more errors |
| openai/whisper-small | +70.6 [+67.2, +74.6] | more errors |
| openai/whisper-tiny | +96.5 [+89.1, +104.4] | more errors |

## WER % by speaker region

| Model | East of Haiti | North of Haiti | South of Haiti | West of Haiti |
|---|---|---|---|---|
| facebook/mms-1b-all | 21.5 (2 spk) | 14.5 (4 spk) | 16.0 (1 spk) | 15.0 (9 spk) |
| openai/whisper-large-v3-turbo | 53.5 (2 spk) | 49.4 (4 spk) | 57.2 (1 spk) | 52.5 (9 spk) |
| openai/whisper-large-v3 | 55.7 (2 spk) | 50.9 (4 spk) | 54.9 (1 spk) | 52.0 (9 spk) |
| openai/whisper-small | 86.4 (2 spk) | 89.9 (4 spk) | 82.1 (1 spk) | 84.4 (9 spk) |
| openai/whisper-tiny | 100.8 (2 spk) | 119.3 (4 spk) | 97.3 (1 spk) | 110.7 (9 spk) |
| phatjmo/whisper-medium-hat | 1.1 (2 spk) | 0.0 (4 spk) | 0.0 (1 spk) | 0.0 (9 spk) |
| jsbeaudry/Oswald-ASR-0.6-V2 | 10.0 (2 spk) | 3.4 (4 spk) | 6.6 (1 spk) | 4.3 (9 spk) |

## WER % by gender

| Model | female | male |
|---|---|---|
| facebook/mms-1b-all | 14.3 (9 spk) | 17.2 (7 spk) |
| openai/whisper-large-v3-turbo | 51.7 (9 spk) | 51.9 (7 spk) |
| openai/whisper-large-v3 | 51.8 (9 spk) | 52.4 (7 spk) |
| openai/whisper-small | 83.5 (9 spk) | 89.7 (7 spk) |
| openai/whisper-tiny | 107.6 (9 spk) | 118.2 (7 spk) |
| phatjmo/whisper-medium-hat | 0.0 (9 spk) | 0.2 (7 spk) |
| jsbeaudry/Oswald-ASR-0.6-V2 | 4.5 (9 spk) | 4.8 (7 spk) |

## Output problems

| Model | Failed | Empty | Runaway | Substitution % | Deletion % | Insertion % |
|---|---|---|---|---|---|---|
| facebook/mms-1b-all | 0 | 0 | 0 | 10.4 | 3.6 | 1.5 |
| openai/whisper-large-v3-turbo | 0 | 0 | 1 | 39.5 | 7.3 | 4.9 |
| openai/whisper-large-v3 | 0 | 0 | 0 | 40.5 | 7.2 | 4.4 |
| openai/whisper-small | 0 | 0 | 4 | 62.4 | 20.2 | 3.5 |
| openai/whisper-tiny | 0 | 0 | 24 | 62.8 | 32.7 | 16.4 |
| phatjmo/whisper-medium-hat | 0 | 0 | 0 | 0.0 | 0.1 | 0.0 |
| jsbeaudry/Oswald-ASR-0.6-V2 | 0 | 0 | 1 | 2.6 | 1.0 | 1.1 |

## Reference spot check

A reviewer listened to 50 randomly sampled clips (seed 0) and rejected 0 references: 0.0% [0.0, 7.1] (Wilson 95%).

## How these numbers were computed

- Text is compared after: lowercase, strip_punctuation; Unicode NFC. Accents are kept except in the "no accents" column.
- Confidence intervals: speaker bootstrap, 1000 resamples, seed 0.
- "WER no-digit utts": only utterances whose reference has no digits (count in brackets). References write some numbers as digits, so other utterances penalize a model for writing them as words, or the reverse.
- Runaway output: more than 2 x reference words + 5.
- Latency: wall-clock seconds per clip on the hardware shown, model loading excluded. RTF = processing time / audio length (below 1 is faster than real time). Hardware differs between rows, so latency is only comparable within one machine.
- A failed prediction counts as an empty transcript.
- Dataset data/exports/cmu_ht_v0.jsonl (sha256 ae338806f8d9), tasks f7657930626b.

Runs: `f909d0d893c2` (facebook/mms-1b-all), `c3b088eb220d` (openai/whisper-large-v3-turbo), `c9b6024a1c3d` (openai/whisper-large-v3), `cd3e605bc95e` (openai/whisper-small), `f7d1e12ad375` (openai/whisper-tiny), `7b55ed9c27ae` (phatjmo/whisper-medium-hat), `ee7efb5a05ab` (jsbeaudry/Oswald-ASR-0.6-V2)
