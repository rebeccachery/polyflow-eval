# Evaluating a served model

`--model http` scores a speech model that is already deployed behind an HTTP
endpoint, such as the ASR service in
[polyflow-inference](https://github.com/rebeccachery/polyflow-inference). The
runner, metrics, normalization and run files are the same as for every other
adapter, so a served model's numbers can be compared with the published
benchmark using `polyflow-eval compare`.

```bash
polyflow-eval evaluate --model http \
  --endpoint http://polyflow-asr:8000 \
  --dataset path/to/speech_tasks.jsonl --split test \
  --task-type speech_transcription --timing
```

## What the service must implement

```
POST /v1/transcribe
  multipart/form-data: file=<audio>, language=<code>
-> 200 {"text": "...", "model_version": "...", "track": "stable" | "canary"}
```

Each task's audio file is uploaded as is. A relative `audio_uri` is resolved
against the dataset file's folder, as everywhere else.

## Model identity

The run's model version is the `model_version` the service reports. Pass
`--model-version` to pin it: answers from any other version are then
recorded as failed.

If one run gets answers from two versions, for example because the endpoint
is a gateway that sends 10% of traffic to a canary, every answer from the
second version is recorded as a failed prediction and the command prints a
warning. A run never mixes two models. Point `--endpoint` at one
deployment's Service (`polyflow-asr-canary`, not the gateway).

The endpoint, language and the tracks that answered are stored in the run's
model config, so they are part of the run ID.

## Settings

A config file's `model` section may set `language` (default `ht`) and
`timeout` in seconds (default 120). `--model-name` changes the stored model
name (default `polyflow-inference-asr`).

## Limits

- Only `speech_transcription` tasks are sent. Other task types are abstained,
  so filter with `--task-type speech_transcription`.
- Latency from `--timing` includes the network and the service's queue, not
  just the model. It is kept out of `metrics.json` and the run ID, as for
  local models.
- There is no retry. A request that fails is a failed prediction, which
  counts as a wrong answer.
