"""Adapter for a speech model served over HTTP (polyflow-inference).

Scores a *deployed* model the same way as a local or precomputed one: the
runner, metrics, normalization and run files are unchanged. Only how a
transcript is obtained differs.

The service must implement::

    POST {base_url}/v1/transcribe
      multipart/form-data: file=<audio>, language=<code>
    -> 200 {"text": "...", "model_version": "...", "track": "stable" | "canary", ...}

Model identity comes from the service. ``model_version`` in each response is
the version stored with the run. If one run receives answers from two model
versions (for example because requests went through a gateway that splits
traffic between a stable and a canary deployment), every answer that does not
match the first version is recorded as a failed prediction, so a run never
silently mixes two models. Point ``base_url`` at one deployment's Service.

Uses only the standard library, so it adds no dependency.
"""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path
from typing import Callable, Optional, Union
from urllib import error, request

from polyflow_eval.dataset import resolve_audio_path
from polyflow_eval.evaluation.adapters import ModelAdapter, Prediction
from polyflow_eval.schema import BaseTask, SpeechTranscriptionTask

TRANSCRIBE_PATH = "/v1/transcribe"
UNKNOWN_VERSION = "unknown"

# send(url, body, headers, timeout) -> (status, response body)
Sender = Callable[[str, bytes, dict, float], "tuple[int, bytes]"]


class EndpointError(RuntimeError):
    """The service answered with an error or an unusable response."""


def _urllib_send(url: str, body: bytes, headers: dict, timeout: float) -> "tuple[int, bytes]":
    req = request.Request(url, data=body, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except error.HTTPError as exc:
        return exc.code, exc.read()


def _multipart(fields: dict, file_field: str, path: Path) -> "tuple[bytes, str]":
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
        + path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class HTTPEndpointAdapter(ModelAdapter):
    """Transcribes speech tasks by calling a polyflow-inference ASR service.

    ``dataset_path`` is needed because a relative ``audio_uri`` is relative to
    the dataset file. ``version`` pins the expected model version: answers
    from any other version are recorded as failed. Without it, the first
    answer's ``model_version`` becomes the run's version.

    Other task types are abstained, as are transcription tasks without audio.
    """

    def __init__(
        self,
        base_url: str,
        dataset_path: Union[str, Path],
        name: str = "polyflow-inference-asr",
        version: Optional[str] = None,
        language: str = "ht",
        timeout: float = 120.0,
        send: Optional[Sender] = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"endpoint must be an http(s) URL, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.dataset_path = Path(dataset_path)
        self.name = name
        self._pinned = version
        self.language = language
        self.timeout = timeout
        self._send = send or _urllib_send
        self._first: Optional[str] = None
        self.versions_seen: set[str] = set()
        self.tracks_seen: set[str] = set()

    @property
    def version(self) -> str:  # type: ignore[override]
        """Pinned version, else the version that answered first."""
        return self._pinned or self._first or UNKNOWN_VERSION

    @property
    def mixed_versions(self) -> bool:
        return len(self.versions_seen) > 1

    @property
    def config(self) -> dict:
        return {
            "endpoint": self.base_url + TRANSCRIBE_PATH,
            "language": self.language,
            "tracks": sorted(self.tracks_seen),
        }

    def predict(self, task: BaseTask) -> Prediction:
        if not isinstance(task, SpeechTranscriptionTask):
            return Prediction.abstain(f"the HTTP endpoint adapter does not handle {task.task_type.value} tasks")
        audio = resolve_audio_path(task, self.dataset_path)
        if audio is None:
            return Prediction.abstain("this task has no audio")
        if not audio.exists():
            raise FileNotFoundError(f"audio file not found: {audio}")

        body, content_type = _multipart({"language": self.language}, "file", audio)
        status, raw = self._send(
            self.base_url + TRANSCRIBE_PATH, body, {"Content-Type": content_type}, self.timeout
        )
        if status != 200:
            raise EndpointError(f"HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
        try:
            answer = json.loads(raw)
            text, served = answer["text"], answer["model_version"]
        except (ValueError, KeyError, TypeError) as exc:
            raise EndpointError(f"unusable response ({exc.__class__.__name__}): {raw[:200]!r}")
        if not isinstance(text, str) or not isinstance(served, str) or not served:
            raise EndpointError("response needs a string 'text' and a non-empty 'model_version'")

        self.versions_seen.add(served)
        if answer.get("track"):
            self.tracks_seen.add(str(answer["track"]))
        expected = self._pinned or self._first
        if expected is None:
            self._first = served
        elif served != expected:
            return Prediction.failed(
                f"served by model_version '{served}', but this run is for '{expected}'; "
                "point the endpoint at one deployment, not a traffic split"
            )
        return Prediction.ok({"transcript": text})
