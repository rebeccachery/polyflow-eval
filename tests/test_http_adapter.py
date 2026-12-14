import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from polyflow_eval.cli import main
from polyflow_eval.evaluation import EvalConfig, HTTPEndpointAdapter, load_run, run_evaluation
from polyflow_eval.evaluation.http_adapter import EndpointError
from polyflow_eval.schema import parse_task


def asr_task(record, task_id, audio, transcript="Bonjou, kijan ou ye?"):
    data = record("asr")
    data["task_id"] = task_id
    data["input"]["audio_uri"] = audio
    data["reference"]["transcript"] = transcript
    return parse_task(data)


@pytest.fixture
def clips(tmp_path):
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_bytes(b"RIFF fake audio " + name.encode())
    return tmp_path


def fake_service(answers):
    """send() that returns the given (status, body) pairs in order and records requests."""
    calls = []

    def send(url, body, headers, timeout):
        calls.append({"url": url, "body": body, "headers": headers})
        status, payload = answers[len(calls) - 1]
        return status, payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    return send, calls


def ok(text, version="whisper-small-ht@abc", track="stable"):
    return 200, {"text": text, "model_version": version, "track": track, "audio_seconds": 1.0}


def test_transcribes_with_multipart_upload_and_takes_version_from_service(record, clips):
    send, calls = fake_service([ok("bonjou kijan ou ye")])
    adapter = HTTPEndpointAdapter("http://asr:8000/", clips / "data.jsonl", send=send)
    prediction = adapter.predict(asr_task(record, "seed-test-asr-001", "a.wav"))

    assert prediction.status == "ok" and prediction.output == {"transcript": "bonjou kijan ou ye"}
    assert calls[0]["url"] == "http://asr:8000/v1/transcribe"
    assert calls[0]["headers"]["Content-Type"].startswith("multipart/form-data; boundary=")
    assert b'name="language"\r\n\r\nht' in calls[0]["body"]
    assert b'filename="a.wav"' in calls[0]["body"] and b"RIFF fake audio a.wav" in calls[0]["body"]
    assert adapter.version == "whisper-small-ht@abc"
    assert adapter.config == {"endpoint": "http://asr:8000/v1/transcribe", "language": "ht", "tracks": ["stable"]}


def test_answers_from_a_second_model_version_are_failed_not_mixed_in(record, clips):
    send, _ = fake_service([ok("x", version="v1"), ok("y", version="v2", track="canary")])
    adapter = HTTPEndpointAdapter("http://asr:8000", clips / "data.jsonl", send=send)
    first = adapter.predict(asr_task(record, "seed-test-asr-001", "a.wav"))
    second = adapter.predict(asr_task(record, "seed-test-asr-002", "b.wav"))

    assert first.status == "ok"
    assert second.status == "failed" and "model_version 'v2'" in second.detail
    assert adapter.version == "v1" and adapter.mixed_versions


def test_pinned_version_rejects_other_versions(record, clips):
    send, _ = fake_service([ok("x", version="v2")])
    adapter = HTTPEndpointAdapter("http://asr:8000", clips / "data.jsonl", version="v1", send=send)
    assert adapter.predict(asr_task(record, "seed-test-asr-001", "a.wav")).status == "failed"
    assert adapter.version == "v1"


@pytest.mark.parametrize(
    "answer, message",
    [
        ((503, b"model loading"), "HTTP 503"),
        ((200, b"not json"), "unusable response"),
        ((200, {"text": "x"}), "unusable response"),
        ((200, {"text": None, "model_version": "v1"}), "string 'text'"),
    ],
)
def test_bad_responses_raise_so_the_runner_records_a_failure(record, clips, answer, message):
    send, _ = fake_service([answer])
    adapter = HTTPEndpointAdapter("http://asr:8000", clips / "data.jsonl", send=send)
    with pytest.raises(EndpointError, match=message):
        adapter.predict(asr_task(record, "seed-test-asr-001", "a.wav"))


def test_abstains_without_audio_and_on_other_task_types(record, clips):
    send, calls = fake_service([])
    adapter = HTTPEndpointAdapter("http://asr:8000", clips / "data.jsonl", send=send)
    assert adapter.predict(parse_task(record("asr"))).status == "abstained"
    assert adapter.predict(parse_task(record("intent"))).status == "abstained"
    assert not calls


def test_missing_audio_file_is_a_failed_prediction_in_a_run(record, clips):
    send, _ = fake_service([ok("bonjou")])
    adapter = HTTPEndpointAdapter("http://asr:8000", clips / "data.jsonl", send=send)
    tasks = [asr_task(record, "seed-test-asr-001", "missing.wav")]
    run = run_evaluation(tasks, adapter, EvalConfig(allow_unreviewed=True))
    assert run.predictions[0]["status"] == "failed" and "audio file not found" in run.predictions[0]["detail"]


def test_rejects_non_http_endpoint(tmp_path):
    with pytest.raises(ValueError):
        HTTPEndpointAdapter("polyflow-asr:8000", tmp_path / "d.jsonl")


# ---- end to end: real HTTP server, CLI, stored run --------------------------


class _ASRHandler(BaseHTTPRequestHandler):
    transcript = "Bonjou, kijan ou ye?"

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"text": self.transcript, "model_version": "stub-1", "track": "stable"}).encode()
        self.send_response(200 if self.path == "/v1/transcribe" else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _ASRHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_cli_evaluate_http_model_end_to_end(record, clips, write_jsonl, server, tmp_path, capsys):
    rows = [asr_task(record, f"seed-test-asr-00{i}", name).model_dump(mode="json")
            for i, name in enumerate(("a.wav", "b.wav"), start=1)]
    dataset = write_jsonl(rows)
    out = tmp_path / "run"
    code = main([
        "evaluate", "--model", "http", "--endpoint", server, "--dataset", str(dataset),
        "--output", str(out), "--allow-unreviewed", "--timing",
    ])
    assert code == 0, capsys.readouterr()
    run = load_run(out)
    assert run.summary["model"]["name"] == "polyflow-inference-asr"
    assert run.summary["model"]["version"] == "stub-1"
    assert run.summary["metrics"]["speech_transcription"]["wer"] == 0.0
    assert (out / "timing.jsonl").exists()


def test_cli_http_model_needs_an_endpoint(write_jsonl, record, capsys):
    dataset = write_jsonl([record("asr")])
    assert main(["evaluate", "--model", "http", "--dataset", str(dataset), "--allow-unreviewed"]) != 0
    assert "--endpoint" in capsys.readouterr().err
