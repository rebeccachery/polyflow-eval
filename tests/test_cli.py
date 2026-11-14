import json
import subprocess
import sys

import pytest

from polyflow_eval.cli import main

from conftest import SEED_PATH


def test_inspect_prints_counts_by_type_and_difficulty(capsys):
    assert main(["inspect", str(SEED_PATH)]) == 0
    out = capsys.readouterr().out
    assert "Tasks: 36" in out
    assert "By task type and difficulty" in out
    for task_type in ("speech_transcription", "intent_classification", "pronunciation_evaluation"):
        row = next(line for line in out.splitlines() if line.strip().startswith(task_type))
        assert row.split()[1:] == ["4", "4", "4", "12"]
    assert "unreviewed" in out


def test_inspect_json_output(capsys):
    assert main(["inspect", str(SEED_PATH), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"] == 36
    assert summary["by_difficulty"] == {"easy": 12, "medium": 12, "hard": 12}


def test_inspect_filters(capsys):
    args = ["inspect", str(SEED_PATH), "--task-type", "intent_classification", "--json"]
    assert main(args + ["--difficulty", "hard"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"] == 4
    assert summary["by_task_type"] == {"intent_classification": 4}


def test_inspect_show_prints_tasks(capsys):
    assert main(["inspect", str(SEED_PATH), "--show", "2", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert [t["task_id"] for t in summary["tasks"]] == ["seed-ht-asr-001", "seed-ht-asr-002"]


def test_inspect_invalid_dataset_exits_1_with_errors(record, write_jsonl, capsys):
    bad = record("asr")
    bad["difficulty"] = "extreme"
    path = write_jsonl([bad])

    assert main(["inspect", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "1 validation error(s)" in captured.err
    assert "line 1 (task_id=seed-test-asr-001): difficulty:" in captured.err


def test_inspect_missing_file_exits_2(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "nope.jsonl")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_invalid_filter_choice_is_rejected_by_parser():
    with pytest.raises(SystemExit):
        main(["inspect", str(SEED_PATH), "--difficulty", "impossible"])


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "polyflow_eval", "inspect", str(SEED_PATH)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Tasks: 36" in result.stdout
