import json

from polyflow_eval.cli import main
from polyflow_eval.dataset import load_dataset
from polyflow_eval.generation import GenerationPipeline, RuleBasedGenerator
from polyflow_eval.generation.pipeline import file_sha256
from polyflow_eval.schema import TaskType

from conftest import REPO_ROOT, SEED_PATH

SYNTHETIC_PATH = REPO_ROOT / "data" / "synthetic" / "ht_synthetic_v0.jsonl"
MANIFEST_PATH = SYNTHETIC_PATH.with_suffix(".manifest.json")


def generate(tmp_path, *extra, name="out.jsonl", count="100"):
    out = tmp_path / name
    args = ["generate", "--count", count, "--seed-data", str(SEED_PATH), "--output", str(out)]
    code = main(args + ["--created-at", "2026-01-15", *extra])
    return code, out


def test_generate_writes_100_valid_synthetic_tasks(tmp_path, capsys):
    code, out = generate(tmp_path)
    assert code == 0
    tasks = load_dataset(out, expected_source="synthetic")
    assert len(tasks) == 100
    stdout = capsys.readouterr().out
    assert "Generated 100 of 100 requested synthetic tasks" in stdout
    assert "unreviewed" in stdout


def test_generate_writes_manifest_with_rerun_config(tmp_path):
    _, out = generate(tmp_path, "--seed", "5")
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    assert config["seed"] == 5
    assert config["count"] == 100
    assert config["created_at"] == "2026-01-15"
    assert config["seed_data_sha256"] == file_sha256(SEED_PATH)
    assert manifest["output_sha256"] == file_sha256(out)


def test_generate_same_seed_same_file_different_seed_different_file(tmp_path):
    _, a = generate(tmp_path, "--seed", "1", name="a.jsonl")
    _, b = generate(tmp_path, "--seed", "1", name="b.jsonl")
    _, c = generate(tmp_path, "--seed", "2", name="c.jsonl")
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()


def test_generate_task_type_and_strategy_options(tmp_path):
    _, out = generate(
        tmp_path, "--task-type", "intent_classification", "--strategy", "orthographic_noise", count="5"
    )
    tasks = load_dataset(out)
    assert len(tasks) == 5
    assert {t.task_type for t in tasks} == {TaskType.INTENT_CLASSIFICATION}
    assert {t.provenance.generator.strategy for t in tasks} == {"orthographic_noise"}


def test_generate_warns_on_shortfall(tmp_path, capsys):
    code, out = generate(tmp_path, count="5000")
    assert code == 0
    captured = capsys.readouterr()
    assert "fewer than requested" in captured.err
    assert len(load_dataset(out)) < 5000


def test_generate_preview_shows_parent_and_variant(tmp_path, capsys):
    generate(tmp_path, "--preview", "2", count="10")
    stdout = capsys.readouterr().out
    assert stdout.count("parent :") == 2 and stdout.count("variant:") == 2


def test_generate_rejects_invalid_seed_data(tmp_path, write_jsonl, record, capsys):
    bad = record("asr")
    bad["difficulty"] = "extreme"
    out = tmp_path / "out.jsonl"
    code = main(["generate", "--count", "5", "--seed-data", str(write_jsonl([bad])), "--output", str(out)])
    assert code == 1
    assert not out.exists()
    assert "validation error" in capsys.readouterr().err


def test_inspect_works_on_generated_output(tmp_path, capsys):
    _, out = generate(tmp_path)
    capsys.readouterr()
    assert main(["inspect", str(out), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["by_source"] == {"synthetic": 100}
    assert summary["by_review_status"] == {"unreviewed": 100}


# ---- the committed synthetic dataset ---------------------------------------


def test_committed_synthetic_dataset_is_valid_and_linked_to_seeds():
    seeds = {t.task_id for t in load_dataset(SEED_PATH, expected_source="seed")}
    tasks = load_dataset(SYNTHETIC_PATH, expected_source="synthetic")
    assert len(tasks) >= 100
    for task in tasks:
        assert task.provenance.generator.parent_task_ids[0] in seeds


def test_committed_synthetic_dataset_can_be_regenerated_exactly():
    """If this fails, the seed data or generator changed: regenerate with
    ``polyflow-eval generate`` using the options recorded in the manifest."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    config = manifest["config"]
    assert config["seed_data_sha256"] == file_sha256(SEED_PATH), "seed data changed since generation"

    from datetime import date

    generator = RuleBasedGenerator(
        strategies=config["strategies"],
        seed=config["seed"],
        created_at=date.fromisoformat(config["created_at"]),
    )
    result = GenerationPipeline(generator).run(
        load_dataset(SEED_PATH), count=config["count"], task_types=config["task_types"]
    )
    assert result.tasks == load_dataset(SYNTHETIC_PATH)
    assert manifest["output_sha256"] == file_sha256(SYNTHETIC_PATH)
