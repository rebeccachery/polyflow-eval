"""Listen to a random sample of clips and record whether each reference is right.

``polyflow-eval review listen`` draws a seeded random sample of clips from one
split (saved to a sample file so it is the same every time), plays each clip,
shows its reference transcript, and records the reviewer's answer as a normal
review decision: approve (the transcript matches what is said) or reject
(with a reason). ``asr-report --spot-check`` turns the decisions into a
measured reference error rate.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from polyflow_eval.dataset import resolve_audio_path
from polyflow_eval.review import APPROVE, REJECT, current_decision, latest_decisions, load_decisions, record_decision
from polyflow_eval.schema import BaseTask, SpeechTranscriptionTask

PathLike = Union[str, Path]
PLAYERS = (["afplay"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"], ["aplay", "-q"])


def make_sample(tasks: Sequence[BaseTask], split: str, size: int, seed: int) -> dict:
    pool = sorted(t.task_id for t in tasks
                  if isinstance(t, SpeechTranscriptionTask) and t.split is not None and t.split.value == split)
    if size > len(pool):
        raise ValueError(f"asked for {size} clips but split '{split}' has {len(pool)}")
    chosen = random.Random(seed).sample(pool, size)
    return {"split": split, "size": size, "seed": seed, "pool": len(pool), "task_ids": chosen}


def load_or_create_sample(path: PathLike, tasks: Sequence[BaseTask], split: str, size: int, seed: int) -> dict:
    path = Path(path)
    if path.exists():
        sample = json.loads(path.read_text(encoding="utf-8"))
        if (sample["split"], sample["size"], sample["seed"]) != (split, size, seed):
            raise ValueError(f"{path} was drawn with other settings ({sample['split']}, {sample['size']}, "
                             f"seed {sample['seed']}); use another --sample file")
        return sample
    sample = make_sample(tasks, split, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    return sample


def default_player() -> Optional[list[str]]:
    return next((p for p in PLAYERS if shutil.which(p[0])), None)


def play(path: Path, player: Optional[list[str]], out=sys.stdout) -> None:
    if player is None:
        print(f"  (no audio player found; open {path} yourself)", file=out)
        return
    subprocess.run([*player, str(path)], check=False)


def listen(
    tasks: Sequence[BaseTask],
    dataset_path: PathLike,
    sample: dict,
    decisions_path: PathLike,
    reviewer: str,
    *,
    verified: bool = False,
    ask: Optional[Callable[[str], str]] = None,
    player: Optional[list[str]] = None,
    out=sys.stdout,
) -> dict:
    """Walk through the sample. Returns counts for this session."""
    ask = ask or input  # looked up at call time, so it can be replaced
    by_id = {t.task_id: t for t in tasks}
    latest = latest_decisions(load_decisions(decisions_path))
    todo = [by_id[i] for i in sample["task_ids"] if current_decision(by_id[i], latest) is None]
    print(f"{len(sample['task_ids']) - len(todo)} of {sample['size']} already decided; {len(todo)} to go.", file=out)
    print("Keys: [a] transcript is right  [r] wrong  [p] play again  [s] skip  [q] quit", file=out)
    counts = {"approved": 0, "rejected": 0, "skipped": 0}
    for n, task in enumerate(todo, start=1):
        path = resolve_audio_path(task, dataset_path)
        print(f"\n[{n}/{len(todo)}] {task.task_id}\n  {task.reference.transcript}", file=out)
        play(path, player, out)
        while True:
            try:
                answer = ask("  a / r / p / s / q? ").strip().lower()
            except EOFError:
                answer = "q"
            if answer == "p":
                play(path, player, out)
            elif answer == "a":
                record_decision(decisions_path, task, APPROVE, reviewer, "listened: transcript matches the audio",
                                verified=verified)
                counts["approved"] += 1
                break
            elif answer == "r":
                reason = ask("  what is wrong? ").strip() or "transcript does not match the audio"
                record_decision(decisions_path, task, REJECT, reviewer, f"listened: {reason}")
                counts["rejected"] += 1
                break
            elif answer == "s":
                counts["skipped"] += 1
                break
            elif answer == "q":
                return counts
    return counts
