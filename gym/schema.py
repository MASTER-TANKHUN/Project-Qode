"""Task records (PQ_GYM_PLAN.md §2). One JSONL line per task; verifiers are looked up by name in
``gym.verifiers.REGISTRY``.

Splits are by ``split_group`` (a source file, a function, a generator template), never by item, so near
copies of one source never sit on both sides. 5% of groups are private_eval (frozen, never trained),
5% val, the rest train.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

GYM_OUT = Path("D:/PQode/M2Data/gym_v1")

FAMILIES = {f"F{i}" for i in range(1, 14)}
PROMPT_MODES = ("chat", "completion")
REQUIRED = ("task_id", "family", "bench_shape", "lang", "prompt", "prompt_mode", "reference", "verifier",
            "reward_spec", "split_group", "split", "provenance")


def split_of(group: str) -> str:
    h = int(hashlib.sha1(f"pqgym:{group}".encode()).hexdigest()[:8], 16) % 100
    return "private_eval" if h < 5 else "val" if h < 10 else "train"


def make_task(*, task_id: str, family: str, bench_shape: str, prompt: Any, reference: Any, verifier: dict,
              reward_spec: str, group: str, provenance: dict, lang: str = "en", code_lang: str | None = None,
              prompt_mode: str = "completion", tests: dict | None = None, tags: list[str] | None = None,
              generator: dict | None = None, difficulty: float | None = None, split: str | None = None) -> dict:
    task = {
        "task_id": task_id, "family": family, "bench_shape": bench_shape, "lang": lang, "code_lang": code_lang,
        "prompt": prompt, "prompt_mode": prompt_mode, "reference": reference, "verifier": verifier,
        "tests": tests, "reward_spec": reward_spec, "difficulty": difficulty, "tags": tags or [],
        "generator": generator, "split_group": hashlib.sha1(group.encode()).hexdigest()[:16],
        "split": split or split_of(group), "contam": None, "provenance": provenance,
    }
    validate(task)
    return task


def validate(task: dict) -> None:
    missing = [k for k in REQUIRED if task.get(k) in (None, "")]
    if missing:
        raise ValueError(f"{task.get('task_id')}: missing {missing}")
    if task["family"] not in FAMILIES:
        raise ValueError(f"{task['task_id']}: bad family {task['family']}")
    if task["prompt_mode"] not in PROMPT_MODES:
        raise ValueError(f"{task['task_id']}: bad prompt_mode {task['prompt_mode']}")
    if task["split"] not in ("train", "val", "private_eval"):
        raise ValueError(f"{task['task_id']}: bad split {task['split']}")


def write_tasks(name: str, tasks: Iterable[dict]) -> dict:
    GYM_OUT.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with (GYM_OUT / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
            key = f"{t['family']}/{t['bench_shape']}/{t['split']}"
            counts[key] = counts.get(key, 0) + 1
    return counts


def read_tasks(name: str) -> list[dict]:
    with (GYM_OUT / f"{name}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]
