"""Unified generation inputs for the four post-training code benchmarks.

The models in this project are base causal language models.  Consequently all
six models receive plain-text completion prompts (never model-specific chat
templates), greedy decoding, and one sample.  Generated programs are only
written here; execution is delegated to the official sandboxed scorers.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


EVAL_ROOT = Path(r"D:\PQode\M2Data\eval_reserve\code_benchmarks")


@dataclass(frozen=True)
class CodeTask:
    benchmark: str
    task_id: str
    prompt: str
    metadata: dict[str, Any]


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    handle = (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("rt", encoding="utf-8")
    )
    with handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def evalplus_tasks(benchmark: str) -> Iterator[CodeTask]:
    names = {
        "humaneval_plus": "HumanEvalPlus-v0.1.10.jsonl.gz",
        "mbpp_plus": "MbppPlus-v0.2.0.jsonl.gz",
    }
    path = EVAL_ROOT / "evalplus" / names[benchmark]
    for row in _jsonl(path):
        yield CodeTask(
            benchmark=benchmark,
            task_id=row["task_id"],
            prompt=row["prompt"],
            metadata={"entry_point": row["entry_point"]},
        )


def _lcb_prompt(row: dict[str, Any]) -> str:
    # This is LiveCodeBench's generic/base plain-text task format without a
    # chat wrapper.  A one-shot example is intentionally omitted: every model
    # has a 2K context and the actual problem must not be displaced by a demo.
    prompt = f"### Question:\n{row['question_content']}\n\n"
    starter = row.get("starter_code") or ""
    if starter:
        prompt += (
            "### Format: Use the following starter code and return the complete "
            "Python solution inside a code block.\n"
            f"```python\n{starter}\n```\n\n"
        )
    else:
        prompt += (
            "### Format: Write a complete Python program that reads stdin and "
            "writes stdout. Return only one Python code block.\n\n"
        )
    return prompt + "### Answer:\n```python\n"


def livecodebench_tasks() -> Iterator[CodeTask]:
    path = EVAL_ROOT / "livecodebench_v6" / "test6.jsonl"
    for row in _jsonl(path):
        yield CodeTask(
            benchmark="livecodebench_v6",
            task_id=str(row["question_id"]),
            prompt=_lcb_prompt(row),
            metadata={
                "question_id": str(row["question_id"]),
                "contest_date": str(row.get("contest_date", "")),
            },
        )


def swebench_tasks() -> Iterator[CodeTask]:
    from datasets import load_from_disk
    import pyarrow.parquet as pq

    path = EVAL_ROOT / "swebench_verified" / "dataset"
    dataset = load_from_disk(str(path))
    verified_ids = set(dataset["instance_id"])
    bm25_path = path.parent / "bm25_27k" / "test-00000-of-00001.parquet"
    if not bm25_path.is_file():
        raise FileNotFoundError(f"missing SWE-bench BM25-27K retrieval data: {bm25_path}")
    # The upstream parquet covers the complete SWE-bench test split.  Scan it
    # in small record batches and retain only the 500 Verified prompts, keeping
    # peak RAM bounded instead of materializing all 2,294 long contexts.
    retrieved: dict[str, str] = {}
    parquet = pq.ParquetFile(bm25_path)
    for batch in parquet.iter_batches(batch_size=16, columns=["instance_id", "text"]):
        for item in batch.to_pylist():
            if item["instance_id"] in verified_ids:
                retrieved[item["instance_id"]] = item["text"]
    missing = verified_ids - set(retrieved)
    if missing:
        raise ValueError(f"BM25-27K is missing {len(missing)} Verified instances")
    for row in dataset:
        yield CodeTask(
            benchmark="swebench_verified",
            task_id=row["instance_id"],
            prompt=retrieved[row["instance_id"]],
            metadata={
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "protocol": "official SWE-bench BM25-27K retrieved text prompt",
            },
        )


LOADERS = {
    "humaneval_plus": lambda: evalplus_tasks("humaneval_plus"),
    "mbpp_plus": lambda: evalplus_tasks("mbpp_plus"),
    "livecodebench_v6": livecodebench_tasks,
    "swebench_verified": swebench_tasks,
}


def tasks(name: str, limit: int | None = None) -> Iterable[CodeTask]:
    if name not in LOADERS:
        raise KeyError(f"unknown code benchmark {name!r}")
    for index, task in enumerate(LOADERS[name]()):
        if limit is not None and index >= limit:
            break
        yield task


_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_PATCH_TAG = re.compile(r"(?is)<patch>\s*(.*?)\s*</patch>")
_DIFF = re.compile(r"(?ms)^(?:diff --git |--- a/).*\Z")


def postprocess(benchmark: str, prompt: str, generated: str) -> str:
    """Convert a raw base-model continuation into the scorer's payload."""
    if benchmark in {"humaneval_plus", "mbpp_plus"}:
        # EvalPlus accepts a complete solution.  Direct completion is the
        # canonical protocol for base models, so retain the supplied prompt.
        return prompt + generated
    if benchmark == "livecodebench_v6":
        match = _FENCE.search(generated)
        if match:
            return match.group(1).strip()
        return generated.split("```", 1)[0].strip()
    if benchmark == "swebench_verified":
        tagged = _PATCH_TAG.search(generated)
        candidate = tagged.group(1) if tagged else generated
        match = _DIFF.search(candidate)
        return match.group(0).strip() if match else ""
    raise KeyError(benchmark)
