#!/usr/bin/env python3
r"""Download the 40M checkpoint's benchmark suite and its baseline models.

``goal/conversation.md`` sets the 40M gate as a *sanity checkpoint*, not a
contest: "40M ไม่ใช่สนามแข่ง เป้าคือพิสูจน์ว่า scaling pipeline ใช้งานได้".
It names six benchmarks plus LAMBADA, the score bands, and the two models to
beat. This script fetches exactly those, and nothing else.

Everything here is **EVAL ONLY**. `dataset_knowledge.md` §3.3 lists these by
name as forbidden training data, along with any corpus *derived* from them, so
they land under a directory whose name the corpus builder refuses by path. That
is not decoration: the builder's ``guard()`` exits on the path, so a future mix
config that pointed at this directory would abort rather than quietly train on
the test set.

    python scripts/corpus_queue/fetch_eval_suite.py            # benchmarks + models
    python scripts/corpus_queue/fetch_eval_suite.py --datasets # benchmarks only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

# "eval_reserve" is inside FORBIDDEN in build_corpus_v2_shards.py, so this whole
# tree is unreachable from the training pipeline by construction.
EVAL_ROOT = Path(r"D:\PQode\M2Data\eval_reserve")
MODEL_ROOT = Path(r"D:\PQode\M2Data\baseline_models")
RECEIPTS = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1")

# (repo, config-or-None, what conversation.md says it measures, healthy, good)
BENCHMARKS: list[tuple[str, str | None, str, str, str]] = [
    ("Rowan/hellaswag",          None,             "commonsense completion",   "25-27", "28-30"),
    ("allenai/ai2_arc",          "ARC-Challenge",  "science reasoning",        "20-23", "24-25"),
    ("ybisk/piqa",               "plain_text",     "physical reasoning",       "~55",   "58-60"),
    ("allenai/winogrande",       "winogrande_xl",  "reference / coreference",  "~50",   "51-52"),
    ("cais/mmlu",                "all",            "general knowledge",        "24-25", "26"),
    ("openai/gsm8k",             "main",           "math",                     "~0",    ">0"),
    ("EleutherAI/lambada_openai", None,            "next-word over context",   "trend", ">33M baseline"),
]

# The two models conversation.md names as the 40M floor, plus one deliberate
# over-reference. SmolLM2-135M is 5x the parameters and saw ~2T tokens; it is
# here to show how far a well-fed small model gets, not as a fair opponent.
BASELINES: list[tuple[str, str]] = [
    ("roneneldan/TinyStories-33M", "33M. conversation.md floor: Hella 25.69 ARC 24.23 MMLU 23.82 Wino 49.09 GSM8K 0"),
    ("EleutherAI/pythia-70m",      "70M nominal / 95.6M actual: Hella 27.29 ARC 21.59 MMLU 25.9 Wino 51.46 GSM8K 0.3"),
    ("EleutherAI/pythia-160m",     "160M. the next rung up, for reading the slope rather than a point"),
    ("HuggingFaceTB/SmolLM2-135M", "135M on ~2T tokens. NOT a fair opponent - a data-budget reference"),
]


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} TB"


#: Repos whose `main` is a loading script rather than data. The Hub keeps an
#: auto-converted parquet branch for these; without it the snapshot is a 5 KB
#: python file and the benchmark silently has no rows.
PARQUET_BRANCH = {"ybisk/piqa"}


def fetch(repo: str, kind: str, dest: Path, allow: list[str] | None = None) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    started = time.time()
    revision = "refs/convert/parquet" if repo in PARQUET_BRANCH else None
    try:
        path = snapshot_download(
            repo_id=repo,
            repo_type=kind,
            revision=revision,
            local_dir=str(dest),
            allow_patterns=allow,
        )
    except Exception as exc:  # noqa: BLE001
        return {"repo": repo, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    size = dir_bytes(Path(path))
    # A benchmark that downloaded only a loader script is a silent failure: the
    # eval would report 0 examples and look like a bug in the model. Refuse it
    # here instead.
    data_files = [p for p in Path(path).rglob("*")
                  if p.is_file() and p.suffix in {".parquet", ".jsonl", ".json", ".arrow", ".gz", ".zst"}
                  and ".cache" not in p.parts]
    if kind == "dataset" and not data_files:
        return {"repo": repo, "status": "FAIL", "path": str(path), "bytes": size,
                "error": "no data files - repo is probably a loading script; "
                         "try revision refs/convert/parquet"}
    return {
        "repo": repo, "status": "PASS", "path": str(path), "bytes": size,
        "data_files": len(data_files),
        "seconds": round(time.time() - started, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", action="store_true", help="benchmarks only")
    ap.add_argument("--models", action="store_true", help="baseline models only")
    args = ap.parse_args()
    do_data = args.datasets or not args.models
    do_models = args.models or not args.datasets

    results: dict[str, Any] = {"fetched_utc": now_utc(), "benchmarks": {}, "baselines": {}}

    if do_data:
        print("=" * 78)
        print("40M BENCHMARK SUITE  (EVAL ONLY - forbidden as training data)")
        print("=" * 78)
        print(f"{'benchmark':30} {'measures':26} {'healthy':>8} {'good':>16}")
        for repo, config, measures, healthy, good in BENCHMARKS:
            print(f"{repo:30} {measures:26} {healthy:>8} {good:>16}")
        print()
        for repo, config, measures, healthy, good in BENCHMARKS:
            dest = EVAL_ROOT / repo.replace("/", "__")
            record = fetch(repo, "dataset", dest)
            record.update({"config": config, "measures": measures,
                           "healthy_40m": healthy, "good_40m": good})
            results["benchmarks"][repo] = record
            state = record["status"]
            extra = human(record["bytes"]) if state == "PASS" else record.get("error", "")
            print(f"  {state:4} {repo:34} {extra}", flush=True)

    if do_models:
        print("\n" + "=" * 78)
        print("BASELINE MODELS  (the 40M floor, per goal/conversation.md)")
        print("=" * 78)
        for repo, note in BASELINES:
            dest = MODEL_ROOT / repo.replace("/", "__")
            # Weights + tokenizer + config only. No optimizer states, no ONNX
            # exports, no per-step revisions -- pythia in particular ships 143
            # checkpoint branches and a full clone is enormous.
            record = fetch(repo, "model", dest, allow=[
                "*.json", "*.txt", "*.model", "*.safetensors", "*.bin",
            ])
            record["note"] = note
            results["baselines"][repo] = record
            state = record["status"]
            extra = human(record["bytes"]) if state == "PASS" else record.get("error", "")
            print(f"  {state:4} {repo:34} {extra}")
            print(f"       {note}", flush=True)

    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / "eval_suite.receipt.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    failed = [r for group in ("benchmarks", "baselines")
              for r in results[group].values() if r["status"] != "PASS"]
    total = sum(r.get("bytes", 0) for group in ("benchmarks", "baselines")
                for r in results[group].values())
    print(f"\n{human(total)} total.  eval -> {EVAL_ROOT}   models -> {MODEL_ROOT}")
    if failed:
        print(f"{len(failed)} failed:", ", ".join(r["repo"] for r in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
