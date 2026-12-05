"""Measure pre-materialization CodeNet supply for semantic admission v2."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
SEMANTIC_REL = Path("manifests/m2_code_codenet_semantic_admission_v2.jsonl")
SHARDS_REL = Path("manifests/m2_codenet_protected_scan_v4/shards")
OUTPUT_REL = Path("manifests/m2_code_codenet_semantic_supply_v2.json")
TARGET_BYTES = 700_000_000
TARGET_LANGUAGES = frozenset({"C++", "Python", "C", "Java", "C#", "Rust", "Go", "JavaScript"})
DATA_RE = re.compile(r"/data/[^/]+/([^/]+)/")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    semantic_path = root / SEMANTIC_REL
    shards_dir = root / SHARDS_REL
    if not semantic_path.exists() or not shards_dir.exists():
        raise RuntimeError("semantic admission inputs are incomplete")

    eligible_train: set[str] = set()
    eligible_holdout: set[str] = set()
    with semantic_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["admission_state"] != "ELIGIBLE_NO_STRONG_PROTECTED_MATCH":
                continue
            if row["partition"] == "TRAIN":
                eligible_train.add(str(row["problem_id"]))
            else:
                eligible_holdout.add(str(row["problem_id"]))

    counters = Counter()
    bytes_by_partition: Counter[str] = Counter()
    bytes_by_partition_language: Counter[tuple[str, str]] = Counter()
    bytes_by_language: Counter[str] = Counter()
    rows_by_partition: Counter[str] = Counter()
    rows_by_language: Counter[str] = Counter()
    problems_by_language: defaultdict[str, set[str]] = defaultdict(set)
    problem_bytes: Counter[str] = Counter()
    problem_rows: Counter[str] = Counter()

    for shard in sorted(shards_dir.glob("shard-*.jsonl")):
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                counters["members_scanned"] += 1
                path = str(row["path"])
                if "/data/" not in path.lower():
                    continue
                problem_id = str(row["problem_id"])
                if problem_id in eligible_train:
                    partition = "TRAIN"
                elif problem_id in eligible_holdout:
                    partition = "HOLDOUT"
                else:
                    continue
                match = DATA_RE.search(path)
                language = match.group(1) if match else "UNKNOWN"
                size = int(row.get("size", 0))
                counters["eligible_data_rows"] += 1
                counters[f"eligible_{partition.lower()}_rows"] += 1
                bytes_by_partition[partition] += size
                bytes_by_partition_language[(partition, language)] += size
                bytes_by_language[language] += size
                rows_by_partition[partition] += 1
                rows_by_language[language] += 1
                problems_by_language[language].add(problem_id)
                problem_bytes[problem_id] += size
                problem_rows[problem_id] += 1

    top_problem = problem_bytes.most_common(10)
    target_language_bytes = sum(bytes_by_language[lang] for lang in TARGET_LANGUAGES)
    report = {
        "schema_version": "m2-code-codenet-semantic-supply-v2",
        "generated_at": now(),
        "status": "CODENET_GATE_D_SUPPLY_INSUFFICIENT" if bytes_by_partition["TRAIN"] < TARGET_BYTES else "SUPPLY_MEASUREMENT_PASS",
        "semantic_admission_manifest": str(semantic_path.resolve()),
        "policy_note": "This is pre-materialization supply only; accepted-status, target-language canonicalization, and frozen submission dedup are not yet applied.",
        "target": {
            "gate_d_target_bytes": TARGET_BYTES,
            "target_languages": sorted(TARGET_LANGUAGES),
        },
        "eligible_problem_groups": {
            "TRAIN": len(eligible_train),
            "HOLDOUT": len(eligible_holdout),
            "total": len(eligible_train | eligible_holdout),
        },
        "eligible_submission_supply_proxy": {
            "bytes_by_partition": dict(sorted(bytes_by_partition.items())),
            "rows_by_partition": dict(sorted(rows_by_partition.items())),
            "bytes_by_language": dict(sorted(bytes_by_language.items())),
            "bytes_by_partition_language": {
                f"{partition}|{language}": size
                for (partition, language), size in sorted(bytes_by_partition_language.items())
            },
            "rows_by_language": dict(sorted(rows_by_language.items())),
            "target_language_train_bytes": sum(
                bytes_by_partition_language[("TRAIN", language)]
                for language in TARGET_LANGUAGES
            ),
            "largest_problem_share_train": (
                top_problem[0][1] / bytes_by_partition["TRAIN"]
                if top_problem and bytes_by_partition["TRAIN"] else 0.0
            ),
            "top_train_problems_by_bytes": [
                {"problem_id": problem_id, "bytes": size, "rows": problem_rows[problem_id]}
                for problem_id, size in top_problem
                if problem_id in eligible_train
            ],
        },
        "counters": dict(sorted(counters.items())),
        "admitted_bytes": 0,
        "training_view_created": False,
        "training_mixture_created": False,
        "next_gate": (
            "CodeNet supply is below the frozen Gate-D target; do not refill/rerank/broaden policy. Resolve source-expansion or rung decision before any CodeNet materialization."
            if bytes_by_partition["TRAIN"] < TARGET_BYTES
            else "join accepted-status/language metadata and apply frozen global submission dedup before bounded materialization"
        ),
    }
    output_path = root / OUTPUT_REL
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
