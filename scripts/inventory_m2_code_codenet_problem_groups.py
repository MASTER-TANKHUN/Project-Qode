"""Build a memory-bounded CodeNet problem-group inventory from the frozen manifest."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = REPO_ROOT / "configs/m17_acquisition_manifests/code_project_codenet_source_manifest.json"
OUTPUT_REL = Path("manifests/m2_code_codenet_problem_group_inventory_v1.jsonl")
SUMMARY_REL = Path("manifests/m2_code_codenet_problem_group_inventory_summary.json")
PROBLEM_RE = re.compile(r"/(p\d{5})(?=[/.-]|$)", re.IGNORECASE)
FROZEN_SOURCE_REVISION = "69f2f118f3f8e92e1a748b6dc6e7719efbab35e1"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def problem_ids(path: str) -> list[str]:
    return sorted({match.group(1).lower() for match in PROBLEM_RE.finditer("/" + path)})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    artifact = source["artifact"]
    member_path = Path(artifact["manifest"])
    if sha256_file(member_path) != artifact["manifest_sha256"]:
        raise RuntimeError("member manifest SHA-256 mismatch; refusing inventory")
    groups: dict[str, dict[str, Any]] = {}
    counters = Counter()
    with gzip.open(member_path, "rt", encoding="utf-8", newline="") as handle:
        for line in handle:
            row = json.loads(line)
            counters["members_seen"] += 1
            ids = problem_ids(str(row["path"]))
            if len(ids) != 1 or row.get("type") != "file":
                counters["unassigned_or_non_file"] += 1
                continue
            problem_id = ids[0]
            group = groups.setdefault(
                problem_id,
                {
                    "problem_id": problem_id,
                    "member_count": 0,
                    "group_raw_bytes": 0,
                    "group_digest": hashlib.sha256(),
                },
            )
            group["member_count"] += 1
            group["group_raw_bytes"] += int(row["size"])
            group["group_digest"].update(
                f"{row['path']}\0{row['size']}\0{row['sha256']}\0{row['type']}\n".encode("utf-8")
            )
    rows = []
    for problem_id in sorted(groups):
        group = groups[problem_id]
        rows.append({
            "schema_version": "m2-code-codenet-problem-group-inventory-row-v1",
            "source_id": source["allocation_id"],
            "source_dataset": source["source_dataset"],
            "source_revision": FROZEN_SOURCE_REVISION,
            "physical_artifact_sha256": artifact["archive_sha256"],
            "member_manifest_sha256": artifact["manifest_sha256"],
            "grouping_unit": "problem_id",
            "problem_id": problem_id,
            "group_member_count": group["member_count"],
            "group_raw_bytes": group["group_raw_bytes"],
            "group_digest": group["group_digest"].hexdigest(),
            "partition": "UNASSIGNED_UNTIL_PROTECTED_SCAN",
            "admission_status": "BLOCKED_PROTECTED_EVAL_HOLDOUT_UNRESOLVED",
        })
    output = root / OUTPUT_REL
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "schema_version": "m2-code-codenet-problem-group-inventory-summary-v1",
        "generated_at": now(),
        "status": "PASS_GROUP_INVENTORY_ONLY",
        "source_id": source["allocation_id"],
        "source_revision": FROZEN_SOURCE_REVISION,
        "physical_artifact_sha256": artifact["archive_sha256"],
        "member_manifest_sha256": artifact["manifest_sha256"],
        "problem_groups": len(rows),
        "member_counts": dict(counters),
        "group_regular_members": sum(row["group_member_count"] for row in rows),
        "group_raw_bytes": sum(row["group_raw_bytes"] for row in rows),
        "partition_status": "UNASSIGNED_UNTIL_PROTECTED_SCAN",
        "normalized_content_scan": "NOT_RUN",
        "training_view_created": False,
        "training_mixture_created": False,
        "inventory_path": str(output.resolve()),
        "next_gate": "run resumable protected raw+normalized scan, then freeze final problem holdout manifest",
    }
    (root / SUMMARY_REL).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
