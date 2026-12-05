#!/usr/bin/env python3
"""Freeze the immutable V1 evidence ledger and Mutation V2 input contract."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file


DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\00_frozen_inputs\v1_ledger.json")
DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
EXPECTED = {
    "facebookresearch_hydra": ("mutation_bulk_v7", 666, 5),
    "pydantic_pydantic": ("mutation_bulk_v7", 1378, 383),
    "conan-io_conan": ("mutation_bulk_v7_threads1", 3971, 475),
    "dask_dask": ("mutation_bulk_v7_threads1", 1950, 195),
    "bokeh_bokeh": ("mutation_bulk_v7_grouped", 3289, 0),
    "iterative_dvc": ("mutation_bulk_v7_grouped", 3268, 0),
    "getmoto_moto": ("mutation_bulk_v7_grouped", 4796, 1036),
    "modin-project_modin": ("mutation_bulk_v7_grouped", 2561, 0),
    "Project-MONAI_MONAI": ("mutation_bulk_v7_grouped", 5987, 0),
    "pandas-dev_pandas": ("mutation_bulk_v7_grouped", 4631, 0),
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def verify_execution_file(path: Path, *, expected_jobs: int) -> dict[str, Any]:
    decisions: Counter[str] = Counter()
    jobs = 0
    training_admitted = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            jobs += 1
            decisions[str(row.get("decision"))] += 1
            training_admitted += int(bool(row.get("training_admitted")))
            candidate = row.get("candidate") or {}
            if not isinstance(candidate.get("job_id"), str):
                raise RuntimeError(f"{path}:{line_number}: missing candidate job_id")
    if jobs != expected_jobs:
        raise RuntimeError(f"execution closure mismatch for {path}: {jobs} != {expected_jobs}")
    return {
        **artifact(path),
        "jobs_recounted": jobs,
        "training_admitted_recounted": training_admitted,
        "decisions_recounted": dict(sorted(decisions.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    args = parser.parse_args()

    result_root = ROOT / "results" / "m2_2arm_40m"
    manifest = result_root / "mutation_candidate_jobs.jsonl"
    supply = result_root / "mutation_supply_audit.json"
    config = ROOT / "configs" / "coqtok_v7_mutation_v2.json"
    plan = ROOT / "docs" / "Fix Mutation.md"
    handoff = ROOT / "docs" / "CLAUDE_HANDOFF_120M_FULL_V7_AUDIT_2026-08-24.md"

    repos: list[dict[str, Any]] = []
    total_jobs = 0
    total_admitted = 0
    total_training = 0
    for repo, (root_name, expected_jobs, expected_admitted) in EXPECTED.items():
        repo_root = result_root / root_name / repo
        receipt_path = repo_root / "receipt.json"
        execution_path = repo_root / "executions.jsonl"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        actual = (
            int(receipt.get("jobs", -1)),
            int(receipt.get("execution_admitted", -1)),
            int(receipt.get("training_admitted", -1)),
        )
        expected = (expected_jobs, expected_admitted, 0)
        if actual != expected:
            raise RuntimeError(f"V1 final receipt drift for {repo}: {actual} != {expected}")
        execution = verify_execution_file(execution_path, expected_jobs=expected_jobs)
        if execution["training_admitted_recounted"] != 0:
            raise RuntimeError(f"V1 execution unexpectedly training-admitted: {repo}")
        repos.append({
            "repo": repo,
            "result_root": str(repo_root.resolve()),
            "receipt": artifact(receipt_path),
            "execution": execution,
            "jobs": expected_jobs,
            "execution_admitted": expected_admitted,
            "training_admitted": 0,
        })
        total_jobs += expected_jobs
        total_admitted += expected_admitted
        total_training += actual[2]

    if (total_jobs, total_admitted, total_training) != (32497, 2094, 0):
        raise RuntimeError("V1 aggregate mutation evidence drift")

    supply_json = json.loads(supply.read_text(encoding="utf-8"))
    if int((supply_json.get("totals") or {}).get("candidate_jobs", -1)) != 32497:
        raise RuntimeError("V1 supply candidate count drift")
    if supply_json.get("candidate_manifest_sha256") != sha256_file(manifest):
        raise RuntimeError("V1 supply-to-manifest hash drift")

    manifest_archives: dict[str, str] = {}
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            job = json.loads(line)
            prior = manifest_archives.setdefault(job["archive"], job["archive_sha256"])
            if prior != job["archive_sha256"]:
                raise RuntimeError(f"archive hash split in V1 manifest: {job['archive']}")
    archives: list[dict[str, Any]] = []
    for name, expected_hash in sorted(manifest_archives.items()):
        path = args.archives / name
        item = artifact(path)
        if item["sha256"] != expected_hash:
            raise RuntimeError(f"frozen archive hash drift: {name}")
        archives.append(item)

    implementation_files = [
        ROOT / "train" / "coqtok_v7_mutation_v2.py",
        ROOT / "docker" / "coqtok_v7_mutation_v2" / "strict_phase_runner.py",
        ROOT / "scripts" / "run_coqtok_v7_mutation_v2.py",
        ROOT / "tests" / "test_v7_mutation_v2.py",
    ]
    ledger: dict[str, Any] = {
        "schema": "CoQTokV7MutationV2FrozenInputLedger",
        "created_utc": now_utc(),
        "status": "V1_LOGICALLY_FROZEN_V2_SEPARATE_ROOT",
        "workspace": str(ROOT),
        "git": {
            "head": git_output("rev-parse", "HEAD"),
            "dirty": bool(git_output("status", "--porcelain")),
        },
        "v1": {
            "candidate_manifest": artifact(manifest),
            "supply_audit": artifact(supply),
            "repositories": repos,
            "totals": {
                "candidate_jobs": total_jobs,
                "execution_admitted": total_admitted,
                "training_admitted": total_training,
            },
            "archives": archives,
        },
        "v2_contract": artifact(config),
        "fix_plan": artifact(plan),
        "claude_handoff_at_start": artifact(handoff),
        "v2_implementation_at_freeze": [artifact(path) for path in implementation_files],
        "immutability_policy": (
            "V1 files remain byte-for-byte evidence. V2 uses only "
            "D:\\PQode\\M2Data\\mutation_gold_v2 and never overwrites V1 roots."
        ),
    }
    ledger["ledger_payload_sha256"] = sha256_bytes(canonical_json(ledger).encode("utf-8"))
    atomic_write_text(args.output, json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "sha256": sha256_file(args.output),
        "candidate_jobs": total_jobs,
        "execution_admitted": total_admitted,
        "training_admitted": total_training,
        "archives": len(archives),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
