#!/usr/bin/env python3
"""Fail-closed final audit for the Full-v7 Mutation V2 Gold corpus."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import validate_execution_row
from train.shards import Shard


DEFAULT_ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def hash_receipt_valid(value: dict[str, Any], field: str) -> bool:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    return saved == sha256_bytes(canonical_json(payload).encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--minimum-gold", type=int, default=15_000)
    parser.add_argument("--minimum-train", type=int, default=12_825)
    parser.add_argument("--minimum-heldout-ratio", type=float, default=0.10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.root / "09_audits" / "final_gold_audit.json"
    errors: list[str] = []
    facts: dict[str, Any] = {}

    materialization_path = args.root / "03_coverage_and_supply" / "materialization_audit_static_cap50.json"
    try:
        materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
        facts["materialization"] = {
            "path": str(materialization_path.resolve()),
            "sha256": sha256_file(materialization_path),
            "status": materialization.get("status"),
            "audited": materialization.get("audited_candidates"),
            "failures": materialization.get("failures"),
        }
        if materialization.get("failures") != 0 or not str(materialization.get("status", "")).startswith("PASS"):
            errors.append("materialization audit is not a zero-error PASS")
    except Exception as exc:
        errors.append(f"materialization audit unreadable: {exc}")

    certification_root = args.root / "05_certification"
    gold_jobs: set[str] = set()
    decisions: Counter[str] = Counter()
    cert_repos: dict[str, Any] = {}
    for receipt_path in sorted(certification_root.glob("*/receipt.json")):
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if not hash_receipt_valid(receipt, "receipt_sha256"):
                raise ValueError("receipt hash mismatch")
            rows_path = Path(str(receipt["output"]))
            if not rows_path.is_file() or sha256_file(rows_path) != receipt["output_sha256"]:
                raise ValueError("execution output hash mismatch")
            rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line]
            if len(rows) != receipt["expected_rows"] or len(rows) != receipt["completed_rows"]:
                raise ValueError("execution row closure mismatch")
            admitted = 0
            for row in rows:
                validate_execution_row(row)
                decisions[str(row.get("decision"))] += 1
                if row.get("execution_admitted"):
                    job_id = str((row.get("candidate") or {}).get("job_id"))
                    if job_id in gold_jobs:
                        raise ValueError(f"duplicate Gold job {job_id}")
                    gold_jobs.add(job_id)
                    admitted += 1
            if admitted != receipt["execution_admitted"]:
                raise ValueError("execution-admitted count mismatch")
            cert_repos[receipt_path.parent.name] = {
                "receipt": str(receipt_path.resolve()),
                "receipt_sha256": sha256_file(receipt_path),
                "rows": len(rows),
                "gold": admitted,
            }
        except Exception as exc:
            errors.append(f"certification {receipt_path.parent.name}: {exc}")
    facts["certification"] = {
        "repos": cert_repos,
        "decisions": dict(sorted(decisions.items())),
        "unique_gold_jobs": len(gold_jobs),
    }
    if len(gold_jobs) < args.minimum_gold:
        errors.append(f"Gold floor not met: {len(gold_jobs)} < {args.minimum_gold}")

    admission_path = args.root / "06_training_records" / "admission_receipt.json"
    records_path = args.root / "06_training_records" / "records.jsonl"
    admitted_jobs: set[str] = set()
    try:
        admission = json.loads(admission_path.read_text(encoding="utf-8"))
        if not hash_receipt_valid(admission, "receipt_sha256"):
            raise ValueError("admission receipt hash mismatch")
        if sha256_file(records_path) != admission["output_sha256"]:
            raise ValueError("training records hash mismatch")
        records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line]
        for record in records:
            if not hash_receipt_valid(record, "record_receipt_sha256"):
                raise ValueError("training record receipt mismatch")
            if record.get("training_admitted") is not True:
                raise ValueError("training record not admitted")
            if (record.get("protected_eval") or {}).get("blocked") is not False:
                raise ValueError("protected-blocked record admitted")
            if (record.get("repair_verification") or {}).get("target_passed_fresh_phases") != 2:
                raise ValueError("repair target does not have 2/2 evidence")
            admitted_jobs.add(str(record["job_id"]))
        if len(records) != admission["training_records"] or len(admitted_jobs) != admission["unique_training_jobs"]:
            raise ValueError("training record closure mismatch")
        if admitted_jobs != gold_jobs:
            raise ValueError("training jobs differ from strict unique Gold jobs")
        facts["training_records"] = {
            "records": len(records),
            "unique_jobs": len(admitted_jobs),
            "source_sha256": sha256_file(records_path),
            "protected_blocked": 0,
        }
    except Exception as exc:
        errors.append(f"training admission: {exc}")

    split_path = args.root / "07_splits" / "split_receipt.json"
    train_jobs = 0
    try:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        if not hash_receipt_valid(split, "receipt_sha256"):
            raise ValueError("split receipt hash mismatch")
        if split.get("cross_split_job_overlap") != 0 or split.get("cross_split_ancestry_overlap") != 0:
            raise ValueError("split leakage is nonzero")
        train_jobs = int((split.get("outputs") or {}).get("train", {}).get("unique_jobs", -1))
        if train_jobs < args.minimum_train:
            raise ValueError(f"train floor not met: {train_jobs} < {args.minimum_train}")
        if float(split.get("heldout_ratio", -1)) < args.minimum_heldout_ratio:
            raise ValueError("held-out ratio floor not met")
        for name, info in (split.get("outputs") or {}).items():
            path = Path(str(info["path"]))
            if not path.is_file() or sha256_file(path) != info["sha256"]:
                raise ValueError(f"split file hash mismatch: {name}")
        facts["splits"] = split
    except Exception as exc:
        errors.append(f"ancestry split: {exc}")

    shard_path = args.root / "08_qtok16k_shards" / "shard_receipt.json"
    try:
        shard_receipt = json.loads(shard_path.read_text(encoding="utf-8"))
        if not hash_receipt_valid(shard_receipt, "receipt_sha256"):
            raise ValueError("shard receipt hash mismatch")
        tokenizer = shard_receipt.get("tokenizer") or {}
        if tokenizer.get("tokenizer_id") != "QTok-16k" or tokenizer.get("vocab_size") != 16_384:
            raise ValueError("shards are not bound to frozen QTok-16k")
        verified = 0
        for split_info in (shard_receipt.get("splits") or {}).values():
            for header in split_info.get("shards") or []:
                path = args.root / "08_qtok16k_shards" / header["name"]
                shard = Shard(path)
                try:
                    if not shard.verify():
                        raise ValueError(f"shard content verification failed: {path}")
                finally:
                    shard.close()
                if header.get("loss_mask_sha256") is None or header.get("loss_mask_true_tokens", 0) <= 0:
                    raise ValueError(f"shard lacks supervised loss mask: {path}")
                verified += 1
        if shard_receipt.get("records") != len(admitted_jobs):
            raise ValueError("shard records do not close to admitted jobs")
        facts["shards"] = {
            "receipt": str(shard_path.resolve()),
            "receipt_sha256": sha256_file(shard_path),
            "verified_shards": verified,
            "records": shard_receipt.get("records"),
            "rows": shard_receipt.get("rows"),
            "supervised_tokens": shard_receipt.get("supervised_tokens"),
            "tokenizer": tokenizer,
        }
    except Exception as exc:
        errors.append(f"QTok-16k shards: {exc}")

    report: dict[str, Any] = {
        "schema": "CoQTokV7MutationGoldFinalAuditV2",
        "created_utc": now_utc(),
        "status": "PASS_FULL_V7_GOLD_MUTATION_READY" if not errors else "FAIL_NOT_READY",
        "definition_of_done": {
            "minimum_gold": args.minimum_gold,
            "minimum_train": args.minimum_train,
            "minimum_heldout_ratio": args.minimum_heldout_ratio,
        },
        "facts": facts,
        "errors": errors,
        "error_count": len(errors),
        "training_admitted_unique_jobs": train_jobs,
    }
    report["receipt_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    atomic_write_text(output, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
