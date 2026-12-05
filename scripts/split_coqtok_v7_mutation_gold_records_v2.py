#!/usr/bin/env python3
"""Create deterministic ancestry-disjoint Mutation V2 train/validation/test splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import MutationV2ContractError


DEFAULT_INPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\06_training_records\records.jsonl")
DEFAULT_RECEIPT = DEFAULT_INPUT.parent / "admission_receipt.json"
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\07_splits")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_hash_receipt(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"{field} mismatch")


def assign_clusters(groups: dict[str, list[dict[str, Any]]], seed: str) -> dict[str, str]:
    total = sum(len(rows) for rows in groups.values())
    targets = {"validation": total * 0.06, "test": total * 0.06}
    assigned_counts = {"validation": 0, "test": 0}
    assignments: dict[str, str] = {}
    ordered = sorted(
        groups,
        key=lambda cluster: hashlib.sha256((seed + "\0" + cluster).encode("utf-8")).hexdigest(),
    )
    # Assign whole clusters to the two held-out sets until each reaches its
    # weighted target.  Remaining clusters are train; ancestry never crosses.
    for cluster in ordered:
        pending = [name for name in ("validation", "test") if assigned_counts[name] < targets[name]]
        if not pending:
            assignments[cluster] = "train"
            continue
        split = max(pending, key=lambda name: targets[name] - assigned_counts[name])
        assignments[cluster] = split
        assigned_counts[split] += len(groups[cluster])
    return assignments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--admission-receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", default="coqtok-v7-mutation-split-20260826")
    parser.add_argument("--minimum-train", type=int, default=12_825)
    parser.add_argument("--minimum-heldout-ratio", type=float, default=0.10)
    args = parser.parse_args()
    if args.minimum_train < 0 or not 0 <= args.minimum_heldout_ratio < 1:
        parser.error("invalid split floors")
    admission = json.loads(args.admission_receipt.read_text(encoding="utf-8"))
    validate_hash_receipt(admission, "receipt_sha256")
    allowed_admission_statuses = {
        "TRAINING_RECORDS_ADMITTED_AWAITING_ANCESTRY_SPLIT",
        "PARTIAL_4096_TRAINING_RECORDS_ADMITTED_AWAITING_ANCESTRY_SPLIT",
    }
    if admission.get("status") not in allowed_admission_statuses:
        raise MutationV2ContractError("training admission receipt is not split-ready")
    if sha256_file(args.input) != admission.get("output_sha256"):
        raise MutationV2ContractError("training record input hash differs from admission receipt")
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    if len(records) != int(admission.get("training_records", -1)):
        raise MutationV2ContractError("training record row closure mismatch")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_jobs: set[str] = set()
    for record in records:
        validate_hash_receipt(record, "record_receipt_sha256")
        if record.get("schema") != "CoQTokV7MutationTrainingRecordV2":
            raise MutationV2ContractError("wrong admitted record schema")
        if record.get("training_admitted") is not True or (record.get("protected_eval") or {}).get("blocked") is not False:
            raise MutationV2ContractError("non-admitted or protected-blocked record reached splitting")
        job_id = str(record.get("job_id", ""))
        if job_id in seen_jobs:
            raise MutationV2ContractError(f"duplicate training job: {job_id}")
        seen_jobs.add(job_id)
        groups[str(record["ancestry_cluster"])].append(record)
    assignments = assign_clusters(groups, args.seed)
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for cluster, rows in groups.items():
        split = assignments[cluster]
        for record in rows:
            value = dict(record)
            value["admission_record_receipt_sha256"] = value.pop("record_receipt_sha256")
            value["split"] = split
            value["split_seed"] = args.seed
            value["record_receipt_sha256"] = sha256_bytes(canonical_json(value).encode("utf-8"))
            split_rows[split].append(value)
    for split in split_rows:
        split_rows[split].sort(key=lambda row: str(row["record_id"]))

    all_jobs = {name: {row["job_id"] for row in rows} for name, rows in split_rows.items()}
    all_clusters = {name: {row["ancestry_cluster"] for row in rows} for name, rows in split_rows.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if all_jobs[left] & all_jobs[right] or all_clusters[left] & all_clusters[right]:
            raise MutationV2ContractError(f"split leakage between {left} and {right}")
    total = len(records)
    heldout = len(split_rows["validation"]) + len(split_rows["test"])
    heldout_ratio = heldout / max(total, 1)
    if len(split_rows["train"]) < args.minimum_train:
        raise MutationV2ContractError(
            f"training floor not met: {len(split_rows['train'])} < {args.minimum_train}"
        )
    if heldout_ratio < args.minimum_heldout_ratio:
        raise MutationV2ContractError(
            f"held-out ratio not met: {heldout_ratio:.6f} < {args.minimum_heldout_ratio:.6f}"
        )

    outputs: dict[str, dict[str, Any]] = {}
    for split, rows in split_rows.items():
        path = args.output_dir / f"{split}.jsonl"
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        atomic_write_text(path, text)
        outputs[split] = {
            "path": str(path.resolve()),
            "sha256": sha256_bytes(text.encode("utf-8")),
            "records": len(rows),
            "unique_jobs": len(all_jobs[split]),
            "ancestry_clusters": len(all_clusters[split]),
        }
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationSplitReceiptV2",
        "created_utc": now_utc(),
        "status": "ANCESTRY_DISJOINT_SPLITS_READY_FOR_TOKENIZATION",
        "partial_corpus_label": admission.get("partial_corpus_label"),
        "seed": args.seed,
        "input": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "admission_receipt": str(args.admission_receipt.resolve()),
        "admission_receipt_sha256": sha256_file(args.admission_receipt),
        "total_records": total,
        "unique_jobs": len(seen_jobs),
        "total_ancestry_clusters": len(groups),
        "heldout_ratio": heldout_ratio,
        "minimum_heldout_ratio": args.minimum_heldout_ratio,
        "minimum_train": args.minimum_train,
        "cross_split_job_overlap": 0,
        "cross_split_ancestry_overlap": 0,
        "outputs": outputs,
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    receipt_path = args.output_dir / "split_receipt.json"
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
