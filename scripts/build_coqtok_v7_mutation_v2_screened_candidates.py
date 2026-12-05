#!/usr/bin/env python3
"""Close Mutation V2 screen receipts into an immutable certification manifest."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import MutationV2ContractError, validate_candidate_v2


DEFAULT_ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2\04_screen")
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\04_screen\screen_killed_candidates_v2.jsonl")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_hash_receipt(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"{field} mismatch")


def validate_stream(stream: dict[str, Any]) -> None:
    blob = Path(str(stream.get("blob", "")))
    if not blob.is_file() or sha256_file(blob) != stream.get("retained_sha256"):
        raise MutationV2ContractError(f"screen log blob mismatch: {blob}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    receipts = sorted(args.screen_root.glob("*/receipt.json"))
    if not receipts:
        raise MutationV2ContractError(f"no completed repo screen receipts under {args.screen_root}")
    selected: dict[str, dict[str, Any]] = {}
    repo_evidence: list[dict[str, Any]] = []
    total_rows = 0
    for receipt_path in receipts:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        validate_hash_receipt(receipt, "receipt_sha256")
        if receipt.get("mode") != "screen" or receipt.get("status") != "COMPLETE_NOT_TRAINING_ADMITTED":
            raise MutationV2ContractError(f"repo screen receipt is not closed: {receipt_path}")
        rows_path = Path(str(receipt.get("output", "")))
        if not rows_path.is_file() or sha256_file(rows_path) != receipt.get("output_sha256"):
            raise MutationV2ContractError(f"repo screen output hash mismatch: {rows_path}")
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != int(receipt.get("completed_rows", -1)) or len(rows) != int(receipt.get("expected_rows", -2)):
            raise MutationV2ContractError(f"repo screen row closure mismatch: {receipt_path}")
        repo_selected = 0
        for row in rows:
            validate_hash_receipt(row, "screen_receipt_sha256")
            if row.get("schema") != "CoQTokV7MutationScreenV2":
                raise MutationV2ContractError("wrong screen row schema")
            if row.get("execution_admitted") is not False or row.get("training_admitted") is not False:
                raise MutationV2ContractError("screen row illegally self-admits")
            phase = row.get("phase") or {}
            validate_stream(phase.get("stdout") or {})
            validate_stream(phase.get("stderr") or {})
            candidate = row.get("candidate") or {}
            validate_candidate_v2(candidate)
            is_selected = bool(row.get("screen_selected"))
            if is_selected != (row.get("status") == "SCREEN_KILLED_CANDIDATE"):
                raise MutationV2ContractError("screen selection/status mismatch")
            if not is_selected:
                continue
            job_id = str(candidate["job_id"])
            if job_id in selected:
                raise MutationV2ContractError(f"duplicate screened job id: {job_id}")
            selected[job_id] = candidate
            repo_selected += 1
        if repo_selected != int(receipt.get("screen_selected", -1)):
            raise MutationV2ContractError(f"repo selected count mismatch: {receipt_path}")
        total_rows += len(rows)
        repo_evidence.append({
            "repo": receipt_path.parent.name,
            "receipt": str(receipt_path.resolve()),
            "receipt_sha256": sha256_file(receipt_path),
            "rows": len(rows),
            "screen_selected": repo_selected,
        })

    if not selected:
        raise MutationV2ContractError("screen closed with zero killed candidates")
    text = "".join(
        json.dumps(selected[job_id], ensure_ascii=False, sort_keys=True) + "\n"
        for job_id in sorted(selected)
    )
    atomic_write_text(args.output, text)
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationScreenManifestReceiptV2",
        "created_utc": now_utc(),
        "status": "SCREEN_KILLED_NOT_EXECUTION_OR_TRAINING_ADMITTED",
        "screen_root": str(args.screen_root.resolve()),
        "repos": repo_evidence,
        "total_screen_rows": total_rows,
        "selected_candidates": len(selected),
        "execution_admitted": 0,
        "training_admitted": 0,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(text.encode("utf-8")),
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    receipt_path = args.output.with_suffix(".receipt.json")
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
