#!/usr/bin/env python3
"""Fail-closed final audit for PARTIAL_4096 mutation records and QTok shards."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_coqtok_v7_mutation_gold_shards_v2 import record_to_rows
from scripts.build_coqtok_v7_mutation_partial4096_records import (
    DEFAULT_LEDGER,
    PARTIAL_LABEL,
    TOTAL_TARGET,
    V1_TARGET,
    V2_TARGET,
    evidence_job_id,
    load_v1_gold,
    load_v2_gold,
    select_evidence,
    semantic_key,
)
from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.shards import Shard
from train.tokenizer_qtok import DEFAULT_DIST, load_qtok


DEFAULT_ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2\target4096")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_payload_hash(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise ValueError(f"{field} mismatch")


def validate_segments(record: dict[str, Any]) -> None:
    text = record.get("text")
    segments = record.get("segments") or []
    if not isinstance(text, str) or [segment.get("tag") for segment in segments] != ["U", "C", "A"]:
        raise ValueError("record does not contain ordered U/C/A segments")
    cursor = 0
    for segment in segments:
        start = int(segment.get("char_start", -1))
        end = int(segment.get("char_end", -1))
        if start != cursor or text[start:end] != segment.get("text"):
            raise ValueError("record segment text/offset closure mismatch")
        cursor = end
    if cursor != len(text) or [bool(segment.get("trainable")) for segment in segments] != [False, False, True]:
        raise ValueError("record loss policy differs from context/context/target")
    if record.get("target_eos_required") is not True:
        raise ValueError("record does not require EOS supervision")


def selection_stage(root: Path, ledger: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    receipt_path = root / "05_certification" / "selection_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_payload_hash(receipt, "receipt_sha256")
    if (
        receipt.get("status") != "PARTIAL_4096_EXECUTION_EVIDENCE_SELECTED"
        or receipt.get("partial_corpus_label") != PARTIAL_LABEL
    ):
        raise ValueError("selection receipt is not PARTIAL_4096-ready")
    output = Path(str(receipt.get("output", "")))
    if not output.is_file() or sha256_file(output) != receipt.get("output_sha256"):
        raise ValueError("selection output hash mismatch")
    rows = read_jsonl(output)
    jobs: set[str] = set()
    sites: set[str] = set()
    counts: Counter[str] = Counter()
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        validate_payload_hash(row, "selection_row_sha256")
        if row.get("schema") != "CoQTokV7MutationPartial4096SelectionRowV1":
            raise ValueError("wrong selection-row schema")
        job_id = str(row.get("job_id", ""))
        site = str(row.get("semantic_site_key_sha256", ""))
        if not job_id or job_id in jobs or not site or site in sites:
            raise ValueError("selection job or semantic-site dedup failed")
        jobs.add(job_id)
        sites.add(site)
        counts[str(row.get("evidence_generation"))] += 1
        selected[job_id] = row
    if len(rows) != TOTAL_TARGET or counts != Counter({"V1": V1_TARGET, "V2": V2_TARGET}):
        raise ValueError(f"selection count closure failed: rows={len(rows)} counts={dict(counts)}")

    # Re-open every canonical source receipt, phase-log blob, and execution row.
    # This proves that the compact selection index still points at the exact
    # evidence which originally granted admission.
    v1 = load_v1_gold(ledger)
    v2, _ = load_v2_gold(root / "batches")
    expected = select_evidence(v1, v2)
    expected_map = {evidence_job_id(item): item for item in expected}
    if set(expected_map) != jobs:
        raise ValueError("selection jobs differ from deterministic source reconstruction")
    for job_id, item in expected_map.items():
        row = selected[job_id]
        expected_site = sha256_bytes(canonical_json(semantic_key(item.row)).encode("utf-8"))
        if (
            row.get("evidence_generation") != item.generation
            or row.get("semantic_site_key_sha256") != expected_site
            or row.get("execution_receipt_sha256") != item.row.get("execution_receipt_sha256")
            or row.get("source_output_sha256") != item.source_output_sha256
            or row.get("source_receipt_sha256") != item.source_receipt_sha256
        ):
            raise ValueError(f"selection evidence drift for {job_id}")
    return receipt, selected


def records_stage(
    root: Path,
    selection: dict[str, dict[str, Any]],
    registry_path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    receipt_path = root / "06_training_records" / "admission_receipt.json"
    records_path = root / "06_training_records" / "records.jsonl"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_payload_hash(receipt, "receipt_sha256")
    if (
        receipt.get("status") != "PARTIAL_4096_TRAINING_RECORDS_ADMITTED_AWAITING_ANCESTRY_SPLIT"
        or receipt.get("partial_corpus_label") != PARTIAL_LABEL
    ):
        raise ValueError("training admission is not PARTIAL_4096-ready")
    if not records_path.is_file() or sha256_file(records_path) != receipt.get("output_sha256"):
        raise ValueError("training records hash mismatch")
    if receipt.get("protected_registry_sha256") != sha256_file(registry_path):
        raise ValueError("protected-eval registry drift")
    records = read_jsonl(records_path)
    by_job: dict[str, dict[str, Any]] = {}
    sites: set[str] = set()
    counts: Counter[str] = Counter()
    for record in records:
        validate_payload_hash(record, "record_receipt_sha256")
        validate_segments(record)
        if (
            record.get("schema") != "CoQTokV7MutationTrainingRecordV2"
            or record.get("partial_corpus_label") != PARTIAL_LABEL
            or record.get("execution_admitted") is not True
            or record.get("training_admitted") is not True
            or (record.get("protected_eval") or {}).get("blocked") is not False
        ):
            raise ValueError("non-admitted or protected-blocked training record")
        job_id = str(record.get("job_id", ""))
        site = str(record.get("semantic_site_key_sha256", ""))
        if not job_id or job_id in by_job or not site or site in sites:
            raise ValueError("training record job or semantic-site dedup failed")
        if job_id not in selection:
            raise ValueError(f"training record lacks selected evidence: {job_id}")
        selected = selection[job_id]
        generation = str(record.get("evidence_generation"))
        verification = record.get("repair_verification") or {}
        if (
            generation != selected.get("evidence_generation")
            or site != selected.get("semantic_site_key_sha256")
            or record.get("execution_receipt_sha256") != selected.get("execution_receipt_sha256")
            or record.get("source_execution_output_sha256") != selected.get("source_output_sha256")
            or record.get("source_execution_receipt_sha256") != selected.get("source_receipt_sha256")
            or verification.get("reverse_edits_apply_exactly") is not True
            or verification.get("original_compiles") is not True
            or int(verification.get("target_passed_certified_phases", -1)) != 2
            or int(verification.get("mutant_failed_certified_phases", -1)) != 2
        ):
            raise ValueError(f"training record evidence closure failed: {job_id}")
        if generation == "V1":
            if verification.get("canonical_execution_generation") != "V1_HARD_SANDBOX_ABCD":
                raise ValueError("V1 record mislabels its evidence generation")
        elif generation == "V2":
            if (
                verification.get("canonical_execution_generation") != "V2_FRESH_CONTAINER_ABCD"
                or int(verification.get("target_passed_fresh_phases", -1)) != 2
                or int(verification.get("fresh_container_phases", -1)) != 4
            ):
                raise ValueError("V2 record lacks fresh-container A/B/C/D evidence")
        else:
            raise ValueError(f"unknown evidence generation: {generation}")
        by_job[job_id] = record
        sites.add(site)
        counts[generation] += 1
    if set(by_job) != set(selection) or len(records) != TOTAL_TARGET:
        raise ValueError("training records do not close to selected jobs")
    if counts != Counter({"V1": V1_TARGET, "V2": V2_TARGET}):
        raise ValueError("training record generation counts drift")
    if (
        int(receipt.get("training_records", -1)) != TOTAL_TARGET
        or int(receipt.get("unique_training_jobs", -1)) != TOTAL_TARGET
        or int(receipt.get("unique_semantic_sites", -1)) != TOTAL_TARGET
        or int(receipt.get("blocked_records", -1)) != 0
    ):
        raise ValueError("training admission receipt count closure failed")
    return receipt, by_job


def split_stage(
    root: Path,
    admitted: dict[str, dict[str, Any]],
    *,
    minimum_train: int,
    minimum_heldout_ratio: float,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    receipt_path = root / "07_splits" / "split_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_payload_hash(receipt, "receipt_sha256")
    if (
        receipt.get("status") != "ANCESTRY_DISJOINT_SPLITS_READY_FOR_TOKENIZATION"
        or receipt.get("partial_corpus_label") != PARTIAL_LABEL
        or int(receipt.get("total_records", -1)) != TOTAL_TARGET
        or int(receipt.get("unique_jobs", -1)) != TOTAL_TARGET
        or int(receipt.get("cross_split_job_overlap", -1)) != 0
        or int(receipt.get("cross_split_ancestry_overlap", -1)) != 0
    ):
        raise ValueError("split receipt closure failed")
    if float(receipt.get("heldout_ratio", -1)) < minimum_heldout_ratio:
        raise ValueError("held-out ratio floor not met")
    outputs = receipt.get("outputs") or {}
    if int((outputs.get("train") or {}).get("unique_jobs", -1)) < minimum_train:
        raise ValueError("training split floor not met")
    split_rows: dict[str, list[dict[str, Any]]] = {}
    jobs: dict[str, set[str]] = {}
    clusters: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        info = outputs.get(split) or {}
        path = Path(str(info.get("path", "")))
        if not path.is_file() or sha256_file(path) != info.get("sha256"):
            raise ValueError(f"split file hash mismatch: {split}")
        rows = read_jsonl(path)
        if len(rows) != int(info.get("records", -1)):
            raise ValueError(f"split row count mismatch: {split}")
        for row in rows:
            validate_payload_hash(row, "record_receipt_sha256")
            validate_segments(row)
            if row.get("split") != split or row.get("job_id") not in admitted:
                raise ValueError(f"invalid split row: {split}")
            source = dict(row)
            source.pop("record_receipt_sha256", None)
            source.pop("split_seed", None)
            source["record_receipt_sha256"] = source.pop("admission_record_receipt_sha256")
            source.pop("split", None)
            if source != admitted[str(row["job_id"])]:
                raise ValueError(f"split row differs from admitted record: {row['job_id']}")
        split_rows[split] = rows
        jobs[split] = {str(row["job_id"]) for row in rows}
        clusters[split] = {str(row["ancestry_cluster"]) for row in rows}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if jobs[left] & jobs[right] or clusters[left] & clusters[right]:
            raise ValueError(f"independent split leakage detected: {left}/{right}")
    if set().union(*jobs.values()) != set(admitted):
        raise ValueError("split union differs from admitted jobs")
    return receipt, split_rows


def shard_stage(
    root: Path,
    split_receipt: dict[str, Any],
    split_rows: dict[str, list[dict[str, Any]]],
    tokenizer_dist: Path,
    *,
    expected_sequence_length: int,
) -> dict[str, Any]:
    receipt_path = root / "08_qtok16k_shards" / "shard_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_payload_hash(receipt, "receipt_sha256")
    tokenizer = load_qtok(tokenizer_dist)
    identity = receipt.get("tokenizer") or {}
    if (
        receipt.get("status") != "QTOK16K_MUTATION_GOLD_SHARDS_COMPLETE"
        or receipt.get("partial_corpus_label") != PARTIAL_LABEL
        or int(receipt.get("records", -1)) != TOTAL_TARGET
        or int(receipt.get("sequence_length", -1)) != expected_sequence_length
        or identity != tokenizer.identity()
    ):
        raise ValueError("QTok-16k shard receipt identity/count closure failed")
    expected_split_hash = sha256_file(root / "07_splits" / "split_receipt.json")
    if receipt.get("split_receipt_sha256") != expected_split_hash:
        raise ValueError("shards do not bind the audited split receipt")
    sequence_length = int(receipt["sequence_length"])
    continuation_context = int(receipt["continuation_context"])
    anchor_max_tokens = int(receipt.get("anchor_max_tokens", -1))
    if anchor_max_tokens <= 2:
        raise ValueError("invalid shard anchor token cap")
    verified_shards = 0
    total_rows = 0
    total_supervised = 0
    for split in ("train", "validation", "test"):
        split_info = (receipt.get("splits") or {}).get(split) or {}
        source_info = (split_receipt.get("outputs") or {}).get(split) or {}
        if split_info.get("source_sha256") != source_info.get("sha256"):
            raise ValueError(f"shard source hash mismatch: {split}")
        actual: list[tuple[np.ndarray, np.ndarray]] = []
        for header in split_info.get("shards") or []:
            path = root / "08_qtok16k_shards" / str(header["name"])
            shard = Shard(path)
            try:
                if not shard.verify() or shard.header.to_dict() != header:
                    raise ValueError(f"shard/header verification failed: {path}")
                if (
                    shard.header.split != split
                    or shard.header.tokenizer_id != "QTok-16k"
                    or shard.header.tokenizer_revision != "V2"
                    or shard.header.vocab_size != 16_384
                    or shard.header.loss_mask_sha256 is None
                    or int(shard.header.loss_mask_true_tokens or 0) <= 0
                ):
                    raise ValueError(f"shard binding/loss-mask policy failed: {path}")
                for index in range(len(shard)):
                    actual.append((shard[index], shard.get_loss_mask(index).astype(np.uint8)))
            finally:
                shard.close()
            verified_shards += 1
        expected_rows: list[list[int]] = []
        expected_masks: list[list[int]] = []
        for record in split_rows[split]:
            rows, masks, _ = record_to_rows(
                record,
                tokenizer,
                sequence_length=sequence_length,
                continuation_context=continuation_context,
                anchor_max_tokens=anchor_max_tokens,
            )
            expected_rows.extend(rows)
            expected_masks.extend(masks)
        if len(actual) != len(expected_rows) or len(actual) != int(split_info.get("rows", -1)):
            raise ValueError(f"shard row closure mismatch: {split}")
        for index, ((tokens, mask), expected_tokens, expected_mask) in enumerate(
            zip(actual, expected_rows, expected_masks)
        ):
            if not np.array_equal(tokens, np.asarray(expected_tokens, dtype=np.int64)):
                raise ValueError(f"shard token drift: {split} row {index}")
            if not np.array_equal(mask, np.asarray(expected_mask, dtype=np.uint8)):
                raise ValueError(f"shard loss-mask drift: {split} row {index}")
        supervised = sum(sum(mask) for mask in expected_masks)
        if supervised != int(split_info.get("supervised_tokens", -1)):
            raise ValueError(f"supervised-token closure mismatch: {split}")
        total_rows += len(expected_rows)
        total_supervised += supervised
    if total_rows != int(receipt.get("rows", -1)) or total_supervised != int(receipt.get("supervised_tokens", -1)):
        raise ValueError("aggregate shard row/supervised-token closure failed")
    return {
        "receipt": str(receipt_path.resolve()),
        "receipt_sha256": sha256_file(receipt_path),
        "verified_shards": verified_shards,
        "records": receipt["records"],
        "rows": total_rows,
        "supervised_tokens": total_supervised,
        "tokenizer": identity,
        "sequence_length": sequence_length,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--v1-ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--tokenizer-dist", type=Path, default=DEFAULT_DIST)
    parser.add_argument("--protected-registry", type=Path, default=ROOT / "configs" / "protected_eval_registry.yaml")
    parser.add_argument("--minimum-train", type=int, default=3_500)
    parser.add_argument("--minimum-heldout-ratio", type=float, default=0.10)
    parser.add_argument("--expected-sequence-length", type=int, default=2_048)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.root / "09_audits" / "final_partial4096_audit.json"
    errors: list[str] = []
    facts: dict[str, Any] = {}
    selection: dict[str, dict[str, Any]] = {}
    admitted: dict[str, dict[str, Any]] = {}
    split_receipt: dict[str, Any] = {}
    split_rows: dict[str, list[dict[str, Any]]] = {}

    try:
        selection_receipt, selection = selection_stage(args.root, args.v1_ledger)
        facts["selection"] = {
            "receipt": str((args.root / "05_certification" / "selection_receipt.json").resolve()),
            "receipt_sha256": sha256_file(args.root / "05_certification" / "selection_receipt.json"),
            "selected_jobs": len(selection),
            "available_v2_gold": selection_receipt.get("available_v2_gold"),
            "selected_by_generation": selection_receipt.get("selected_by_generation"),
            "selected_v2_by_batch": selection_receipt.get("selected_v2_by_batch"),
        }
    except Exception as exc:
        errors.append(f"selection/evidence: {exc}")

    try:
        admission, admitted = records_stage(args.root, selection, args.protected_registry)
        facts["training_records"] = {
            "receipt_sha256": sha256_file(args.root / "06_training_records" / "admission_receipt.json"),
            "records": len(admitted),
            "records_by_generation": admission.get("records_by_generation"),
            "blocked_records": admission.get("blocked_records"),
            "protected_findings_nonblocking": admission.get("protected_findings_nonblocking"),
        }
    except Exception as exc:
        errors.append(f"training records/protected eval: {exc}")

    try:
        split_receipt, split_rows = split_stage(
            args.root,
            admitted,
            minimum_train=args.minimum_train,
            minimum_heldout_ratio=args.minimum_heldout_ratio,
        )
        facts["splits"] = {
            "receipt_sha256": sha256_file(args.root / "07_splits" / "split_receipt.json"),
            "heldout_ratio": split_receipt.get("heldout_ratio"),
            "outputs": split_receipt.get("outputs"),
            "cross_split_job_overlap": split_receipt.get("cross_split_job_overlap"),
            "cross_split_ancestry_overlap": split_receipt.get("cross_split_ancestry_overlap"),
        }
    except Exception as exc:
        errors.append(f"ancestry-disjoint split: {exc}")

    try:
        facts["shards"] = shard_stage(
            args.root,
            split_receipt,
            split_rows,
            args.tokenizer_dist,
            expected_sequence_length=args.expected_sequence_length,
        )
    except Exception as exc:
        errors.append(f"QTok-16k shards: {exc}")

    report: dict[str, Any] = {
        "schema": "CoQTokV7MutationPartial4096FinalAuditV1",
        "created_utc": now_utc(),
        "status": "PASS_PARTIAL_4096_MUTATION_QTOK16K_READY" if not errors else "FAIL_NOT_READY",
        "partial_corpus_label": PARTIAL_LABEL,
        "not_full_v7": True,
        "definition_of_done": {
            "total_execution_admitted_pairs": TOTAL_TARGET,
            "v1_canonical_pairs": V1_TARGET,
            "v2_fresh_container_pairs": V2_TARGET,
            "minimum_train": args.minimum_train,
            "minimum_heldout_ratio": args.minimum_heldout_ratio,
            "tokenizer_id": "QTok-16k",
            "tokenizer_vocab_size": 16_384,
            "sequence_length": args.expected_sequence_length,
        },
        "facts": facts,
        "errors": errors,
        "error_count": len(errors),
    }
    report["receipt_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    atomic_write_text(output, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
