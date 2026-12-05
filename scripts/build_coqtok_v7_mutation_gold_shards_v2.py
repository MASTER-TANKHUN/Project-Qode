#!/usr/bin/env python3
"""Tokenize ancestry-split Mutation V2 repair records into QTok-16k masked shards."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.coqtok_v7 import ANCHOR_END_TOKEN_ID, ANCHOR_START_TOKEN_ID, SPEC_VERSION
from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import MutationV2ContractError
from train.shards import Shard, write_shard
from train.tokenizer_qtok import DEFAULT_DIST, load_qtok


DEFAULT_SPLITS = Path(r"D:\PQode\M2Data\mutation_gold_v2\07_splits")
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\08_qtok16k_shards")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_hash_receipt(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"{field} mismatch")


def encoded_byte_spans(text: str, tokenizer: Any) -> tuple[list[int], list[tuple[int, int]]]:
    ids = [int(token) for token in tokenizer.encode(text)]
    pieces = [tokenizer.encoding.decode_single_token_bytes(token) for token in ids]
    raw = text.encode("utf-8")
    if b"".join(pieces) != raw:
        raise MutationV2ContractError("QTok failed exact UTF-8 reconstruction")
    spans: list[tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    return ids, spans


def validate_segments(record: dict[str, Any]) -> None:
    text = record.get("text")
    segments = record.get("segments") or []
    if not isinstance(text, str) or [item.get("tag") for item in segments] != ["U", "C", "A"]:
        raise MutationV2ContractError("mutation record must contain ordered U/C/A segments")
    cursor = 0
    for item in segments:
        if item.get("char_start") != cursor or text[cursor:item.get("char_end")] != item.get("text"):
            raise MutationV2ContractError("record segment offsets/text mismatch")
        cursor = int(item["char_end"])
    if cursor != len(text):
        raise MutationV2ContractError("record segments do not cover text exactly")
    if [bool(item.get("trainable")) for item in segments] != [False, False, True]:
        raise MutationV2ContractError("Mutation V2 loss policy must be context/context/target")
    if record.get("target_eos_required") is not True:
        raise MutationV2ContractError("Mutation V2 record must require EOS supervision")


def rest_ids_and_mask(record: dict[str, Any], tokenizer: Any, rest_char_start: int) -> tuple[list[int], list[int]]:
    text = record["text"]
    ids, token_spans = encoded_byte_spans(text[rest_char_start:], tokenizer)
    prefix_bytes = len(text[:rest_char_start].encode("utf-8"))
    trainable: list[tuple[int, int]] = []
    for item in record["segments"]:
        if item.get("trainable") is not True or int(item["char_end"]) <= rest_char_start:
            continue
        start = len(text[: int(item["char_start"])].encode("utf-8")) - prefix_bytes
        end = len(text[: int(item["char_end"])].encode("utf-8")) - prefix_bytes
        trainable.append((start, end))
    mask = [int(any(start >= lo and end <= hi for lo, hi in trainable)) for start, end in token_spans]
    return ids, mask


def record_to_rows(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    sequence_length: int,
    continuation_context: int,
    anchor_max_tokens: int,
) -> tuple[list[list[int]], list[list[int]], dict[str, int]]:
    validate_hash_receipt(record, "record_receipt_sha256")
    validate_segments(record)
    user = record["segments"][0]
    user_ids, _ = encoded_byte_spans(user["text"], tokenizer)
    if len(user_ids) > anchor_max_tokens - 2:
        raise MutationV2ContractError(
            f"job {record['job_id']} instruction uses {len(user_ids)} tokens, cap is {anchor_max_tokens - 2}"
        )
    prefix = [int(tokenizer.bos_id), ANCHOR_START_TOKEN_ID, *user_ids, ANCHOR_END_TOKEN_ID]
    prefix_mask = [0] * len(prefix)
    rest_ids, rest_mask = rest_ids_and_mask(record, tokenizer, int(user["char_end"]))
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    cursor = 0
    first = True
    supervised_once = 0
    while first or cursor < len(rest_ids):
        context_start = cursor if first else max(0, cursor - continuation_context)
        context = [] if first else rest_ids[context_start:cursor]
        capacity = sequence_length - len(prefix) - len(context) - 1
        if capacity <= 0:
            raise MutationV2ContractError("continuation context leaves no token capacity")
        end = min(len(rest_ids), cursor + capacity)
        target = rest_ids[cursor:end]
        final = end == len(rest_ids)
        row = [*prefix, *context, *target, int(tokenizer.eos_id)]
        mask = [*prefix_mask, *([0] * len(context)), *rest_mask[cursor:end], int(final)]
        supervised_once += sum(rest_mask[cursor:end]) + int(final)
        padding = sequence_length - len(row)
        row.extend([int(tokenizer.pad_id)] * padding)
        mask.extend([0] * padding)
        rows.append(row)
        masks.append(mask)
        cursor = end
        first = False
    expected = sum(rest_mask) + 1
    if supervised_once != expected or supervised_once <= 1:
        raise MutationV2ContractError("target tokens were not supervised exactly once")
    return rows, masks, {
        "rows": len(rows),
        "instruction_tokens": len(user_ids),
        "supervised_tokens": supervised_once,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--split-receipt", type=Path, default=DEFAULT_SPLITS / "split_receipt.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer-dist", type=Path, default=DEFAULT_DIST)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--continuation-context", type=int, default=512)
    parser.add_argument("--anchor-max-tokens", type=int, default=256)
    parser.add_argument("--max-rows-per-shard", type=int, default=4096)
    args = parser.parse_args()
    if args.sequence_length <= 2 or args.max_rows_per_shard <= 0 or args.continuation_context < 0:
        parser.error("invalid shard dimensions")
    split_receipt = json.loads(args.split_receipt.read_text(encoding="utf-8"))
    validate_hash_receipt(split_receipt, "receipt_sha256")
    if split_receipt.get("status") != "ANCESTRY_DISJOINT_SPLITS_READY_FOR_TOKENIZATION":
        raise MutationV2ContractError("split receipt is not tokenization-ready")
    tokenizer = load_qtok(args.tokenizer_dist)
    if tokenizer.special_tokens.get("<|im_start|>") != ANCHOR_START_TOKEN_ID:
        raise MutationV2ContractError("QTok anchor-start id drift")
    if tokenizer.special_tokens.get("<|im_end|>") != ANCHOR_END_TOKEN_ID:
        raise MutationV2ContractError("QTok anchor-end id drift")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("mutation_v2_*.*")):
        raise MutationV2ContractError(f"refusing to overwrite existing shard artifacts in {args.out}")

    split_outputs: dict[str, Any] = {}
    total_records = total_rows = total_supervised = 0
    for split in ("train", "validation", "test"):
        source = args.splits_dir / f"{split}.jsonl"
        expected = (split_receipt.get("outputs") or {}).get(split) or {}
        if not source.is_file() or sha256_file(source) != expected.get("sha256"):
            raise MutationV2ContractError(f"split source hash mismatch: {source}")
        records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
        if len(records) != int(expected.get("records", -1)):
            raise MutationV2ContractError(f"split record closure mismatch: {split}")
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        stats: list[dict[str, int]] = []
        for record in records:
            record_rows, record_masks, record_stats = record_to_rows(
                record,
                tokenizer,
                sequence_length=args.sequence_length,
                continuation_context=args.continuation_context,
                anchor_max_tokens=args.anchor_max_tokens,
            )
            rows.extend(record_rows)
            masks.extend(record_masks)
            stats.append(record_stats)
        headers: list[dict[str, Any]] = []
        rows_array = np.asarray(rows, dtype=np.uint16) if rows else np.empty((0, args.sequence_length), dtype=np.uint16)
        masks_array = np.asarray(masks, dtype=np.uint8) if masks else np.empty((0, args.sequence_length), dtype=np.uint8)
        pack_config = {
            "schema": "CoQTokV7MutationGoldShardV2",
            "spec_version": SPEC_VERSION,
            "partial_corpus_label": split_receipt.get("partial_corpus_label"),
            "split_receipt_sha256": sha256_file(args.split_receipt),
            "source_sha256": sha256_file(source),
            "framing": "BOS+IM_START+[U]+IM_END+[C]+[A]+EOS+masked_PAD",
            "loss_mask": "1=verified [A] repair target or final EOS; 0=instruction/context/padding",
            "continuation_context": args.continuation_context,
            "anchor_max_tokens": args.anchor_max_tokens,
            "anchor_start_token_id": ANCHOR_START_TOKEN_ID,
            "anchor_end_token_id": ANCHOR_END_TOKEN_ID,
        }
        for shard_index, start in enumerate(range(0, len(rows), args.max_rows_per_shard)):
            end = min(len(rows), start + args.max_rows_per_shard)
            path = args.out / f"mutation_v2_{split}_{shard_index:04d}"
            header = write_shard(
                rows_array[start:end],
                path,
                split=split,
                sequence_length=args.sequence_length,
                vocab_size=tokenizer.vocab_size,
                tokenizer_id=tokenizer.tokenizer_id,
                tokenizer_revision=tokenizer.tokenizer_revision,
                tokenizer_artifact_sha256=tokenizer.artifact_sha256,
                pack_config=pack_config,
                loss_masks=masks_array[start:end],
            )
            shard = Shard(path)
            try:
                if not shard.verify():
                    raise MutationV2ContractError(f"shard verification failed: {path}")
            finally:
                shard.close()
            headers.append(asdict(header))
        supervised = int(masks_array.sum())
        split_outputs[split] = {
            "source": str(source.resolve()),
            "source_sha256": sha256_file(source),
            "records": len(records),
            "unique_jobs": len({record["job_id"] for record in records}),
            "rows": len(rows),
            "supervised_tokens": supervised,
            "masked_or_padding_tokens": len(rows) * args.sequence_length - supervised,
            "records_requiring_continuation": sum(item["rows"] > 1 for item in stats),
            "instruction_tokens_max": max((item["instruction_tokens"] for item in stats), default=0),
            "shards": headers,
        }
        total_records += len(records)
        total_rows += len(rows)
        total_supervised += supervised
    if total_records != int(split_receipt.get("total_records", -1)):
        raise MutationV2ContractError("shard source records do not close to split receipt")
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationGoldShardReceiptV2",
        "created_utc": now_utc(),
        "status": "QTOK16K_MUTATION_GOLD_SHARDS_COMPLETE",
        "partial_corpus_label": split_receipt.get("partial_corpus_label"),
        "spec_version": SPEC_VERSION,
        "split_receipt": str(args.split_receipt.resolve()),
        "split_receipt_sha256": sha256_file(args.split_receipt),
        "tokenizer": tokenizer.identity(),
        "sequence_length": args.sequence_length,
        "continuation_context": args.continuation_context,
        "anchor_max_tokens": args.anchor_max_tokens,
        "records": total_records,
        "rows": total_rows,
        "supervised_tokens": total_supervised,
        "splits": split_outputs,
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    receipt_path = args.out / "shard_receipt.json"
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
