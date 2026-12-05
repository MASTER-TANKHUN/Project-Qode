#!/usr/bin/env python3
r"""Build loss-masked, instruction-anchored CoQTok-v7 overlay shards.

The ordinary 553M-token QTok shards are frozen pretraining text and contain no
``<|im_start|>/<|im_end|>`` ids.  Section 15 of the v7 spec also makes
mutation+tests a primary data axis.  This builder closes both gaps without
repacking the base corpus:

* it accepts only ``EXECUTION_GATED_V2`` PQR records whose final feedback and
  admission cases all passed;
* the ``[U]`` problem statement is delimited by QTok ids 11/12 so anchored
  local attention sees a real semantic instruction (all admitted ``[U]``
  segments fit the frozen 256-token cap);
* PQR's trainable/environment mask is preserved at token granularity, so failed
  attempts and harness observations remain context but never become targets;
* records longer than 2,048 tokens become independent windows. Continuations
  repeat the instruction and recent context as mask-zero input, while every
  original target token is supervised exactly once;
* each window occupies one row and pads only at its tail. This wastes some
  compute but guarantees an instruction marker is never stranded in a previous
  packed row.

The default overlay receives 5% of training rows.  That coefficient is an
explicit conservative engineering choice, not a number claimed by v7: the
current grounded supply is 1,000 trajectories, so a larger share would still
increase repetition rather than information until more unique jobs are admitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_pipeline.pqr.tokenization import validate_record_spans  # noqa: E402
from model.coqtok_v7 import (  # noqa: E402
    ANCHOR_END_TOKEN_ID,
    ANCHOR_START_TOKEN_ID,
    SPEC_VERSION,
)
from train.coqtok_v7_data import GROUNDED_OVERLAY_SCHEMA  # noqa: E402
from train.shards import Shard, ShardSet, write_shard  # noqa: E402
from train.tokenizer_qtok import DEFAULT_DIST, load_qtok  # noqa: E402


DEFAULT_SOURCE = REPO / "md for extra m2" / "PQR-Code" / "PQR-Train.production.execution-gated.v2.jsonl"
DEFAULT_SOURCE_RECEIPT = REPO / "md for extra m2" / "PQR-Code" / "PQR_PRODUCTION_EXECUTION_GATED_V2_RECEIPT.json"
DEFAULT_BASE = Path(r"D:\PQode\M2Data\work\M2_SHARDS_q40m_2048")
DEFAULT_OUT = Path(r"D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048")
SCHEMA = GROUNDED_OVERLAY_SCHEMA


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _all_cases_passed(result: dict[str, Any]) -> bool:
    cases = result.get("cases") or []
    return bool(cases) and all(case.get("passed") is True for case in cases)


def validate_grounded_record(record: dict[str, Any]) -> None:
    validate_record_spans(record)
    meta = record.get("artifact_meta") or {}
    execution = record.get("execution") or {}
    calibration = record.get("calibration") or {}
    if meta.get("quality_tier") != "EXECUTION_GATED_V2":
        raise ValueError("record is not EXECUTION_GATED_V2")
    if meta.get("execution_grounded") is not True:
        raise ValueError("record does not assert execution_grounded=true")
    if meta.get("mode") not in {"TRACE", "REPAIR"}:
        raise ValueError(f"unsupported grounded mode {meta.get('mode')!r}")
    if calibration.get("harness_verdict") != "ACCEPTED":
        raise ValueError("final harness verdict is not ACCEPTED")
    for split in ("feedback", "admission"):
        result = execution.get(split) or {}
        if result.get("verdict") != "ACCEPTED" or not _all_cases_passed(result):
            raise ValueError(f"{split} split is not an all-cases ACCEPTED result")
    if meta["mode"] == "REPAIR":
        initial = calibration.get("initial_harness_verdict")
        if initial not in {"WRONG_ANSWER", "RUNTIME_ERROR"}:
            raise ValueError("repair record lacks a reproducible failing initial verdict")

    user = [segment for segment in record["segments"] if segment.get("tag") == "U"]
    if len(user) != 1 or user[0]["char_start"] != 0:
        raise ValueError("record must begin with exactly one [U] instruction segment")
    if user[0].get("trainable") is not True:
        raise ValueError("the admitted PQR loss policy unexpectedly masks [U]")


def _encoded_byte_spans(text: str, tokenizer: Any) -> tuple[list[int], list[tuple[int, int]]]:
    ids = [int(token) for token in tokenizer.encode(text)]
    pieces = [tokenizer.encoding.decode_single_token_bytes(token) for token in ids]
    raw = text.encode("utf-8")
    if b"".join(pieces) != raw:
        raise ValueError("QTok encoding failed exact UTF-8 reconstruction")
    spans: list[tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    return ids, spans


def _rest_ids_and_mask(
    record: dict[str, Any], tokenizer: Any, rest_char_start: int
) -> tuple[list[int], list[int]]:
    text = record["text"]
    rest = text[rest_char_start:]
    ids, token_spans = _encoded_byte_spans(rest, tokenizer)
    rest_prefix_bytes = len(text[:rest_char_start].encode("utf-8"))
    trainable_spans: list[tuple[int, int]] = []
    for segment in record["segments"]:
        if segment.get("trainable") is not True or segment["char_end"] <= rest_char_start:
            continue
        start = len(text[: segment["char_start"]].encode("utf-8")) - rest_prefix_bytes
        end = len(text[: segment["char_end"]].encode("utf-8")) - rest_prefix_bytes
        trainable_spans.append((start, end))
    mask = [
        int(end > start and any(start >= lo and end <= hi for lo, hi in trainable_spans))
        for start, end in token_spans
    ]
    return ids, mask


def record_to_rows(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    sequence_length: int = 2048,
    continuation_context: int = 768,
    anchor_max_tokens: int = 256,
) -> tuple[list[list[int]], list[list[int]], dict[str, int]]:
    """Convert one admitted record into full rows plus token-target masks."""
    validate_grounded_record(record)
    user = next(segment for segment in record["segments"] if segment["tag"] == "U")
    user_ids, _ = _encoded_byte_spans(user["text"], tokenizer)
    if len(user_ids) > anchor_max_tokens - 2:
        raise ValueError(
            f"[U] uses {len(user_ids)} tokens, exceeding anchor payload cap "
            f"{anchor_max_tokens - 2}"
        )
    prefix = [
        int(tokenizer.bos_id),
        ANCHOR_START_TOKEN_ID,
        *user_ids,
        ANCHOR_END_TOKEN_ID,
    ]
    # A shard mask describes whether the token at that exact position may be a
    # *target*.  Position zero is BOS and disappears when the loader shifts
    # ``row[1:]`` into labels, so counting it as supervised made the build
    # receipt one token too high for every first window.  IM_START, [U], and
    # IM_END are genuine next-token targets; BOS is context only.
    prefix_mask = [0, *([1] * (len(prefix) - 1))]
    rest_ids, rest_mask = _rest_ids_and_mask(record, tokenizer, user["char_end"])
    if continuation_context < 0:
        raise ValueError("continuation_context cannot be negative")
    if len(prefix) + min(continuation_context, len(rest_ids)) + 2 >= sequence_length:
        raise ValueError("instruction plus continuation context leaves no target capacity")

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
            raise AssertionError("window construction produced no target capacity")
        end = min(len(rest_ids), cursor + capacity)
        target = rest_ids[cursor:end]
        final = end == len(rest_ids)
        row = [*prefix, *context, *target, int(tokenizer.eos_id)]
        mask = [
            *(prefix_mask if first else [0] * len(prefix)),
            *([0] * len(context)),
            *rest_mask[cursor:end],
            int(final),
        ]
        supervised_once += sum(rest_mask[cursor:end])
        padding = sequence_length - len(row)
        row.extend([int(tokenizer.pad_id)] * padding)
        mask.extend([0] * padding)
        rows.append(row)
        masks.append(mask)
        cursor = end
        first = False
    expected_supervised = len(user_ids) + 2 + sum(rest_mask) + 1
    # start + U + end are trained on the first row; EOS only on the final.
    actual_supervised = sum(sum(mask) for mask in masks)
    if actual_supervised != expected_supervised:
        raise AssertionError(
            f"target coverage drift: {actual_supervised} != {expected_supervised}"
        )
    return rows, masks, {
        "instruction_tokens": len(user_ids),
        "rest_tokens": len(rest_ids),
        "source_trainable_rest_tokens": sum(rest_mask),
        "rows": len(rows),
        "supervised_tokens": actual_supervised,
        "masked_or_padding_tokens": len(rows) * sequence_length - actual_supervised,
    }


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                validate_grounded_record(record)
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            record_id = record.get("record_id")
            if not isinstance(record_id, str) or not record_id:
                raise ValueError(f"{path}:{line_number}: missing record_id")
            if record_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate record_id {record_id}")
            seen.add(record_id)
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def _selection_indices(unique_rows: int, target_rows: int, seed: int) -> tuple[list[int], Counter[int]]:
    if target_rows < unique_rows:
        raise ValueError(
            f"target_rows={target_rows} is below unique_rows={unique_rows}; refusing to drop "
            "execution-grounded windows"
        )
    selected: list[int] = []
    epoch = 0
    while len(selected) < target_rows:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
        order = rng.permutation(unique_rows).tolist()
        selected.extend(int(index) for index in order[: target_rows - len(selected)])
        epoch += 1
    return selected, Counter(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-receipt", type=Path, default=DEFAULT_SOURCE_RECEIPT)
    parser.add_argument("--base-shards", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokenizer-dist", type=Path, default=DEFAULT_DIST)
    parser.add_argument("--target-row-share", type=float, default=0.05)
    parser.add_argument("--target-rows", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--continuation-context", type=int, default=768)
    parser.add_argument("--max-rows-per-shard", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260822)
    args = parser.parse_args()
    if not 0.0 < args.target_row_share < 1.0:
        parser.error("--target-row-share must lie strictly between 0 and 1")
    if args.max_rows_per_shard <= 0:
        parser.error("--max-rows-per-shard must be positive")
    if args.target_rows is not None and args.target_rows <= 0:
        parser.error("--target-rows must be positive")
    if args.sequence_length <= 2:
        parser.error("--sequence-length must exceed two tokens")
    if args.continuation_context < 0:
        parser.error("--continuation-context cannot be negative")

    tokenizer = load_qtok(args.tokenizer_dist)
    if tokenizer.special_tokens.get("<|im_start|>") != ANCHOR_START_TOKEN_ID:
        raise SystemExit("frozen QTok <|im_start|> id drift")
    if tokenizer.special_tokens.get("<|im_end|>") != ANCHOR_END_TOKEN_ID:
        raise SystemExit("frozen QTok <|im_end|> id drift")

    records = _read_records(args.source)
    source_receipt = json.loads(args.source_receipt.read_text(encoding="utf-8"))
    counts = source_receipt.get("counts") or {}
    if int(counts.get("production_records", -1)) != len(records):
        raise SystemExit(
            f"source receipt says {counts.get('production_records')} records, file has {len(records)}"
        )

    unique_rows: list[list[int]] = []
    unique_masks: list[list[int]] = []
    record_stats: list[dict[str, int]] = []
    modes: Counter[str] = Counter()
    for record in records:
        rows, masks, stats = record_to_rows(
            record,
            tokenizer,
            sequence_length=args.sequence_length,
            continuation_context=args.continuation_context,
        )
        unique_rows.extend(rows)
        unique_masks.extend(masks)
        record_stats.append(stats)
        modes[record["artifact_meta"]["mode"]] += 1

    base = ShardSet.from_dir(args.base_shards, split="train")
    try:
        base.assert_compatible_with(
            tokenizer.tokenizer_id, tokenizer.tokenizer_revision, tokenizer.vocab_size
        )
        if base.tokenizer_artifact_sha256 != tokenizer.artifact_sha256:
            raise SystemExit(
                "base shard tokenizer artifact differs from frozen QTok; refusing overlay build"
            )
        base_rows = len(base)
        base_manifest_sha256 = base.manifest_hash()
    finally:
        base.close()
    target_rows = args.target_rows or math.ceil(
        base_rows * args.target_row_share / (1.0 - args.target_row_share)
    )
    realized_row_share = target_rows / (base_rows + target_rows)
    selected, repetitions = _selection_indices(len(unique_rows), target_rows, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    conflicting = sorted(
        path for path in args.out.glob("train_v7_grounded_*")
        if path.suffix in {".bin", ".json"} or path.name.endswith(".mask.bin")
    )
    if conflicting:
        raise SystemExit(
            f"refusing to overwrite {len(conflicting)} existing overlay artifacts in {args.out}"
        )

    rows_array = np.asarray(unique_rows, dtype=np.uint16)
    masks_array = np.asarray(unique_masks, dtype=np.uint8)
    source_sha256 = sha256_file(args.source)
    source_receipt_sha256 = sha256_file(args.source_receipt)
    pack_config = {
        "schema": SCHEMA,
        "spec_version": SPEC_VERSION,
        "source_sha256": source_sha256,
        "source_receipt_sha256": source_receipt_sha256,
        "base_manifest_sha256": base_manifest_sha256,
        "target_row_share": realized_row_share,
        "target_row_share_requested": args.target_row_share,
        "seed": args.seed,
        "framing": "BOS+IM_START+[U]+IM_END+trajectory+EOS+masked_PAD",
        "anchor_start_token_id": ANCHOR_START_TOKEN_ID,
        "anchor_end_token_id": ANCHOR_END_TOKEN_ID,
        "continuation_context": args.continuation_context,
        "loss_mask": "1=token may be a target; 0=context/environment/failed-code/padding",
    }
    shard_receipts: list[dict[str, Any]] = []
    for shard_index, start in enumerate(range(0, target_rows, args.max_rows_per_shard)):
        indices = selected[start : start + args.max_rows_per_shard]
        path = args.out / f"train_v7_grounded_{shard_index:04d}"
        header = write_shard(
            (rows_array[index] for index in indices),
            path,
            split="train",
            sequence_length=args.sequence_length,
            vocab_size=tokenizer.vocab_size,
            tokenizer_id=tokenizer.tokenizer_id,
            tokenizer_revision=tokenizer.tokenizer_revision,
            tokenizer_artifact_sha256=tokenizer.artifact_sha256,
            pack_config=pack_config,
            loss_masks=(masks_array[index] for index in indices),
        )
        shard = Shard(path)
        try:
            if not shard.verify():
                raise RuntimeError(f"write verification failed for {path}")
        finally:
            shard.close()
        shard_receipts.append(asdict(header))

    total_supervised = sum(
        int(masks_array[index].sum()) for index in selected
    )
    receipt = {
        "schema": SCHEMA,
        "spec_version": SPEC_VERSION,
        "finished_utc": now_utc(),
        "source": str(args.source.resolve()),
        "source_sha256": source_sha256,
        "source_receipt": str(args.source_receipt.resolve()),
        "source_receipt_sha256": source_receipt_sha256,
        "tokenizer": tokenizer.identity(),
        "base_shards": str(args.base_shards.resolve()),
        "base_rows": base_rows,
        "base_manifest_sha256": base_manifest_sha256,
        "target_row_share": realized_row_share,
        "target_row_share_requested": args.target_row_share,
        "realized_row_share_when_combined": realized_row_share,
        "share_status": (
            "EXPLICIT_TARGET_ROWS_DEDUPLICATED"
            if args.target_rows is not None
            else "EXPLICIT_ENGINEERING_CHOICE_NOT_FIXED_BY_V7"
        ),
        "share_rationale": (
            "one row per unique token window; no repetition was materialized"
            if args.target_rows is not None
            else "5% compute allocation is conservative for grounded trajectories; "
            "a larger value would mostly repeat examples"
        ),
        "records": len(records),
        "records_by_mode": dict(sorted(modes.items())),
        "unique_windows": len(unique_rows),
        "target_rows": target_rows,
        "sequence_length": args.sequence_length,
        "continuation_context": args.continuation_context,
        "instruction_tokens_max": max(stat["instruction_tokens"] for stat in record_stats),
        "records_requiring_continuation": sum(stat["rows"] > 1 for stat in record_stats),
        "repetition_min": min(repetitions.values()),
        "repetition_max": max(repetitions.values()),
        "supervised_tokens": total_supervised,
        "masked_or_padding_tokens": target_rows * args.sequence_length - total_supervised,
        "anchor_start_token_id": ANCHOR_START_TOKEN_ID,
        "anchor_end_token_id": ANCHOR_END_TOKEN_ID,
        "all_rows_have_exactly_one_anchor_pair": all(
            row.count(ANCHOR_START_TOKEN_ID) == 1 and row.count(ANCHOR_END_TOKEN_ID) == 1
            for row in unique_rows
        ),
        "shards": shard_receipts,
    }
    atomic_json(args.out / "coqtok_v7_grounded.receipt.json", receipt)
    print(json.dumps({
        "records": len(records),
        "unique_windows": len(unique_rows),
        "target_rows": target_rows,
        "realized_row_share": receipt["realized_row_share_when_combined"],
        "supervised_tokens": total_supervised,
        "out": str(args.out.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
