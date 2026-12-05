"""Fail-closed data gate for the frozen CoQTok-v7 grounded overlay.

The ordinary QTok corpus and the execution-grounded overlay are separate shard
directories so the frozen base corpus never has to be repacked.  Combining two
directories is mechanically easy; proving that the second directory is the
overlay built for this exact base corpus is the important part.  This module is
shared by the trainer and validation tooling so a command cannot bypass those
locks by constructing :class:`ShardSet` directly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from model.coqtok_v7 import (
    ANCHOR_END_TOKEN_ID,
    ANCHOR_START_TOKEN_ID,
    SPEC_VERSION,
)

from .shards import ShardSet


GROUNDED_OVERLAY_SCHEMA = "CoQTokV7GroundedOverlayV1"
GROUNDED_OVERLAY_RECEIPT = "coqtok_v7_grounded.receipt.json"
# §14/§15 measured 2,565 frozen modules with tests and names five
# mutations/module as the smallest concrete operating point.
SECTION15_MIN_MUTATION_JOBS = 12_825


class CoQTokV7DataError(RuntimeError):
    """The auxiliary shards do not prove the frozen Full-v7 data contract."""


def assess_section15_data_axis(overlay_receipt: dict[str, Any]) -> dict[str, Any]:
    """Separate valid rows from the stronger §15 primary-data-axis claim."""

    source_receipt_path = Path(overlay_receipt["source_receipt"])
    source = json.loads(source_receipt_path.read_text(encoding="utf-8"))
    counts = source.get("counts") or {}
    outcomes = source.get("target_outcomes") or {}
    source_corpora = source.get("source_corpora") or {}
    mutation_jobs = int(outcomes.get("PASS_AFTER_REPAIR", 0))
    unique_problems = int(counts.get("production_unique_problems", 0))
    supply_ratio = mutation_jobs / SECTION15_MIN_MUTATION_JOBS
    frozen_repo_machine = bool(source_corpora) and all(
        "taco" not in str(name).lower() for name in source_corpora
    )
    sufficient = (
        mutation_jobs >= SECTION15_MIN_MUTATION_JOBS and frozen_repo_machine
    )
    return {
        "status": "PASS" if sufficient else "SPEC_EVIDENCE_GAP",
        "section15_minimum_concrete_jobs": SECTION15_MIN_MUTATION_JOBS,
        "actual_unique_mutation_repair_jobs": mutation_jobs,
        "actual_unique_problems": unique_problems,
        "supply_ratio_to_section15_minimum": supply_ratio,
        "source_corpora": source_corpora,
        "uses_frozen_repo_mutation_machine": frozen_repo_machine,
        "repeated_overlay_rows_count_as_new_jobs": False,
        "interpretation": (
            "Mechanically valid execution-grounded PQR data, but it does not yet "
            "support the Full-v7 claim that mutation+tests is the primary data axis."
            if not sufficient else
            "The unique mutation supply and provenance meet the Full-v7 data-axis gate."
        ),
    }


def _fail(message: str) -> None:
    raise CoQTokV7DataError(message)


def _require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        _fail(f"{label}: {actual!r} != {expected!r}")


def _load_receipt(directory: Path) -> dict[str, Any]:
    path = directory / GROUNDED_OVERLAY_RECEIPT
    if not path.is_file():
        _fail(f"grounded overlay receipt is missing: {path}")
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"cannot read grounded overlay receipt {path}: {exc}")
    if not isinstance(receipt, dict):
        _fail(f"grounded overlay receipt {path} is not a JSON object")
    return receipt


def validate_grounded_overlay(
    base: ShardSet,
    overlay: ShardSet,
    directory: str | Path,
    *,
    scan_rows: bool = True,
    bos_token_id: int = 1,
    pad_token_id: int = 3,
    anchor_max_tokens: int = 256,
) -> dict[str, Any]:
    """Validate and return the immutable receipt for one grounded overlay.

    ``scan_rows`` intentionally defaults to true.  The overlay is small enough
    to inspect once at preflight, and header hashes alone cannot prove semantic
    facts such as marker ordering or that padding is excluded from the loss.
    """

    directory = Path(directory).resolve()
    if overlay.split != "train":
        _fail(f"grounded overlay split must be 'train', got {overlay.split!r}")
    overlay.assert_compatible_with(
        base.tokenizer_id, base.tokenizer_revision, base.vocab_size
    )
    _require_equal(
        "overlay tokenizer artifact",
        overlay.tokenizer_artifact_sha256,
        base.tokenizer_artifact_sha256,
    )
    _require_equal("overlay sequence length", overlay.sequence_length, base.sequence_length)

    base_manifest_sha256 = base.manifest_hash()
    canonical_pack: dict[str, Any] | None = None
    for shard in overlay.shards:
        header = shard.header
        if header.loss_mask_sha256 is None or header.loss_mask_true_tokens is None:
            _fail(f"overlay shard {header.name!r} has no loss-mask sidecar identity")
        pack = header.pack_config
        _require_equal(f"{header.name}.pack.schema", pack.get("schema"), GROUNDED_OVERLAY_SCHEMA)
        _require_equal(f"{header.name}.pack.spec_version", pack.get("spec_version"), SPEC_VERSION)
        _require_equal(
            f"{header.name}.pack.base_manifest_sha256",
            pack.get("base_manifest_sha256"),
            base_manifest_sha256,
        )
        _require_equal(
            f"{header.name}.pack.anchor_start_token_id",
            pack.get("anchor_start_token_id"),
            ANCHOR_START_TOKEN_ID,
        )
        _require_equal(
            f"{header.name}.pack.anchor_end_token_id",
            pack.get("anchor_end_token_id"),
            ANCHOR_END_TOKEN_ID,
        )
        if canonical_pack is None:
            canonical_pack = pack
        elif pack != canonical_pack:
            _fail(f"overlay shard {header.name!r} has a different pack_config")

    receipt = _load_receipt(directory)
    _require_equal("receipt.schema", receipt.get("schema"), GROUNDED_OVERLAY_SCHEMA)
    _require_equal("receipt.spec_version", receipt.get("spec_version"), SPEC_VERSION)
    _require_equal(
        "receipt.base_manifest_sha256",
        receipt.get("base_manifest_sha256"),
        base_manifest_sha256,
    )
    _require_equal("receipt.base_rows", receipt.get("base_rows"), len(base))
    _require_equal("receipt.target_rows", receipt.get("target_rows"), len(overlay))
    _require_equal(
        "receipt.sequence_length", receipt.get("sequence_length"), overlay.sequence_length
    )
    _require_equal(
        "receipt.anchor_start_token_id",
        receipt.get("anchor_start_token_id"),
        ANCHOR_START_TOKEN_ID,
    )
    _require_equal(
        "receipt.anchor_end_token_id",
        receipt.get("anchor_end_token_id"),
        ANCHOR_END_TOKEN_ID,
    )
    _require_equal(
        "receipt.all_rows_have_exactly_one_anchor_pair",
        receipt.get("all_rows_have_exactly_one_anchor_pair"),
        True,
    )
    tokenizer = receipt.get("tokenizer") or {}
    for field, expected in (
        ("tokenizer_id", base.tokenizer_id),
        ("tokenizer_revision", base.tokenizer_revision),
        ("tokenizer_artifact_sha256", base.tokenizer_artifact_sha256),
        ("vocab_size", base.vocab_size),
        ("bos_id", bos_token_id),
        ("pad_id", pad_token_id),
    ):
        _require_equal(f"receipt.tokenizer.{field}", tokenizer.get(field), expected)

    assert canonical_pack is not None
    for field in ("source_sha256", "source_receipt_sha256", "target_row_share"):
        _require_equal(f"receipt.{field}", receipt.get(field), canonical_pack.get(field))

    expected_share = len(overlay) / (len(base) + len(overlay))
    try:
        realized_share = float(receipt.get("realized_row_share_when_combined"))
    except (TypeError, ValueError):
        _fail("receipt.realized_row_share_when_combined is not numeric")
    if not math.isclose(realized_share, expected_share, rel_tol=0.0, abs_tol=1e-15):
        _fail(
            "receipt.realized_row_share_when_combined: "
            f"{realized_share!r} != {expected_share!r}"
        )

    receipt_shards = receipt.get("shards")
    if not isinstance(receipt_shards, list):
        _fail("receipt.shards is not a list")
    by_name = {
        item.get("name"): item for item in receipt_shards if isinstance(item, dict)
    }
    _require_equal("receipt shard count", len(by_name), len(overlay.shards))
    for shard in overlay.shards:
        item = by_name.get(shard.header.name)
        if item is None:
            _fail(f"receipt has no entry for shard {shard.header.name!r}")
        for field in (
            "n_sequences",
            "content_sha256",
            "loss_mask_sha256",
            "loss_mask_true_tokens",
        ):
            _require_equal(
                f"receipt.shards[{shard.header.name!r}].{field}",
                item.get(field),
                getattr(shard.header, field),
            )

    header_supervised = sum(
        int(shard.header.loss_mask_true_tokens or 0) for shard in overlay.shards
    )
    _require_equal("receipt.supervised_tokens", receipt.get("supervised_tokens"), header_supervised)
    _require_equal(
        "receipt.masked_or_padding_tokens",
        receipt.get("masked_or_padding_tokens"),
        len(overlay) * overlay.sequence_length - header_supervised,
    )

    if scan_rows:
        scanned_supervised = 0
        for row_index in range(len(overlay)):
            row = overlay[row_index]
            mask = overlay.get_loss_mask(row_index)
            starts = np.flatnonzero(row == ANCHOR_START_TOKEN_ID)
            ends = np.flatnonzero(row == ANCHOR_END_TOKEN_ID)
            if len(starts) != 1 or len(ends) != 1:
                _fail(
                    f"overlay row {row_index} has {len(starts)} start and "
                    f"{len(ends)} end markers"
                )
            start, end = int(starts[0]), int(ends[0])
            if start >= end:
                _fail(f"overlay row {row_index} has reversed semantic anchor")
            if end - start + 1 > anchor_max_tokens:
                _fail(
                    f"overlay row {row_index} anchor length {end - start + 1} "
                    f"exceeds {anchor_max_tokens}"
                )
            if int(row[0]) != bos_token_id:
                _fail(f"overlay row {row_index} does not begin with BOS={bos_token_id}")
            if bool(mask[0]):
                _fail(f"overlay row {row_index} incorrectly counts BOS as a target")
            if np.any(mask[row == pad_token_id]):
                _fail(f"overlay row {row_index} gives loss to PAD={pad_token_id}")
            # Position zero is not present in the shifted labels.  Keeping the
            # explicit slice makes this audit match the loader, even if a future
            # format adds another input-only control at row zero.
            scanned_supervised += int(mask[1:].sum())
        _require_equal("row-scan supervised tokens", scanned_supervised, header_supervised)

    return json.loads(json.dumps(receipt, sort_keys=True))


def combine_with_grounded_overlays(
    base: ShardSet,
    overlay_directories: Sequence[str | Path],
    *,
    scan_rows: bool = True,
) -> tuple[ShardSet, list[dict[str, Any]]]:
    """Load, validate, then append overlays to the base shard order."""

    if not overlay_directories:
        _fail("Full-v7 requires at least one --aux-data grounded overlay")
    combined = list(base.shards)
    receipts: list[dict[str, Any]] = []
    opened: list[ShardSet] = []
    try:
        for directory in overlay_directories:
            overlay = ShardSet.from_dir(directory, split="train")
            opened.append(overlay)
            receipts.append(
                validate_grounded_overlay(
                    base, overlay, directory, scan_rows=scan_rows
                )
            )
            combined.extend(overlay.shards)
        return ShardSet(combined), receipts
    except Exception:
        for overlay in opened:
            overlay.close()
        raise
