from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from model.coqtok_v7 import SPEC_VERSION
from train.coqtok_v7_data import (
    GROUNDED_OVERLAY_RECEIPT,
    GROUNDED_OVERLAY_SCHEMA,
    CoQTokV7DataError,
    validate_grounded_overlay,
)
from train.shards import Shard, ShardSet, write_shard


TOKENIZER = {
    "tokenizer_id": "QTok-16k",
    "tokenizer_revision": "V2",
    "tokenizer_artifact_sha256": "frozen-test-artifact",
    "vocab_size": 16_384,
}


def _build_pair(tmp_path: Path, *, bos_mask: int = 0, wrong_base_hash: bool = False):
    base_dir = tmp_path / "base"
    overlay_dir = tmp_path / "overlay"
    base_dir.mkdir()
    overlay_dir.mkdir()
    base_header = write_shard(
        [[1, 20, 21, 22, 23, 24, 2, 3]],
        base_dir / "train_0000",
        split="train",
        sequence_length=8,
        pack_config={"schema": "base"},
        **TOKENIZER,
    )
    base = ShardSet([Shard(base_dir / "train_0000")])
    base_hash = base.manifest_hash()
    pack = {
        "schema": GROUNDED_OVERLAY_SCHEMA,
        "spec_version": SPEC_VERSION,
        "source_sha256": "source-hash",
        "source_receipt_sha256": "source-receipt-hash",
        "base_manifest_sha256": "wrong" if wrong_base_hash else base_hash,
        "target_row_share": 0.5,
        "anchor_start_token_id": 11,
        "anchor_end_token_id": 12,
    }
    overlay_header = write_shard(
        [[1, 11, 100, 12, 101, 2, 3, 3]],
        overlay_dir / "train_v7_grounded_0000",
        split="train",
        sequence_length=8,
        pack_config=pack,
        loss_masks=[[bos_mask, 1, 1, 1, 1, 1, 0, 0]],
        **TOKENIZER,
    )
    overlay = ShardSet([Shard(overlay_dir / "train_v7_grounded_0000")])
    supervised = int(overlay_header.loss_mask_true_tokens or 0)
    receipt = {
        "schema": GROUNDED_OVERLAY_SCHEMA,
        "spec_version": SPEC_VERSION,
        "base_manifest_sha256": pack["base_manifest_sha256"],
        "base_rows": len(base),
        "target_rows": len(overlay),
        "sequence_length": 8,
        "anchor_start_token_id": 11,
        "anchor_end_token_id": 12,
        "all_rows_have_exactly_one_anchor_pair": True,
        "source_sha256": pack["source_sha256"],
        "source_receipt_sha256": pack["source_receipt_sha256"],
        "target_row_share": pack["target_row_share"],
        "realized_row_share_when_combined": 0.5,
        "supervised_tokens": supervised,
        "masked_or_padding_tokens": 8 - supervised,
        "tokenizer": {
            **TOKENIZER,
            "bos_id": 1,
            "pad_id": 3,
        },
        "shards": [asdict(overlay_header)],
    }
    (overlay_dir / GROUNDED_OVERLAY_RECEIPT).write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    return base, overlay, overlay_dir


def test_full_v7_data_gate_accepts_bound_masked_overlay(tmp_path: Path):
    base, overlay, directory = _build_pair(tmp_path)
    try:
        receipt = validate_grounded_overlay(base, overlay, directory)
        assert receipt["supervised_tokens"] == 5
    finally:
        base.close()
        overlay.close()


def test_full_v7_data_gate_rejects_bos_as_supervised_target(tmp_path: Path):
    base, overlay, directory = _build_pair(tmp_path, bos_mask=1)
    try:
        with pytest.raises(CoQTokV7DataError, match="BOS"):
            validate_grounded_overlay(base, overlay, directory)
    finally:
        base.close()
        overlay.close()


def test_full_v7_data_gate_rejects_overlay_built_for_another_base(tmp_path: Path):
    base, overlay, directory = _build_pair(tmp_path, wrong_base_hash=True)
    try:
        with pytest.raises(CoQTokV7DataError, match="base_manifest_sha256"):
            validate_grounded_overlay(base, overlay, directory)
    finally:
        base.close()
        overlay.close()
