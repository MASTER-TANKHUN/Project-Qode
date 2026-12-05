from __future__ import annotations

from scripts.build_coqtok_v7_grounded_shards import record_to_rows


class ByteEncoding:
    @staticmethod
    def decode_single_token_bytes(token: int) -> bytes:
        return bytes([token - 100])


class ByteTokenizer:
    bos_id = 1
    eos_id = 2
    pad_id = 3
    encoding = ByteEncoding()

    @staticmethod
    def encode(text: str) -> list[int]:
        return [100 + byte for byte in text.encode("utf-8")]


def record(rest: str, *, mask_environment: bool = True) -> dict:
    user = "[U] task"
    separator = "\n\n"
    answer = "[C] answer " + rest
    environment = "[J#1] observed"
    text = user + separator + answer + separator + environment
    segments = [
        {"tag": "U", "speaker": "model", "trainable": True,
         "text": user, "char_start": 0, "char_end": len(user)},
        {"tag": "C", "speaker": "model", "trainable": True,
         "text": answer, "char_start": len(user) + len(separator),
         "char_end": len(user) + len(separator) + len(answer)},
        {"tag": "J#1", "speaker": "environment", "trainable": not mask_environment,
         "text": environment, "char_start": len(user) + 2 * len(separator) + len(answer),
         "char_end": len(text)},
    ]
    return {
        "schema_version": "pqode.egcp.training_record/1.0",
        "text": text,
        "segments": segments,
        "artifact_meta": {
            "quality_tier": "EXECUTION_GATED_V2",
            "execution_grounded": True,
            "mode": "TRACE",
        },
        "calibration": {"harness_verdict": "ACCEPTED"},
        "execution": {
            "feedback": {"verdict": "ACCEPTED", "cases": [{"passed": True}]},
            "admission": {"verdict": "ACCEPTED", "cases": [{"passed": True}]},
        },
    }


def test_grounded_row_has_real_anchor_and_masks_environment_and_padding():
    rows, masks, stats = record_to_rows(
        record("ok"), ByteTokenizer(), sequence_length=64, continuation_context=8
    )
    assert len(rows) == 1
    row, mask = rows[0], masks[0]
    assert row.count(11) == row.count(12) == 1
    assert row.index(11) < row.index(12)
    # BOS is input-only after the causal shift; the semantic anchor itself is
    # trained as a target.
    assert mask[0] == 0
    assert mask[row.index(11)] == 1
    assert mask[row.index(12)] == 1
    environment_start = row.index(100 + ord("["), row.index(12) + 1)
    # The first '[' after the anchor is [C], the second is the environment.
    environment_start = row.index(100 + ord("["), environment_start + 1)
    assert mask[environment_start] == 0
    assert all(value == 0 for value in mask[row.index(3):])
    assert stats["supervised_tokens"] == sum(mask)


def test_long_record_repeats_anchor_and_context_without_double_supervision():
    rows, masks, stats = record_to_rows(
        record("x" * 100), ByteTokenizer(), sequence_length=48, continuation_context=8
    )
    assert len(rows) > 1
    assert all(row.count(11) == row.count(12) == 1 for row in rows)
    # Repeated instruction prefixes are context-only after the first window.
    assert masks[0][0] == 0
    assert masks[0][1] == 1
    assert all(mask[1] == 0 for mask in masks[1:])
    assert sum(sum(mask) for mask in masks) == stats["supervised_tokens"]
