"""Tokenizer adapter that turns PQR character spans into causal-LM labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


IGNORE_INDEX = -100


def iter_training_records(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc}") from exc
            validate_record_spans(record)
            yield record


def validate_record_spans(record: Mapping[str, Any]) -> None:
    if record.get("schema_version") != "pqode.egcp.training_record/1.0":
        raise ValueError("unsupported PQR training record schema")
    text = record.get("text")
    segments = record.get("segments")
    if not isinstance(text, str) or not isinstance(segments, list) or not segments:
        raise ValueError("record requires non-empty text and segments")
    previous_end = 0
    trainable_count = 0
    for segment in segments:
        start = segment.get("char_start")
        end = segment.get("char_end")
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("segment offsets must be integers")
        if start < previous_end or end <= start or end > len(text):
            raise ValueError("segment offsets overlap or are out of range")
        if text[start:end] != segment.get("text"):
            raise ValueError("segment text does not match its declared offsets")
        if segment.get("speaker") == "environment" and segment.get("trainable") is not False:
            raise ValueError("environment segments must never be trainable")
        if segment.get("trainable") is True:
            trainable_count += 1
        previous_end = end
    if trainable_count == 0:
        raise ValueError("record has no trainable segment")


def tokenize_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    *,
    add_special_tokens: bool = False,
    max_length: int | None = None,
    truncation: bool = False,
) -> dict[str, list[int]]:
    """Tokenize once, then derive labels from complete offset containment.

    Tokenizing the complete string is mandatory.  Per-segment tokenization can
    change BPE/SentencePiece boundaries and silently train on a different token
    sequence.  Tokens with no usable offset, separator tokens, truncated
    boundary-crossing tokens, and environment spans receive ``IGNORE_INDEX``.
    """

    validate_record_spans(record)
    kwargs: dict[str, Any] = {
        "add_special_tokens": add_special_tokens,
        "return_offsets_mapping": True,
        "truncation": truncation,
    }
    if max_length is not None:
        kwargs["max_length"] = max_length
    encoded = tokenizer(record["text"], **kwargs)
    if "offset_mapping" not in encoded:
        raise ValueError("tokenizer must support return_offsets_mapping")
    input_ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    if len(input_ids) != len(offsets):
        raise ValueError("tokenizer returned mismatched ids and offsets")

    trainable_spans = [
        (int(segment["char_start"]), int(segment["char_end"]))
        for segment in record["segments"] if segment["trainable"] is True
    ]
    labels: list[int] = []
    loss_mask: list[int] = []
    for token_id, (start, end) in zip(input_ids, offsets):
        use_loss = end > start and any(
            start >= span_start and end <= span_end
            for span_start, span_end in trainable_spans
        )
        labels.append(int(token_id) if use_loss else IGNORE_INDEX)
        loss_mask.append(int(use_loss))
    if not any(loss_mask):
        raise ValueError("tokenization/truncation removed every trainable token")

    output = {
        "input_ids": [int(token_id) for token_id in input_ids],
        "labels": labels,
        "loss_mask": loss_mask,
    }
    if "attention_mask" in encoded:
        output["attention_mask"] = [int(value) for value in encoded["attention_mask"]]
    else:
        output["attention_mask"] = [1] * len(input_ids)
    return output


def tokenize_records(
    records: Iterable[Mapping[str, Any]], tokenizer: Any, **kwargs: Any,
) -> Iterator[dict[str, list[int]]]:
    for record in records:
        yield tokenize_record(record, tokenizer, **kwargs)
