"""Prefix equivalence: a bounded read is the same experiment as a full one.

    full_decode(payload)[:N complete records] == early_decode(prefix_bytes)

This is the invariant that lets a range-bounded adapter exist without touching
selection semantics, so it is proved here — offline, against local fixtures,
before any network adapter is written.  Equality is checked on the *canonically
serialized record*, not on the text: two records can carry identical content and
still differ in identity, origin, split or projected metadata, and any of those
differences would mean the bounded stage measured a different corpus.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pytest
import zstandard

from data_pipeline.m17_adapters import record_from_mapping
from data_pipeline.m17_bounded_read import (
    PREFIX_DECODABLE_FAMILIES, TruncatedPrefix, decode_prefix,
)
from data_pipeline.m17_read_contract import STATUS_FROZEN, ReadContract, apply_contract
from data_pipeline.m17_readers import iter_rows

SEMANTICS = {
    "content_fields": ["text"],
    "record_identity": {"fields": ["id"]},
    "split": {"assign": "train"},
    "decoding": {"encoding": "utf-8"},
    "document_grouping": {"unit": "row"},
    "metadata_kept": ["id", "url"],
    "ignore": {"field_values": {"lang": ["xx"]}},
    "container_traversal": None,
    "parser_version": "prefix-equivalence-v1",
}

CONTRACT = ReadContract(allocation_id="demo", status=STATUS_FROZEN, reader_family="jsonl",
                        semantics=SEMANTICS, capabilities={})

ROWS = [
    {"id": f"doc-{index:03d}", "text": f"เอกสารที่ {index} " + "ก" * (index % 7),
     "url": f"https://example.invalid/{index}", "lang": "th" if index % 5 else "xx"}
    for index in range(60)
]


def _payload() -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n" for row in ROWS)


def _compress(family: str, blob: bytes) -> bytes:
    if family in ("jsonl_gz", "json_gz", "gz_text"):
        return gzip.compress(blob)
    if family in ("jsonl_zst", "zst_text"):
        # Flushed in blocks, as a multi-gigabyte published shard necessarily is.
        # A single-block frame decodes to nothing until its last byte arrives,
        # which would make a prefix test pass for the wrong reason.
        import io

        buffer = io.BytesIO()
        with zstandard.ZstdCompressor().stream_writer(buffer, closefd=False) as writer:
            for start in range(0, len(blob), 512):
                writer.write(blob[start:start + 512])
                writer.flush(zstandard.FLUSH_BLOCK)
        return buffer.getvalue()
    return blob


def _canonical(family: str, rows) -> list[str]:
    """Serialize each row through the contract, exactly as a stage would."""

    out = []
    for origin, row in rows:
        if family in ("gz_text", "zst_text"):
            row = json.loads(row["line"])
        projected = apply_contract(CONTRACT, origin=origin, row=row)
        if projected is None:
            continue
        record = record_from_mapping(projected, source_dataset="demo/ds",
                                     source_family="text", source_revision="rev1")
        out.append(json.dumps(dataclasses.asdict(record), ensure_ascii=False,
                              sort_keys=True, separators=(",", ":")))
    return out


@pytest.mark.parametrize("family", sorted(PREFIX_DECODABLE_FAMILIES))
def test_an_early_read_is_a_prefix_of_the_full_read(family: str, tmp_path: Path) -> None:
    """The metamorphic invariant itself, on every prefix-decodable family."""

    blob = _compress(family, _payload())
    container = "demo-container"

    full_rows, full_stats = decode_prefix(family, blob, container=container)
    assert full_stats.ends_on_record_boundary
    assert full_stats.complete_records == len(ROWS)
    full = _canonical(family, full_rows)

    # Several cut points, so this is not one lucky boundary.
    checked = 0
    for fraction in (0.1, 0.25, 0.5, 0.77, 0.99):
        cut = max(1, int(len(blob) * fraction))
        try:
            early_rows, early_stats = decode_prefix(family, blob[:cut], container=container)
        except TruncatedPrefix:
            # A compressed prefix can decode to less than one record. Refusing
            # is the correct outcome; it is the alternative to inventing one.
            continue
        checked += 1
        early = _canonical(family, early_rows)
        assert early == full[:len(early)], (
            f"{family} at {fraction}: a bounded read produced different records, "
            "so the bound would change what the corpus is"
        )
        assert early_stats.complete_records <= full_stats.complete_records
    assert checked >= 2, f"{family}: too few prefixes decoded to test the invariant"


def test_a_partial_final_line_is_discarded_rather_than_repaired() -> None:
    """The stop is decided by the delimiter, never by a successful parse."""

    blob = _payload()
    # Cut inside the last record, at a point where the JSON is still unbalanced.
    cut = blob.rindex(b"\n", 0, len(blob) - 1) + 20
    rows, stats = decode_prefix("jsonl", blob[:cut], container="c")
    assert not stats.ends_on_record_boundary
    assert stats.trailing_partial_bytes > 0
    assert len(rows) == stats.complete_records
    # The discarded bytes are not silently added to the last kept record.
    assert all("id" in row for _, row in rows)


def test_a_prefix_with_no_complete_record_refuses_rather_than_emitting_one() -> None:
    blob = _payload()
    with pytest.raises(TruncatedPrefix, match="no complete record"):
        decode_prefix("jsonl", blob[:10], container="c")


def test_prefix_decoding_agrees_with_the_full_reader_on_disk(tmp_path: Path) -> None:
    """Guard against the two decoders drifting apart.

    ``decode_prefix`` is a second implementation of something ``m17_readers``
    already does.  If they ever disagree on origin indexing or blank-line
    handling, a bounded stage and a full stage would assign different record
    identities to the same row.
    """

    path = tmp_path / "payload.jsonl.gz"
    path.write_bytes(_compress("jsonl_gz", _payload()))

    on_disk = _canonical("jsonl_gz", list(iter_rows("jsonl_gz", path)))
    in_memory = _canonical("jsonl_gz", decode_prefix(
        "jsonl_gz", path.read_bytes(), container=str(path))[0])
    assert on_disk == in_memory


def test_blank_lines_do_not_shift_record_identity(tmp_path: Path) -> None:
    """A blank line must not renumber the rows that follow it."""

    blob = _payload().replace(b"\n", b"\n\n", 3)
    rows, _ = decode_prefix("jsonl", blob, container="c")
    assert [origin.row_index for origin, _ in rows] == list(range(len(rows)))


def test_parquet_is_not_offered_as_prefix_decodable() -> None:
    """A columnar footer format has no record prefix, and must not pretend to."""

    assert "parquet" not in PREFIX_DECODABLE_FAMILIES
    with pytest.raises(ValueError, match="not prefix-decodable"):
        decode_prefix("parquet", b"PAR1", container="c")
