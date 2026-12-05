"""Decoding a byte *prefix* into whole records, and nothing more.

A bounded acquisition hands us the first N bytes of a container instead of all
of it.  Two things must then be true, or the bound is not free:

1. the decoder stops on a **complete-record boundary** — a half-written final
   line is discarded, never repaired and never emitted;
2. the records it produces are exactly the ones a full read would have produced,
   in the same order — a *prefix* of the full sequence, byte for byte after the
   contract has projected them.

Property 2 is what makes a bounded stage the same experiment as an unbounded
one.  It is a metamorphic property, it is provable offline against a local
fixture, and it is proved that way in ``tests/test_m17_prefix_equivalence.py``
before any network adapter exists.

Only line-delimited families appear here.  Parquet keeps its schema in a footer
at the end of the object, so a prefix of a parquet file decodes to nothing; that
family is handled by a footer range in ``m17_evidence_fetch``, not here.
"""

from __future__ import annotations

import bz2
import json
import zlib
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

from data_pipeline.m17_readers import Origin

#: Families whose containers are a sequence of newline-delimited units, so that
#: a byte prefix is a record prefix.  Membership is a property of the container
#: format only, and says nothing about whether the transport can be bounded.
PREFIX_DECODABLE_FAMILIES = frozenset({
    "jsonl", "jsonl_gz", "jsonl_zst", "gz_text", "zst_text",
})


class TruncatedPrefix(ValueError):
    """A prefix too short to contain even one complete record."""


@dataclass(frozen=True)
class PrefixDecode:
    """What a prefix yielded, and how much of it was thrown away."""

    family: str
    prefix_bytes: int
    decompressed_bytes: int
    complete_records: int
    trailing_partial_bytes: int
    ends_on_record_boundary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family, "prefix_bytes": self.prefix_bytes,
            "decompressed_bytes": self.decompressed_bytes,
            "complete_records": self.complete_records,
            "trailing_partial_bytes": self.trailing_partial_bytes,
            "ends_on_record_boundary": self.ends_on_record_boundary,
        }


def _decompress_prefix(family: str, blob: bytes) -> bytes:
    """Decode as much of a possibly-truncated compressed prefix as is valid.

    Incremental decompressor objects are used rather than the one-shot helpers
    precisely because the input is expected to end mid-stream: they return the
    output produced so far instead of raising on a missing trailer.
    """

    if family in ("jsonl",):
        return blob
    if family in ("jsonl_gz", "gz_text"):
        # 16 + MAX_WBITS selects the gzip wrapper; a truncated member simply
        # stops producing output.
        return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(blob)
    if family in ("jsonl_zst", "zst_text"):
        import zstandard

        return zstandard.ZstdDecompressor().decompressobj().decompress(blob)
    if family in ("json_bz2",):
        return bz2.BZ2Decompressor().decompress(blob)
    raise ValueError(f"{family} is not prefix-decodable; a prefix of it yields no records")


def decode_prefix(family: str, blob: bytes, *, container: str, encoding: str = "utf-8",
                  ) -> tuple[list[tuple[Origin, Mapping[str, Any]]], PrefixDecode]:
    """Rows from a byte prefix, stopping at the last complete record.

    The final line is dropped unless the decoded stream ends with a newline.
    That is deliberately pessimistic: a line that *looks* like valid JSON may
    still be a truncated object whose closing brace happened to arrive, so the
    boundary is decided by the delimiter, never by whether a parse succeeds.
    """

    if family not in PREFIX_DECODABLE_FAMILIES:
        raise ValueError(f"{family} is not prefix-decodable; a prefix of it yields no records")

    decoded = _decompress_prefix(family, blob)
    complete, _, partial = decoded.rpartition(b"\n")
    ends_on_boundary = decoded.endswith(b"\n")
    if not ends_on_boundary and not complete:
        raise TruncatedPrefix(
            f"{container}: {len(blob)} prefix bytes contain no complete record; "
            "widen the prefix rather than emitting a partial one"
        )

    text_only = family in ("gz_text", "zst_text")
    rows: list[tuple[Origin, Mapping[str, Any]]] = []
    for line in complete.split(b"\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # Indexed over non-empty lines, matching the full reader exactly: an
        # origin that counted blank lines would give the same row a different
        # identity depending on how much of the container was fetched.
        text = stripped.decode(encoding)
        rows.append((Origin(container, None, len(rows)),
                     {"line": text} if text_only else json.loads(text)))

    return rows, PrefixDecode(
        family=family, prefix_bytes=len(blob), decompressed_bytes=len(decoded),
        complete_records=len(rows), trailing_partial_bytes=len(partial),
        ends_on_record_boundary=ends_on_boundary,
    )


def iter_prefix_rows(family: str, blob: bytes, *, container: str,
                     encoding: str = "utf-8") -> Iterator[tuple[Origin, Mapping[str, Any]]]:
    """``decode_prefix`` without the accounting, for callers that want rows."""

    rows, _ = decode_prefix(family, blob, container=container, encoding=encoding)
    return iter(rows)


__all__ = [
    "PREFIX_DECODABLE_FAMILIES", "PrefixDecode", "TruncatedPrefix",
    "decode_prefix", "iter_prefix_rows",
]
