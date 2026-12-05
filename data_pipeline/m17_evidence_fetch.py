"""Bounded evidence acquisition: schema and identity, never corpus.

Everything here fetches bytes under a declared ceiling and records what the
server said about them in the *same* response that produced them.  That last
part is the point.  A `HEAD` and a later `GET` can see two different generations
of an object, so an identity assembled from headers observed at one moment and
bytes observed at another proves nothing.  Every result below carries the status
code, `Content-Range`, total object length, `Last-Modified`, `ETag` and the hash
of the bytes actually received, all from one request.

Three rules, all fail-closed:

* a ceiling is never widened at runtime — exceeding it raises, so an unexpected
  object is reported rather than quietly paid for;
* a server that ignores a `Range` header and answers `200` is a failure, not a
  fallback: honouring it would download the whole object;
* a metadata footer larger than its declared cap is reported, never chased.

This is not the acquisition stage.  It buys evidence needed to freeze read
contracts and to test whether a bounded adapter is possible at all.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

import requests

#: Parquet stores, in its last 8 bytes, the footer length followed by the magic.
PARQUET_MAGIC = b"PAR1"
PARQUET_TRAILER_BYTES = 8
#: Parquet readers fetch a fixed tail block and look for the footer inside it.
#: pyarrow uses 64 KiB, so a tail shorter than that is rejected by the reader
#: even when it contains the whole footer.  This is the reader's read
#: granularity, not a guess about footer size: the exact length still comes from
#: the file's own trailer, and a footer larger than this is fetched in full.
PARQUET_READER_TAIL_BYTES = 64 * 1024

_CHUNK = 64 * 1024


class BoundedFetchError(RuntimeError):
    """A fetch could not be completed inside its declared bounds."""


class FooterTooLarge(BoundedFetchError):
    """Parquet metadata exceeds the declared cap. Reported, never chased."""


@dataclass
class NetworkBudget:
    """A preregistered ceiling for a whole batch of requests.

    Held across requests so that "each request is small" cannot add up to
    something nobody approved.
    """

    ceiling_bytes: int
    spent_bytes: int = 0
    requests_made: int = 0

    def charge(self, amount: int) -> None:
        if self.spent_bytes + amount > self.ceiling_bytes:
            raise BoundedFetchError(
                f"refusing to transfer {amount:,} bytes: it would take the batch to "
                f"{self.spent_bytes + amount:,} against a preregistered ceiling of "
                f"{self.ceiling_bytes:,}"
            )
        self.spent_bytes += amount
        self.requests_made += 1

    def remaining(self) -> int:
        return max(0, self.ceiling_bytes - self.spent_bytes)


@dataclass(frozen=True)
class RangeEvidence:
    """One bounded response, and everything identifying it, from one request."""

    url: str
    status: int
    requested_range: str
    content_range: str | None
    total_object_bytes: int | None
    last_modified: str | None
    etag: str | None
    bytes_received: int
    sha256: str
    aborted_early: bool = False
    content_length_header: int | None = None
    #: Kept only when the caller asked for it, so a capped fetch cannot become
    #: an uncapped allocation just because someone forgot to stream.
    body: bytes | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url, "status": self.status, "requested_range": self.requested_range,
            "content_range": self.content_range, "total_object_bytes": self.total_object_bytes,
            "last_modified": self.last_modified, "etag": self.etag,
            "bytes_received": self.bytes_received, "sha256": self.sha256,
            "aborted_early": self.aborted_early,
            "content_length_header": self.content_length_header,
        }

    def same_generation_as(self, other: "RangeEvidence") -> bool:
        """Whether two responses plausibly saw the same object generation."""

        return (self.total_object_bytes == other.total_object_bytes
                and self.last_modified == other.last_modified
                and self.etag == other.etag)


def _parse_content_range(value: str | None) -> tuple[int | None, int | None, int | None]:
    if not value or not value.lower().startswith("bytes "):
        return None, None, None
    span, _, total = value[6:].partition("/")
    start, _, end = span.partition("-")
    def _int(text: str) -> int | None:
        try:
            return int(text)
        except ValueError:
            return None
    return _int(start), _int(end), _int(total)


def range_get(url: str, *, spec: str, cap_bytes: int, budget: NetworkBudget | None = None,
              expect_total: int | None = None, timeout: int = 60, retain: bool = False,
              session: requests.Session | None = None) -> RangeEvidence:
    """Fetch one byte range, refusing anything the server did not bound.

    ``spec`` is the raw range expression (``"0-2097151"``, ``"-8"``), because a
    suffix range is exactly what a Parquet footer needs and there is no reason
    to hide it behind a friendlier signature that cannot express it.
    """

    if budget is not None and cap_bytes > budget.remaining():
        raise BoundedFetchError(
            f"a cap of {cap_bytes:,} exceeds the {budget.remaining():,} bytes left in the batch")

    http = session or requests
    headers = {"Range": f"bytes={spec}", "Accept-Encoding": "identity"}
    response = http.get(url, headers=headers, stream=True, timeout=timeout)
    try:
        if response.status_code == 200:
            raise BoundedFetchError(
                f"{url}: the server ignored the Range header and answered 200; honouring "
                "that response would transfer the whole object, so it is refused")
        if response.status_code != 206:
            raise BoundedFetchError(f"{url}: expected 206 for a ranged request, got "
                                    f"{response.status_code}")

        digest = hashlib.sha256()
        kept = bytearray() if retain else None
        received = 0
        aborted = False
        for chunk in response.iter_content(_CHUNK):
            if received + len(chunk) > cap_bytes:
                # Take the cap exactly, then stop reading and drop the connection.
                chunk = chunk[:cap_bytes - received]
                aborted = True
            digest.update(chunk)
            if kept is not None:
                kept.extend(chunk)
            received += len(chunk)
            if aborted:
                break

        _, _, total = _parse_content_range(response.headers.get("Content-Range"))
        if expect_total is not None and total is not None and total != expect_total:
            raise BoundedFetchError(
                f"{url}: object is {total:,} bytes but {expect_total:,} was expected; the "
                "object changed between requests, so this evidence is refused")

        length_header = response.headers.get("Content-Length")
        evidence = RangeEvidence(
            url=url, status=response.status_code, requested_range=spec,
            content_range=response.headers.get("Content-Range"), total_object_bytes=total,
            last_modified=response.headers.get("Last-Modified"),
            etag=response.headers.get("ETag"), bytes_received=received,
            sha256=digest.hexdigest(), aborted_early=aborted,
            content_length_header=int(length_header) if length_header else None,
            body=bytes(kept) if kept is not None else None,
        )
    finally:
        response.close()

    if budget is not None:
        budget.charge(evidence.bytes_received)
    return evidence


def abort_probe(url: str, *, max_bytes: int, budget: NetworkBudget | None = None,
                timeout: int = 60, retain: bool = False,
                session: requests.Session | None = None) -> RangeEvidence:
    """Start an unranged GET, read a bounded prefix, then drop the connection.

    This measures the other half of "bounded": ``range_get`` proves the *server*
    can be asked for less, and this proves *we* can stop a full-object response
    after N bytes.  What it measures is bytes handed to this process; a socket
    and kernel buffer may hold a little more, so the number is a close lower
    bound on transfer, not an exact wire count.  The honest claim it supports is
    the large one — that a 27 GB object cost megabytes — not a byte-exact one.
    """

    http = session or requests
    response = http.get(url, headers={"Accept-Encoding": "identity"}, stream=True,
                        timeout=timeout)
    try:
        if response.status_code != 200:
            raise BoundedFetchError(f"{url}: expected 200, got {response.status_code}")
        digest = hashlib.sha256()
        kept = bytearray() if retain else None
        received = 0
        aborted = False
        for chunk in response.iter_content(_CHUNK):
            keep = min(len(chunk), max_bytes - received)
            digest.update(chunk[:keep])
            if kept is not None:
                kept.extend(chunk[:keep])
            received += keep
            if received >= max_bytes:
                aborted = True
                break
        length_header = response.headers.get("Content-Length")
        evidence = RangeEvidence(
            url=url, status=response.status_code, requested_range="(none)",
            content_range=None,
            total_object_bytes=int(length_header) if length_header else None,
            last_modified=response.headers.get("Last-Modified"),
            etag=response.headers.get("ETag"), bytes_received=received,
            sha256=digest.hexdigest(), aborted_early=aborted,
            content_length_header=int(length_header) if length_header else None,
            body=bytes(kept) if kept is not None else None,
        )
    finally:
        # Closing before the body is drained is what makes this an abort rather
        # than a download we happened to ignore.
        response.close()

    if budget is not None:
        budget.charge(evidence.bytes_received)
    return evidence


@dataclass(frozen=True)
class ParquetFooter:
    """A Parquet metadata footer, fetched in two exact steps."""

    url: str
    total_object_bytes: int
    metadata_length: int
    footer_bytes: bytes = field(repr=False)
    trailer: RangeEvidence = field(repr=False)
    footer: RangeEvidence = field(repr=False)

    @property
    def transferred_bytes(self) -> int:
        return self.trailer.bytes_received + self.footer.bytes_received

    def to_dict(self) -> dict[str, Any]:
        return {"url": self.url, "total_object_bytes": self.total_object_bytes,
                "metadata_length": self.metadata_length,
                "transferred_bytes": self.transferred_bytes,
                "trailer": self.trailer.to_dict(), "footer": self.footer.to_dict()}


def parquet_footer(url: str, *, cap_bytes: int, budget: NetworkBudget | None = None,
                   timeout: int = 60, session: requests.Session | None = None) -> ParquetFooter:
    """Read a Parquet metadata footer with two exact ranges and no guessing.

    A fixed tail guess is not freeze-grade: a footer may be larger than any
    round number chosen in advance, and a guess that falls short yields a
    *silently* truncated schema.  So the length is read from the file's own
    trailer first:

        [ ... data ... ][ metadata ][ metadata_length: 4 LE ][ "PAR1" ]

    then exactly ``metadata_length + 8`` bytes are requested.  If that exceeds
    the declared cap, this raises: the cap is a decision someone made, and
    widening it silently would spend bytes nobody approved.
    """

    trailer = range_get(url, spec=f"-{PARQUET_TRAILER_BYTES}", cap_bytes=PARQUET_TRAILER_BYTES,
                        budget=budget, timeout=timeout, retain=True, session=session)
    if trailer.bytes_received != PARQUET_TRAILER_BYTES:
        raise BoundedFetchError(
            f"{url}: expected {PARQUET_TRAILER_BYTES} trailer bytes, got {trailer.bytes_received}")

    raw = trailer.body or b""
    if raw[4:8] != PARQUET_MAGIC:
        raise BoundedFetchError(
            f"{url}: trailer magic is {raw[4:8]!r}, not {PARQUET_MAGIC!r}; this object is not "
            "a Parquet file at the pinned revision")
    metadata_length = int.from_bytes(raw[:4], "little")

    want = metadata_length + PARQUET_TRAILER_BYTES
    if want > cap_bytes:
        raise FooterTooLarge(
            f"{url}: Parquet metadata is {want:,} bytes, above the declared cap of "
            f"{cap_bytes:,}; reporting rather than widening the cap")
    if trailer.total_object_bytes is None:
        raise BoundedFetchError(f"{url}: no Content-Range total, so the footer offset is unknown")

    # Ask for the footer, or for the reader's tail block if that is larger and
    # still inside the cap. Correctness comes from `want`; the extra bytes only
    # satisfy how the parser reads.
    fetch = min(max(want, PARQUET_READER_TAIL_BYTES), cap_bytes, trailer.total_object_bytes)
    start = trailer.total_object_bytes - fetch
    footer = range_get(url, spec=f"{start}-{trailer.total_object_bytes - 1}", cap_bytes=fetch,
                       budget=budget, expect_total=trailer.total_object_bytes, timeout=timeout,
                       retain=True, session=session)
    if not footer.same_generation_as(trailer):
        raise BoundedFetchError(
            f"{url}: the object changed between the trailer and footer requests "
            f"({trailer.etag} / {trailer.last_modified} then {footer.etag} / "
            f"{footer.last_modified}); this evidence is refused")

    body = footer.body or b""
    if len(body) != fetch:
        raise BoundedFetchError(f"{url}: footer range returned {len(body):,} of {fetch:,} bytes")
    return ParquetFooter(url=url, total_object_bytes=trailer.total_object_bytes,
                         metadata_length=metadata_length, footer_bytes=body,
                         trailer=trailer, footer=footer)


class _FooterOnlyFile(io.RawIOBase):
    """A read-only view of an object where only the footer is actually present.

    Parquet readers seek to the end, read the footer, and parse it; they never
    touch a data page unless asked for rows.  So the schema can be read from a
    file-like that serves the real footer bytes, the real leading magic, and
    zeroes in between — without allocating, downloading, or writing the
    gigabytes those zeroes stand for.  Any read outside the footer raises rather
    than returning padding, so a reader that *does* reach for data pages fails
    loudly instead of silently parsing nulls.
    """

    def __init__(self, total: int, footer: bytes) -> None:
        self._total = total
        self._footer = footer
        self._start = total - len(footer)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._total}[whence]
        self._pos = max(0, min(self._total, base + offset))
        return self._pos

    def readall(self) -> bytes:
        return self.read(self._total - self._pos)

    def read(self, size: int = -1) -> bytes:  # type: ignore[override]
        if size is None or size < 0:
            size = self._total - self._pos
        size = min(size, self._total - self._pos)
        if size == 0:
            return b""
        start, end = self._pos, self._pos + size
        if start >= self._start:
            chunk = self._footer[start - self._start:end - self._start]
        elif end <= len(PARQUET_MAGIC):
            chunk = PARQUET_MAGIC[start:end]
        else:
            raise BoundedFetchError(
                f"a Parquet reader asked for bytes {start:,}-{end:,}, outside the fetched "
                "footer; reading the schema must not require a data page")
        self._pos += len(chunk)
        return chunk


def parquet_schema(footer: ParquetFooter) -> dict[str, Any]:
    """Column names, types and row counts, from footer bytes alone."""

    import pyarrow.parquet as pq

    handle = _FooterOnlyFile(footer.total_object_bytes, footer.footer_bytes)
    metadata = pq.ParquetFile(handle).metadata
    schema = metadata.schema.to_arrow_schema()
    return {
        "columns": [{"name": name, "type": str(schema.field(name).type),
                     "nullable": schema.field(name).nullable} for name in schema.names],
        "num_columns": metadata.num_columns,
        "num_rows": metadata.num_rows,
        "num_row_groups": metadata.num_row_groups,
        "created_by": metadata.created_by,
        "key_value_metadata": {
            key.decode("utf-8", "replace"): value.decode("utf-8", "replace")[:4000]
            for key, value in (metadata.metadata or {}).items()
        },
    }


__all__ = [
    "BoundedFetchError", "FooterTooLarge", "NetworkBudget", "ParquetFooter",
    "PARQUET_MAGIC", "PARQUET_TRAILER_BYTES", "RangeEvidence", "abort_probe",
    "parquet_footer", "parquet_schema", "range_get",
]
