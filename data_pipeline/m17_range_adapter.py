"""``http_range_snapshot``: the first acquisition adapter that is actually bounded.

Every other adapter in this project fetches a whole object and verifies it
against a pinned size and hash.  That is why none of them can stop early: a
half-downloaded file fails its own verification, so aborting produces nothing
usable.  This adapter is built the other way round — it asks the server for a
byte range, stops at a declared ceiling, and derives its identity from *the
bytes it actually consumed* rather than from an object it never finished.

What it therefore guarantees is narrower than a whole-object hash, and is named
accordingly:

    PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY
      = remote object generation metadata
      + the exact compressed byte range consumed
      + SHA-256 of that range

    guarantees      the exact bytes this acquisition consumed
    guarantees NOT  the suffix that was never fetched
    guarantees NOT  the object as a whole

That is sufficient for a bounded stage exactly when the corpus admits only the
prefix — which is why this adapter emits complete records and refuses to hand a
partial one downstream.

Two limits are deliberate.  The adapter is only usable with a *prefix-decodable*
family: a byte prefix of a Parquet file decodes to nothing, so being able to
range-fetch it does not make it boundable, and the check for that lives here
rather than in the caller.  And a server that ignores the ``Range`` header is
never allowed to turn a bounded request into a full download.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from data_pipeline.m17_bounded_read import PREFIX_DECODABLE_FAMILIES, decode_prefix
from data_pipeline.m17_evidence_fetch import BoundedFetchError, NetworkBudget, range_get

ADAPTER_NAME = "http_range_snapshot"
IDENTITY_KIND = "PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY"

#: What to do when a server answers 200 to a ranged request. Failing is the
#: default because the alternative silently changes the size of the transfer.
ON_RANGE_IGNORED_FAIL = "fail_closed"
ON_RANGE_IGNORED_BOUNDED = "bounded_read"


class RangeUnsupported(BoundedFetchError):
    """The server did not honour a Range request under fail-closed mode."""


@dataclass(frozen=True)
class PrefixIdentity:
    """Identity over the consumed range, with its scope stated in the object."""

    kind: str
    url: str
    prefix_bytes: int
    prefix_sha256: str
    content_range: str | None
    total_object_bytes: int | None
    last_modified: str | None
    etag: str | None
    guarantees: str = "the exact bytes consumed by this bounded acquisition"
    does_not_guarantee: tuple[str, ...] = (
        "identity of the unfetched suffix", "identity of the object as a whole")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "url": self.url, "prefix_bytes": self.prefix_bytes,
            "prefix_sha256": self.prefix_sha256, "content_range": self.content_range,
            "total_object_bytes": self.total_object_bytes,
            "last_modified": self.last_modified, "etag": self.etag,
            "guarantees": self.guarantees,
            "does_not_guarantee": list(self.does_not_guarantee),
        }


@dataclass
class RangeAcquisition:
    """One bounded acquisition: what it cost, what it produced, what it is."""

    url: str
    container_id: str
    family: str
    transferred_bytes: int
    decompressed_bytes: int
    records: list[Mapping[str, Any]] = field(default_factory=list)
    discarded_partial_bytes: int = 0
    reached_ceiling: bool = True
    identity: PrefixIdentity | None = None
    materialized_path: Path | None = None
    #: The consumed compressed bytes, bounded by the ceiling that was declared.
    #: Kept so a caller can hash, cache or re-decode exactly what was measured
    #: without paying for the range twice.
    raw_prefix: bytes | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": ADAPTER_NAME, "url": self.url, "container_id": self.container_id,
            "family": self.family, "transferred_bytes": self.transferred_bytes,
            "decompressed_bytes": self.decompressed_bytes, "records": len(self.records),
            "discarded_partial_bytes": self.discarded_partial_bytes,
            "reached_ceiling": self.reached_ceiling,
            "identity": self.identity.to_dict() if self.identity else None,
            "materialized_path": str(self.materialized_path) if self.materialized_path else None,
        }


def require_prefix_decodable(family: str) -> None:
    """Refuse families where a byte prefix is not a record prefix.

    Range support is a property of the server; prefix-decodability is a property
    of the container format.  Bounded acquisition needs both, and conflating
    them is the same mistake as reading "the reader streams" as "the stage is
    bounded".
    """

    if family not in PREFIX_DECODABLE_FAMILIES:
        raise BoundedFetchError(
            f"{ADAPTER_NAME} cannot bound a {family} container: a byte prefix of it does not "
            "decode to records, so a range fetch would buy nothing. Range support on the "
            "server does not make a columnar or whole-document format boundable")


def acquire_http_range_prefix(
    source: Mapping[str, Any], *, url: str, family: str, container_id: str,
    transfer_ceiling_bytes: int, budget: NetworkBudget | None = None,
    expect_total: int | None = None, on_range_ignored: str = ON_RANGE_IGNORED_FAIL,
    materialize_to: Path | None = None, session=None, timeout: int = 60,
) -> RangeAcquisition:
    """Fetch a bounded prefix and return only the complete records inside it.

    ``transfer_ceiling_bytes`` is a hard ceiling on compressed bytes, enforced
    at the socket rather than checked afterwards.  Nothing here consults a
    corpus budget: how many records the prefix happens to contain is the
    caller's problem, and inferring the ceiling from the corpus target is the
    exact coupling the envelope model exists to prevent.
    """

    require_prefix_decodable(family)
    if transfer_ceiling_bytes <= 0:
        raise ValueError("a transfer ceiling must be declared before a bounded fetch")

    spec = f"0-{transfer_ceiling_bytes - 1}"
    try:
        evidence = range_get(url, spec=spec, cap_bytes=transfer_ceiling_bytes, budget=budget,
                             expect_total=expect_total, retain=True, timeout=timeout,
                             session=session)
    except BoundedFetchError as exc:
        if "ignored the Range header" not in str(exc):
            raise
        if on_range_ignored == ON_RANGE_IGNORED_FAIL:
            raise RangeUnsupported(
                f"{url}: the server ignored the Range header. Reading the response anyway "
                f"would transfer up to the whole object instead of {transfer_ceiling_bytes:,} "
                "bytes, so this acquisition fails closed") from exc
        if on_range_ignored != ON_RANGE_IGNORED_BOUNDED:
            raise
        # Explicitly chosen fallback: read to the same ceiling and drop the
        # connection. The ceiling still holds; only the server's cooperation
        # changed, and the identity below still covers exactly what was read.
        from data_pipeline.m17_evidence_fetch import abort_probe

        evidence = abort_probe(url, max_bytes=transfer_ceiling_bytes, budget=budget,
                               timeout=timeout, retain=True, session=session)
        if evidence.body is None:
            raise RangeUnsupported(
                f"{url}: bounded fallback produced no retained bytes to decode") from exc

    blob = evidence.body or b""
    if hashlib.sha256(blob).hexdigest() != evidence.sha256:
        raise BoundedFetchError(f"{url}: retained bytes do not match the measured hash")

    rows, stats = decode_prefix(family, blob, container=container_id)
    identity = PrefixIdentity(
        kind=IDENTITY_KIND, url=url, prefix_bytes=evidence.bytes_received,
        prefix_sha256=evidence.sha256, content_range=evidence.content_range,
        total_object_bytes=evidence.total_object_bytes,
        last_modified=evidence.last_modified, etag=evidence.etag,
    )

    acquisition = RangeAcquisition(
        url=url, container_id=container_id, family=family,
        transferred_bytes=evidence.bytes_received, decompressed_bytes=stats.decompressed_bytes,
        records=[row for _origin, row in rows],
        discarded_partial_bytes=stats.trailing_partial_bytes,
        reached_ceiling=evidence.bytes_received >= transfer_ceiling_bytes,
        identity=identity, raw_prefix=blob,
    )

    if materialize_to is not None:
        # Written as complete records, not as the raw truncated stream: a
        # half-finished compressed frame on disk is not a container any reader
        # should be asked to open.
        #
        # And written in the SAME container family it was fetched from. Writing
        # plain JSON lines and handing the path to a reader whose frozen
        # contract says jsonl_zst produces a container the stage cannot open --
        # which is how the first real run failed on HPLT, with a zstd frame
        # error against a file that had never been compressed.
        from .m17_hf_bounded import materialize

        materialize(family, acquisition.records, materialize_to)
        acquisition.materialized_path = materialize_to

    return acquisition


__all__ = [
    "ADAPTER_NAME", "IDENTITY_KIND", "ON_RANGE_IGNORED_BOUNDED", "ON_RANGE_IGNORED_FAIL",
    "PrefixIdentity", "RangeAcquisition", "RangeUnsupported", "acquire_http_range_prefix",
    "require_prefix_decodable",
]
