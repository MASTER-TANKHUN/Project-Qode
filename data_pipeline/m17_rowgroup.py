"""B2: bounded acquisition of a Parquet object through its own index.

A Parquet file is the case the old rule got backwards.  Its bytes are not
prefix-decodable — the schema lives at the end — and it is one of the most
boundable formats in the recipe, because the footer names the exact byte range
of every row group.  FineWeb2's Thai shard is 4,839,852,338 bytes in 2,363 row
groups, mean 2.05 MB: one addressed unit is 0.04% of the object.

    trailer 8 B      ->  metadata_length
    footer  N B      ->  row-group offsets and sizes
    row group  M B   ->  records

Three bounds, each exact and each known before the request that spends it, so
the ceiling for this class is arithmetic rather than a safety multiplier:

    max_network_bytes = 8 + footer_bytes + sum(selected row-group byte ranges)

Row-group selection is deterministic in the same way stage selection already is:
ranked by ``sha256(allocation \\0 revision \\0 index)`` and taken until the byte
budget is covered.  It never reads a value to decide, so the selection is a
property of the pinned object, not of its contents.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

from .m17_evidence_fetch import (
    BoundedFetchError, NetworkBudget, ParquetFooter, RangeEvidence, parquet_footer, range_get,
)

ROWGROUP_SELECTION_VERSION = "m17-rowgroup-selection-v1"
IDENTITY_KIND = "ROW_GROUP_SCOPED_CRYPTOGRAPHIC_IDENTITY"


class RowGroupError(BoundedFetchError):
    """A row group could not be located or read within its declared bounds."""


@dataclass(frozen=True)
class RowGroup:
    """One addressable unit of a Parquet object, located from the footer alone."""

    index: int
    start: int
    length: int
    num_rows: int

    @property
    def end(self) -> int:
        return self.start + self.length - 1

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "start": self.start, "length": self.length,
                "num_rows": self.num_rows}


def row_groups(footer: ParquetFooter) -> list[RowGroup]:
    """Read every row group's byte range out of the footer that is already paid for.

    Two traps here, both of which produce a range that looks right and is not:

    * ``file_offset`` is optional in the format and some writers leave it zero,
      so the start is taken from the first column chunk's dictionary or data
      page offset instead;
    * ``total_byte_size`` is the *uncompressed* size of the group.  Using it as
      a byte length asks the publisher for a range that does not correspond to
      anything -- too long for a compressed group, too short for an expanded
      one -- so the extent is summed from each chunk's ``total_compressed_size``,
      which is what actually occupies the file.

    A group whose columns report nothing usable raises rather than yielding a
    guessed offset, because a silently wrong range decodes into silently wrong
    records.
    """

    import pyarrow.parquet as pq

    metadata = pq.ParquetFile(_FooterView(footer)).metadata
    groups: list[RowGroup] = []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        starts: list[int] = []
        ends: list[int] = []
        for column in range(group.num_columns):
            chunk = group.column(column)
            candidates = [value for value in (chunk.dictionary_page_offset,
                                              chunk.data_page_offset) if value]
            if not candidates:
                continue
            start = min(candidates)
            starts.append(start)
            ends.append(start + int(chunk.total_compressed_size))
        if not starts:
            raise RowGroupError(
                f"row group {index} reports no page offsets; its byte range cannot be "
                "derived from the footer without reading the object")
        groups.append(RowGroup(index=index, start=min(starts), length=max(ends) - min(starts),
                               num_rows=int(group.num_rows)))
    return groups


def select_row_groups(groups: Sequence[RowGroup], *, allocation_id: str, source_revision: str,
                      budget_bytes: int) -> list[RowGroup]:
    """Rank deterministically and cover the budget, exactly as unit selection does.

    Ranking on the index rather than on any statistic keeps the choice
    independent of the data: a group is not preferred for containing longer
    documents, so the selection is reproducible from the manifest alone.
    """

    def rank(group: RowGroup) -> str:
        payload = f"{allocation_id}\0{source_revision}\0rowgroup:{group.index}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    ranked = sorted(groups, key=lambda group: (rank(group), group.index))
    selected: list[RowGroup] = []
    total = 0
    for group in ranked:
        if total >= budget_bytes:
            break
        selected.append(group)
        total += group.length
    return selected


def declared_network_bytes(footer: ParquetFooter, selected: Sequence[RowGroup]) -> int:
    """The exact ceiling for a B2 acquisition, derived not estimated.

    Every request this class makes is known in advance and its length is known
    exactly, so a safety multiplier here would not be caution: it would be
    permission to spend bytes nobody accounted for.
    """

    return footer.transferred_bytes + sum(group.length for group in selected)


@dataclass(frozen=True)
class RowGroupAcquisition:
    """What one bounded row-group read fetched, and what it does not claim."""

    url: str
    row_group: RowGroup
    evidence: RangeEvidence
    identity_kind: str = IDENTITY_KIND

    @property
    def guarantees(self) -> str:
        return "the exact bytes of this row group at this object generation"

    @property
    def does_not_guarantee(self) -> tuple[str, ...]:
        return ("identity of the other row groups",
                "identity of the object as a whole",
                "that the object still has this generation now")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.identity_kind, "url": self.url,
                "row_group": self.row_group.to_dict(),
                "guarantees": self.guarantees,
                "does_not_guarantee": list(self.does_not_guarantee),
                "content_range": self.evidence.content_range,
                "total_object_bytes": self.evidence.total_object_bytes,
                "bytes_received": self.evidence.bytes_received,
                "sha256": self.evidence.sha256, "etag": self.evidence.etag,
                "last_modified": self.evidence.last_modified}


def fetch_row_group(url: str, *, footer: ParquetFooter, group: RowGroup,
                    budget: NetworkBudget | None = None, timeout: int = 60,
                    session: Any = None) -> RowGroupAcquisition:
    """Fetch exactly one row group's byte range, refusing anything else.

    The generation check is not a formality here.  A prefix read that spans a
    republish is merely stale; a row-group read that does is *incoherent* --
    the offsets came from one generation of the footer and the bytes from
    another, so the decode would either fail loudly or, worse, succeed on
    whatever now occupies that offset.
    """

    evidence = range_get(url, spec=f"{group.start}-{group.end}", cap_bytes=group.length,
                         budget=budget, expect_total=footer.total_object_bytes,
                         timeout=timeout, retain=True, session=session)
    if not evidence.same_generation_as(footer.footer):
        raise RowGroupError(
            f"{url}: the object changed between reading the footer and reading row group "
            f"{group.index}; the offsets and the bytes are from different generations")
    if evidence.bytes_received != group.length:
        raise RowGroupError(
            f"{url}: row group {group.index} returned {evidence.bytes_received:,} of "
            f"{group.length:,} bytes")
    return RowGroupAcquisition(url=url, row_group=group, evidence=evidence)


def decode_row_group(footer: ParquetFooter, acquisition: RowGroupAcquisition,
                     *, columns: Sequence[str] | None = None) -> Iterator[dict[str, Any]]:
    """Decode one fetched row group into rows, with no other part of the object present.

    The file-like below serves the real footer, the real leading magic and the
    real bytes of this one row group; every other offset raises.  A reader that
    strays outside what was fetched therefore fails loudly instead of parsing
    zeroes into plausible-looking records.
    """

    import pyarrow.parquet as pq

    view = _FooterView(footer, row_group=acquisition)
    table = pq.ParquetFile(view).read_row_group(acquisition.row_group.index, columns=columns)
    for batch in table.to_batches():
        for row in batch.to_pylist():
            yield row


class _FooterView(io.RawIOBase):
    """An object where only the footer, the magic, and one row group are present."""

    def __init__(self, footer: ParquetFooter, row_group: RowGroupAcquisition | None = None) -> None:
        self._total = footer.total_object_bytes
        self._footer = footer.footer_bytes
        self._footer_start = self._total - len(self._footer)
        self._pos = 0
        self._group_start = self._group_end = -1
        self._group = b""
        if row_group is not None:
            self._group = row_group.evidence.body or b""
            self._group_start = row_group.row_group.start
            self._group_end = self._group_start + len(self._group)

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
        if start >= self._footer_start:
            chunk = self._footer[start - self._footer_start:end - self._footer_start]
        elif self._group_start <= start and end <= self._group_end:
            chunk = self._group[start - self._group_start:end - self._group_start]
        elif end <= 4:
            chunk = b"PAR1"[start:end]
        else:
            raise RowGroupError(
                f"a Parquet reader asked for bytes {start:,}-{end:,}, which are neither the "
                "footer nor the fetched row group; a bounded read must not reach outside "
                "what it paid for")
        self._pos += len(chunk)
        return chunk


def acquire_bounded_row_groups(url: str, *, allocation_id: str, source_revision: str,
                               budget_bytes: int, footer_cap_bytes: int,
                               budget: NetworkBudget | None = None,
                               columns: Sequence[str] | None = None,
                               timeout: int = 60, session: Any = None) -> dict[str, Any]:
    """The whole B2 path: index probe, deterministic selection, addressed reads.

    Returns the rows together with the exact byte accounting, so the caller
    never has to infer what a bounded read cost from the size of the object it
    came from.
    """

    footer = parquet_footer(url, cap_bytes=footer_cap_bytes, budget=budget, timeout=timeout,
                            session=session)
    groups = row_groups(footer)
    selected = select_row_groups(groups, allocation_id=allocation_id,
                                 source_revision=source_revision, budget_bytes=budget_bytes)
    rows: list[dict[str, Any]] = []
    identities: list[dict[str, Any]] = []
    fetched_bytes = 0
    for group in selected:
        acquisition = fetch_row_group(url, footer=footer, group=group, budget=budget,
                                      timeout=timeout, session=session)
        fetched_bytes += acquisition.evidence.bytes_received
        identities.append(acquisition.to_dict())
        rows.extend(decode_row_group(footer, acquisition, columns=columns))
    return {
        "selection_version": ROWGROUP_SELECTION_VERSION,
        "url": url, "total_object_bytes": footer.total_object_bytes,
        "row_groups_available": len(groups), "row_groups_selected": len(selected),
        "index_probe_bytes": footer.transferred_bytes,
        "row_group_bytes": fetched_bytes,
        "network_bytes": footer.transferred_bytes + fetched_bytes,
        "declared_network_bytes": declared_network_bytes(footer, selected),
        "rows": rows, "identities": identities,
    }


__all__ = [
    "IDENTITY_KIND", "ROWGROUP_SELECTION_VERSION", "RowGroup", "RowGroupAcquisition",
    "RowGroupError", "acquire_bounded_row_groups", "declared_network_bytes",
    "decode_row_group", "fetch_row_group", "parquet_footer", "row_groups",
    "select_row_groups",
]
