"""Bounded evidence fetching, tested on the ways it must refuse.

Fetching a small range successfully is the easy half. The half that matters is
what happens when the server does not cooperate: ignores the range, serves a
different generation between two requests, or offers a footer bigger than the
cap. Each of those must fail closed, because each of them is a way to spend
bytes nobody approved or to freeze a contract on evidence that is not what it
appears to be.
"""

from __future__ import annotations

import hashlib
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.m17_evidence_fetch import (
    PARQUET_READER_TAIL_BYTES, BoundedFetchError, FooterTooLarge, NetworkBudget,
    ParquetFooter, _FooterOnlyFile, parquet_footer, parquet_schema, range_get,
)


class _Response:
    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers

    def iter_content(self, size: int):
        for start in range(0, len(self._body), size):
            yield self._body[start:start + size]

    def close(self) -> None:
        self.closed = True


class _Server:
    """A minimal range server over one in-memory object."""

    def __init__(self, blob: bytes, *, honour_range: bool = True,
                 mutate_after: int | None = None) -> None:
        self.blob = blob
        self.honour_range = honour_range
        self.mutate_after = mutate_after
        self.calls = 0

    def get(self, url, headers=None, stream=False, timeout=None):
        self.calls += 1
        total = len(self.blob)
        etag = f'"{total:x}-aaa"'
        if self.mutate_after is not None and self.calls > self.mutate_after:
            etag = f'"{total:x}-bbb"'
        if not self.honour_range:
            return _Response(200, self.blob, {"Content-Length": str(total), "ETag": etag})
        spec = (headers or {})["Range"].split("=", 1)[1]
        if spec.startswith("-"):
            start, end = total - int(spec[1:]), total - 1
        else:
            first, _, last = spec.partition("-")
            start, end = int(first), int(last)
        body = self.blob[start:end + 1]
        return _Response(206, body, {
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Content-Length": str(len(body)),
            "Last-Modified": "Fri, 08 Aug 2025 19:37:30 GMT",
            "ETag": etag,
        })


@pytest.fixture(scope="module")
def parquet_blob(tmp_path_factory) -> bytes:
    # Unique values, so the object is genuinely larger than its metadata rather
    # than being dictionary-compressed down to footer size.
    rows = 40_000
    table = pa.table({"id": [f"doc-{index:07d}" for index in range(rows)],
                      "text": [f"เอกสาร {index} " + "ก" * (index % 23) for index in range(rows)]})
    path = pathlib.Path(tmp_path_factory.mktemp("pq") / "t.parquet")
    pq.write_table(table, path, row_group_size=5_000)
    return path.read_bytes()


def test_a_server_that_ignores_the_range_is_refused(parquet_blob: bytes) -> None:
    """Honouring a 200 would download the whole object under a cap that lied."""

    server = _Server(parquet_blob, honour_range=False)
    with pytest.raises(BoundedFetchError, match="ignored the Range header"):
        range_get("http://x/o", spec="-8", cap_bytes=8, session=server)


def test_the_batch_ceiling_is_charged_across_requests(parquet_blob: bytes) -> None:
    """Many small requests must not add up past a preregistered total."""

    server = _Server(parquet_blob)
    budget = NetworkBudget(ceiling_bytes=20)
    range_get("http://x/o", spec="-8", cap_bytes=8, budget=budget, session=server)
    range_get("http://x/o", spec="-8", cap_bytes=8, budget=budget, session=server)
    assert budget.spent_bytes == 16
    with pytest.raises(BoundedFetchError, match="left in the batch"):
        range_get("http://x/o", spec="-8", cap_bytes=8, budget=budget, session=server)


def test_a_footer_larger_than_its_cap_is_reported_not_chased(parquet_blob: bytes) -> None:
    """The cap is somebody's decision; widening it silently spends their bytes."""

    server = _Server(parquet_blob)
    with pytest.raises(FooterTooLarge, match="above the declared cap"):
        parquet_footer("http://x/o", cap_bytes=64, session=server)


def test_an_object_that_changes_between_the_two_requests_is_refused(parquet_blob: bytes) -> None:
    """Two ranges of two generations are not evidence about one object."""

    server = _Server(parquet_blob, mutate_after=1)
    with pytest.raises(BoundedFetchError, match="changed between the trailer and footer"):
        parquet_footer("http://x/o", cap_bytes=1 << 20, session=server)


def test_a_non_parquet_object_is_refused_before_the_second_request() -> None:
    server = _Server(b"not a parquet file at all, no magic here")
    with pytest.raises(BoundedFetchError, match="not a Parquet file"):
        parquet_footer("http://x/o", cap_bytes=1 << 20, session=server)
    assert server.calls == 1, "the length was never trusted, so no second range was paid for"


def test_the_two_step_footer_reads_the_schema_without_a_data_page(parquet_blob: bytes) -> None:
    """The whole point: full schema, no rows, a tiny fraction of the object."""

    server = _Server(parquet_blob)
    budget = NetworkBudget(ceiling_bytes=1 << 20)
    footer = parquet_footer("http://x/o", cap_bytes=1 << 20, budget=budget, session=server)

    assert footer.total_object_bytes == len(parquet_blob)
    assert footer.transferred_bytes <= PARQUET_READER_TAIL_BYTES + 8
    assert footer.transferred_bytes < footer.total_object_bytes / 4
    assert budget.spent_bytes == footer.transferred_bytes

    schema = parquet_schema(footer)
    assert [column["name"] for column in schema["columns"]] == ["id", "text"]
    assert schema["num_rows"] == 40_000
    assert schema["num_row_groups"] > 1


def test_the_footer_view_refuses_to_serve_bytes_it_never_fetched() -> None:
    """Padding a data page with zeroes would let a reader parse fiction."""

    handle = _FooterOnlyFile(1_000_000, b"z" * 100)
    handle.seek(500_000)
    with pytest.raises(BoundedFetchError, match="outside the fetched footer"):
        handle.read(1000)


def test_evidence_hashes_the_bytes_it_returns(parquet_blob: bytes) -> None:
    """The bytes parsed must provably be the bytes measured."""

    server = _Server(parquet_blob)
    evidence = range_get("http://x/o", spec="-8", cap_bytes=8, retain=True, session=server)
    assert evidence.body == parquet_blob[-8:]
    assert evidence.sha256 == hashlib.sha256(evidence.body).hexdigest()
    assert evidence.total_object_bytes == len(parquet_blob)


def test_a_footer_is_schema_evidence_and_not_a_frozen_contract(parquet_blob: bytes) -> None:
    """A column list does not say which column is the document.

    Two string columns are indistinguishable to a schema reader, so the result
    of this batch is evidence for a review, never a contract that skipped one.
    """

    footer = parquet_footer("http://x/o", cap_bytes=1 << 20, session=_Server(parquet_blob))
    schema = parquet_schema(footer)
    candidates = [column["name"] for column in schema["columns"] if column["type"] == "string"]
    assert len(candidates) > 1
