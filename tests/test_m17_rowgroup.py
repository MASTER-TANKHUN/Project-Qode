"""B2 row-group addressing, proven against a real Parquet file over real Range requests.

The point of this class is that a 4.8 GB object can be read for a few MB, so the
tests that matter are the ones that would catch a bounded read quietly becoming
an unbounded one: bytes fetched outside the selected group, a reader reaching
into data it did not pay for, offsets and bytes taken from different generations
of a republished object.
"""

from __future__ import annotations

import http.server
import threading
from pathlib import Path

import pytest

pyarrow = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from data_pipeline.m17_evidence_fetch import NetworkBudget, parquet_footer  # noqa: E402
from data_pipeline.m17_rowgroup import (  # noqa: E402
    RowGroupError, acquire_bounded_row_groups, declared_network_bytes, decode_row_group,
    fetch_row_group, row_groups, select_row_groups,
)

ROW_GROUPS = 8
ROWS_PER_GROUP = 500


@pytest.fixture(scope="module")
def parquet_object(tmp_path_factory) -> Path:
    """A file with several row groups and content too varied to dictionary away."""

    path = tmp_path_factory.mktemp("b2") / "shard.parquet"
    table = pyarrow.table({
        "id": [f"doc-{index:06d}" for index in range(ROW_GROUPS * ROWS_PER_GROUP)],
        "text": [f"document {index} " + "เนื้อหาภาษาไทย " * (index % 17 + 1)
                 for index in range(ROW_GROUPS * ROWS_PER_GROUP)],
        "language_score": [0.5 + (index % 50) / 100 for index in range(ROW_GROUPS * ROWS_PER_GROUP)],
    })
    pq.write_table(table, path, row_group_size=ROWS_PER_GROUP)
    return path


class _RangeServer(http.server.BaseHTTPRequestHandler):
    """A publisher that honours Range honestly, and counts what it sent."""

    payload = b""
    bytes_served = 0

    def do_GET(self) -> None:  # noqa: N802
        header = self.headers.get("Range")
        total = len(self.payload)
        if not header:
            self.send_response(200)
            body = self.payload
        else:
            spec = header.split("=", 1)[1]
            if spec.startswith("-"):
                start, end = total - int(spec[1:]), total - 1
            else:
                first, _, last = spec.partition("-")
                start = int(first)
                end = int(last) if last else total - 1
            end = min(end, total - 1)
            body = self.payload[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        type(self).bytes_served += len(body)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", '"generation-one"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def served(parquet_object):
    _RangeServer.payload = parquet_object.read_bytes()
    _RangeServer.bytes_served = 0
    server = http.server.HTTPServer(("127.0.0.1", 0), _RangeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/shard.parquet", _RangeServer
    server.shutdown()


def test_the_footer_alone_locates_every_row_group(served) -> None:
    url, _ = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    assert len(groups) == ROW_GROUPS
    assert sum(group.num_rows for group in groups) == ROW_GROUPS * ROWS_PER_GROUP
    # Ranges must be ordered and disjoint, or an "exact" ceiling is not exact.
    for previous, current in zip(groups, groups[1:]):
        assert previous.end < current.start
    assert groups[0].start >= 4, "no group may start inside the leading magic"
    assert groups[-1].end < footer.total_object_bytes


def test_one_row_group_costs_a_fraction_of_the_object(served) -> None:
    """The claim the whole class exists to make."""

    url, server = served
    result = acquire_bounded_row_groups(
        url, allocation_id="thai_fineweb2_candidate", source_revision="af9c133",
        budget_bytes=1, footer_cap_bytes=1 << 20)

    assert result["row_groups_selected"] == 1
    assert len(result["rows"]) == ROWS_PER_GROUP
    assert result["network_bytes"] < result["total_object_bytes"]
    assert server.bytes_served == result["network_bytes"], (
        "the publisher and the ledger must agree on what was transferred")


def test_the_declared_ceiling_is_exact_rather_than_a_multiplier(served) -> None:
    """Every request in this class is known in advance, so the bound is arithmetic.

    A safety margin here would not be caution: it would be permission to spend
    bytes nobody accounted for.
    """

    url, server = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    selected = select_row_groups(groups, allocation_id="a", source_revision="r",
                                 budget_bytes=groups[0].length + 1)
    declared = declared_network_bytes(footer, selected)

    budget = NetworkBudget(ceiling_bytes=declared)
    server.bytes_served = 0
    result = acquire_bounded_row_groups(
        url, allocation_id="a", source_revision="r", budget_bytes=groups[0].length + 1,
        footer_cap_bytes=1 << 20, budget=budget)
    assert result["network_bytes"] == declared
    assert budget.remaining() == 0, "the declared ceiling is met exactly, not approached"


def test_selection_is_deterministic_and_does_not_read_the_data(served) -> None:
    url, _ = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    first = select_row_groups(groups, allocation_id="a", source_revision="r", budget_bytes=10_000)
    again = select_row_groups(groups, allocation_id="a", source_revision="r", budget_bytes=10_000)
    other = select_row_groups(groups, allocation_id="b", source_revision="r", budget_bytes=10_000)
    assert [group.index for group in first] == [group.index for group in again]
    assert first != other or len(groups) == 1, "a different allocation ranks differently"

    # Selection must depend only on identity, revision and size -- never on values.
    shuffled = list(reversed(groups))
    assert ([group.index for group in select_row_groups(
        shuffled, allocation_id="a", source_revision="r", budget_bytes=10_000)]
        == [group.index for group in first])


def test_a_reader_straying_outside_the_fetched_group_fails_loudly(served) -> None:
    """Silently parsing absent bytes is the failure mode worth paying for."""

    from data_pipeline.m17_rowgroup import _FooterView

    url, _ = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    acquisition = fetch_row_group(url, footer=footer, group=groups[0])

    # The view itself refuses, rather than returning padding that would parse.
    view = _FooterView(footer, row_group=acquisition)
    view.seek(groups[3].start)
    with pytest.raises(RowGroupError, match="neither the footer nor the fetched row group"):
        view.read(1024)

    # And through the reader: pyarrow wraps a file-object error in OSError, so
    # what is asserted is that it fails at all and yields nothing -- never that
    # it decodes absent bytes into records.
    mismatched = type(acquisition)(url=acquisition.url, row_group=groups[3],
                                   evidence=acquisition.evidence)
    with pytest.raises((RowGroupError, OSError)):
        list(decode_row_group(footer, mismatched))


def test_offsets_and_bytes_from_different_generations_are_refused(served, monkeypatch) -> None:
    """A republish between the footer and the group is incoherent, not merely stale.

    The offsets came from one generation and the bytes from another, so the
    decode would either fail or, worse, succeed on whatever now sits there.
    """

    url, server = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    original = server.do_GET

    def republished(self) -> None:
        original(self)

    monkeypatch.setattr(server, "do_GET", republished)
    # Change the generation the server reports, leaving the bytes in place.
    monkeypatch.setattr(server, "end_headers",
                        lambda self: http.server.BaseHTTPRequestHandler.end_headers(self))
    footer.footer.__dict__  # frozen dataclass; the check reads etag/last_modified
    stale = type(footer.footer)(**{**footer.footer.to_dict(), "body": None,
                                   "etag": '"generation-two"'})
    with pytest.raises(RowGroupError, match="different generations"):
        fetch_row_group(url, footer=type(footer)(
            url=footer.url, total_object_bytes=footer.total_object_bytes,
            metadata_length=footer.metadata_length, footer_bytes=footer.footer_bytes,
            trailer=footer.trailer, footer=stale), group=groups[0])


def test_the_rows_decoded_match_the_same_row_group_read_locally(served, parquet_object) -> None:
    """Bounded and unbounded reads of the same group must agree exactly."""

    url, _ = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    acquisition = fetch_row_group(url, footer=footer, group=groups[2])
    bounded = list(decode_row_group(footer, acquisition))
    local = pq.ParquetFile(parquet_object).read_row_group(2).to_pylist()
    assert bounded == local
    assert len(bounded) == ROWS_PER_GROUP


def test_a_column_projection_still_reads_only_the_fetched_group(served) -> None:
    url, _ = served
    footer = parquet_footer(url, cap_bytes=1 << 20)
    groups = row_groups(footer)
    acquisition = fetch_row_group(url, footer=footer, group=groups[0])
    rows = list(decode_row_group(footer, acquisition, columns=["id", "text"]))
    assert set(rows[0]) == {"id", "text"}
