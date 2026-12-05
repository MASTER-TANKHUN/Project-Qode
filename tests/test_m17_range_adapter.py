"""``http_range_snapshot``: every capability it declares, earned by a test.

The profile in ``m17_envelope`` claims three things no other adapter claims —
``streaming_transport``, ``partial_fetch_supported`` and ``early_abort_safe``.
A flag is cheap to set and expensive to be wrong about, so each clause of that
claim has a test here, and the profile's evidence string points back at this
file. If a behaviour below regresses, the capability is no longer true and the
adapter must stop claiming it.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest
import zstandard

from data_pipeline.m17_bounded_read import decode_prefix
from data_pipeline.m17_envelope import ACQUISITION_PROFILES, acquisition_profile
from data_pipeline.m17_evidence_fetch import BoundedFetchError, NetworkBudget
from data_pipeline.m17_range_adapter import (
    ADAPTER_NAME, IDENTITY_KIND, ON_RANGE_IGNORED_BOUNDED, RangeUnsupported,
    acquire_http_range_prefix, require_prefix_decodable,
)

ROWS = [{"id": f"doc-{index:04d}", "text": f"เอกสาร {index} " + "ก" * (index % 31),
         "lang": "th"} for index in range(6000)]


def _payload() -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n" for row in ROWS)


def _zst(blob: bytes) -> bytes:
    buffer = io.BytesIO()
    with zstandard.ZstdCompressor().stream_writer(buffer, closefd=False) as writer:
        for start in range(0, len(blob), 4096):
            writer.write(blob[start:start + 4096])
            writer.flush(zstandard.FLUSH_BLOCK)
    return buffer.getvalue()


class _Response:
    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers
        self.drained = 0
        self.closed = False

    def iter_content(self, size: int):
        for start in range(0, len(self._body), size):
            chunk = self._body[start:start + size]
            self.drained += len(chunk)
            yield chunk

    def close(self) -> None:
        self.closed = True


class _Server:
    """A range server that records exactly how much of the body was consumed."""

    def __init__(self, blob: bytes, *, honour_range: bool = True) -> None:
        self.blob = blob
        self.honour_range = honour_range
        self.responses: list[_Response] = []

    def get(self, url, headers=None, stream=False, timeout=None):
        total = len(self.blob)
        common = {"Last-Modified": "Fri, 08 Aug 2025 19:37:30 GMT",
                  "ETag": f'"{total:x}-abc"'}
        if not self.honour_range or not (headers or {}).get("Range"):
            response = _Response(200, self.blob, {**common, "Content-Length": str(total)})
        else:
            first, _, last = (headers["Range"].split("=", 1)[1]).partition("-")
            start, end = int(first), min(int(last), total - 1)
            body = self.blob[start:end + 1]
            response = _Response(206, body, {
                **common, "Content-Range": f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(body))})
        self.responses.append(response)
        return response


CEILING = 16 * 1024


def _acquire(server: _Server, **kwargs):
    return acquire_http_range_prefix(
        {}, url="http://host/shard.jsonl.zst", family="jsonl_zst",
        container_id="shard.jsonl.zst", transfer_ceiling_bytes=CEILING,
        session=server, **kwargs)


# --- partial_fetch_supported --------------------------------------------------

def test_a_range_is_requested_and_its_content_range_is_carried_into_identity() -> None:
    server = _Server(_zst(_payload()))
    result = _acquire(server)

    assert result.identity.kind == IDENTITY_KIND
    assert result.identity.content_range == f"bytes 0-{CEILING - 1}/{len(server.blob)}"
    assert result.identity.total_object_bytes == len(server.blob)
    assert result.identity.last_modified and result.identity.etag


def test_the_declared_total_must_match_or_the_evidence_is_refused() -> None:
    """Two requests against two generations are not evidence about one object."""

    server = _Server(_zst(_payload()))
    with pytest.raises(BoundedFetchError, match="object changed between requests"):
        _acquire(server, expect_total=len(server.blob) + 1)


# --- early_abort_safe ---------------------------------------------------------

def test_the_transfer_stops_at_the_ceiling_rather_than_at_the_end_of_the_object() -> None:
    server = _Server(_zst(_payload()))
    assert len(server.blob) > CEILING * 2, "the fixture must be larger than the ceiling"

    result = _acquire(server)

    assert result.transferred_bytes == CEILING
    assert result.reached_ceiling
    assert server.responses[-1].closed, "the connection must be dropped, not merely ignored"


def test_the_ceiling_is_charged_against_a_batch_budget() -> None:
    server = _Server(_zst(_payload()))
    budget = NetworkBudget(ceiling_bytes=CEILING)
    _acquire(server, budget=budget)
    assert budget.spent_bytes == CEILING
    with pytest.raises(BoundedFetchError, match="left in the batch"):
        _acquire(server, budget=budget)


def test_only_complete_records_are_admitted_and_the_partial_one_is_discarded() -> None:
    server = _Server(_zst(_payload()))
    result = _acquire(server)

    assert result.records, "a ceiling this size must yield at least one record"
    assert result.discarded_partial_bytes > 0, "a mid-record cut is the interesting case"
    assert all(set(row) == {"id", "text", "lang"} for row in result.records)
    assert result.records == ROWS[:len(result.records)]


def test_identity_covers_the_consumed_range_and_says_what_it_does_not_cover() -> None:
    server = _Server(_zst(_payload()))
    result = _acquire(server)

    assert result.identity.prefix_bytes == result.transferred_bytes
    assert result.identity.prefix_sha256 == hashlib.sha256(server.blob[:CEILING]).hexdigest()
    disclaimed = " ".join(result.identity.does_not_guarantee)
    assert "suffix" in disclaimed and "as a whole" in disclaimed


# --- full-vs-bounded equivalence ---------------------------------------------

def test_the_bounded_read_is_a_prefix_of_the_full_read() -> None:
    blob = _zst(_payload())
    server = _Server(blob)
    bounded = _acquire(server)

    full_rows, _ = decode_prefix("jsonl_zst", blob, container="shard.jsonl.zst")
    full = [row for _origin, row in full_rows]
    assert full == ROWS, "the fixture must round-trip before it can be a baseline"
    assert bounded.records == full[:len(bounded.records)]


# --- refusals -----------------------------------------------------------------

def test_a_server_that_ignores_the_range_does_not_get_to_send_the_whole_object() -> None:
    """The failure this adapter exists to prevent, in its purest form."""

    server = _Server(_zst(_payload()), honour_range=False)
    with pytest.raises(RangeUnsupported, match="fails closed"):
        _acquire(server)
    assert server.responses[-1].drained < len(server.blob)


def test_the_bounded_fallback_still_honours_the_ceiling() -> None:
    """The only other permitted mode: read to the ceiling, then abort."""

    server = _Server(_zst(_payload()), honour_range=False)
    result = _acquire(server, on_range_ignored=ON_RANGE_IGNORED_BOUNDED)

    assert result.transferred_bytes == CEILING
    assert result.records == ROWS[:len(result.records)]
    assert server.responses[-1].drained <= CEILING + 64 * 1024


def test_range_support_does_not_make_a_columnar_format_boundable() -> None:
    """A Parquet prefix decodes to nothing; its schema lives in a footer."""

    with pytest.raises(BoundedFetchError, match="does not decode to records"):
        require_prefix_decodable("parquet")
    for family in ("parquet", "tar_gz", "git_tree", "json_bz2"):
        with pytest.raises(BoundedFetchError):
            require_prefix_decodable(family)


def test_a_ceiling_must_be_declared_rather_than_defaulted() -> None:
    server = _Server(_zst(_payload()))
    with pytest.raises(ValueError, match="ceiling must be declared"):
        acquire_http_range_prefix({}, url="http://host/o", family="jsonl_zst",
                                  container_id="o", transfer_ceiling_bytes=0, session=server)


# --- the declared profile matches the tested behaviour -----------------------

def test_the_profile_claims_exactly_what_these_tests_prove() -> None:
    profile = acquisition_profile(ADAPTER_NAME)
    assert profile.streaming_transport and profile.partial_fetch_supported
    assert profile.early_abort_safe
    assert "tests/test_m17_range_adapter.py" in profile.evidence


def test_no_other_adapter_inherited_the_new_capability() -> None:
    """The capability is earned per adapter, not granted to the module.

    This replaces the old tripwire, which asserted that *no* adapter could abort
    safely.  That assertion was true when written and is now false, exactly as
    intended.  What still needs guarding is the thing that would actually be a
    bug: a whole-file downloader picking up the flag by association.
    """

    # Each adapter here carries its own proof; the set grows only by review.
    # ``hf_range_snapshot`` was added when tests/test_m17_hf_range.py landed a
    # misbehaving server for every clause of its claim.
    earned = {ADAPTER_NAME, "hf_range_snapshot"}
    claiming = {name for name, profile in ACQUISITION_PROFILES.items()
                if profile.early_abort_safe}
    assert claiming == earned
    for name, profile in ACQUISITION_PROFILES.items():
        if name in earned:
            assert "tests/test_m17" in profile.evidence, (
                f"{name} claims the capability without citing the tests that prove it")
            continue
        assert not profile.partial_fetch_supported, (
            f"{name} claims partial fetch without a test proving it")


def test_the_materialized_container_holds_records_in_its_own_family(tmp_path: Path) -> None:
    """Whole records, and in the container family the frozen contract reads.

    Two failures in one assertion. A half-finished compressed frame is not a
    container any reader should open -- so what is written is complete records.
    And plain JSON lines are not a container a jsonl_zst contract can open
    either: the first real 100 MB stage run failed on HPLT with a zstd frame
    error against a file that had never been compressed, because this
    materializer wrote .jsonl whatever it had fetched.
    """

    from data_pipeline.m17_readers import iter_rows

    server = _Server(_zst(_payload()))
    target = tmp_path / "shard.jsonl.zst"
    result = _acquire(server, materialize_to=target)

    assert result.materialized_path == target
    # Opened the way the stage opens it: through the production reader, by family.
    rows = [row for _origin, row in iter_rows("jsonl_zst", target, container_id="shard")]
    assert len(rows) == len(result.records)
    assert rows[0] == ROWS[0]


def test_the_ceiling_is_cumulative_for_the_allocation_not_per_request() -> None:
    """The bug this guards: N objects each spending the whole ceiling.

    A ceiling read per request lets three selected objects -- or three retries --
    cost 3x what the envelope reports, which is precisely the class of lie the
    physical ledger exists to prevent. Every object, probe and retry draws from
    one counter, and exhausting it fails closed rather than resetting.
    """

    from data_pipeline.m17_execution import acquire_http_range_objects

    blob = _zst(_payload())
    objects = [{"key": f"{index}.jsonl.zst", "url": f"http://host/{index}.jsonl.zst",
                "size": len(blob)} for index in range(3)]
    manifest = {"manifest_kind": "http_object_manifest", "objects": objects,
                "reader_family": "jsonl_zst"}

    def run(ceiling: int):
        server = _Server(blob)
        import data_pipeline.m17_evidence_fetch as fetch
        original = fetch.requests
        fetch.requests = server
        try:
            return acquire_http_range_objects(
                {"id": "demo"}, manifest=manifest, output_dir=_tmp(),
                selected_objects=objects, allocation_network_ceiling_bytes=ceiling,
                allow_download=True)
        finally:
            fetch.requests = original

    # Room for all three: the total is what all three cost together.
    generous = run(3 * len(blob))
    assert generous["cold_cache_transfer_bytes"] == 3 * len(blob)
    assert len(generous["downloaded"]) == 3

    # Two objects' worth of room for three objects. Under a per-request ceiling
    # each would fetch in full and the total would be 3x what was declared;
    # under a cumulative one the last object gets only what is left.
    tight = run(2 * len(blob) + 1000)
    assert tight["cold_cache_transfer_bytes"] == 2 * len(blob) + 1000
    assert [row["bytes"] for row in tight["downloaded"]] == [len(blob), len(blob), 1000]


def test_a_spent_ceiling_refuses_the_next_object_rather_than_resetting() -> None:
    from data_pipeline.m17_execution import acquire_http_range_objects

    blob = _zst(_payload())
    server = _Server(blob)
    objects = [{"key": f"{index}.jsonl.zst", "url": f"http://host/{index}.jsonl.zst",
                "size": len(blob)} for index in range(2)]
    manifest = {"manifest_kind": "http_object_manifest", "objects": objects,
                "reader_family": "jsonl_zst"}

    import data_pipeline.m17_evidence_fetch as fetch
    original = fetch.requests
    fetch.requests = server
    try:
        with pytest.raises(PermissionError, match="ceiling of"):
            acquire_http_range_objects(
                {"id": "demo"}, manifest=manifest, output_dir=_tmp(),
                selected_objects=objects,
                # Exactly one object's worth: the second must be refused.
                allocation_network_ceiling_bytes=len(blob), allow_download=True)
    finally:
        fetch.requests = original


def test_a_bounded_acquisition_without_a_declared_ceiling_is_refused() -> None:
    from data_pipeline.m17_execution import acquire_http_range_objects

    with pytest.raises(PermissionError, match="declared allocation network ceiling"):
        acquire_http_range_objects({"id": "demo"},
                                   manifest={"manifest_kind": "http_object_manifest",
                                             "objects": [], "reader_family": "jsonl_zst"},
                                   output_dir=_tmp(), selected_objects=[], allow_download=True)


def _tmp():
    import tempfile
    return Path(tempfile.mkdtemp())
