"""The stage runner, tested mostly on what it refuses to do.

An acquire -> read -> M17Record path that works is necessary but not the risky
part.  The risky parts are: running when the stage is not admissible, admitting
bytes whose identity does not match the frozen manifest, and reading a payload
under semantics nobody reviewed.  Those get the coverage.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from data_pipeline.m17_read_contract import (
    STATUS_FROZEN, STATUS_NEEDS_REVIEW, ReadContract, apply_contract,
)
from data_pipeline.m17_readers import Origin
from data_pipeline.m17_stage_runner import (
    AllocationLedger, SourceFailure, StageNotAdmissible, read_allocation,
    require_admissible, run_allocation, stage_totals, verify_payload_identity,
)

SEMANTICS = {
    "content_fields": ["text"],
    "record_identity": {"fields": ["id"]},
    "split": {"assign": "train"},
    "decoding": {"encoding": "utf-8"},
    "document_grouping": {"unit": "row"},
    "metadata_kept": ["url", "id"],
    "ignore": {"field_values": {"lang": ["xx"]}},
    "container_traversal": None,
    "parser_version": "test-v1",
}


def _contract(status: str = STATUS_FROZEN, family: str = "jsonl_gz") -> ReadContract:
    return ReadContract(allocation_id="demo", status=status, reader_family=family,
                        semantics=SEMANTICS, capabilities={})


def _payload(tmp: Path) -> Path:
    rows = [
        {"id": "a", "text": "keep me", "url": "https://example.invalid/a", "lang": "en"},
        {"id": "b", "text": "drop me", "url": "https://example.invalid/b", "lang": "xx"},
        {"id": "c", "text": "keep me too", "url": "https://example.invalid/c", "lang": "th"},
    ]
    path = tmp / "payload.jsonl.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    return path


def test_the_runner_refuses_to_open_the_network_when_not_admissible() -> None:
    with pytest.raises(StageNotAdmissible, match="SEMANTIC_CONTRACTS_READY"):
        require_admissible(network_enabled=True, admissible=False,
                           evidence={"ACQUISITION_LAYER_READY": True,
                                     "SEMANTIC_CONTRACTS_READY": False})


def test_a_non_admissible_stage_may_still_run_with_the_network_closed() -> None:
    require_admissible(network_enabled=False, admissible=False, evidence={"E2E_READY": False})


def test_bytes_whose_identity_does_not_match_the_manifest_are_refused() -> None:
    with pytest.raises(SourceFailure, match="does not match the frozen identity"):
        verify_payload_identity({"evidence_sha256": "deadbeef"},
                                expected_sha256="cafebabe", allocation_id="demo")


def test_an_unreviewed_contract_refuses_to_read_rather_than_guessing(tmp_path: Path) -> None:
    ledger = AllocationLedger(allocation_id="demo")
    with pytest.raises(PermissionError, match="have not been reviewed"):
        list(read_allocation(allocation_id="demo", contract=_contract(STATUS_NEEDS_REVIEW),
                             containers=[_payload(tmp_path)], source={},
                             admitted_budget_bytes=1 << 20, ledger=ledger))


def test_acquire_to_m17record_end_to_end_under_a_frozen_contract(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    ledger = AllocationLedger(allocation_id="demo")
    records = list(read_allocation(
        allocation_id="demo", contract=_contract(), containers=[payload],
        source={"source_dataset": "demo/ds", "source_family": "text",
                "immutable_revision": "rev1"},
        admitted_budget_bytes=1 << 20, ledger=ledger))

    assert [record.content for record in records] == ["keep me", "keep me too"]
    assert ledger.rows_read == 3
    assert ledger.rows_ignored_by_contract == 1, "the contract's ignore rule must be applied"
    assert ledger.records_emitted == 2
    assert all(record.source_revision == "rev1" for record in records)
    assert all(record.split == "train" for record in records)
    # Identity carries where the row came from, so a record traces back to a
    # container and offset rather than only to a dataset name. Two rows with
    # identical text would still be distinct records.
    assert records[0].provenance_chain[0] == "demo"
    assert records[0].provenance_chain[1].endswith("@0")
    assert records[1].provenance_chain[1].endswith("@2")
    assert records[0].document_id != records[1].document_id


def test_reading_is_deterministic_across_repeats(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    def run() -> list[str]:
        ledger = AllocationLedger(allocation_id="demo")
        return [record.document_id for record in read_allocation(
            allocation_id="demo", contract=_contract(), containers=[payload],
            source={}, admitted_budget_bytes=1 << 20, ledger=ledger)]

    assert run() == run()


def test_ingest_stops_at_the_admitted_budget(tmp_path: Path) -> None:
    ledger = AllocationLedger(allocation_id="demo")
    records = list(read_allocation(
        allocation_id="demo", contract=_contract(), containers=[_payload(tmp_path)],
        source={}, admitted_budget_bytes=8, ledger=ledger))
    assert len(records) == 1
    assert ledger.stopped_at_budget
    # Stopping ingest is not a claim about acquisition: the container was
    # already fetched in full before the first row was produced.
    assert ledger.network_transfer_bytes == 0


def test_a_frozen_contract_naming_absent_fields_is_a_stop_condition() -> None:
    contract = ReadContract(allocation_id="demo", status=STATUS_FROZEN, reader_family="jsonl",
                            semantics={**SEMANTICS, "content_fields": ["body"]}, capabilities={})
    with pytest.raises(ValueError, match="does not match the frozen contract"):
        apply_contract(contract, origin=Origin("c", None, 0), row={"text": "hello"})


def test_a_source_failure_is_reported_and_never_substituted(tmp_path: Path) -> None:
    def acquire(_source, **_kwargs):
        raise OSError("upstream returned 503")

    ledger, records = run_allocation(
        allocation_id="demo", source={}, contract=_contract(), acquire=acquire,
        acquire_kwargs={}, plan={"selected_bytes": 1024}, expected_sha256=None,
        admitted_budget_bytes=1 << 20)

    assert records == []
    assert ledger.failures and "503" in ledger.failures[0]
    assert ledger.logical_selected_bytes == 1024, "the plan is still reported"
    totals = stage_totals([ledger])
    assert totals["allocations_failed"] == ["demo"]
    assert totals["records_emitted"] == 0


def test_totals_keep_transfer_and_resident_bytes_apart() -> None:
    downloaded = AllocationLedger(allocation_id="net", network_transfer_bytes=500,
                                  new_materialized_bytes=500, admitted_corpus_bytes=100)
    resident = AllocationLedger(allocation_id="local", existing_local_input_bytes=8_000_000_000,
                                admitted_corpus_bytes=100)
    totals = stage_totals([downloaded, resident])
    assert totals["network_transfer_bytes"] == 500
    assert totals["new_materialized_bytes"] == 500
    assert totals["existing_local_input_bytes"] == 8_000_000_000
    assert totals["admitted_corpus_bytes"] == 200
