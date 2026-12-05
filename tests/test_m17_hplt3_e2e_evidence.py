"""The recorded HPLT3 end-to-end run, held to what it claims.

The run itself needs the network, so it lives in a script and writes its
evidence to ``results/m17_hplt3_e2e.json``. These tests are offline: they read
that file and check the claims are internally consistent and actually
substantive — a recorded ``True`` next to an empty list proves nothing, and an
earlier version of the script had exactly that bug.

They also pin the facts the re-pin depends on, so a manifest edit that quietly
drops shards or switches adapters is caught here rather than at acquisition
time.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results" / "m17_hplt3_e2e.json"
MANIFEST = ROOT / "configs" / "m17_acquisition_manifests" / "thai_hplt3.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("run scripts/m17_hplt3_e2e.py to produce the evidence")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_the_repin_keeps_every_quality_bin(manifest: dict) -> None:
    """Dropping bins to fit a budget would change the corpus, not the plumbing."""

    bins = sorted(row["quality_bin"] for row in manifest["objects"])
    assert bins == [5, 6, 7, 8, 9, 10]
    assert sum(int(row["size"]) for row in manifest["objects"]) == 88_260_118_793
    assert manifest["acquisition_adapter"] == "http_range_snapshot"
    assert manifest["reader_family"] == "jsonl_zst"


def test_the_manifest_claims_no_object_level_cryptographic_identity(manifest: dict) -> None:
    """The publisher cannot support that claim, so the manifest must not make it."""

    identity = manifest["cryptographic_identity"]
    assert identity["scope"] == "FETCHED_PREFIX_ONLY"
    assert identity["sha256"] is None
    assert manifest["remote_object_identity"]["publisher_checksums"] is None
    assert "not a content hash" in manifest["remote_object_identity"]["etag_class"]
    for row in manifest["objects"]:
        assert "sha256" not in row, f"{row['key']} implies an object hash nobody computed"


def test_the_run_stayed_inside_its_declared_ceiling(evidence: dict) -> None:
    assert evidence["within_declared_ceiling"]
    # Checked on the cold-cache figure. The actual figure is zero on a cached
    # re-run, and a ceiling that only holds while a cache survives is not a
    # ceiling.
    assert evidence["cold_cache_transfer_bytes"] <= evidence["declared_transfer_ceiling_bytes"]
    assert evidence["cold_cache_transfer_bytes"] >= evidence["actual_network_bytes"]
    assert evidence["cold_cache_transfer_bytes"] > 0


def test_the_shard_tested_is_the_one_the_frozen_planner_selects(evidence: dict) -> None:
    """An earlier probe used bin 10; the planner picks by hash, and picked another.

    Passing an end-to-end test on a shard the plan does not select would prove
    the adapter works somewhere and say nothing about this allocation.
    """

    selected = evidence["plan"]["selected_units"]
    assert len(selected) == 1
    assert evidence["selected_unit"]["key"] == selected[0]
    assert evidence["selected_unit"]["key"] != "10_1.jsonl.zst"
    assert evidence["plan"]["source_revision"].startswith("hplt3-tha_Thai-manifest-")


def test_equivalence_is_reported_over_a_non_empty_comparison(evidence: dict) -> None:
    """Guard against the vacuous pass: True over nothing compared."""

    short = evidence["prefixes"]["short"]
    long = evidence["prefixes"]["long"]
    assert short["complete_records"] > 100
    assert long["complete_records"] > short["complete_records"]
    assert evidence["kept_metadata_reaches_the_record"]
    assert evidence["sample_record_id"], "an id comparison over empty values proves nothing"
    assert evidence["prefix_equivalence_all_pass"]
    assert set(evidence["prefix_equivalence"]) == {
        "record_sequence", "text", "id", "document_id", "canonical_bytes", "provenance"}


def test_both_prefixes_came_from_one_object_generation(evidence: dict) -> None:
    assert evidence["same_object_generation"]
    identities = [row["identity"] for row in evidence["prefixes"].values()]
    assert len({row["total_object_bytes"] for row in identities}) == 1
    assert len({row["last_modified"] for row in identities}) == 1
    assert len({row["prefix_sha256"] for row in identities}) == 2, "different ranges, same hash?"


def test_the_partial_final_record_was_discarded_not_repaired(evidence: dict) -> None:
    for row in evidence["prefixes"].values():
        assert row["discarded_partial_bytes"] > 0


def test_the_allocations_whole_stage_share_fits_inside_the_prefix(evidence: dict) -> None:
    """The result that makes this allocation stageable at all.

    The selected shard is 16.9 GB. The admitted budget is satisfied from part of
    a 2 MiB prefix, so the acquisition cost is four orders of magnitude below
    the object — without touching selection semantics or the quality mix.
    """

    stop = evidence["admitted_byte_stop"]
    assert stop["stopped_before_exhausting_prefix"], (
        "the budget was not reached inside the prefix, so this run does not show "
        "the allocation's share is affordable")
    assert stop["admitted_bytes"] <= stop["admitted_budget_bytes"]
    assert evidence["selected_unit"]["object_bytes"] > 1000 * evidence["cold_cache_transfer_bytes"]


def test_provenance_names_the_manifest_unit_not_a_local_path(evidence: dict) -> None:
    """Cross-machine determinism: identity must not depend on where bytes landed."""

    provenance = evidence["sample_provenance"]
    assert provenance[0] == "thai_hplt3"
    assert provenance[1].startswith(evidence["selected_unit"]["key"])
    assert "#None" not in provenance[1]
    assert ":" not in provenance[1] and "\\" not in provenance[1], "looks like a local path"


def test_transport_bytes_and_admitted_records_are_recorded_separately(evidence: dict) -> None:
    """The transport hash is not the corpus's identity.

    2 MiB was pulled and decoded to 1,315 records; the corpus admitted 728. A
    hash over the fetched bytes therefore covers material the corpus never took,
    so acquisition evidence and corpus identity are kept as two fields with two
    scopes rather than one number doing both jobs.
    """

    fetched = evidence["fetched_prefix"]
    consumed = evidence["consumed_record_prefix"]
    assert fetched["transport_prefix_sha256"] != consumed["canonical_record_digest"]
    assert consumed["records_admitted"] < consumed["records_decoded_from_transport_prefix"]
    assert consumed["last_admitted_record_id"]
    assert fetched["transport_range"].startswith("bytes 0-")


def test_the_contract_is_frozen_and_excludes_the_markup_representation() -> None:
    """`xml` carries the same document; admitting both would duplicate content."""

    from data_pipeline.m17_read_contract import STATUS_FROZEN, load_read_contracts

    contract = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")["thai_hplt3"]
    assert contract.status == STATUS_FROZEN
    assert contract.semantics["content_fields"] == ["text"]
    assert "xml" not in contract.semantics["content_fields"]
    assert "xml" not in (contract.semantics["metadata_kept"] or [])
    assert contract.semantics["decoding"]["xml_fallback"] is False
    identity = contract.semantics["record_identity"]
    assert identity["fields"] == ["id"] and identity["require_nonempty"]
    assert identity["origin_scope"] == "unit"


def test_the_declared_ceiling_is_stage_specific_and_evidence_backed() -> None:
    """A ceiling is a fact about this stage, not a property of the source."""

    ceilings = json.loads(
        (ROOT / "configs/m17_stage_100mb_ceilings.json").read_text(encoding="utf-8"))
    assert ceilings["stage_default"] is None, "an undeclared default must stay undeclared"
    entry = ceilings["per_allocation"]["thai_hplt3"]
    assert entry["allocation_network_ceiling_bytes"] == 4_194_304
    assert entry["evidence"] == "results/m17_hplt3_e2e.json"
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["cold_cache_transfer_bytes"] <= entry["allocation_network_ceiling_bytes"], (
        "the declared ceiling must cover what the measurement actually cost")
