"""Adversarial tests for the physical envelope of a staged run.

These exist because three plausible-sounding beliefs each turned out to be
false, and each one would have let a "100 MB stage" pull tens of gigabytes
while reporting entirely truthful numbers:

    a callable adapter   != an executable pipeline
    a streaming reader   != a bounded acquisition
    a known unit size    != a bounded acquisition

The happy path is not what needs defending here.  Each test below pins one of
those refutations so it cannot quietly come back.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_pipeline.m17_envelope import (
    ACQUISITION_PROFILES,
    StageCeilings,
    acquisition_profile,
    allocation_envelope,
    stage_envelope,
)
from data_pipeline.m17_execution import plan_stage_selection, stage_budget_bytes
from data_pipeline.m17_pilot import load_pilot_config
from data_pipeline.m17_read_contract import (
    REASON_ENVELOPE_EXCEEDS,
    REASON_ENVELOPE_UNKNOWN,
    REASON_UNBOUNDED,
    STATUS_FROZEN,
    ReadContract,
    stage_eligibility,
)
from data_pipeline.m17_readers import IMPLEMENTED_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "configs" / "m17_acquisition_manifests"
STAGE_BYTES = 100 * 1024 * 1024
GENEROUS = StageCeilings(allocation_network_ceiling_bytes=1 << 40,
                         allocation_new_disk_ceiling_bytes=1 << 40, allocation_temp_disk_ceiling_bytes=1 << 40)


def _frozen_contract(allocation_id: str, **capabilities) -> ReadContract:
    return ReadContract(allocation_id=allocation_id, status="FROZEN", reader_family="jsonl",
                        semantics={}, capabilities=capabilities)


def _stage_plans() -> list[tuple[str, dict, dict]]:
    config = load_pilot_config(ROOT / "configs" / "m17_pilot_16gb.yaml")
    corpus = sum(int(source.raw["target_raw_bytes"]) for source in config.sources)
    rows = []
    for source in config.sources:
        manifest = json.loads((MANIFESTS / f"{source.id}.json").read_text(encoding="utf-8"))
        budget = stage_budget_bytes(int(source.raw["target_raw_bytes"]),
                                    stage_total_bytes=STAGE_BYTES, corpus_total_bytes=corpus)
        rows.append((source.id, manifest,
                     plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget)))
    return rows


def test_a_whole_file_downloader_may_never_claim_a_bounded_capability() -> None:
    """Successor to the early-abort tripwire, which has now fired.

    The tripwire asserted that *no* adapter could abort a transfer safely. That
    was true when written and became false when ``http_range_snapshot`` landed
    with tests behind each clause of its claim — which is what the tripwire
    existed to force, so it was retired rather than relaxed.

    What still needs guarding is the failure it was really protecting against:
    an adapter that downloads whole objects picking up a bounded capability by
    association. Every profile below fetches to completion and verifies the
    finished object, so aborting one leaves bytes that fail their own check.
    """

    # Adapters that earned the capability, each with the tests that prove every
    # clause of its claim. Adding a name here is a review, not a convenience:
    # what is being asserted is that the tests exist, not that the code looks
    # careful.
    earned = {
        "http_range_snapshot": "tests/test_m17_range_adapter.py",
        "hf_range_snapshot": "tests/test_m17_hf_range.py",
    }
    whole_file = {name: profile for name, profile in ACQUISITION_PROFILES.items()
                  if name not in earned}
    for path in earned.values():
        assert (ROOT / path).is_file(), f"{path} is cited as proof and does not exist"
    assert whole_file, "the guard is vacuous if the registry is empty"
    for name, profile in whole_file.items():
        assert not profile.early_abort_safe, f"{name} claims early abort without earning it"
        assert not profile.partial_fetch_supported, f"{name} claims partial fetch untested"


def test_a_bounded_adapter_cannot_bound_a_format_no_class_covers() -> None:
    """Range support is the server's; being addressable at all is the format's.

    This asserted that Parquet was unboundable, which was true when written:
    its schema lives in a footer and a prefix decodes to nothing. B2 made it
    false by addressing row groups through that same footer, so the tripwire is
    retargeted rather than deleted. What still has to hold is the property it
    was protecting -- declaring an adapter abort-safe must not make every
    container it can reach boundable -- so it now asserts it of the families no
    implemented class covers: a tar member's offset needs the members before it,
    an lrzip stream matches across the whole file, a git tree is not one object.
    """

    profile = ACQUISITION_PROFILES["http_range_snapshot"]
    envelope = {"streaming_transport": profile.streaming_transport,
                "acquisition_early_abort_safe": profile.early_abort_safe,
                "transfer_envelope_known": False, "materialization_envelope_known": False}
    capabilities = {"streaming_ingest": True, "early_stop_safe": True}

    def verdict(family: str) -> dict:
        contract = ReadContract(allocation_id="demo", status=STATUS_FROZEN,
                                reader_family=family, semantics={}, capabilities=capabilities)
        return stage_eligibility("demo", contract, envelope=envelope,
                                 ceilings=StageCeilings(1 << 30, 1 << 30, 1 << 30),
                                 implemented_families=IMPLEMENTED_FAMILIES)

    assert verdict("jsonl_zst")["eligible"], "a line-delimited prefix is genuinely bounded"
    assert verdict("parquet")["eligible"], "B2 addresses row groups through the footer"
    for family in ("tar_gz", "sql_lrz", "git_tree", "json_bz2"):
        assert "UNBOUNDED_FOR_STAGE" in verdict(family)["reasons"], (
            f"{family} has no implemented boundedness class and must not be eligible")


def test_a_resident_artifact_costs_no_new_disk_and_is_counted_once() -> None:
    """Two allocations, one archive on disk: the stage pays for it zero times.

    CodeNet is reachable through two allocations. Summing materialization
    naively would report 15.9 GB of disk pressure from a file the stage neither
    downloads nor copies.
    """

    plan = {"selected_bytes": 7956 << 20, "sizes_pinned": True, "selected_units": ["codenet.tar.gz"]}
    shared = "sha256:the-same-archive"
    envelopes = [
        allocation_envelope(allocation_id=name, entrypoint="verified_archive_manifest",
                            plan=plan, admitted_limit=1 << 20, artifact_identity=shared)
        for name in ("repair_project_codenet", "code_project_codenet_source_manifest")
    ]
    for row in envelopes:
        assert row["cold_cache_transfer_bytes"] == 0
        assert row["new_materialized_bytes"] == 0
        assert row["existing_local_input_bytes"] == 7956 << 20

    summary = stage_envelope(envelopes, stage_target_admitted_bytes=STAGE_BYTES, ceilings=None)
    assert summary["distinct_resident_artifacts"] == 1
    assert summary["existing_local_input_bytes_deduplicated"] == 7956 << 20
    assert summary["planned_new_materialized_bytes_min"] == 0


def test_streaming_transport_alone_does_not_make_an_adapter_abortable() -> None:
    """acquire_http_objects streams, and still writes every byte of the body."""

    http = acquisition_profile("http_snapshot")
    assert http.streaming_transport
    assert not http.early_abort_safe and not http.partial_fetch_supported


def test_git_blob_filter_is_not_partial_acquisition() -> None:
    """--filter=blob:none is undone by the checkout that follows it."""

    git = acquisition_profile("git_commit_snapshot")
    assert not git.partial_fetch_supported
    assert git.transfer_rule == "not_derivable_from_manifest"
    assert git.materialization_rule == "not_derivable_from_manifest"


def test_known_selected_bytes_do_not_imply_a_known_transfer_envelope() -> None:
    envelope = allocation_envelope(
        allocation_id="math_mathlib4", entrypoint="git_commit_snapshot",
        plan={"selected_bytes": 20 << 20, "sizes_pinned": True, "selected_units": ["a"]},
        admitted_limit=1 << 20,
    )
    assert envelope["logical_selected_bytes"] == 20 << 20
    assert not envelope["transfer_envelope_known"]
    assert envelope["cold_cache_transfer_bytes"] is None


def test_a_first_unit_larger_than_the_budget_is_not_bounded_by_knowing_its_size() -> None:
    """The exact shape of the CodeNet defect: pinned size, 4000x the budget."""

    plan = {"selected_bytes": 7956 << 20, "sizes_pinned": True, "selected_units": ["codenet.tar.gz"]}
    envelope = allocation_envelope(allocation_id="repair_project_codenet",
                                   entrypoint="hf_dataset_revision", plan=plan,
                                   admitted_limit=1_966_080)
    verdict = stage_eligibility(
        "repair_project_codenet", _frozen_contract("repair_project_codenet"),
        envelope=envelope,
        ceilings=StageCeilings(allocation_network_ceiling_bytes=200 << 20,
                               allocation_new_disk_ceiling_bytes=200 << 20, allocation_temp_disk_ceiling_bytes=200 << 20),
        implemented_families=frozenset({"jsonl"}),
    )
    assert verdict["selection_size_pinned"] is True
    assert not verdict["eligible"]
    assert REASON_ENVELOPE_EXCEEDS in verdict["reasons"]
    assert REASON_UNBOUNDED in verdict["reasons"]


def test_streaming_reader_behind_a_whole_file_downloader_is_unbounded() -> None:
    """The reader can stop at row one; the adapter already paid for the file."""

    envelope = allocation_envelope(
        allocation_id="knowledge_wikipedia_th_en", entrypoint="http_snapshot",
        plan={"selected_bytes": 0, "sizes_pinned": False, "selected_units": ["dump.bz2"]},
        admitted_limit=10 << 20,
    )
    verdict = stage_eligibility(
        "knowledge_wikipedia_th_en",
        _frozen_contract("knowledge_wikipedia_th_en", streaming_ingest=True, early_stop_safe=True),
        envelope=envelope, ceilings=GENEROUS, implemented_families=frozenset({"jsonl"}),
    )
    assert verdict["streaming_ingest"] and verdict["early_stop_safe"]
    assert not verdict["deterministic_stop_rule"], "reader capability must not stand in for the adapter"
    assert not verdict["eligible"]
    assert REASON_ENVELOPE_UNKNOWN in verdict["reasons"]
    assert REASON_UNBOUNDED in verdict["reasons"]


def test_an_allocation_inside_its_ceilings_is_eligible() -> None:
    envelope = allocation_envelope(
        allocation_id="math_mathpile_commercial", entrypoint="hf_dataset_revision",
        plan={"selected_bytes": 12 << 20, "sizes_pinned": True, "selected_units": ["a.jsonl.gz"]},
        admitted_limit=8 << 20,
    )
    verdict = stage_eligibility(
        "math_mathpile_commercial", _frozen_contract("math_mathpile_commercial"),
        envelope=envelope,
        ceilings=StageCeilings(allocation_network_ceiling_bytes=64 << 20,
                               allocation_new_disk_ceiling_bytes=64 << 20, allocation_temp_disk_ceiling_bytes=64 << 20),
        implemented_families=frozenset({"jsonl"}),
    )
    # Transferring 12 MB to admit 8 MB is fine; the defect was never "acquisition
    # exceeds the admitted budget", it was "acquisition exceeds it by 4000x".
    assert verdict["eligible"], verdict["reasons"]


def test_ceilings_must_be_declared_rather_than_inferred_from_the_corpus_budget() -> None:
    envelope = allocation_envelope(
        allocation_id="x", entrypoint="generated_freeze",
        plan={"selected_bytes": 1 << 20, "sizes_pinned": True, "selected_units": ["a"]},
        admitted_limit=1 << 20)
    verdict = stage_eligibility("x", _frozen_contract("x"), envelope=envelope, ceilings=None,
                                implemented_families=frozenset({"jsonl"}))
    assert not verdict["eligible"]
    assert "STAGE_CEILINGS_NOT_DECLARED" in verdict["reasons"]


def test_a_new_adapter_must_declare_its_envelope_before_it_can_stage() -> None:
    with pytest.raises(ValueError, match="no declared acquisition profile"):
        acquisition_profile("some_future_adapter")


def test_frozen_manifests_still_reproduce_the_oversize_stage_evidence() -> None:
    """Preserve the measurement that exposed the defect.

    On the manifests pinned today, a nominal 100 MB stage plans tens of
    gigabytes of physical acquisition.  Bounds are deliberately loose so a
    re-pin does not fail the test, but a silent return to "the plan fits"
    would.
    """

    envelopes = []
    for allocation_id, manifest, plan in _stage_plans():
        entrypoint = {
            "hf_dataset_tree": "hf_dataset_revision",
            "http_object_manifest": "http_snapshot",
            "git_tree": "git_commit_snapshot",
            "verified_local_artifact": "verified_archive_manifest",
            "composite_materialization_plan": "composite_local_manifest",
            "generated_materialization_plan": "generated_freeze",
        }[manifest["manifest_kind"]]
        envelopes.append(allocation_envelope(
            allocation_id=allocation_id, entrypoint=entrypoint, plan=plan,
            admitted_limit=plan["budget_bytes"]))

    summary = stage_envelope(envelopes, stage_target_admitted_bytes=STAGE_BYTES, ceilings=None)
    logical_gb = summary["planned_logical_source_bytes"] / 2 ** 30
    network_gb = summary["cold_cache_transfer_min"] / 2 ** 30

    assert logical_gb > 40, f"logical selection collapsed to {logical_gb:.1f} GB"
    assert network_gb > 15, f"known network floor collapsed to {network_gb:.1f} GB"
    # Unknown envelopes exist, so there is no maximum to state.
    assert summary["cold_cache_transfer_max"] is None
    assert summary["envelope_unknown_allocations"]
    assert not summary["physical_envelope_ready"]

    worst = max(envelopes, key=lambda row: row["logical_selected_bytes"] / max(1, row["admitted_corpus_bytes_limit"]))
    ratio = worst["logical_selected_bytes"] / worst["admitted_corpus_bytes_limit"]
    assert ratio > 1000, f"worst overshoot fell to {ratio:.0f}x for {worst['allocation_id']}"


def test_a_bounded_adapter_is_charged_its_ceiling_not_the_object_it_stopped_reading() -> None:
    """The envelope has to model the adapter, not the object.

    ``http_range_snapshot`` stops at a declared ceiling, so charging it for the
    whole selected object would report tens of gigabytes for a fetch that costs
    megabytes — and would defer exactly the allocations the bounded path exists
    to admit. HPLT's selected shard is the real case: 16.9 GB selected, a few
    MB transferred.
    """

    plan = {"selected_bytes": 16_866_915_322, "sizes_pinned": True,
            "selected_units": ["6_1.jsonl.zst"], "sampling_unit": "record"}
    ceilings = StageCeilings(allocation_network_ceiling_bytes=8 << 20,
                             allocation_new_disk_ceiling_bytes=256 << 20, allocation_temp_disk_ceiling_bytes=256 << 20)

    bounded = allocation_envelope(allocation_id="thai_hplt3", entrypoint="http_range_snapshot",
                                  plan=plan, admitted_limit=4_587_520, ceilings=ceilings)
    assert bounded["cold_cache_transfer_bytes"] == 8 << 20
    assert bounded["logical_selected_bytes"] == 16_866_915_322

    whole_file = allocation_envelope(allocation_id="thai_hplt3", entrypoint="http_snapshot",
                                     plan=plan, admitted_limit=4_587_520, ceilings=ceilings)
    assert whole_file["cold_cache_transfer_bytes"] == 16_866_915_322


def test_a_bounded_adapter_without_a_declared_ceiling_has_no_envelope_at_all() -> None:
    """Fail closed: no ceiling must never read as no cost."""

    plan = {"selected_bytes": 16_866_915_322, "sizes_pinned": True,
            "selected_units": ["6_1.jsonl.zst"], "sampling_unit": "record"}
    envelope = allocation_envelope(allocation_id="thai_hplt3", entrypoint="http_range_snapshot",
                                   plan=plan, admitted_limit=4_587_520, ceilings=None)
    assert not envelope["transfer_envelope_known"]
    assert not envelope["materialization_envelope_known"]
