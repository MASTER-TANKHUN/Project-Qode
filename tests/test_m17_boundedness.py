"""BoundednessV2, tested on the beliefs it exists to stop being treated as proof.

The model replaces a single format test with four classes, which widens what can
be called bounded. Everything worth testing here is a way that widening could
become a licence: zero network standing in for an envelope, a class claimed
before the capability exists, a composite averaging an unbounded component away.
"""

from __future__ import annotations

from data_pipeline.m17_boundedness import (
    B1_BYTE_PREFIX, B2_STRUCTURAL, B3_LOCAL_TRANSFORM, B4_GENERATED, COMPOSITE_DERIVED,
    PROVEN_CLASSES, REASON_COMPONENT_UNBOUNDED, REASON_ENVELOPE_EXCEEDED,
    REASON_ENVELOPE_MISSING, REASON_NOT_IMPLEMENTED, REASON_NO_COMPONENTS,
    REASON_UNKNOWN_CLASS, REQUIRED_ENVELOPES, BoundednessClaim, derive_composite,
    evaluate_claim, within_stage_ceilings,
)
from data_pipeline.m17_envelope import StageCeilings

HPLT = {
    "boundedness_class": B1_BYTE_PREFIX,
    "envelopes": {"max_network_bytes": 4194304, "max_new_disk_bytes": 4194304,
                  "stop_behavior": "fail closed when the allocation ceiling is spent"},
}


def test_a_complete_claim_in_an_implemented_class_is_bounded() -> None:
    claim = evaluate_claim("thai_hplt3", HPLT)
    assert claim.bounded
    assert claim.class_id == B1_BYTE_PREFIX


def test_zero_network_is_not_by_itself_a_bound() -> None:
    """The whole reason B3 is not called "local".

    A 4 TB archive on disk and a generator that never terminates both transfer
    zero bytes. What makes a local transform bounded is the temp, memory, time
    and output it declares -- and declaring none of them while pointing at the
    absent network leg is the failure this class was split out to catch.
    """

    claim = evaluate_claim("repair_runbugrun", {
        "boundedness_class": B3_LOCAL_TRANSFORM,
        "envelopes": {"max_network_bytes": 0},
    })
    assert not claim.bounded
    assert REASON_ENVELOPE_MISSING in claim.reasons
    assert "max_temp_bytes" in claim.envelopes["_not_declared"]


def test_generated_is_not_automatically_bounded() -> None:
    """A source with no input artifact still needs a generation budget."""

    claim = evaluate_claim("synthetic_verified_math", {
        "boundedness_class": B4_GENERATED, "envelopes": {"determinism": "seed 17"},
    })
    assert not claim.bounded
    assert set(claim.envelopes["_not_declared"]) == {
        "max_records", "max_output_bytes", "max_wall_seconds", "stop_behavior"}


def test_a_class_may_not_be_claimed_before_the_capability_exists() -> None:
    """A complete, honest declaration is still not a licence to run.

    The gate would be authorizing a stage against an adapter nobody has written.
    This was originally asserted against B2, which has since been implemented;
    it is asserted against B4 now, and should be retargeted again rather than
    deleted whenever the last class lands.
    """

    claim = evaluate_claim("synthetic_verified_math", {
        "boundedness_class": B4_GENERATED,
        "envelopes": {"max_records": 1000, "max_output_bytes": 4194304,
                      "max_wall_seconds": 600, "determinism": "seed 17",
                      "stop_behavior": "fail closed"},
    })
    assert not claim.bounded
    assert claim.reasons == (REASON_NOT_IMPLEMENTED,)
    assert not claim.envelopes.get("_not_declared"), "the declaration itself is complete"


def test_every_class_in_the_model_declares_what_it_requires() -> None:
    assert set(REQUIRED_ENVELOPES) == {B1_BYTE_PREFIX, B2_STRUCTURAL, B3_LOCAL_TRANSFORM,
                                       B4_GENERATED}
    assert COMPOSITE_DERIVED not in REQUIRED_ENVELOPES, (
        "a composite must not be able to declare its own boundedness; it is derived "
        "from the components it resolves to")
    assert set(PROVEN_CLASSES) <= set(REQUIRED_ENVELOPES)
    for class_id, required in REQUIRED_ENVELOPES.items():
        assert "stop_behavior" in required, class_id


def test_an_unknown_class_is_refused_rather_than_defaulted() -> None:
    claim = evaluate_claim("somewhere", {"boundedness_class": "B9_TRUST_ME"})
    assert claim.reasons == (REASON_UNKNOWN_CLASS,)


def test_a_missing_declaration_is_not_an_empty_one() -> None:
    assert evaluate_claim("nothing", None).reasons == (REASON_ENVELOPE_MISSING,)


def test_a_complete_claim_can_still_be_too_large_for_a_stage() -> None:
    """"Bounded" and "affordable here" are different sentences.

    Keeping them apart is what lets a source be reported as reader implemented,
    execution deferred -- rather than as a source that cannot be bounded.
    """

    claim = evaluate_claim("thai_hplt3", HPLT)
    tight = within_stage_ceilings(claim, StageCeilings(1024, 1024, 1024))
    assert tight.reasons == (REASON_ENVELOPE_EXCEEDED,)
    assert tight.class_id == B1_BYTE_PREFIX, "the class survives; only this stage refuses it"
    roomy = within_stage_ceilings(claim, StageCeilings(8388608, 8388608, 8388608))
    assert roomy.bounded


def _bounded(identity: str, network: int, temp: int = 0) -> BoundednessClaim:
    return BoundednessClaim(identity, B1_BYTE_PREFIX,
                            {"max_network_bytes": network, "max_temp_bytes": temp,
                             "max_new_disk_bytes": network, "stop_behavior": "fail closed"})


def test_a_composite_pays_once_for_a_component_it_names_twice() -> None:
    """The arithmetic that must be derived rather than asserted."""

    shared = _bounded("sha256:aaa", 1_000_000, temp=500_000)
    claim = derive_composite("english_common_pile_prose",
                             [("sha256:aaa", shared), ("sha256:aaa", shared),
                              ("sha256:bbb", _bounded("sha256:bbb", 250_000))])
    assert claim.bounded
    assert claim.envelopes["max_network_bytes"] == 1_250_000, "not 2,250,000"
    assert claim.envelopes["unique_component_count"] == 2
    assert claim.envelopes["component_reference_count"] == 3
    assert claim.components == ("sha256:aaa", "sha256:bbb")


def test_composite_temp_is_summed_over_every_reference_not_only_unique_ones() -> None:
    """Resident bytes are free to fetch and not free to compose.

    Deduplicating the network leg is correct; deduplicating the working set
    would understate what the stage has to hold at once.
    """

    shared = _bounded("sha256:aaa", 1_000_000, temp=500_000)
    claim = derive_composite("repo_docs", [("sha256:aaa", shared), ("sha256:aaa", shared)])
    assert claim.envelopes["max_network_bytes"] == 1_000_000
    assert claim.envelopes["max_temp_bytes"] == 1_000_000


def test_one_unbounded_component_makes_the_composite_unbounded() -> None:
    """A composite cannot average an unbounded component away."""

    claim = derive_composite("repo_tests", [
        ("sha256:aaa", _bounded("sha256:aaa", 1_000)),
        ("sha256:ccc", evaluate_claim("sha256:ccc", {"boundedness_class": B3_LOCAL_TRANSFORM,
                                                     "envelopes": {"max_network_bytes": 0}})),
    ])
    assert not claim.bounded
    assert REASON_COMPONENT_UNBOUNDED in claim.reasons


def test_a_composite_resolving_to_nothing_is_not_vacuously_bounded() -> None:
    """Otherwise an unresolved composite is the cheapest way to look bounded."""

    claim = derive_composite("change_custom_histories", [])
    assert not claim.bounded
    assert claim.reasons == (REASON_NO_COMPONENTS,)


def test_the_runbugrun_manifest_records_its_transition_rather_than_replacing_it() -> None:
    """Re-pinned before decompression, not documented after it.

    V1 acquired this artifact as identity evidence and forbade ingesting it. The
    decision to write the reader changes that, and the manifest has to say so
    *before* any code reads the payload -- otherwise the code runs against a
    frozen declaration and the document is corrected to match afterwards.
    """

    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (root / "configs/m17_acquisition_manifests/repair_runbugrun.json").read_text("utf-8"))
    assert manifest["acquisition_revision"] == "RUNBUGRUN_ACQUISITION_V2"
    assert manifest["supersedes"]["acquisition_revision"] == "RUNBUGRUN_ACQUISITION_V1"
    assert "do not unpack or ingest" in manifest["supersedes"]["artifact_purpose"]
    # Payload identity is not what changed, and re-pinning must not smuggle it.
    assert manifest["payload_expected_size"] == 120_501_798
    assert manifest["payload_expected_sha256"].startswith("c46225277296add8")

    claim = evaluate_claim("repair_runbugrun", manifest["boundedness"])
    assert not claim.bounded, "the envelope is not measurable until lrzip is installed"
    assert claim.class_id == B3_LOCAL_TRANSFORM
    # The 2 GB intermediate stays visible even though nothing is downloaded.
    assert claim.envelopes["max_network_bytes"] == 0
    assert claim.envelopes["max_temp_bytes"] == 2_099_563_917


def test_b2_is_now_a_proven_class_and_names_its_proof() -> None:
    """Row-group addressing exists, so the class it enables may be claimed."""

    assert B2_STRUCTURAL in PROVEN_CLASSES
    assert "test_m17_rowgroup" in PROVEN_CLASSES[B2_STRUCTURAL]
    claim = evaluate_claim("thai_fineweb2_candidate", {
        "boundedness_class": B2_STRUCTURAL,
        "envelopes": {"max_index_probe_bytes": 7884193, "max_unit_bytes": 4194304,
                      "max_network_bytes": 12582912, "max_new_disk_bytes": 4194304,
                      "stop_behavior": "fail closed"}})
    assert claim.bounded


def test_envelope_evidence_reports_numbers_recorded_without_a_basis() -> None:
    """A ceiling nobody can explain is not evidence, whatever its value.

    Deterministic quantities are arithmetic over the request structure;
    empirical ones have to be observed. Either way the number carries where it
    came from, or the report says which ones do not.
    """

    from data_pipeline.m17_boundedness import (
        DETERMINISTIC_ENVELOPES, EMPIRICAL_ENVELOPES, StageEnvelopeEvidence,
    )

    assert not (DETERMINISTIC_ENVELOPES & EMPIRICAL_ENVELOPES), (
        "a quantity is either derivable before the run or measured during it, not both")

    bare = StageEnvelopeEvidence(
        allocation_id="thai_fineweb2_candidate", boundedness_class=B2_STRUCTURAL,
        requested_stage_contribution_bytes=12_500_000,
        network_bytes_required=7_884_193, peak_rss_bytes=512_000_000)
    assert bare.missing_basis() == ["network_bytes_required", "peak_rss_bytes"]

    explained = StageEnvelopeEvidence(
        allocation_id="thai_fineweb2_candidate", boundedness_class=B2_STRUCTURAL,
        requested_stage_contribution_bytes=12_500_000,
        network_bytes_required=7_884_193, peak_rss_bytes=512_000_000,
        basis={"network_bytes_required": "exact: 8 trailer + 7,884,185 footer",
               "peak_rss_bytes": "measured: peak RSS over the calibration run"})
    assert explained.missing_basis() == []
    assert explained.to_dict()["evidence_version"] == "StageEnvelopeEvidenceV1"


def test_the_contribution_target_is_not_a_ceiling() -> None:
    """They are different sentences and the evidence keeps them apart.

    The target says how much corpus this allocation owes the stage; the ceilings
    say what it may spend getting there. An allocation that can only reach its
    target by exceeding its envelope fails -- it does not get a larger envelope.
    """

    from data_pipeline.m17_boundedness import StageEnvelopeEvidence

    evidence = StageEnvelopeEvidence(
        allocation_id="a", boundedness_class=B1_BYTE_PREFIX,
        requested_stage_contribution_bytes=12_500_000, network_bytes_required=24_000_000)
    payload = evidence.to_dict()
    assert payload["requested_stage_contribution_bytes"] < payload["network_bytes_required"], (
        "spending more physically than the corpus contribution is normal, not a fault")
    assert "requested_stage_contribution_bytes" not in REQUIRED_ENVELOPES[B1_BYTE_PREFIX]
