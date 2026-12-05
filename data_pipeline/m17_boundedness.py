"""Boundedness as a capability with classes, rather than a single format test.

M1.7 had been asking one question — is this container's byte prefix decodable —
and treating the answer as though it were the question *can this allocation be
executed under a declared physical envelope*.  Those are different.  A Parquet
object is not prefix-decodable and is one of the most boundable formats there
is: its footer names the byte range of every row group, so a bounded probe of
the index yields a bounded read of one unit out of a 4.8 GB object.  Conversely
a local file is not bounded merely by being local; a 4 TB archive on disk and a
generator that never terminates both transfer zero bytes.

So boundedness is declared per class, and each class has to publish the
envelopes that are meaningful *for that class*:

    B1  BYTE_PREFIX_BOUNDED       range request + prefix-decodable container
    B2  STRUCTURALLY_ADDRESSABLE  bounded index probe + addressed sub-range
    B3  LOCAL_BOUNDED_TRANSFORM   no network leg, everything else declared
    B4  GENERATED_BOUNDED         no input artifact; a generation budget

A composite is deliberately *not* a fifth class.  Its boundedness is not a
property it can declare: it is a function of the components it resolves to, and
the whole point of the composite work is that two allocations naming one
component pay for it once.  A class it declares for itself would be a place for
that arithmetic to be asserted rather than derived, so ``derive_composite``
computes it from the component claims instead and cannot return bounded when a
component is not.

Two rules apply to every class:

* ``network_bytes == 0`` is never a proof of anything.  It removes one envelope
  from the list; the others still have to be declared.
* a class is only claimable once the capability it names is implemented and
  proven by tests.  Declaring B2 for an allocation while no adapter can address
  a row group would be exactly the failure this module exists to prevent: a
  capability asserted in configuration and hoped for at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

BOUNDEDNESS_MODEL_VERSION = "m17-boundedness-v2"

B1_BYTE_PREFIX = "B1_BYTE_PREFIX_BOUNDED"
B2_STRUCTURAL = "B2_STRUCTURALLY_ADDRESSABLE"
B3_LOCAL_TRANSFORM = "B3_LOCAL_BOUNDED_TRANSFORM"
B4_GENERATED = "B4_GENERATED_BOUNDED"
COMPOSITE_DERIVED = "COMPOSITE_DERIVED"

#: What each class must declare before it may claim to be bounded. These are
#: not defaults: a missing field is a missing decision, and the claim fails.
REQUIRED_ENVELOPES: Mapping[str, tuple[str, ...]] = {
    B1_BYTE_PREFIX: (
        "max_network_bytes",          # cumulative for the allocation, not per request
        "max_new_disk_bytes",
        "stop_behavior",              # what happens when the ceiling is reached
    ),
    B2_STRUCTURAL: (
        "max_index_probe_bytes",      # the bounded read that locates the units
        "max_unit_bytes",             # the largest addressable unit that may be fetched
        "max_network_bytes",
        "max_new_disk_bytes",
        "stop_behavior",
    ),
    B3_LOCAL_TRANSFORM: (
        "max_local_input_bytes",      # what it reads, even though it reads it locally
        "max_temp_bytes",             # the decompressed intermediate, in full
        "max_output_bytes_consumed",
        "max_memory_bytes",
        "max_wall_seconds",
        "stop_behavior",
        "cleanup_behavior",           # temp that is not cleaned is temp that is disk
    ),
    B4_GENERATED: (
        "max_records",
        "max_output_bytes",
        "max_wall_seconds",
        "determinism",                # a seed or a stated derivation; not "it is deterministic"
        "stop_behavior",
    ),
}

#: Classes whose capability actually exists in this tree, each naming the tests
#: that prove it. A class absent here may be designed and discussed; it may not
#: be claimed by an allocation, because the gate would then authorize a run
#: against a capability nobody has written.
PROVEN_CLASSES: Mapping[str, str] = {
    B1_BYTE_PREFIX: "tests/test_m17_range_adapter.py, tests/test_m17_prefix_equivalence.py",
    B2_STRUCTURAL: "tests/test_m17_rowgroup.py",
}

#: Envelope quantities that are *derivable* before any request, because the
#: request structure of the class fixes them. These must be exact: a safety
#: multiplier on a known quantity is not caution, it is permission to spend
#: bytes nobody accounted for.
DETERMINISTIC_ENVELOPES = frozenset({
    "max_network_bytes", "max_index_probe_bytes", "max_unit_bytes", "max_local_input_bytes",
})
#: Envelope quantities nothing but a run can establish. These must be measured
#: on the target machine and carry their basis, never derived from a headline
#: file size.
EMPIRICAL_ENVELOPES = frozenset({
    "max_temp_bytes", "max_memory_bytes", "max_wall_seconds", "max_new_disk_bytes",
    "max_output_bytes_consumed", "max_output_bytes", "max_records",
})

REASON_UNKNOWN_CLASS = "BOUNDEDNESS_CLASS_OUTSIDE_MODEL"
REASON_NOT_IMPLEMENTED = "BOUNDEDNESS_CLASS_NOT_IMPLEMENTED"
REASON_ENVELOPE_MISSING = "BOUNDEDNESS_ENVELOPE_NOT_DECLARED"
REASON_ENVELOPE_EXCEEDED = "BOUNDEDNESS_ENVELOPE_EXCEEDS_STAGE_CEILING"
REASON_COMPONENT_UNBOUNDED = "COMPOSITE_COMPONENT_NOT_BOUNDED"
REASON_NO_COMPONENTS = "COMPOSITE_RESOLVES_TO_NO_COMPONENTS"


@dataclass(frozen=True)
class BoundednessClaim:
    """One allocation's claim to be executable under a declared envelope."""

    allocation_id: str
    class_id: str
    envelopes: Mapping[str, Any] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    #: For composites: the unique component artifacts the envelope was summed
    #: over, so that paying once for a shared component is visible rather than
    #: implied.
    components: tuple[str, ...] = ()

    @property
    def bounded(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "boundedness_class": self.class_id,
            "bounded": self.bounded,
            "envelopes": dict(self.envelopes),
            "reasons": list(self.reasons),
            "components": list(self.components),
            "model_version": BOUNDEDNESS_MODEL_VERSION,
        }


def evaluate_claim(allocation_id: str, declaration: Mapping[str, Any] | None) -> BoundednessClaim:
    """Check one declared claim against its class's required envelopes.

    Nothing here looks at whether the numbers are *small*; that is the stage
    ceiling's job and it is a different question with a different answer per
    stage.  This asks only whether the allocation has said, in advance and in
    full, what executing it would cost.
    """

    if not declaration:
        return BoundednessClaim(allocation_id, class_id="", reasons=(REASON_ENVELOPE_MISSING,))

    class_id = str(declaration.get("boundedness_class") or "")
    envelopes = dict(declaration.get("envelopes") or {})
    reasons: list[str] = []

    if class_id not in REQUIRED_ENVELOPES:
        return BoundednessClaim(allocation_id, class_id=class_id, envelopes=envelopes,
                                reasons=(REASON_UNKNOWN_CLASS,))
    if class_id not in PROVEN_CLASSES:
        reasons.append(REASON_NOT_IMPLEMENTED)

    missing = sorted(name for name in REQUIRED_ENVELOPES[class_id]
                     if envelopes.get(name) in (None, ""))
    if missing:
        reasons.append(REASON_ENVELOPE_MISSING)
        envelopes["_not_declared"] = missing

    return BoundednessClaim(allocation_id, class_id=class_id, envelopes=envelopes,
                            reasons=tuple(sorted(set(reasons))))


def within_stage_ceilings(claim: BoundednessClaim, ceilings: Any | None) -> BoundednessClaim:
    """Add the stage's own limits to an otherwise well-formed claim.

    A claim can be complete and still too expensive for a particular stage, and
    that is a different sentence from "this source cannot be bounded".  Keeping
    them separate is what lets an allocation be honestly reported as *reader
    implemented, execution deferred for this stage*.
    """

    if ceilings is None or not claim.bounded:
        return claim
    envelopes = claim.envelopes
    over = (
        int(envelopes.get("max_network_bytes") or 0) > ceilings.allocation_network_ceiling_bytes
        or int(envelopes.get("max_new_disk_bytes") or envelopes.get("max_output_bytes") or 0)
        > ceilings.allocation_new_disk_ceiling_bytes
        or int(envelopes.get("max_temp_bytes") or 0) > ceilings.allocation_temp_disk_ceiling_bytes
    )
    if not over:
        return claim
    return BoundednessClaim(claim.allocation_id, claim.class_id, envelopes,
                            reasons=(REASON_ENVELOPE_EXCEEDED,), components=claim.components)


def derive_composite(allocation_id: str,
                     component_claims: Iterable[tuple[str, BoundednessClaim]]) -> BoundednessClaim:
    """Derive a composite's envelope from the components it resolves to.

    Network is summed over *unique artifact identities*: two allocations naming
    one component pay for it once, and so do two components of one composite.
    Temp and output are summed over every component, because composing them is
    work each one causes regardless of whether the bytes were already resident.

    A composite is bounded only if every component is.  It cannot rescue an
    unbounded component by averaging it against bounded ones.
    """

    claims = list(component_claims)
    if not claims:
        return BoundednessClaim(allocation_id, class_id=COMPOSITE_DERIVED,
                                reasons=(REASON_NO_COMPONENTS,))

    unbounded = sorted({identity for identity, claim in claims if not claim.bounded})
    seen: set[str] = set()
    network = temp = output = 0
    for identity, claim in claims:
        if identity not in seen:
            seen.add(identity)
            network += int(claim.envelopes.get("max_network_bytes") or 0)
        temp += int(claim.envelopes.get("max_temp_bytes") or 0)
        output += int(claim.envelopes.get("max_output_bytes_consumed")
                      or claim.envelopes.get("max_output_bytes") or 0)

    return BoundednessClaim(
        allocation_id, class_id=COMPOSITE_DERIVED,
        envelopes={"max_network_bytes": network, "max_temp_bytes": temp,
                   "max_output_bytes_consumed": output,
                   "unique_component_count": len(seen),
                   "component_reference_count": len(claims),
                   "stop_behavior": "inherited from every component; the strictest applies"},
        reasons=(REASON_COMPONENT_UNBOUNDED,) if unbounded else (),
        components=tuple(sorted(seen)))


STAGE_ENVELOPE_EVIDENCE_VERSION = "StageEnvelopeEvidenceV1"


@dataclass(frozen=True)
class StageEnvelopeEvidence:
    """What one allocation actually cost on this machine, measured not projected.

    A ceiling is only honest if someone can say where the number came from, and
    the two kinds of number come from different places.  Deterministic
    quantities are arithmetic over the request structure -- 8 trailer bytes plus
    a footer plus the selected row-group ranges is *the* figure, not an estimate
    of it.  Empirical quantities -- peak RSS, temporary disk, how far raw bytes
    expand and what fraction survives into the corpus -- cannot be derived from
    a headline file size and have to be observed.

    The stage contribution target is recorded alongside, and is deliberately not
    a ceiling: the target says how much corpus this allocation owes the stage,
    the ceilings say what it may spend getting there.  An allocation that can
    only reach its target by exceeding its envelope fails; it does not get a
    larger envelope.
    """

    allocation_id: str
    boundedness_class: str
    requested_stage_contribution_bytes: int

    network_bytes_required: int = 0
    materialized_bytes_required: int = 0
    temporary_bytes_peak: int = 0
    peak_rss_bytes: int = 0

    records_scanned: int = 0
    records_emitted: int = 0
    canonical_bytes_emitted: int = 0
    admitted_bytes: int = 0

    request_count: int = 0
    range_count: int = 0
    stop_reason: str = ""

    measurement_source_revision: str = ""
    adapter_revision: str = ""
    machine_identity: str = ""
    measurement_timestamp: str = ""
    #: Per-field note on where the number came from: "exact: 8 + footer + ranges"
    #: or "measured: peak RSS over the calibration run".
    basis: Mapping[str, str] = field(default_factory=dict)

    def missing_basis(self) -> list[str]:
        """Quantities recorded without saying where they came from."""

        recorded = {name for name in (
            "network_bytes_required", "materialized_bytes_required", "temporary_bytes_peak",
            "peak_rss_bytes") if getattr(self, name)}
        return sorted(recorded - set(self.basis))

    def to_dict(self) -> dict[str, Any]:
        payload = {"evidence_version": STAGE_ENVELOPE_EVIDENCE_VERSION}
        for name in self.__dataclass_fields__:
            payload[name] = getattr(self, name)
        payload["basis"] = dict(self.basis)
        payload["missing_basis"] = self.missing_basis()
        return payload


#: Which class an allocation *could* be bounded under, from its format and the
#: shape of its acquisition. This is a routing hint for the work still to do,
#: never an authorization: the class it names may not be implemented, and even
#: when it is, the allocation still has to declare that class's envelopes. Kept
#: here rather than in the gate so the roadmap and the rule read from one table.
CANDIDATE_BY_READER_FAMILY: Mapping[str, str] = {
    "jsonl": B1_BYTE_PREFIX, "jsonl_gz": B1_BYTE_PREFIX, "jsonl_zst": B1_BYTE_PREFIX,
    "json_gz": B1_BYTE_PREFIX, "gz_text": B1_BYTE_PREFIX, "zst_text": B1_BYTE_PREFIX,
    "csv_gz": B1_BYTE_PREFIX,
    "parquet": B2_STRUCTURAL,
    # Whole-object formats with no addressable index: a tar member's offset is
    # only knowable by reading the members before it, an lrzip stream matches
    # across the whole file, a bz2 XML dump has no record index. Each is a local
    # transform whose cost is temp and time, not range requests.
    "tar_gz": B3_LOCAL_TRANSFORM, "sql_lrz": B3_LOCAL_TRANSFORM,
    "json_bz2": B3_LOCAL_TRANSFORM, "git_tree": B3_LOCAL_TRANSFORM,
    "generated": B4_GENERATED,
    "composite": COMPOSITE_DERIVED,
}


def candidate_class(reader_family: str | None) -> str | None:
    return CANDIDATE_BY_READER_FAMILY.get(str(reader_family or ""))


__all__ = [
    "B1_BYTE_PREFIX", "B2_STRUCTURAL", "B3_LOCAL_TRANSFORM", "B4_GENERATED",
    "CANDIDATE_BY_READER_FAMILY", "DETERMINISTIC_ENVELOPES", "EMPIRICAL_ENVELOPES",
    "STAGE_ENVELOPE_EVIDENCE_VERSION", "StageEnvelopeEvidence", "candidate_class",
    "BOUNDEDNESS_MODEL_VERSION", "BoundednessClaim", "COMPOSITE_DERIVED",
    "PROVEN_CLASSES", "REASON_COMPONENT_UNBOUNDED", "REASON_ENVELOPE_EXCEEDED",
    "REASON_ENVELOPE_MISSING", "REASON_NOT_IMPLEMENTED", "REASON_NO_COMPONENTS",
    "REASON_UNKNOWN_CLASS", "REQUIRED_ENVELOPES", "derive_composite", "evaluate_claim",
    "within_stage_ceilings",
]
