"""Physical resource envelope for a staged M1.7 run.

A stage named "100 MB" makes four different claims that are routinely confused
with one another, and confusing them is how a 100 MB stage quietly pulls tens of
gigabytes while every number in its report stays true.  So they are counted
separately here:

    semantic_selected_bytes   source bytes the selection policy chose, logically
    network_transfer_bytes    bytes the adapter must actually pull over the wire
    materialized_bytes        bytes that land on disk after fetch and extraction
    admitted_corpus_bytes     bytes the reader hands to the pipeline as records

These diverge badly in practice.  A Wikipedia dump is ~500 MB compressed on the
wire, ~2 GB of XML on disk, ~40 MB of article text admitted, and perhaps 10 MB
after filtering.  A git checkout transfers an unknown pack, materializes a whole
working tree, and admits only the files the contract selects.  Capping the last
ledger says nothing about the first three.

Acquisition capabilities are declared per *adapter*, from what the adapter's
code actually does, never inferred from a file extension: a jsonl.gz behind a
whole-file downloader is not streamable in any sense that bounds a stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

LEDGERS = (
    "logical_selected_bytes",       # what selection policy chose, logically
    "network_transfer_bytes",       # bytes over the wire
    "existing_local_input_bytes",   # artifacts already resident, deduplicated
    "new_materialized_bytes",       # bytes this stage newly writes
    "temp_working_bytes",           # peak extraction/checkpoint footprint
    "admitted_corpus_bytes",        # bytes the pipeline admits as records
)

#: Transfer envelope derivations. ``selected`` means the planner's selected
#: bytes are a faithful upper bound on the transfer because the adapter fetches
#: exactly the selected units and their sizes are pinned.  ``none`` means no
#: network is touched at all.  ``unknown`` means the bytes on the wire are not
#: derivable from the pinned manifest and must not be guessed.
ENVELOPE_FROM_SELECTED = "selected_units"
#: A bounded adapter's transfer is set by the ceiling the stage declares, not by
#: how large the selected object happens to be. Charging such an adapter for the
#: whole object would report 16.9 GB for a fetch that stops at a few megabytes —
#: and would defer the very allocations the bounded path exists to admit. The
#: figure is unknown until a ceiling is declared, which keeps it fail-closed.
ENVELOPE_FROM_CEILING = "declared_transfer_ceiling"
ENVELOPE_NONE = "no_network"
ENVELOPE_UNKNOWN = "not_derivable_from_manifest"

#: Where an adapter's bytes land. An artifact that is already on disk costs the
#: stage no new disk, and two allocations reading the same artifact cost it once
#: — so existing input is tracked separately and deduplicated by identity.
MATERIALIZE_EXISTING = "already_resident"
MATERIALIZE_NEW = "written_by_this_stage"
MATERIALIZE_UNKNOWN = "not_derivable_from_manifest"


@dataclass(frozen=True)
class AcquisitionProfile:
    """What an acquisition adapter physically does, read from its implementation."""

    entrypoint: str
    uses_network: bool
    #: How the *cold-cache* transfer is derived. Admission always uses the cold
    #: figure: a warm cache makes a run cheaper, but eligibility must not rest
    #: on a cache still being there.
    transfer_rule: str
    materialization_rule: str
    #: Whether the adapter's bytes are already resident or newly written.
    materialization_kind: str
    #: The transport yields incrementally (does not buffer the whole object).
    streaming_transport: bool
    #: A byte range or partial object can be requested deterministically.
    partial_fetch_supported: bool
    #: The transfer can be abandoned at a budget and still leave a usable,
    #: identity-verified result.  Aborting a whole-file download does not.
    early_abort_safe: bool
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entrypoint": self.entrypoint, "uses_network": self.uses_network,
            "transfer_rule": self.transfer_rule,
            "materialization_rule": self.materialization_rule,
            "materialization_kind": self.materialization_kind,
            "streaming_transport": self.streaming_transport,
            "partial_fetch_supported": self.partial_fetch_supported,
            "early_abort_safe": self.early_abort_safe, "evidence": self.evidence,
        }


#: Families whose containers a bounded prefix actually decodes into records.
#: ``http_range_snapshot`` is only abort-safe for these: range support is a
#: property of the server, prefix-decodability is a property of the format, and
#: bounded acquisition needs both. A Parquet object can be range-fetched and is
#: still unboundable, because its schema lives in a footer and a prefix of it
#: decodes to nothing.
PREFIX_DECODABLE_FAMILIES = frozenset({
    "jsonl", "jsonl_gz", "jsonl_zst", "gz_text", "zst_text",
})

#: One entry per acquisition entrypoint. Every ``early_abort_safe`` here was
#: False until ``http_range_snapshot`` landed, and that was not an oversight:
#: a whole-object adapter that stops partway fails its own size/SHA-256 check,
#: so aborting produces nothing usable. The bounded adapter is built the other
#: way round — it verifies the range it consumed rather than an object it never
#: finished — which is what makes its abort safe.
ACQUISITION_PROFILES: dict[str, AcquisitionProfile] = {
    "hf_dataset_revision": AcquisitionProfile(
        "hf_dataset_revision", True, ENVELOPE_FROM_SELECTED, ENVELOPE_FROM_SELECTED,
        MATERIALIZE_NEW,
        streaming_transport=False, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_hf_files calls hf_hub_download per selected file, then verifies "
                 "size and SHA-256 against the manifest; the whole file lands before the "
                 "reader is given a path. A warm hub cache can make the actual transfer "
                 "zero, which is why the envelope here is the cold-cache figure",
    ),
    "http_snapshot": AcquisitionProfile(
        "http_snapshot", True, ENVELOPE_FROM_SELECTED, ENVELOPE_FROM_SELECTED,
        MATERIALIZE_NEW,
        streaming_transport=True, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_http_objects streams with iter_content but loops to end of body "
                 "into a .part file with no budget and no abort; streaming transport does "
                 "not bound the transfer",
    ),
    "hf_range_snapshot": AcquisitionProfile(
        "hf_range_snapshot", True, ENVELOPE_FROM_CEILING, ENVELOPE_FROM_CEILING,
        MATERIALIZE_NEW,
        streaming_transport=True, partial_fetch_supported=True, early_abort_safe=True,
        evidence="hf_range_get follows the resolve/ -> CDN redirect one hop at a time, "
                 "re-attaching Range at each and recording the chain, because that hop is "
                 "where a bounded read becomes a full download: a CDN answering 200 is "
                 "refused with the body unread rather than truncated. It also refuses a 206 "
                 "with no or malformed Content-Range, an object whose total length is not "
                 "the pinned one, an x-repo-commit that moved under the pin, and a redirect "
                 "loop; the allocation ceiling is checked before the request rather than "
                 "after paying. Each clause is proved by its own misbehaving server in "
                 "tests/test_m17_hf_range.py",
    ),
    "http_range_snapshot": AcquisitionProfile(
        "http_range_snapshot", True, ENVELOPE_FROM_CEILING, ENVELOPE_FROM_CEILING,
        MATERIALIZE_NEW,
        streaming_transport=True, partial_fetch_supported=True, early_abort_safe=True,
        evidence="acquire_http_range_prefix requests bytes=0-(ceiling-1), enforces the "
                 "ceiling at the socket, and derives a PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY "
                 "from the range it consumed rather than from an object it never finished, "
                 "so an abort leaves a verifiable result. It refuses families whose prefix "
                 "does not decode to records, and fails closed when a server answers 200 to "
                 "a ranged request. Each clause is proved in tests/test_m17_range_adapter.py; "
                 "against the publisher, 3.1 MB of a 185 MB HPLT shard yielded 121 complete "
                 "records with full-vs-bounded prefix equivalence holding",
    ),
    "git_commit_snapshot": AcquisitionProfile(
        "git_commit_snapshot", True, ENVELOPE_UNKNOWN, ENVELOPE_UNKNOWN,
        MATERIALIZE_UNKNOWN,
        streaming_transport=True, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_git_snapshot clones with --filter=blob:none but then runs "
                 "checkout --detach, which refetches every blob in the tree; neither the "
                 "pack size nor the working-tree size is derivable from a git_tree manifest",
    ),
    "verified_archive_manifest": AcquisitionProfile(
        "verified_archive_manifest", False, ENVELOPE_NONE, ENVELOPE_FROM_SELECTED,
        MATERIALIZE_EXISTING,
        streaming_transport=False, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_verified_local verifies an artifact that is already on disk; it "
                 "opens no socket and writes no copy, so it costs zero transfer and zero "
                 "new disk regardless of how large the artifact is",
    ),
    "composite_local_manifest": AcquisitionProfile(
        "composite_local_manifest", True, ENVELOPE_UNKNOWN, ENVELOPE_UNKNOWN,
        MATERIALIZE_UNKNOWN,
        streaming_transport=True, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_composite fetches each admitted component through "
                 "acquire_git_snapshot, so it inherits that adapter's unknown envelope",
    ),
    "generated_freeze": AcquisitionProfile(
        "generated_freeze", False, ENVELOPE_NONE, ENVELOPE_FROM_SELECTED,
        MATERIALIZE_NEW,
        streaming_transport=False, partial_fetch_supported=False, early_abort_safe=False,
        evidence="acquire_generated runs the frozen local generator against approved "
                 "seeds and writes to the stage budget; nothing is transferred, but the "
                 "output is new bytes on disk",
    ),
}
ACQUISITION_PROFILES["verified_release_manifest"] = AcquisitionProfile(
    "verified_release_manifest", **{k: v for k, v in
    ACQUISITION_PROFILES["verified_archive_manifest"].to_dict().items() if k != "entrypoint"})
ACQUISITION_PROFILES["verified_hf_artifact"] = AcquisitionProfile(
    "verified_hf_artifact", **{k: v for k, v in
    ACQUISITION_PROFILES["verified_archive_manifest"].to_dict().items() if k != "entrypoint"})


def acquisition_profile(entrypoint: str) -> AcquisitionProfile:
    try:
        return ACQUISITION_PROFILES[entrypoint]
    except KeyError as exc:
        raise ValueError(
            f"no declared acquisition profile for entrypoint: {entrypoint}; a new adapter "
            "must state its physical envelope before it can take part in a bounded stage"
        ) from exc


@dataclass(frozen=True)
class StageCeilings:
    """Physical limits a stage promises to stay inside.

    These are deliberately not derived from the corpus budget.  A source that
    transfers 12 MB compressed to admit 8 MB is entirely reasonable even though
    its transfer exceeds its admitted budget; a source that must transfer 7.9 GB
    to admit 1.9 MB is not.  Only a human who knows the machine and the purpose
    of the run can draw that line, so there are no defaults here.
    """

    #: Cumulative cold-cache transfer for ONE allocation across everything it
    #: does: every object it selects, every probe, every retry, every range
    #: extension. Not a per-request cap. A per-request reading would let three
    #: retries of a 4 MiB request cost 12 MiB while the ledger reported 4 --
    #: the same class of lie the ledger exists to prevent -- so the adapter
    #: draws every byte from one shared counter and fails closed when it is
    #: spent. It bounds the cold-cache figure, never the figure this particular
    #: machine happens to need: eligibility must not rest on a warm cache.
    allocation_network_ceiling_bytes: int
    #: Per allocation, like the above. Bounds new bytes written by this stage.
    #: Artifacts already resident before the stage started are governed
    #: separately: reading a 7.9 GB file in place did not spend 7.9 GB of disk.
    allocation_new_disk_ceiling_bytes: int
    #: Per allocation: peak temporary working set during extraction.
    allocation_temp_disk_ceiling_bytes: int

    def to_dict(self) -> dict[str, int]:
        return {"allocation_network_ceiling_bytes": self.allocation_network_ceiling_bytes,
                "allocation_new_disk_ceiling_bytes": self.allocation_new_disk_ceiling_bytes,
                "allocation_temp_disk_ceiling_bytes": self.allocation_temp_disk_ceiling_bytes}


@dataclass(frozen=True)
class CeilingBook:
    """Declared ceilings, per allocation, with an optional stage-wide default.

    Ceilings are per allocation because the cost of staging one source says
    nothing about another: a bounded range adapter needs a few MiB, a whole-file
    downloader needs whatever the file weighs. And they are stage-specific, not
    a property of the source: change the stage size or the allocation's share of
    the recipe and the compressed prefix it needs changes with it.

    An allocation with no ceiling of its own and no stage default has none, and
    is deferred rather than defaulted.
    """

    default: "StageCeilings | None" = None
    per_allocation: Mapping[str, "StageCeilings"] = field(default_factory=dict)

    def for_allocation(self, allocation_id: str) -> "StageCeilings | None":
        return self.per_allocation.get(allocation_id, self.default)

    def to_dict(self) -> dict[str, Any]:
        return {"default": self.default.to_dict() if self.default else None,
                "per_allocation": {key: value.to_dict()
                                   for key, value in sorted(self.per_allocation.items())}}


def allocation_envelope(
    *, allocation_id: str, entrypoint: str, plan: Mapping[str, Any], admitted_limit: int,
    artifact_identity: str | None = None, ceilings: "StageCeilings | None" = None,
) -> dict[str, Any]:
    """Project the physical ledgers for one allocation, before any I/O.

    ``artifact_identity`` names the physical thing an already-resident source
    reads, so two allocations sharing one artifact are counted once rather than
    twice.  Without it a stage that reads the same 7.9 GB archive from two
    allocations would report 15.9 GB of disk that does not exist.
    """

    profile = acquisition_profile(entrypoint)
    selected = int(plan.get("selected_bytes") or 0)
    sizes_pinned = bool(plan.get("sizes_pinned"))

    def resolve(rule: str) -> tuple[bool, int | None]:
        if rule == ENVELOPE_NONE:
            return True, 0
        if rule == ENVELOPE_FROM_SELECTED:
            # Selected bytes only bound the transfer when every selected unit
            # carried a pinned size; otherwise the total is a floor, not a bound.
            return (True, selected) if sizes_pinned else (False, None)
        if rule == ENVELOPE_FROM_CEILING:
            # The adapter stops at the declared ceiling, so that is the cost —
            # unless the selected object is smaller, in which case the object
            # is. Fail closed while no ceiling exists: an unbounded default
            # would let this adapter look free.
            if ceilings is None:
                return False, None
            ceiling = int(ceilings.allocation_network_ceiling_bytes)
            return True, (min(ceiling, selected) if sizes_pinned else ceiling)
        return False, None

    transfer_known, transfer = resolve(profile.transfer_rule)
    material_known, material = resolve(profile.materialization_rule)

    resident = new_bytes = None
    if material_known:
        if profile.materialization_kind == MATERIALIZE_EXISTING:
            resident, new_bytes = material, 0
        else:
            resident, new_bytes = 0, material

    return {
        "allocation_id": allocation_id,
        "acquisition_entrypoint": entrypoint,
        "selection_unit": plan.get("sampling_unit"),
        "selected_units": len(plan.get("selected_units") or []),
        "logical_selected_bytes": selected,
        "selection_size_pinned": sizes_pinned,
        # Cold cache: what this costs on a machine that has never seen it.
        "transfer_envelope_known": transfer_known,
        "cold_cache_transfer_bytes": transfer,
        "network_transfer_bytes": transfer,
        "materialization_envelope_known": material_known,
        "materialization_kind": profile.materialization_kind,
        "existing_local_input_bytes": resident,
        "new_materialized_bytes": new_bytes,
        "artifact_identity": artifact_identity,
        # Peak extraction/checkpoint footprint is a property of the reader and
        # the runner, neither of which exists yet; unknown rather than zero.
        "temp_working_bytes": None,
        "admitted_corpus_bytes_limit": int(admitted_limit),
        "streaming_transport": profile.streaming_transport,
        "partial_fetch_supported": profile.partial_fetch_supported,
        "acquisition_early_abort_safe": profile.early_abort_safe,
        "uses_network": profile.uses_network,
    }


def stage_envelope(envelopes: list[Mapping[str, Any]], *, stage_target_admitted_bytes: int,
                   ceilings: "CeilingBook | StageCeilings | None" = None) -> dict[str, Any]:
    """Summarize what a stage would physically cost, before it costs anything."""

    known = [row for row in envelopes if row["transfer_envelope_known"]]
    unknown = [row for row in envelopes if not row["transfer_envelope_known"]]
    transfer_min = sum(int(row["cold_cache_transfer_bytes"] or 0) for row in known)
    new_min = sum(int(row["new_materialized_bytes"] or 0)
                  for row in envelopes if row["materialization_envelope_known"])

    # Already-resident artifacts are deduplicated by identity: two allocations
    # reading one archive cost the disk once. An allocation with no declared
    # identity is counted on its own, which over-counts rather than under-counts.
    seen: set[str] = set()
    resident_total = 0
    for index, row in enumerate(envelopes):
        if not row["materialization_envelope_known"] or not row["existing_local_input_bytes"]:
            continue
        identity = row.get("artifact_identity") or f"__unidentified__{index}"
        if identity in seen:
            continue
        seen.add(identity)
        resident_total += int(row["existing_local_input_bytes"])

    summary = {
        "stage_target_admitted_bytes": int(stage_target_admitted_bytes),
        "planned_logical_source_bytes": sum(int(row["logical_selected_bytes"]) for row in envelopes),
        "cold_cache_transfer_known": not unknown,
        "cold_cache_transfer_min": transfer_min,
        # With an unknown allocation in the plan there is no maximum to report.
        # Saying so beats inventing a ceiling that the run can exceed silently.
        "cold_cache_transfer_max": None if unknown else transfer_min,
        # What this machine would actually pull depends on cache residency,
        # which is measured by the runner. Admission never uses it.
        "expected_network_if_current_cache": None,
        "actual_network_bytes": None,
        "planned_new_materialized_bytes_min": new_min,
        "existing_local_input_bytes_deduplicated": resident_total,
        "distinct_resident_artifacts": len(seen),
        "planned_temp_working_bytes": None,
        "envelope_known_allocations": sorted(row["allocation_id"] for row in known),
        "envelope_unknown_allocations": sorted(row["allocation_id"] for row in unknown),
        "ceilings": ceilings.to_dict() if ceilings else None,
        "ceilings_declared": ceilings is not None,
    }
    # Ready means every allocation has a ceiling and a known envelope. A book
    # with a default covers everything; one with only per-allocation entries
    # covers only those, and the rest are deferred by their own reason code.
    if isinstance(ceilings, CeilingBook):
        declared = {row["allocation_id"] for row in envelopes
                    if ceilings.for_allocation(str(row["allocation_id"])) is not None}
        fully_declared = len(declared) == len(envelopes)
    else:
        fully_declared = ceilings is not None
    summary["allocations_with_declared_ceilings"] = sorted(
        row["allocation_id"] for row in envelopes
        if (ceilings.for_allocation(str(row["allocation_id"])) if isinstance(ceilings, CeilingBook)
            else ceilings) is not None)
    summary["physical_envelope_ready"] = fully_declared and not unknown
    return summary


__all__ = [
    "ACQUISITION_PROFILES", "CeilingBook", "ENVELOPE_FROM_CEILING", "ENVELOPE_FROM_SELECTED",
    "ENVELOPE_NONE", "ENVELOPE_UNKNOWN",
    "LEDGERS", "MATERIALIZE_EXISTING", "MATERIALIZE_NEW", "MATERIALIZE_UNKNOWN",
    "AcquisitionProfile", "StageCeilings", "acquisition_profile",
    "allocation_envelope", "stage_envelope",
]
