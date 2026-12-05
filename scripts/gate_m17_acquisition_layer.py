#!/usr/bin/env python3
"""Report how far the M1.7 acquisition layer actually reaches.

This gate deliberately does NOT claim readiness for a real staged run. A
callable acquisition adapter is not an executable corpus pipeline: bytes on
disk still have to become canonical ``M17Record``s, and that path is reported
here as coverage rather than asserted as ready.

  EXECUTABLE_ADAPTERS           every allocation has a callable path that
                                produces local bytes, not just a validated plan
  ACQUISITION_PREFLIGHT         the registry still validates against the frozen
                                config and the pinned evidence manifests
  ALLOW_DOWNLOAD_GATE           every network-capable adapter still refuses to
                                move a byte without an explicit operator flag
  READ_CONTRACTS                allocations whose payload-to-record semantics
                                are reviewed and frozen
  PAYLOAD_READERS               allocations whose reader family is implemented
  END_TO_END_ACQUIRE_TO_RECORD  allocations that have both

This command never downloads and never generates.  The allow-download probe
calls each acquisition entrypoint with the flag *off* and requires it to raise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_acquisition import validate_registry  # noqa: E402
from data_pipeline.m17_execution import ACQUISITION_ENTRYPOINTS  # noqa: E402
from data_pipeline.m17_pilot import (  # noqa: E402
    load_pilot_config, load_pilot_storage, preflight_pilot,
)
from data_pipeline.m17_read_contract import (  # noqa: E402
    contract_coverage, load_read_contracts, stage_eligibility,
)
from data_pipeline.m17_stage_runner import STAGE_RUNNER_VERSION  # noqa: E402
from data_pipeline.m17_boundedness import (
    BOUNDEDNESS_MODEL_VERSION, PROVEN_CLASSES, candidate_class,
)
from data_pipeline.m17_stage_plan import evaluate_stage_plan
from data_pipeline.m17_envelope import (
    CeilingBook,  # noqa: E402
    StageCeilings, allocation_envelope, stage_envelope,
)

from data_pipeline.m17_readers import IMPLEMENTED_FAMILIES  # noqa: E402

#: Reader families with a working implementation. ``composite`` is deliberately
#: not one of them: a composite has no container of its own and is read through
#: its components, which the stage runner resolves.
IMPLEMENTED_READER_FAMILIES = IMPLEMENTED_FAMILIES

#: Adapters that can reach the network, and the flag that must gate them.
NETWORK_GATED = {
    "hf_dataset_revision": "allow_download",
    "git_commit_snapshot": "allow_download",
    "http_snapshot": "allow_download",
    "http_range_snapshot": "allow_download",
    "hf_range_snapshot": "allow_download",
    "composite_local_manifest": "allow_download",
    "generated_freeze": "allow_generate",
}
#: Adapters that only read an artifact already downloaded and hash-verified in a
#: previous, separately evidenced task.  They have no network path to gate.
LOCAL_ONLY = {"verified_archive_manifest", "verified_release_manifest", "verified_hf_artifact"}

PROBE_ARGUMENTS = {
    "hf_dataset_revision": {"cache_dir": ROOT / "does-not-exist", "selected_files": []},
    "git_commit_snapshot": {"output_dir": ROOT / "does-not-exist"},
    "http_snapshot": {"output_dir": ROOT / "does-not-exist", "selected_objects": []},
    # A declared ceiling is passed so the probe tests the download gate rather
    # than tripping the separate refusal for a missing ceiling. Both refusals
    # are PermissionError, so without this the probe could pass for the wrong
    # reason.
    "http_range_snapshot": {"output_dir": ROOT / "does-not-exist", "selected_objects": [],
                            "allocation_network_ceiling_bytes": 1},
    "hf_range_snapshot": {"output_dir": ROOT / "does-not-exist", "selected_units": [],
                          "reader_family": "jsonl", "allocation_network_ceiling_bytes": 1},
    "composite_local_manifest": {"output_dir": ROOT / "does-not-exist", "budget_bytes": 1},
    "generated_freeze": {"output_dir": ROOT / "does-not-exist", "budget_bytes": 1},
}


def probe_download_gate(config, registry) -> dict[str, object]:
    """Call every network-capable adapter with the gate closed; it must refuse."""

    by_id = {row["allocation_id"]: row for row in registry["allocations"]}
    refused: list[str] = []
    leaked: list[str] = []
    local_only: list[str] = []
    for source in config.sources:
        row = by_id.get(source.id)
        adapter = str(row.get("adapter")) if row else ""
        if adapter in LOCAL_ONLY:
            local_only.append(source.id)
            continue
        if adapter not in NETWORK_GATED:
            leaked.append(f"{source.id}: adapter {adapter} is not classified as gated or local-only")
            continue
        evidence = row.get("evidence", "")
        path = Path(evidence) if Path(evidence).is_absolute() else ROOT / str(evidence)
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        try:
            ACQUISITION_ENTRYPOINTS[adapter](
                source.raw, manifest=manifest, **PROBE_ARGUMENTS[adapter]
            )
        except PermissionError:
            refused.append(source.id)
        except Exception as exc:  # pragma: no cover - a wrong exception is still a failure
            leaked.append(f"{source.id}: refused with {type(exc).__name__} instead of PermissionError: {exc}")
        else:
            leaked.append(f"{source.id}: acquisition entrypoint returned without the explicit flag")
    return {"status": "PASS" if not leaked else "FAIL", "refused": sorted(refused),
            "local_only": sorted(local_only), "failures": sorted(leaked)}


MANIFEST_DIR = ROOT / "configs" / "m17_acquisition_manifests"


#: Ceilings declared for this stage protocol, per allocation. Committed only
#: where evidence supports the number; everything else stays undeclared and is
#: deferred rather than defaulted.
DEFAULT_CEILINGS = ROOT / "configs" / "m17_stage_100mb_ceilings.json"
#: Which allocations this stage executes, and the accepted reason each omitted
#: one is omitted for.
DEFAULT_STAGE_PLAN = ROOT / "configs" / "m17_stage_100mb_plan.json"


def load_stage_plan(path: str | None) -> dict:
    target = Path(path) if path else DEFAULT_STAGE_PLAN
    if not target.is_absolute():
        target = ROOT / target
    if not target.is_file():
        return {"accepted_deferrals": {}, "minimum_executed_allocations": None}
    return json.loads(target.read_text(encoding="utf-8"))


def _ceilings(raw) -> StageCeilings:
    return StageCeilings(
        allocation_network_ceiling_bytes=int(raw["allocation_network_ceiling_bytes"]),
        allocation_new_disk_ceiling_bytes=int(raw["allocation_new_disk_ceiling_bytes"]),
        allocation_temp_disk_ceiling_bytes=int(raw["allocation_temp_disk_ceiling_bytes"]),
    )


def load_stage_ceilings(path: str | None) -> CeilingBook:
    """Read declared ceilings. Absent ones stay absent; nothing is defaulted."""

    target = Path(path) if path else DEFAULT_CEILINGS
    if not target.is_absolute():
        target = ROOT / target
    if not target.is_file():
        return CeilingBook()
    raw = json.loads(target.read_text(encoding="utf-8"))
    return CeilingBook(
        default=_ceilings(raw["stage_default"]) if raw.get("stage_default") else None,
        per_allocation={key: _ceilings(value)
                        for key, value in (raw.get("per_allocation") or {}).items()},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--runtime-config", default="configs/local/m17_pilot_windows.yaml")
    parser.add_argument("--registry", default="configs/m17_pilot_acquisition_registry.yaml")
    parser.add_argument("--stage-bytes", type=int, default=100_000_000)
    parser.add_argument("--contracts", default="configs/m17_source_read_contracts.yaml")
    parser.add_argument("--stage-plan", default=None,
                        help="which allocations this stage executes, and why the rest are not")
    parser.add_argument("--output", default="results/m17_acquisition_layer_gate.json")
    parser.add_argument(
        "--ceilings", default=None,
        help="JSON file declaring network/materialized/temp-disk ceilings for this stage. "
             "Absent by design: nothing infers these from the corpus budget, and without "
             "them no allocation is admissible.",
    )
    args = parser.parse_args()

    config = load_pilot_config(ROOT / args.config)
    storage = load_pilot_storage(ROOT / args.runtime_config)
    registry_path = ROOT / args.registry
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))

    result = validate_registry(config, registry, storage=storage, stage_total_bytes=args.stage_bytes)
    control = preflight_pilot(config, max_raw_bytes=config.target_raw_bytes,
                              work_dir=storage.hot_work_dir, allow_download=False, storage=storage)
    gate = probe_download_gate(config, registry)

    total = len(config.sources)
    executable = int(result["executable_count"])
    staged = [row for row in result["allocations"] if row["stage_selection"]]
    unpinned = sorted(row["allocation_id"] for row in staged
                      if not row["stage_selection"]["sizes_pinned"])
    preflight_pass = result["status"] == "PASS" and control["ready_for_real_acquisition"]
    acquisition_layer_ready = (executable == total and preflight_pass
                               and gate["status"] == "PASS" and len(staged) == total)

    contracts = load_read_contracts(ROOT / args.contracts)
    coverage = contract_coverage(
        [source.id for source in config.sources], contracts, IMPLEMENTED_READER_FAMILIES,
    )
    # The physical envelope is projected before any I/O, per allocation, from
    # the adapter that would actually fetch it. Ceilings are not derived from
    # the corpus budget: only an operator who knows the machine and the purpose
    # of the run can set them, so absent ceilings fail closed.
    ceilings = load_stage_ceilings(args.ceilings)
    by_id = {row["allocation_id"]: row for row in result["allocations"]}
    envelopes = []
    for source in config.sources:
        row = by_id.get(source.id) or {}
        plan = row.get("stage_selection") or {"selected_bytes": 0, "sizes_pinned": False}
        manifest = json.loads(
            (MANIFEST_DIR / f"{source.id}.json").read_text(encoding="utf-8"))
        envelopes.append(allocation_envelope(
            allocation_id=source.id,
            entrypoint=str(row["adapter"]),
            plan=plan, admitted_limit=int(plan.get("budget_bytes") or 0),
            # Two allocations can name the same local archive; the payload hash
            # is what decides whether the stage pays for it once or twice.
            artifact_identity=(manifest.get("payload_expected_sha256")
                               or manifest.get("payload_path")),
            # A bounded adapter's cost is the declared ceiling, so the envelope
            # needs to see it. Absent ceilings keep that envelope unknown.
            ceilings=ceilings.for_allocation(source.id),
        ))
    envelope_by_id = {row["allocation_id"]: row for row in envelopes}
    physical = stage_envelope(envelopes, stage_target_admitted_bytes=args.stage_bytes,
                              ceilings=ceilings)
    eligibility = [
        stage_eligibility(source.id, contracts.get(source.id),
                          envelope=envelope_by_id[source.id],
                          ceilings=ceilings.for_allocation(source.id),
                          implemented_families=IMPLEMENTED_READER_FAMILIES)
        for source in config.sources
    ]
    eligible = [row["allocation_id"] for row in eligibility if row["eligible"]]
    deferred: dict[str, list[str]] = {}
    for row in eligibility:
        for reason in row["reasons"]:
            deferred.setdefault(reason, []).append(row["allocation_id"])

    # The runner exists, but "ready" means it can carry an allocation from
    # acquisition to a canonical record, which needs a frozen contract to read
    # under. Present-but-unusable is reported as NO, not as YES with a caveat.
    stage_runner_ready = bool(coverage["end_to_end_ready"])

    # Admissibility is judged against the *effective stage plan*, not against
    # 34/34. Some allocations cannot reach 34/34 by construction -- a gated
    # source, a source that turned out to be a recipe -- so a gate demanding it
    # is one that can never say yes, and chasing it means chasing a counter that
    # some sources cannot make green. What replaces it is not "whatever passes":
    # every omitted allocation needs a deferral accepted in advance, naming a
    # reason this gate independently computed, and the executed set must clear a
    # floor declared before the run. Otherwise an empty plan would qualify.
    # Breadth facets come from the recipe and the contracts rather than from the
    # plan file, so a plan cannot declare its own coverage into existence. The
    # semantic group is the recipe's own frozen `category`; the family is the
    # reader family where a source has one and the adapter where it cannot
    # (a composite has no reader of its own, a generated source is never read
    # off a wire), so each executed allocation contributes exactly one.
    facets = {
        source.id: {
            "semantic_group": source.raw.get("category"),
            "family": (getattr(contracts.get(source.id), "reader_family", None)
                       or f"adapter:{(by_id.get(source.id) or {}).get('adapter')}"),
        }
        for source in config.sources
    }
    # What class each allocation could be bounded under, and what stands between
    # it and being executable. Reported, never counted: an allocation is
    # eligible because a capability exists and its envelope is declared, not
    # because a table says which capability would suit it.
    boundedness: dict[str, list[str]] = {}
    for source in config.sources:
        contract = contracts.get(source.id)
        candidate = candidate_class(getattr(contract, "reader_family", None))
        boundedness.setdefault(candidate or "UNCLASSIFIED", []).append(source.id)

    plan_config = load_stage_plan(args.stage_plan)
    stage_plan = evaluate_stage_plan(
        eligibility,
        accepted_deferrals=plan_config.get("accepted_deferrals") or {},
        minimum_executed_allocations=plan_config.get("minimum_executed_allocations"),
        minimum_stage_coverage=plan_config.get("minimum_stage_coverage"),
        allocation_facets=facets,
    )

    # The only line permitted to authorize network I/O for a real staged run.
    admissible = bool(
        acquisition_layer_ready
        and stage_runner_ready
        and stage_plan["plan_complete"]
    )

    report = {
        "effective_stage_plan": stage_plan,
        "boundedness_model": {"version": BOUNDEDNESS_MODEL_VERSION,
                              "implemented_classes": sorted(PROVEN_CLASSES),
                              "candidates_by_class": boundedness},
        "stage_bytes": args.stage_bytes,
        "one_hundred_mb_stage_admissible": admissible,
        "allocation_count": total,
        "executable_adapters": executable,
        "acquisition_preflight": "PASS" if preflight_pass else "BLOCKED",
        "allow_download_gate": gate,
        "stage_planned_count": len(staged),
        "stage_selection_sha256": result["stage_selection_sha256"],
        "byte_sizes_not_pinned": unpinned,
        "acquisition_layer_ready": bool(acquisition_layer_ready),
        "read_contract_coverage": coverage,
        "physical_envelope": physical,
        "allocation_envelopes": envelopes,
        "stage_eligibility": eligibility,
        "allocations_eligible_for_100mb": sorted(eligible),
        "allocations_deferred_by_reason": {key: sorted(value) for key, value in sorted(deferred.items())},
        "contract_sha256": {key: value.sha256() for key, value in sorted(contracts.items())},
        # Deliberately absent: any field claiming readiness for a real staged
        # run. That claim requires a production caller that opens acquisition
        # and an end-to-end acquire -> read -> M17Record path for every
        # allocation in the plan; see END_TO_END_ACQUIRE_TO_RECORD below.
        "stage_runner": STAGE_RUNNER_VERSION,
        "stage_runner_ready": stage_runner_ready,
        "network_bytes": 0,
        "payload_downloaded": False,
        "payload_generated": False,
        "registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        "blockers": result["blockers"],
        "allocations": [
            {"allocation_id": row["allocation_id"], "adapter": row["adapter"],
             "executable": row["executable"], "acquisition_entrypoint": row["acquisition_entrypoint"],
             "stage_selection": row["stage_selection"]}
            for row in result["allocations"]
        ],
    }
    output = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Each line is a separate claim. Earlier lines have been true for a while
    # and mean less than they sound: a callable adapter is not an executable
    # pipeline, and a plan that fits its admitted budget is not a plan whose
    # acquisition fits anything. Only the last line may open the network.
    print(f"ACQUISITION_LAYER_READY: {'YES' if acquisition_layer_ready else 'NO'}")
    print(f"READ_LAYER_READY: {'YES' if len(coverage['payload_readers_available']) == total else 'NO'}"
          f" ({len(coverage['payload_readers_available'])}/{total} payload readers)")
    print(f"STAGE_RUNNER_READY: {'YES' if stage_runner_ready else 'NO'} ({STAGE_RUNNER_VERSION})")
    print(f"SEMANTIC_CONTRACTS_READY: {'YES' if len(coverage['read_contracts_frozen']) == total else 'NO'}"
          f" ({len(coverage['read_contracts_frozen'])}/{total} frozen)")
    print(f"PHYSICAL_ENVELOPE_READY: {'YES' if physical['physical_envelope_ready'] else 'NO'}"
          f" ({len(physical['envelope_known_allocations'])}/{total} known,"
          f" {len(physical['allocations_with_declared_ceilings'])}/{total} with declared"
          f" ceilings)")
    print(f"E2E_READY: {'YES' if len(coverage['end_to_end_ready']) == total else 'NO'}"
          f" ({len(coverage['end_to_end_ready'])}/{total})")
    print(f"100MB_STAGE_ADMISSIBLE: {'YES' if admissible else 'NO'}")
    print()
    # The four lines above are recipe-wide diagnostics: useful for knowing how
    # much of the recipe is reachable, but not the admission criterion. These
    # are.
    print(f"STAGE_PLAN_EXECUTES: {stage_plan['executed_count']}/{total}"
          f" -> {', '.join(stage_plan['executed']) or 'none'}")
    print(f"STAGE_PLAN_DEFERRED_WITH_ACCEPTED_REASON: {stage_plan['deferred_count']}/{total}")
    for allocation_id, row in stage_plan["deferred"].items():
        print(f"  {allocation_id}: {row['reason']}")
    floor = stage_plan["minimum_executed_allocations"]
    print(f"STAGE_PLAN_FLOOR: {floor if floor is not None else 'NOT DECLARED'}")
    for dimension, required in sorted(stage_plan["minimum_stage_coverage"].items()):
        observed = stage_plan["coverage"]["observed"].get(dimension) or []
        print(f"STAGE_PLAN_COVERAGE[{dimension}]: {len(observed)}/{required}"
              f" -> {', '.join(observed) or 'none'}")
    print(f"BOUNDEDNESS_MODEL: {BOUNDEDNESS_MODEL_VERSION},"
          f" implemented: {', '.join(sorted(PROVEN_CLASSES))}")
    for class_id, ids in sorted(boundedness.items()):
        mark = "implemented" if class_id in PROVEN_CLASSES else "NOT IMPLEMENTED"
        print(f"  {class_id}: {len(ids)} candidate(s), {mark}")
    print(f"STAGE_PLAN_BLOCKERS: {len(stage_plan['blockers'])}")
    for row in stage_plan["blockers"][:8]:
        target = row.get("allocation_id", "(stage)")
        print(f"  {target}: {row['blocker']}")
    if len(stage_plan["blockers"]) > 8:
        print(f"  ... and {len(stage_plan['blockers']) - 8} more")
    print()
    print(f"EXECUTABLE_ADAPTERS: {executable}/{total}")
    print(f"ACQUISITION_PREFLIGHT: {report['acquisition_preflight']}")
    print(f"ALLOW_DOWNLOAD_GATE: {gate['status']}")
    print(f"STAGE_TARGET_ADMITTED_BYTES: {args.stage_bytes:,}")
    print(f"LOGICAL_SELECTED_BYTES: {physical['planned_logical_source_bytes']:,}")
    print(f"COLD_CACHE_TRANSFER_MIN: {physical['cold_cache_transfer_min']:,}")
    maximum = physical["cold_cache_transfer_max"]
    print(f"COLD_CACHE_TRANSFER_MAX: {'UNKNOWN' if maximum is None else format(maximum, ',')}")
    print(f"COLD_CACHE_TRANSFER_KNOWN: {'YES' if physical['cold_cache_transfer_known'] else 'NO'}")
    # Cache residency and actual transfer are measured by the runner, never by
    # the gate: admission must not depend on a cache that may be evicted.
    print("EXPECTED_NETWORK_IF_CURRENT_CACHE: UNMEASURED (requires stage runner)")
    print(f"NEW_MATERIALIZED_BYTES_MIN: {physical['planned_new_materialized_bytes_min']:,}")
    print(f"EXISTING_LOCAL_INPUT_BYTES: {physical['existing_local_input_bytes_deduplicated']:,}"
          f" ({physical['distinct_resident_artifacts']} distinct artifact(s), deduplicated)")
    print("TEMP_WORKING_BYTES: UNKNOWN (requires stage runner)")
    print(f"ENVELOPE_KNOWN_ALLOCATIONS: {len(physical['envelope_known_allocations'])}/{total}")
    if physical["envelope_unknown_allocations"]:
        print("ENVELOPE_UNKNOWN_ALLOCATIONS: "
              + ", ".join(physical["envelope_unknown_allocations"]))
    print(f"ALLOCATIONS_IN_RECIPE: {total}")
    print(f"ALLOCATIONS_RUNNABLE_E2E: {len(coverage['end_to_end_ready'])}/{total}")
    print(f"ALLOCATIONS_ELIGIBLE_FOR_100MB: {len(eligible)}/{total}")
    for reason, ids in sorted(deferred.items()):
        print(f"DEFERRED[{reason}]: {len(ids)} -> {', '.join(sorted(ids))}")
    if unpinned:
        print(f"NOTE: per-unit byte sizes are not pinned for {len(unpinned)} allocation(s), so "
              "their transfer envelope is unknown rather than merely large: " + ", ".join(unpinned))
    for blocker in report["blockers"]:
        print(f"BLOCKER: {blocker}")
    for failure in gate["failures"]:
        print(f"GATE FAILURE: {failure}")
    return 0 if acquisition_layer_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
