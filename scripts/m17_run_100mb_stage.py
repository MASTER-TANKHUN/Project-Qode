#!/usr/bin/env python3
"""Execute the frozen effective 100 MB stage, or refuse to.

The gate decides whether this may run at all; this script does not re-decide it.
It reads the frozen plan, refuses unless the gate says the stage is admissible,
and then takes every allocation down the production path -- frozen planner,
bounded adapter, frozen contract, production reader -- in the frozen allocation
order.

    python scripts/m17_run_100mb_stage.py --allow-download
    python scripts/m17_run_100mb_stage.py --allow-download --rerun   # determinism check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_execution import (  # noqa: E402
    ACQUISITION_ENTRYPOINTS, plan_stage_selection, stage_budget_bytes,
)
from data_pipeline.m17_pilot import load_pilot_config  # noqa: E402
from data_pipeline.m17_read_contract import load_read_contracts  # noqa: E402
from data_pipeline.m17_stage_runner import (  # noqa: E402
    STAGE_RUNNER_VERSION, AllocationLedger, ContentAdmissionLedger, StageNotAdmissible,
    read_allocation,
)

MANIFESTS = ROOT / "configs" / "m17_acquisition_manifests"
GATE = ROOT / "results" / "m17_acquisition_layer_gate.json"
PLAN = ROOT / "configs" / "m17_stage_100mb_plan.json"
CEILINGS = ROOT / "configs" / "m17_stage_100mb_ceilings.json"
OUT = ROOT / "results" / "m17_100mb_stage_run.json"
WORK = ROOT / "results" / "_m17_stage_work"
STAGE_BYTES = 100_000_000


def require_admissible() -> dict[str, Any]:
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    if not gate.get("one_hundred_mb_stage_admissible"):
        raise StageNotAdmissible(
            "the gate does not report this stage admissible; a run that opens the network "
            "without that is the exact failure the acquisition layer exists to prevent")
    plan = gate["effective_stage_plan"]
    if plan["blockers"]:
        raise StageNotAdmissible(f"{len(plan['blockers'])} unresolved plan blockers")
    return gate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--rerun", action="store_true",
                        help="second run, for the determinism comparison")
    args = parser.parse_args()

    gate = require_admissible()
    executed = list(gate["effective_stage_plan"]["executed"])
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    corpus = sum(int(source.raw["target_raw_bytes"]) for source in config.sources)
    contracts = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")
    ceilings = json.loads(CEILINGS.read_text(encoding="utf-8"))["per_allocation"]
    by_id = {source.id: source for source in config.sources}

    # The frozen allocation order is the recipe's own order restricted to the
    # executed set. Content admission depends on it, so it is recorded in the
    # report rather than left implicit in however the loop happens to iterate.
    order = tuple(source.id for source in config.sources if source.id in executed)
    admission = ContentAdmissionLedger(allocation_order=order)
    work = WORK / ("rerun" if args.rerun else "run")

    ledgers: list[AllocationLedger] = []
    records_by_allocation: dict[str, list[str]] = {}
    acquisitions: dict[str, Any] = {}
    started = time.monotonic()

    for allocation_id in order:
        source = by_id[allocation_id]
        contract = contracts[allocation_id]
        manifest = json.loads((MANIFESTS / f"{allocation_id}.json").read_text(encoding="utf-8"))
        ceiling = ceilings[allocation_id]
        budget_bytes = stage_budget_bytes(int(source.raw["target_raw_bytes"]),
                                          stage_total_bytes=STAGE_BYTES,
                                          corpus_total_bytes=corpus)
        plan = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget_bytes)
        ledger = AllocationLedger(allocation_id=allocation_id)
        ledger.logical_selected_bytes = int(plan.get("selected_bytes") or 0)
        admission.begin(allocation_id)
        began = time.monotonic()

        try:
            entrypoint = ACQUISITION_ENTRYPOINTS[
                {"hf_range_snapshot": "hf_range_snapshot",
                 "http_range_snapshot": "http_range_snapshot"}[_adapter(gate, allocation_id)]]
            kwargs: dict[str, Any] = {
                "output_dir": work, "allow_download": args.allow_download,
                "allocation_network_ceiling_bytes": ceiling["allocation_network_ceiling_bytes"],
            }
            if _adapter(gate, allocation_id) == "hf_range_snapshot":
                kwargs["reader_family"] = contract.reader_family
                kwargs["selected_units"] = plan["selected_units"]
            else:
                kwargs["selected_objects"] = [
                    {"key": row.get("key") or row["url"], "url": row["url"],
                     "size": row.get("size")}
                    for row in manifest["objects"]
                    if (row.get("key") or row["url"]) in set(plan["selected_units"])]
            acquired = entrypoint(source.raw, manifest=manifest, **kwargs)
            acquisitions[allocation_id] = {
                "adapter": acquired.get("adapter"), "stop_reason": acquired.get("stop_reason"),
                "network_bytes": int(acquired.get("network_bytes")
                                     or acquired.get("cold_cache_transfer_bytes") or 0),
                "requests": acquired.get("requests"),
                "identities": acquired.get("identities") or [],
                "containers": [row.get("path") for row in (acquired.get("downloaded") or [])],
            }

            containers = []
            container_ids = {}
            for row in acquired.get("downloaded") or []:
                path = Path(row["path"])
                containers.append(path)
                container_ids[str(path)] = str(row.get("unit") or row.get("key") or path.name)
                ledger.network_transfer_bytes += int(acquired.get("network_bytes") or 0) \
                    if len(acquired.get("downloaded") or []) == 1 else 0
                ledger.new_materialized_bytes += int(row.get("bytes") or 0)
            ledger.network_transfer_bytes = int(acquired.get("network_bytes")
                                                or acquired.get("cold_cache_transfer_bytes") or 0)

            if ledger.network_transfer_bytes > ceiling["allocation_network_ceiling_bytes"]:
                raise StageNotAdmissible(
                    f"{allocation_id}: spent {ledger.network_transfer_bytes:,} against a frozen "
                    f"ceiling of {ceiling['allocation_network_ceiling_bytes']:,}")

            records = list(read_allocation(
                allocation_id=allocation_id, contract=contract, containers=containers,
                source=source.raw, admitted_budget_bytes=budget_bytes, ledger=ledger,
                container_ids=container_ids, content_admission=admission))
            records_by_allocation[allocation_id] = [
                hashlib.sha256((record.content or "").encode("utf-8")).hexdigest()
                for record in records]
        except Exception as exc:  # noqa: BLE001 - reported, never substituted
            ledger.failures.append(f"{type(exc).__name__}: {exc}")
            records_by_allocation[allocation_id] = []

        ledger.wall_seconds = round(time.monotonic() - began, 3)
        ledgers.append(ledger)
        print(f"{allocation_id:28} net={ledger.network_transfer_bytes:>10,} "
              f"rec={ledger.records_emitted:>6,} admitted={ledger.admitted_corpus_bytes:>10,} "
              f"dup={ledger.duplicate_content_suppressed:>4} "
              f"{'FAIL ' + ledger.failures[0][:60] if ledger.failures else ''}")

    report = {
        "stage_runner_version": STAGE_RUNNER_VERSION,
        "rerun": args.rerun,
        "gate_contract_sha256": gate.get("contract_sha256"),
        "gate_registry_sha256": gate.get("registry_sha256"),
        "allocation_order": list(order),
        "wall_seconds": round(time.monotonic() - started, 3),
        "allocations": [ledger.to_dict() for ledger in ledgers],
        "acquisitions": acquisitions,
        "content_admission": admission.to_dict(),
        "totals": {
            "network_transfer_bytes": sum(l.network_transfer_bytes for l in ledgers),
            "new_materialized_bytes": sum(l.new_materialized_bytes for l in ledgers),
            "admitted_corpus_bytes": sum(l.admitted_corpus_bytes for l in ledgers),
            "records_emitted": sum(l.records_emitted for l in ledgers),
            "rows_read": sum(l.rows_read for l in ledgers),
            "duplicate_content_suppressed": sum(l.duplicate_content_suppressed for l in ledgers),
            "allocations_failed": sum(1 for l in ledgers if l.failures),
        },
        "corpus_fingerprint": hashlib.sha256(json.dumps(
            {k: v for k, v in sorted(records_by_allocation.items())},
            sort_keys=True).encode("utf-8")).hexdigest(),
        "per_allocation_content_hashes": {k: hashlib.sha256(
            "".join(v).encode("utf-8")).hexdigest() for k, v in sorted(
                records_by_allocation.items())},
    }
    target = OUT if not args.rerun else OUT.with_name("m17_100mb_stage_rerun.json")
    target.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    totals = report["totals"]
    print(f"\nnetwork {totals['network_transfer_bytes']:,}  "
          f"materialized {totals['new_materialized_bytes']:,}  "
          f"admitted {totals['admitted_corpus_bytes']:,}  "
          f"records {totals['records_emitted']:,}  failed {totals['allocations_failed']}")
    print(f"corpus fingerprint {report['corpus_fingerprint']}")
    print(f"-> {target.relative_to(ROOT)}")
    return 1 if totals["allocations_failed"] else 0


def _adapter(gate: dict, allocation_id: str) -> str:
    for row in gate["allocations"]:
        if row["allocation_id"] == allocation_id:
            return str(row["adapter"])
    raise KeyError(allocation_id)


if __name__ == "__main__":
    raise SystemExit(main())
