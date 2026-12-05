#!/usr/bin/env python3
"""Prove the M1.7 acquisition data plane is ready for the 100 MB real stage.

The control plane answered "every allocation is mapped".  This answers the four
questions that actually gate a real staged run:

  EXECUTABLE_ADAPTERS        does every allocation have a callable path that
                             produces local bytes, not just a validated plan?
  ACQUISITION_PREFLIGHT      does the registry still validate against the frozen
                             config and the pinned evidence manifests?
  ALLOW_DOWNLOAD_GATE        does every network-capable adapter still refuse to
                             move a byte without an explicit operator flag?
  READY_FOR_100MB_REAL_STAGE does every allocation produce a deterministic,
                             non-empty, budget-bounded selection at 100 MB?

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

#: Adapters that can reach the network, and the flag that must gate them.
NETWORK_GATED = {
    "hf_dataset_revision": "allow_download",
    "git_commit_snapshot": "allow_download",
    "http_snapshot": "allow_download",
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--runtime-config", default="configs/local/m17_pilot_windows.yaml")
    parser.add_argument("--registry", default="configs/m17_pilot_acquisition_registry.yaml")
    parser.add_argument("--stage-bytes", type=int, default=100_000_000)
    parser.add_argument("--output", default="results/m17_100mb_stage_gate.json")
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
    ready = (executable == total and preflight_pass and gate["status"] == "PASS"
             and len(staged) == total)

    report = {
        "stage_bytes": args.stage_bytes,
        "allocation_count": total,
        "executable_adapters": executable,
        "acquisition_preflight": "PASS" if preflight_pass else "BLOCKED",
        "allow_download_gate": gate,
        "stage_planned_count": len(staged),
        "stage_selection_sha256": result["stage_selection_sha256"],
        "byte_sizes_not_pinned": unpinned,
        "ready_for_100mb_real_stage": bool(ready),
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

    print(f"EXECUTABLE_ADAPTERS: {executable}/{total}")
    print(f"ACQUISITION_PREFLIGHT: {report['acquisition_preflight']}")
    print(f"ALLOW_DOWNLOAD_GATE: {gate['status']}")
    print(f"READY_FOR_100MB_REAL_STAGE: {'YES' if ready else 'NO'}")
    if unpinned:
        print(f"NOTE: per-unit byte sizes are not pinned for {len(unpinned)} allocation(s); "
              "their stage budget is enforced at ingest, not at plan time: " + ", ".join(unpinned))
    for blocker in report["blockers"]:
        print(f"BLOCKER: {blocker}")
    for failure in gate["failures"]:
        print(f"GATE FAILURE: {failure}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
