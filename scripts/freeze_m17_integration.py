#!/usr/bin/env python3
"""Bind a measurement run to the exact code, config and manifest state it used.

A staged measurement is only reproducible if the report names the commit it ran
from and the digests of every input that could change the answer.  This writes
that binding once, so the 100 MB report can reference a single identity instead
of a date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: Inputs whose content changes what a staged run would produce.
PINNED_INPUTS = (
    "configs/m17_pilot_16gb.yaml",
    "configs/m17_pilot_acquisition_registry.yaml",
    "configs/m17_pilot_protected_eval_freeze.yaml",
    "configs/m17_pilot_rights_freeze.yaml",
    "configs/m17_pilot_synthetic_freeze.yaml",
    "configs/m17_pilot_tokenizer_freeze.yaml",
    "configs/m17_pilot_source_provenance.yaml",
)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", default="results/m17_100mb_stage_gate.json")
    parser.add_argument("--oracle", choices=("PASS", "FAIL", "NOT_RUN"), default="NOT_RUN")
    parser.add_argument("--focused-tests", choices=("PASS", "FAIL", "NOT_RUN"), default="NOT_RUN")
    parser.add_argument("--output", default="results/m17_integration_freeze.json")
    args = parser.parse_args()

    dirty = _git("status", "--porcelain")
    gate = json.loads((ROOT / args.gate).read_text(encoding="utf-8"))
    manifests = ROOT / "configs" / "m17_acquisition_manifests"

    record = {
        "integration_commit": _git("rev-parse", "HEAD"),
        "integration_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "working_tree_clean": dirty == "",
        "uncommitted_paths": sorted(line[3:] for line in dirty.splitlines()) if dirty else [],
        "gate": {
            "executable_adapters": f"{gate['executable_adapters']}/{gate['allocation_count']}",
            "acquisition_preflight": gate["acquisition_preflight"],
            "allow_download_gate": gate["allow_download_gate"]["status"],
            "ready_for_100mb_real_stage": "YES" if gate["ready_for_100mb_real_stage"] else "NO",
            "stage_selection_sha256": gate["stage_selection_sha256"],
            "registry_sha256": gate["registry_sha256"],
            "network_bytes": gate["network_bytes"],
            "payload_downloaded": gate["payload_downloaded"],
            "byte_sizes_not_pinned": gate["byte_sizes_not_pinned"],
        },
        "heavy_builder_semantic_oracle": args.oracle,
        "focused_tests": args.focused_tests,
        "pinned_input_sha256": {
            name: _sha256(ROOT / name) for name in PINNED_INPUTS if (ROOT / name).is_file()
        },
        "acquisition_manifest_sha256": {
            path.stem: _sha256(path) for path in sorted(manifests.glob("*.json"))
        },
    }
    output = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in record.items()
                      if key not in ("acquisition_manifest_sha256", "pinned_input_sha256")},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
