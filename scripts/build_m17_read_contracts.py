#!/usr/bin/env python3
"""Derive the mechanical half of every source read contract.

Container format is derivable from the pinned manifest, so this fills it in.
Corpus semantics are not derivable and are deliberately left null, which keeps
the contract ``NEEDS_REVIEW`` and fail-closed until a human freezes it.

Existing FROZEN contracts are preserved verbatim; this never rewrites a
reviewed decision.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_pilot import load_pilot_config  # noqa: E402
from data_pipeline.m17_read_contract import (  # noqa: E402
    CONTRACT_VERSION, REQUIRED_SEMANTIC_FIELDS, CAPABILITY_FIELDS, STATUS_BLOCKED_PENDING_REPIN,
    STATUS_FROZEN, STATUS_NEEDS_REVIEW, derive_reader_family, manifest_data_paths,
)

MANIFESTS = ROOT / "configs" / "m17_acquisition_manifests"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--output", default="configs/m17_source_read_contracts.yaml")
    args = parser.parse_args()

    config = load_pilot_config(ROOT / args.config)
    output = ROOT / args.output
    existing = {}
    if output.is_file():
        raw = yaml.safe_load(output.read_text(encoding="utf-8")) or {}
        existing = raw.get("contracts") or {}

    contracts: dict[str, dict] = {}
    for source in config.sources:
        prior = existing.get(source.id) or {}
        if prior.get("status") == STATUS_FROZEN:
            contracts[source.id] = prior
            continue
        manifest = json.loads((MANIFESTS / f"{source.id}.json").read_text(encoding="utf-8"))
        family = derive_reader_family(manifest)
        data_paths = manifest_data_paths(manifest)
        derived_kinds = {"composite_materialization_plan", "generated_materialization_plan", "git_tree"}
        has_payload = bool(data_paths) or manifest.get("manifest_kind") in derived_kinds
        row = {
            "status": STATUS_NEEDS_REVIEW if has_payload else STATUS_BLOCKED_PENDING_REPIN,
            "reader_family": family,
            "manifest_kind": manifest.get("manifest_kind"),
            "data_bearing_paths": len(data_paths),
        }
        for key in REQUIRED_SEMANTIC_FIELDS:
            row[key] = prior.get(key)
        # Acquisition capabilities are a reviewed claim about the transport, not
        # something to infer from a file extension; left null until frozen.
        for key in CAPABILITY_FIELDS:
            row[key] = prior.get(key)
        if not has_payload:
            row["notes"] = (
                "pinned manifest contains no data-bearing file; the acquisition plan would "
                "select only documentation/media entries. The allocation stays reserved in "
                "the recipe: only the manifest is invalid, and substituting a different "
                "source would be a corpus-policy change, not an engineering fix."
            )
        elif prior.get("notes"):
            row["notes"] = prior["notes"]
        contracts[source.id] = row

    payload = {
        "schema_version": "1.0",
        "contract_version": CONTRACT_VERSION,
        "authoritative_config": args.config,
        "contracts": contracts,
    }
    output.write_text(
        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True, width=100),
        encoding="utf-8", newline="\n",
    )
    counts: dict[str, int] = {}
    for row in contracts.values():
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(json.dumps({"written": str(output.relative_to(ROOT)), "status_counts": counts}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
