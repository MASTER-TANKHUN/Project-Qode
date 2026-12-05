#!/usr/bin/env python3
"""Assemble per-worker heavy-builder benchmark cells into one comparison row set.

Fails closed if the cells do not agree on the semantic sidecar SHA-256, the
identity SHA-256, the hash counts, or the verification block: worker count is an
operational setting and must have no semantic effect.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(paths: list[Path]) -> list[dict[str, Any]]:
    cells = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return sorted(cells, key=lambda row: row["workers"])


def check_semantic_identity(cells: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("sidecar_sha256", "identity_sha256", "counts", "verification")
    divergent = {
        key: sorted({json.dumps(cell[key], sort_keys=True) for cell in cells})
        for key in keys
    }
    disagreements = {key: values for key, values in divergent.items() if len(values) > 1}
    if disagreements:
        raise SystemExit(
            "worker count changed a semantic field: "
            + json.dumps(disagreements, indent=2)
        )
    for cell in cells:
        if cell["sidecar_sha256"] != cell["sidecar_sha256_recomputed"]:
            raise SystemExit(f"sidecar SHA mismatch in cell workers={cell['workers']}")
        if cell["verification"]["known_positive_false_negatives"] != 0:
            raise SystemExit(f"false negatives in cell workers={cell['workers']}")
    return {
        "sidecar_sha256": cells[0]["sidecar_sha256"],
        "identity_sha256": cells[0]["identity_sha256"],
        "counts": cells[0]["counts"],
        "verification": cells[0]["verification"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=Path, action="append", required=True)
    parser.add_argument("--baseline", type=Path, help="pre-optimization postmortem JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-sidecar-sha256")
    args = parser.parse_args()

    cells = load(args.cell)
    semantic = check_semantic_identity(cells)
    if args.expect_sidecar_sha256 and semantic["sidecar_sha256"] != args.expect_sidecar_sha256:
        raise SystemExit(
            f"sidecar SHA {semantic['sidecar_sha256']} != frozen "
            f"{args.expect_sidecar_sha256}"
        )

    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    rows = []
    reference = cells[0]["wall_seconds"]
    for cell in cells:
        row = {
            "workers": cell["workers"],
            "max_in_flight": cell["max_in_flight"],
            "wall_seconds": cell["wall_seconds"],
            "phase_seconds": cell["phase_seconds"],
            "cpu_seconds": cell["cpu_seconds"],
            "cpu_utilization": cell["cpu_utilization"],
            "worker_utilization": cell["worker_utilization"],
            "peak_rss_bytes": cell["peak_rss_bytes"],
            "peak_process_count": cell["peak_process_count"],
            "peak_in_flight": cell["peak_in_flight"],
            "peak_completed_buffer": cell["peak_completed_buffer"],
            "recomputed_after_worker_death": cell["recomputed_after_worker_death"],
            "feature_artifact_bytes": cell["feature_artifact_bytes"],
            "disk_read_bytes": cell["disk_read_bytes"],
            "disk_write_bytes": cell["disk_write_bytes"],
            "disk_read_mib_per_second": cell["disk_read_mib_per_second"],
            "disk_write_mib_per_second": cell["disk_write_mib_per_second"],
            "speedup_vs_workers_1": reference / cell["wall_seconds"],
            "feature_speedup_vs_workers_1": (
                cells[0]["phase_seconds"]["feature_extraction"]
                / cell["phase_seconds"]["feature_extraction"]
            ),
        }
        if baseline:
            base_total = baseline["fresh_final_build"]["phase_seconds"]["total"]
            row["speedup_vs_pre_optimization"] = base_total / cell["wall_seconds"]
        rows.append(row)

    fastest = min(rows, key=lambda row: row["wall_seconds"])
    payload = {
        "schema_version": "1.0",
        "measurement": "m17_heavy_builder_worker_scaling",
        "family": "CodeContests",
        "semantic_identity": semantic,
        "worker_count_is_semantically_inert": True,
        "cells": rows,
        "recommended_workers": fastest["workers"],
        "environment": cells[0].get("environment"),
    }
    if baseline:
        payload["baseline_pre_optimization"] = {
            "source": str(args.baseline),
            "phase_seconds": baseline["fresh_final_build"]["phase_seconds"],
            "counts": baseline["counts"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({
        "recommended_workers": payload["recommended_workers"],
        "sidecar_sha256": semantic["sidecar_sha256"],
        "cells": [
            {
                "workers": row["workers"],
                "wall_seconds": round(row["wall_seconds"], 1),
                "speedup_vs_pre_optimization": round(
                    row.get("speedup_vs_pre_optimization", 0.0), 2
                ),
            }
            for row in rows
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
