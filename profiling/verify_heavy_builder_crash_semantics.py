#!/usr/bin/env python3
"""Real-data crash/resume/out-of-order gate for the parallel heavy builder.

The unit regressions in tests/test_heavy_parallel_builder.py exercise the
coordinator on a two-unit fixture. This script runs the same failure modes
against the full 130-unit CodeContests payload and asserts that every path
still reproduces the frozen semantic oracle.

Scenario A  worker crashes mid-run (before close, after fsync, before the task
            is ever attributed to a pid) -> the build recovers in place.
Scenario B  crash after artifact publication but before commit, then crash
            immediately after commit, then resume with a different worker
            count -> the build completes.

Both must produce the frozen sidecar SHA-256.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_m17_code_heavy_protected_fingerprint_supplement import build  # noqa: E402
from build_m17_protected_fingerprints import sha256_file  # noqa: E402

FROZEN_SIDECAR_SHA256 = (
    "303cf8fee72c717f61b054dcbcc6eb4758cb3ba1746cfcadbfaff4c1f15440fa"
)


def _rows(checkpoint: Path) -> list[tuple[int, int]]:
    conn = sqlite3.connect(checkpoint / "checkpoint.sqlite")
    try:
        return conn.execute(
            "SELECT ordinal,commit_sequence FROM feature_units "
            "WHERE status='COMMITTED' ORDER BY commit_sequence"
        ).fetchall()
    finally:
        conn.close()


def _run(
    *, payload: Path, proto: Path, workspace: Path, name: str, workers: int,
    faults: dict[str, Any] | None = None, expect_error: str | None = None,
) -> dict[str, Any]:
    cell = workspace / name
    cell.mkdir(parents=True, exist_ok=True)
    checkpoint = workspace / f"{name.split('/')[0]}-checkpoint"
    started = time.perf_counter()
    error = None
    manifest = None
    try:
        manifest = build(
            "CodeContests", payload, proto, cell / "sidecar.json",
            cell / "manifest.json", checkpoint_dir=checkpoint,
            profile_output=cell / "profile.json", workers=workers, faults=faults,
        )
    except RuntimeError as exc:  # noqa: PERF203 - the failure is the measurement
        error = str(exc)
    elapsed = time.perf_counter() - started
    if expect_error:
        if not error or expect_error not in error:
            raise SystemExit(f"{name}: expected {expect_error!r}, got {error!r}")
    elif error:
        raise SystemExit(f"{name}: unexpected failure: {error}")
    result: dict[str, Any] = {
        "step": name, "workers": workers, "seconds": elapsed,
        "faults": faults or {}, "error": error,
        "committed_units": len(_rows(checkpoint)),
    }
    if manifest:
        observed = sha256_file(cell / "sidecar.json")
        result["sidecar_sha256"] = observed
        result["counts"] = manifest["counts"]
        result["verification"] = manifest["verification"]
        result["identity_sha256"] = manifest["identity_sha256"]
        result["frozen_sidecar_match"] = observed == FROZEN_SIDECAR_SHA256
        profile = json.loads((cell / "profile.json").read_text(encoding="utf-8"))
        result["observability"] = profile["observability"]
        result["phase_seconds"] = profile["phase_seconds"]
        order = _rows(checkpoint)
        result["out_of_order_commits"] = sum(
            1 for position, (ordinal, _seq) in enumerate(order) if ordinal != position
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--proto-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.workspace.exists():
        shutil.rmtree(args.workspace)
    args.workspace.mkdir(parents=True)

    steps = []

    # Scenario A: three distinct worker-death windows in one 130-unit run.
    steps.append(_run(
        payload=args.payload, proto=args.proto_dir, workspace=args.workspace,
        name="A-worker-crashes", workers=5,
        faults={
            "worker_crash_before_close": [7],
            "worker_crash_after_fsync": [23],
            "worker_crash_before_started": [61],
        },
    ))

    # Scenario B: publication crash -> commit crash -> resume at a new width.
    steps.append(_run(
        payload=args.payload, proto=args.proto_dir, workspace=args.workspace,
        name="B-crash-after-publication", workers=3,
        faults={"fail_after_publication": [4]},
        expect_error="after artifact publication",
    ))
    steps.append(_run(
        payload=args.payload, proto=args.proto_dir, workspace=args.workspace,
        name="B-crash-after-commit", workers=2,
        faults={"fail_after_commit": [9]},
        expect_error="after SQLite commit",
    ))
    steps.append(_run(
        payload=args.payload, proto=args.proto_dir, workspace=args.workspace,
        name="B-resume-wider", workers=5,
    ))

    completed = [step for step in steps if "sidecar_sha256" in step]
    failures = [step for step in completed if not step["frozen_sidecar_match"]]
    payload = {
        "schema_version": "1.0",
        "measurement": "m17_heavy_builder_crash_semantics_real_data",
        "family": "CodeContests",
        "frozen_sidecar_sha256": FROZEN_SIDECAR_SHA256,
        "steps": steps,
        "all_completed_runs_match_frozen_oracle": not failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    for step in steps:
        print(json.dumps({
            "step": step["step"],
            "workers": step["workers"],
            "seconds": round(step["seconds"], 1),
            "committed_units": step["committed_units"],
            "error": step["error"],
            "sidecar_sha256": step.get("sidecar_sha256", "")[:16],
            "frozen_match": step.get("frozen_sidecar_match"),
            "recovered": step.get("observability", {}).get(
                "recomputed_after_worker_death"
            ),
            "duplicates_discarded": step.get("observability", {}).get(
                "discarded_duplicate_results"
            ),
            "out_of_order_commits": step.get("out_of_order_commits"),
        }))
    if failures:
        raise SystemExit("crash-semantics gate FAILED: sidecar diverged")
    print("CRASH SEMANTICS GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
