#!/usr/bin/env python3
"""Worker-count benchmark for the parallel heavy protected-eval builder.

Per docs/M1.7_FUTURE_PARALLEL_HEAVY_BUILDER.md the worker count must be chosen
from measurement, not from CPU count. One cell is one fresh process and one
fresh checkpoint directory, selected by CLI option rather than by filtering
output, matching profiling/BENCHMARK_PROTOCOL.md.

Recorded per cell: wall time, per-phase seconds, process CPU (user/system) for
the coordinator and every worker, peak aggregate RSS, disk read/write bytes and
throughput, feature-artifact bytes, coordinator admission depth, completed
result-buffer depth, worker utilization, and the semantic sidecar SHA-256.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_m17_code_heavy_protected_fingerprint_supplement import build  # noqa: E402
from build_m17_protected_fingerprints import sha256_file  # noqa: E402

SAMPLE_SECONDS = 0.25


class ProcessTreeSampler:
    """Sample aggregate RSS/CPU/IO across the coordinator and its children."""

    def __init__(self) -> None:
        self.root = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.peak_rss_bytes = 0
        self.peak_process_count = 1
        self.samples = 0
        self._seen: dict[int, dict[str, float]] = {}

    def _snapshot(self) -> list[psutil.Process]:
        try:
            return [self.root, *self.root.children(recursive=True)]
        except psutil.Error:
            return [self.root]

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = 0
            processes = self._snapshot()
            for process in processes:
                try:
                    with process.oneshot():
                        rss += process.memory_info().rss
                        times = process.cpu_times()
                        self._seen[process.pid] = {
                            "user": times.user, "system": times.system,
                        }
                except psutil.Error:
                    continue
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
            self.peak_process_count = max(self.peak_process_count, len(processes))
            self.samples += 1
            self._stop.wait(SAMPLE_SECONDS)

    def __enter__(self) -> "ProcessTreeSampler":
        self._io_before = _io_counters()
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.io_delta = {
            key: _io_counters().get(key, 0) - self._io_before.get(key, 0)
            for key in ("read_bytes", "write_bytes")
        }

    @property
    def cpu_seconds(self) -> dict[str, float]:
        # Children are sampled while alive; a worker that exits between samples
        # contributes its last observed totals.
        user = sum(row["user"] for row in self._seen.values())
        system = sum(row["system"] for row in self._seen.values())
        return {"user": user, "system": system, "total": user + system}


def _io_counters() -> dict[str, int]:
    try:
        counters = psutil.disk_io_counters()
    except (psutil.Error, RuntimeError):
        return {}
    if counters is None:
        return {}
    return {"read_bytes": counters.read_bytes, "write_bytes": counters.write_bytes}


def run_cell(
    *,
    family: str,
    payload: Path,
    proto_dir: Path | None,
    workspace: Path,
    workers: int,
    max_in_flight: int | None,
    negative_queries: int,
) -> dict:
    cell = workspace / f"workers-{workers}"
    if cell.exists():
        raise RuntimeError(f"refusing to reuse a benchmark cell directory: {cell}")
    cell.mkdir(parents=True)
    sidecar = cell / "sidecar.json"
    manifest_path = cell / "manifest.json"
    profile_path = cell / "profile.json"

    started = time.perf_counter()
    with ProcessTreeSampler() as sampler:
        manifest = build(
            family, payload, proto_dir, sidecar, manifest_path,
            negative_queries=negative_queries,
            checkpoint_dir=cell / "checkpoint",
            profile_output=profile_path, workers=workers,
            max_in_flight=max_in_flight,
        )
    wall = time.perf_counter() - started
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    observability = profile["observability"]
    feature_bytes = profile["feature_checkpoint_bytes"]
    read_bytes = sampler.io_delta.get("read_bytes", 0)
    write_bytes = sampler.io_delta.get("write_bytes", 0)
    cpu = sampler.cpu_seconds
    feature_seconds = profile["phase_seconds"]["feature_extraction"]
    return {
        "workers": workers,
        "max_in_flight": observability["max_in_flight"],
        "wall_seconds": wall,
        "phase_seconds": profile["phase_seconds"],
        "cpu_seconds": cpu,
        "cpu_utilization": cpu["total"] / wall if wall else 0.0,
        "worker_seconds": observability["worker_seconds"],
        "worker_utilization": (
            observability["worker_seconds"] / (feature_seconds * workers)
            if feature_seconds and workers else 0.0
        ),
        "peak_rss_bytes": sampler.peak_rss_bytes,
        "peak_process_count": sampler.peak_process_count,
        "peak_in_flight": observability["peak_in_flight"],
        "peak_completed_buffer": observability["peak_completed_buffer"],
        "recomputed_after_worker_death": observability["recomputed_after_worker_death"],
        "computed_units": observability["computed_units"],
        "resumed_units": observability["resumed_units"],
        "feature_artifact_bytes": feature_bytes,
        "sidecar_bytes": profile["sidecar_bytes"],
        "disk_read_bytes": read_bytes,
        "disk_write_bytes": write_bytes,
        "disk_read_mib_per_second": read_bytes / wall / (1 << 20) if wall else 0.0,
        "disk_write_mib_per_second": write_bytes / wall / (1 << 20) if wall else 0.0,
        "counts": profile["counts"],
        "known_positive_queries": profile["known_positive_queries"],
        "verification": manifest["verification"],
        "sidecar_sha256": manifest["sidecar_sha256"],
        "identity_sha256": manifest["identity_sha256"],
        "sidecar_sha256_recomputed": sha256_file(sidecar),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="CodeContests")
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--proto-dir", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    # One cell per process. Never select a cell by filtering output.
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--max-in-flight", type=int)
    parser.add_argument("--negative-queries", type=int, default=250_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    row = run_cell(
        family=args.family, payload=args.payload, proto_dir=args.proto_dir,
        workspace=args.workspace, workers=args.workers,
        max_in_flight=args.max_in_flight, negative_queries=args.negative_queries,
    )
    row["environment"] = {
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "total_memory_bytes": psutil.virtual_memory().total,
        "python": sys.version.split()[0],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({
        "workers": row["workers"],
        "wall_seconds": round(row["wall_seconds"], 3),
        "feature_extraction": round(row["phase_seconds"]["feature_extraction"], 3),
        "bloom_population": round(row["phase_seconds"]["bloom_population"], 3),
        "known_positive_verification": round(
            row["phase_seconds"]["known_positive_verification"], 3
        ),
        "peak_rss_gib": round(row["peak_rss_bytes"] / (1 << 30), 3),
        "sidecar_sha256": row["sidecar_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
