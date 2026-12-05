"""Deterministic synthetic scale benchmark for the canonical M1.7 engine.

The generated data deliberately includes exact, normalized, identity and near
duplicates, oversized documents, many tiny documents and dense LSH buckets.
Results are synthetic measurements; this harness does not claim to represent
the unavailable 16 GB acquisition corpus.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.m17_dedup import GlobalDedupConfig  # noqa: E402
from data_pipeline.m17_filters import M17FilterConfig  # noqa: E402
from data_pipeline.m17_pipeline import (  # noqa: E402
    M17PipelineConfig,
    run_m17_pipeline,
)
from data_pipeline.schema_v2 import M17Record  # noqa: E402


def peak_rss_bytes() -> int:
    """Return process peak RSS using an OS source, where available."""

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if not psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return 0
            return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError):
            return 0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def synthetic_corpus(
    size: int,
    seed: int = 17,
    *,
    large_tokens: int = 20_000,
    large_period: int = 100,
) -> Iterator[M17Record]:
    """Generate stable pathological cases without retaining the corpus."""

    common = " ".join(f"common-{word}" for word in range(100))
    large = " ".join(f"large-{word}" for word in range(large_tokens))
    for ordinal in range(size):
        kind = ordinal % 100
        identity = {}
        if kind == 0:
            payload = common
        elif kind == 1:
            payload = common  # exact duplicate across submission windows
        elif kind == 2:
            payload = f"normalized&#45;{ordinal // 100}"
        elif kind == 3:
            payload = f"normalized-{ordinal // 100}"
        elif 4 <= kind < 14:
            # Dense related signatures create large candidate buckets.
            payload = common + f" tail-{kind}"
        elif kind == 14 and large_tokens > 0 and ordinal % large_period == 14:
            payload = large + f" {ordinal}"  # large document
        elif kind == 15:
            payload = "tiny"  # many cheap ineligible records
        elif kind in {16, 17}:
            payload = f"identity variant {kind} batch {ordinal // 100}"
            identity = {"upstream_document_id": f"identity-{ordinal // 100}"}
        else:
            payload = (
                f"unique-{seed}-{ordinal} "
                + " ".join(f"token-{ordinal}-{word}" for word in range(55))
            )
        yield M17Record(
            document_id=f"bench-{ordinal:09d}",
            record_type="natural_text",
            source_dataset="synthetic-benchmark",
            source_family="benchmark",
            source_revision=f"generator-v1-seed-{seed}",
            content=payload,
            language="en",
            split="train",
            identity_metadata=identity,
        )


def benchmark_once(
    size: int,
    workers: int,
    *,
    batch_size: int,
    max_in_flight: int,
    profile_path: Path | None = None,
    large_tokens: int = 20_000,
    large_period: int = 100,
    min_near_tokens: int = 40,
    sqlite_cache_mib: int = 2,
    sqlite_mmap_mib: int = 0,
) -> dict[str, Any]:
    progress: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="m17-bench-") as temp:
        config = M17PipelineConfig(
            work_dir=temp,
            workers=workers,
            max_in_flight=max(max_in_flight, workers),
            batch_size=batch_size,
            filter_config=M17FilterConfig(enable_license_gate=False),
            dedup_config=GlobalDedupConfig(
                num_perm=64,
                bands=8,
                shingle_size=5,
                min_tokens_for_near_dup=min_near_tokens,
            ),
            progress_interval=0.0,
            sqlite_cache_mib=sqlite_cache_mib,
            sqlite_mmap_mib=sqlite_mmap_mib,
        )
        profiler = cProfile.Profile() if profile_path else None
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        rss_before = peak_rss_bytes()
        if profiler:
            profiler.enable()
        result = run_m17_pipeline(
            synthetic_corpus(
                size, large_tokens=large_tokens, large_period=large_period
            ),
            config,
            run_id="benchmark",
            progress_callback=lambda snapshot: progress.append(
                {**snapshot, "peak_rss_bytes": peak_rss_bytes()}
            ),
        )
        if profiler:
            profiler.disable()
            profiler.dump_stats(profile_path)
        wall = time.perf_counter() - wall_started
        cpu = time.process_time() - cpu_started
        try:
            sqlite_changes = result.store.conn.total_changes
            dedup = result.dedup_stats.to_dict()
            backend = result.minhash_backend
            execution = dict(result.execution)
        finally:
            result.close()

    final_by_phase: dict[str, dict[str, Any]] = {}
    for snapshot in progress:
        final_by_phase[snapshot["phase"]] = snapshot
    return {
        "records": size,
        "workers": workers,
        "batch_size": batch_size,
        "max_in_flight": max_in_flight,
        "large_tokens": large_tokens,
        "large_period": large_period,
        "min_near_tokens": min_near_tokens,
        "sqlite_cache_mib": sqlite_cache_mib,
        "sqlite_mmap_mib": sqlite_mmap_mib,
        "wall_seconds": wall,
        "cpu_seconds_parent": cpu,
        "records_per_second": size / wall if wall else 0.0,
        "minhash_backend": backend,
        "minhash_signatures": final_by_phase.get("feature_reduce", {}).get(
            "minhash_signatures", 0
        ),
        "minhash_signatures_per_second": final_by_phase.get(
            "feature_reduce", {}
        ).get("minhash_signatures_per_second", 0.0),
        "sqlite_changes": sqlite_changes,
        "sqlite_changes_per_record": sqlite_changes / size if size else 0.0,
        "peak_rss_bytes": max(rss_before, peak_rss_bytes()),
        "phases": final_by_phase,
        "dedup": dedup,
        "execution": execution,
    }


def parse_csv_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="1000,10000,100000")
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-in-flight", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--large-tokens", type=int, default=20_000)
    parser.add_argument("--large-period", type=int, default=100)
    parser.add_argument("--min-near-tokens", type=int, default=40)
    parser.add_argument("--sqlite-cache-mib", type=int, default=2)
    parser.add_argument("--sqlite-mmap-mib", type=int, default=0)
    args = parser.parse_args()
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for size in parse_csv_ints(args.sizes):
        for workers in parse_csv_ints(args.workers):
            profile_path = (
                args.profile_dir / f"m17-{size}-w{workers}.prof"
                if args.profile_dir
                else None
            )
            row = benchmark_once(
                size,
                workers,
                batch_size=args.batch_size,
                max_in_flight=args.max_in_flight,
                profile_path=profile_path,
                large_tokens=args.large_tokens,
                large_period=args.large_period,
                min_near_tokens=args.min_near_tokens,
                sqlite_cache_mib=args.sqlite_cache_mib,
                sqlite_mmap_mib=args.sqlite_mmap_mib,
            )
            results.append(row)
            print(json.dumps(row, sort_keys=True))

    payload = {
        "kind": "synthetic-m17-pathological-benchmark",
        "platform": platform.platform(),
        "python": sys.version,
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
