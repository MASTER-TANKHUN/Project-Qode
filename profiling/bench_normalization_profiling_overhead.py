#!/usr/bin/env python3
"""Measure the cost of the normalization profiling switch.

Instrumentation is only acceptable if it is cheap enough that a profiled staged
pilot still reflects the unprofiled pipeline. This measures throughput with the
switch off versus on, on a synthetic corpus whose TEXT/MATH/CODE mix and record
sizes are configurable, and reports the delta.

Cells alternate off/on across rounds and the reported figure is the median, per
profiling/BENCHMARK_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_dedup import GlobalDedupConfig  # noqa: E402
from data_pipeline.m17_engine import (  # noqa: E402
    NormalizationTelemetry, bounded_feature_map,
)
from data_pipeline.schema_v2 import M17Record  # noqa: E402

CODE_BODY = (
    "def solve_{i}(n):\n"
    "    # accumulate values in a loop\n"
    "    total = 0\n"
    "    for index in range(n * 0x1F):\n"
    "        total += index * 3.5 - 12\n"
    "    return f'result {{total}}'\n"
)
TEXT_BODY = (
    "Paragraph {i} of ordinary prose with enough length to pass the minimum "
    "byte filter and to exercise the HTML and boilerplate scanners.\n\n"
)
MATH_BODY = "Equation {i}: \\( x^2 + {i} y^2 = z^2 \\) with surrounding prose.\n\n"


def _record(index: int, kind: str, repeat: int) -> M17Record:
    if kind == "code":
        return M17Record(
            document_id=f"doc-{index:06d}", record_type="source_code",
            source_dataset="overhead-fixture", source_family="fixture",
            source_revision="r1", domain="code",
            content=CODE_BODY.format(i=index) * repeat, split="train",
        )
    if kind == "math":
        return M17Record(
            document_id=f"doc-{index:06d}", record_type="math",
            source_dataset="overhead-fixture", source_family="fixture",
            source_revision="r1", subdomain="math",
            content=MATH_BODY.format(i=index) * repeat, split="train",
        )
    return M17Record(
        document_id=f"doc-{index:06d}", record_type="natural_text",
        source_dataset="overhead-fixture", source_family="fixture",
        source_revision="r1", content=TEXT_BODY.format(i=index) * repeat,
        language="en", split="train",
    )


def _corpus(records: int, code_fraction: float, repeat: int):
    rows = []
    for index in range(records):
        position = index % 100
        if position < code_fraction * 100:
            kind = "code"
        elif position < code_fraction * 100 + 5:
            kind = "math"
        else:
            kind = "text"
        rows.append(_record(index, kind, repeat))
    return list(enumerate(rows))


def _run(corpus, workers: int, profiled: bool) -> tuple[float, NormalizationTelemetry]:
    telemetry = NormalizationTelemetry()
    config = GlobalDedupConfig()
    started = time.perf_counter()
    for _row in bounded_feature_map(
        corpus, config, workers=workers, max_in_flight=max(workers * 4, 8),
        normalization=telemetry if profiled else None,
        profile_normalization=profiled,
    ):
        pass
    return time.perf_counter() - started, telemetry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=4000)
    parser.add_argument("--code-fraction", type=float, default=0.4)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    corpus = _corpus(args.records, args.code_fraction, args.repeat)
    payload_bytes = sum(len(record.payload.encode("utf-8")) for _o, record in corpus)

    # Warm up both paths so neither pays first-touch import or allocator cost.
    _run(corpus, args.workers, False)
    _run(corpus, args.workers, True)

    off: list[float] = []
    on: list[float] = []
    telemetry = None
    for _round in range(args.rounds):
        seconds, _ = _run(corpus, args.workers, False)
        off.append(seconds)
        seconds, telemetry = _run(corpus, args.workers, True)
        on.append(seconds)

    median_off = statistics.median(off)
    median_on = statistics.median(on)
    result = {
        "records": args.records,
        "payload_bytes": payload_bytes,
        "code_fraction": args.code_fraction,
        "workers": args.workers,
        "rounds": args.rounds,
        "seconds_off": off,
        "seconds_on": on,
        "median_seconds_off": median_off,
        "median_seconds_on": median_on,
        "overhead_fraction": (median_on - median_off) / median_off if median_off else 0.0,
        "records_per_second_off": args.records / median_off if median_off else 0.0,
        "records_per_second_on": args.records / median_on if median_on else 0.0,
        "telemetry": telemetry.to_dict() if telemetry else None,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n",
        )
    print(json.dumps({
        "workers": args.workers,
        "records": args.records,
        "median_seconds_off": round(median_off, 4),
        "median_seconds_on": round(median_on, 4),
        "overhead_percent": round(100 * result["overhead_fraction"], 3),
        "code_ascii_inputs": result["telemetry"]["profiles"].get("CODE", {}).get("ascii_inputs"),
        "code_non_ascii_inputs": result["telemetry"]["profiles"].get("CODE", {}).get("non_ascii_inputs"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
