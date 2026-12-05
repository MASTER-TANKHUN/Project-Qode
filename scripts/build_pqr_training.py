"""Build execution-grounded PQR JSONL records and an admission receipt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.builder import BuildPaths, build_training_records
from data_pipeline.pqr.executor import ExecutorConfig

DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DIR / "PQR-Train.yaml")
    parser.add_argument("--cases", type=Path, default=DEFAULT_DIR / "pqr_cases_v2.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "PQR-Train.ready.jsonl")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_DIR / "PQR_ADMISSION_RECEIPT_V2.json")
    parser.add_argument("--backend", choices=("auto", "local", "docker"), default="auto")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--output-limit-bytes", type=int, default=1 << 20)
    parser.add_argument("--docker-image", default="python:3.12.3-slim@sha256:unconfigured")
    parser.add_argument(
        "--allow-soft-sandbox", action="store_true",
        help="permit guarded-local execution when a hard Docker sandbox is unavailable",
    )
    args = parser.parse_args()
    result = build_training_records(
        BuildPaths(args.source, args.cases, args.output, args.receipt),
        ExecutorConfig(
            backend=args.backend,
            timeout_s=args.timeout,
            memory_limit_mb=args.memory_mb,
            output_limit_bytes=args.output_limit_bytes,
            allow_soft_sandbox=args.allow_soft_sandbox,
            docker_image=args.docker_image,
        ),
    )
    counts = result.receipt["counts"]
    print(f"PQR admitted {counts['admitted']}/{counts['artifacts']} artifacts")
    print(f"feedback cases passed:  {counts['feedback_cases_passed']}")
    print(f"admission cases passed: {counts['admission_cases_passed']}")
    print(f"training JSONL: {args.output}")
    print(f"receipt:       {args.receipt}")
    return 0 if counts["admitted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
