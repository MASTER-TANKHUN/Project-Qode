"""Append one validated TRACE artifact to the PQR source and rebuild admission outputs.

The source append is deliberately guarded: the incoming file must contain one
complete envelope, it must pass the computed parser/validator, and its artifact
ID must not already exist in the source corpus.  Independent-oracle and
execution admission remain the builder's responsibility.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import (  # noqa: E402
    assert_unique_artifact_ids,
    parse_artifact_file,
    parse_artifacts,
    validate_artifact,
)
from data_pipeline.pqr.builder import BuildPaths, build_training_records  # noqa: E402
from data_pipeline.pqr.executor import ExecutorConfig  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"


def _append_artifact(source: Path, incoming: Path) -> str:
    incoming_artifacts = parse_artifact_file(incoming)
    if len(incoming_artifacts) != 1:
        raise ValueError("--trace-file must contain exactly one PQR artifact")
    candidate = incoming_artifacts[0]
    report = validate_artifact(candidate)
    if not report.valid:
        codes = ", ".join(issue.code for issue in report.errors)
        raise ValueError(f"incoming artifact fails computed validation: {codes}")

    existing = parse_artifact_file(source)
    assert_unique_artifact_ids(existing)
    if candidate.artifact_id in {artifact.artifact_id for artifact in existing}:
        raise ValueError(f"duplicate artifact_id already in source: {candidate.artifact_id}")

    original = source.read_text(encoding="utf-8")
    appended = original.rstrip() + "\n\n" + candidate.raw.strip() + "\n"
    # Parse before replacing the source so a malformed append cannot damage it.
    parsed = parse_artifacts(appended)
    assert_unique_artifact_ids(parsed)
    source.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=source.parent,
        prefix=source.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(appended)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(source)
    return candidate.artifact_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-file", type=Path, required=True)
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

    artifact_id = _append_artifact(args.source, args.trace_file)
    print(f"appended {artifact_id} to {args.source}")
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
    print(f"training JSONL: {args.output}")
    print(f"receipt:       {args.receipt}")
    return 0 if counts["admitted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
