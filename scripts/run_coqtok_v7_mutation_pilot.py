#!/usr/bin/env python3
"""Run a bounded CoQTok-v7 mutation pilot in a fail-closed Docker sandbox.

The frozen candidate manifest is discovery evidence only.  A candidate is
execution-admitted by this pilot only when the AST-roundtripped original passes
before and after, while the mutant fails twice.  Pilot decisions are written to
a separate evidence directory and are never appended to training data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import (  # noqa: E402
    EXECUTION_SCHEMA,
    MutationContractError,
    atomic_write_text,
    classify_execution,
    jsonl_text,
    load_candidate_jobs,
    materialize_mutation,
    safe_extract_archive,
    sha256_bytes,
    sha256_file,
    verify_selected_members,
)


DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
DEFAULT_MANIFEST = ROOT / "results" / "m2_2arm_40m" / "mutation_candidate_jobs.jsonl"
DEFAULT_SUPPLY_REPORT = ROOT / "results" / "m2_2arm_40m" / "mutation_supply_audit.json"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "m2_2arm_40m" / "mutation_pilot"
DEFAULT_IMAGE = "pqode/coqtok-v7-mutation-hydra-pilot:20260822"
SANDBOX_SCRIPT = r"""
set -eu
cp -R /repo/. /work/
cp /replacement/source.py "/work/$1"
shift
exec python -m pytest -q --disable-warnings --maxfail=1 \
  -W "ignore:pkg_resources is deprecated as an API:DeprecationWarning" "$@"
""".strip()


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run_checked(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise MutationContractError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result.stdout.strip()


def resolve_image_id(image: str) -> str:
    image_id = _run_checked(["docker", "image", "inspect", image, "--format", "{{.Id}}"])
    if not image_id.startswith("sha256:") or len(image_id) != 71:
        raise MutationContractError(f"Docker did not return an immutable image ID: {image_id!r}")
    return image_id


def _mount(path: Path, destination: str) -> str:
    # Candidate paths never enter this option; both bind sources are paths we
    # created or verified locally.  Subprocess argv avoids shell interpolation.
    return f"type=bind,source={path.resolve()},destination={destination},readonly"


def docker_command(
    *,
    image_id: str,
    container_name: str,
    repository: Path,
    replacement: Path,
    source_member: str,
    tests: list[str],
    cpus: float,
    memory_mb: int,
    pids_limit: int,
) -> list[str]:
    return [
        "docker", "run", "--rm", "--name", container_name,
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--pids-limit", str(pids_limit),
        "--memory", f"{memory_mb}m",
        "--memory-swap", f"{memory_mb}m",
        "--cpus", str(cpus),
        "--ulimit", f"nproc={pids_limit}:{pids_limit}",
        "--ulimit", "nofile=256:256",
        "--user", "65534:65534",
        "--tmpfs", f"/work:rw,nosuid,nodev,noexec,size={memory_mb // 2}m,mode=1777",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=128m,mode=1777",
        "--mount", _mount(repository, "/repo"),
        "--mount", _mount(replacement, "/replacement/source.py"),
        "--env", "HOME=/tmp",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "--env", "PYTHONHASHSEED=0",
        "--env", "TZ=UTC",
        "--env", "LC_ALL=C.UTF-8",
        "--workdir", "/work",
        "--entrypoint", "/bin/sh",
        image_id,
        "-c", SANDBOX_SCRIPT, "sandbox",
        source_member,
        *tests,
    ]


def _bounded_output(raw: bytes, limit: int) -> dict[str, Any]:
    truncated = len(raw) > limit
    bounded = raw[:limit]
    return {
        "sha256": sha256_bytes(raw),
        "bytes": len(raw),
        "truncated": truncated,
        "head": bounded.decode("utf-8", errors="replace"),
    }


def run_phase(
    *,
    job: dict[str, Any],
    phase: str,
    source_text: str,
    repository: Path,
    job_scratch: Path,
    image_id: str,
    timeout_s: float,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    output_limit: int,
) -> dict[str, Any]:
    phase_dir = job_scratch / phase
    phase_dir.mkdir(parents=True, exist_ok=False)
    replacement = phase_dir / "source.py"
    replacement.write_text(source_text, encoding="utf-8")
    container_name = f"pqode-v7-mut-{job['job_id'][:12]}-{phase.replace('_', '-')[:12]}"
    command = docker_command(
        image_id=image_id,
        container_name=container_name,
        repository=repository,
        replacement=replacement,
        source_member=job["source_member"],
        tests=list(job["selected_test_members"]),
        cpus=cpus,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
    )
    started = time.monotonic()
    timed_out = False
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=timeout_s)
        exit_code = int(result.returncode)
        stdout = result.stdout
        stderr = result.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = exc.stdout or b""
        stderr = exc.stderr or b""
        # The exact unique container name is derived from a validated sha256;
        # removing it is the bounded timeout cleanup, never a broad Docker prune.
        subprocess.run(
            ["docker", "rm", "--force", container_name],
            capture_output=True,
            check=False,
            timeout=15,
        )
    elapsed = time.monotonic() - started
    return {
        "phase": phase,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_seconds": round(elapsed, 6),
        "stdout": _bounded_output(stdout, output_limit),
        "stderr": _bounded_output(stderr, output_limit),
    }


def _verify_supply_receipt(report_path: Path, manifest: Path, archives: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "CoQTokV7MutationSupplyAuditV1":
        raise MutationContractError("wrong mutation supply report schema")
    if report.get("execution_performed") is not False:
        raise MutationContractError("supply report unexpectedly claims execution")
    if report.get("candidate_manifest_sha256") != sha256_file(manifest):
        raise MutationContractError("candidate manifest hash no longer matches supply report")
    if Path(report.get("archives_directory", "")).resolve() != archives.resolve():
        raise MutationContractError("archive directory no longer matches supply report")
    return report


def _archive_for_job(job: dict[str, Any], archives: Path) -> Path:
    archive = (archives / job["archive"]).resolve()
    if archive.parent != archives.resolve() or not archive.is_file():
        raise MutationContractError(f"candidate archive is missing or escaped its root: {job['archive']}")
    actual = sha256_file(archive)
    if actual != job["archive_sha256"]:
        raise MutationContractError(
            f"archive hash mismatch for {job['archive']}: {actual} != {job['archive_sha256']}"
        )
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--supply-report", type=Path, default=DEFAULT_SUPPLY_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo", default="facebookresearch_hydra")
    parser.add_argument("--module", default="build_helpers.build_helpers")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--cpus", type=float, default=0.75)
    parser.add_argument("--memory-mb", type=int, default=768)
    parser.add_argument("--pids-limit", type=int, default=64)
    parser.add_argument("--output-limit-bytes", type=int, default=16_384)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit <= 0 or args.timeout <= 0 or not 0.1 <= args.cpus <= 2.0:
        parser.error("limit/timeout must be positive and cpus must be in [0.1, 2.0]")
    if not 256 <= args.memory_mb <= 4096 or not 16 <= args.pids_limit <= 256:
        parser.error("memory-mb must be 256..4096 and pids-limit must be 16..256")
    output_jsonl = args.output_dir / "executions.jsonl"
    receipt_path = args.output_dir / "receipt.json"
    if not args.overwrite and (output_jsonl.exists() or receipt_path.exists()):
        raise SystemExit(f"pilot output already exists at {args.output_dir}; pass --overwrite explicitly")

    supply = _verify_supply_receipt(args.supply_report, args.manifest, args.archives)
    jobs = load_candidate_jobs(
        args.manifest, repo=args.repo, module=args.module, limit=args.limit
    )
    image_id = resolve_image_id(args.image)
    rows: list[dict[str, Any]] = []
    extraction_receipts: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="pqode_v7_mutation_") as scratch_name:
        scratch = Path(scratch_name)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for job in jobs:
            grouped[job["archive"]].append(job)
        for group_index, (archive_name, group_jobs) in enumerate(sorted(grouped.items())):
            archive = _archive_for_job(group_jobs[0], args.archives)
            repository = scratch / f"repo_{group_index}"
            extraction_receipts[archive_name] = safe_extract_archive(archive, repository)
            for job in group_jobs:
                if job["archive_sha256"] != group_jobs[0]["archive_sha256"]:
                    raise MutationContractError("jobs disagree about one archive hash")
                verify_selected_members(repository, job)
                source_path = repository.joinpath(*PurePosixPath(job["source_member"]).parts)
                materialized = materialize_mutation(source_path.read_bytes(), job)
                job_scratch = scratch / f"job_{job['job_id']}"
                job_scratch.mkdir(parents=True, exist_ok=False)
                phases: dict[str, dict[str, Any]] = {}
                phase_sources = (
                    ("original_before", materialized.original_roundtrip),
                    ("mutant_first", materialized.mutant),
                    ("mutant_repeat", materialized.mutant),
                    ("original_after", materialized.original_roundtrip),
                )
                for phase, source_text in phase_sources:
                    phases[phase] = run_phase(
                        job=job,
                        phase=phase,
                        source_text=source_text,
                        repository=repository,
                        job_scratch=job_scratch,
                        image_id=image_id,
                        timeout_s=args.timeout,
                        cpus=args.cpus,
                        memory_mb=args.memory_mb,
                        pids_limit=args.pids_limit,
                        output_limit=args.output_limit_bytes,
                    )
                decision = classify_execution(phases)
                row = {
                    "schema": EXECUTION_SCHEMA,
                    "created_utc": now_utc(),
                    "candidate": job,
                    "decision": decision,
                    "execution_admitted": decision == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL",
                    "training_admitted": False,
                    "materialization": {
                        "method": "Python ast.parse + one audited AST change + ast.unparse",
                        "original_roundtrip_sha256": materialized.original_roundtrip_sha256,
                        "mutant_sha256": materialized.mutant_sha256,
                        "unified_diff": materialized.unified_diff,
                    },
                    "sandbox": {
                        "backend": "docker-hard",
                        "image_requested": args.image,
                        "image_id": image_id,
                        "network": "none",
                        "read_only_root": True,
                        "capabilities": "ALL_DROPPED",
                        "no_new_privileges": True,
                        "host_mounts": "repository+replacement read-only",
                        "cpus": args.cpus,
                        "memory_mb": args.memory_mb,
                        "pids_limit": args.pids_limit,
                        "timeout_seconds_per_phase": args.timeout,
                    },
                    "phases": phases,
                }
                row["execution_receipt_sha256"] = sha256_bytes(canonical_bytes := json.dumps(
                    row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8"))
                # Keep the named value local only to make the hashed surface
                # obvious to reviewers; no raw code is written outside evidence.
                del canonical_bytes
                rows.append(row)
                exits = "/".join(str(phases[name]["exit_code"]) for name, _ in phase_sources)
                print(f"{job['job_id'][:12]} {decision} exits={exits}", flush=True)

    counts = Counter(row["decision"] for row in rows)
    output_text = jsonl_text(rows)
    receipt = {
        "schema": "CoQTokV7MutationPilotReceiptV1",
        "created_utc": now_utc(),
        "status": "PILOT_EXECUTION_COMPLETE_NOT_TRAINING_ADMITTED",
        "candidate_manifest": str(args.manifest.resolve()),
        "candidate_manifest_sha256": sha256_file(args.manifest),
        "supply_report": str(args.supply_report.resolve()),
        "supply_report_sha256": sha256_file(args.supply_report),
        "supply_status": supply.get("status"),
        "selection": {"repo": args.repo, "module": args.module, "limit": args.limit},
        "image_requested": args.image,
        "image_id": image_id,
        "extractions": extraction_receipts,
        "jobs": len(rows),
        "decisions": dict(sorted(counts.items())),
        "execution_admitted": sum(bool(row["execution_admitted"]) for row in rows),
        "training_admitted": 0,
        "output": str(output_jsonl.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
    }
    atomic_write_text(output_jsonl, output_text)
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
