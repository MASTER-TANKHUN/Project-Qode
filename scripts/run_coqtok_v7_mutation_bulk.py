#!/usr/bin/env python3
"""Execute a resumable, resource-bounded Full-v7 mutation batch for one repo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    canonical_json,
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
DEFAULT_SUPPLY = ROOT / "results" / "m2_2arm_40m" / "mutation_supply_audit.json"
DEFAULT_ROOT = ROOT / "results" / "m2_2arm_40m" / "mutation_bulk"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _checked(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise MutationContractError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def resolve_image(image: str) -> dict[str, Any]:
    raw = _checked(["docker", "image", "inspect", image])
    rows = json.loads(raw)
    if len(rows) != 1:
        raise MutationContractError("Docker image inspection was not singular")
    row = rows[0]
    image_id = row.get("Id")
    if not isinstance(image_id, str) or not image_id.startswith("sha256:") or len(image_id) != 71:
        raise MutationContractError("Docker image has no immutable sha256 ID")
    return {
        "requested": image,
        "id": image_id,
        "repo_digests": row.get("RepoDigests") or [],
        "labels": (row.get("Config") or {}).get("Labels") or {},
        "size": int(row.get("Size") or 0),
    }


def _mount(path: Path, destination: str, *, readonly: bool = True) -> str:
    option = f"type=bind,source={path.resolve()},destination={destination}"
    return option + (",readonly" if readonly else "")


def docker_job_command(
    *,
    image_id: str,
    container_name: str,
    repository: Path,
    job_dir: Path,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
) -> list[str]:
    tmpfs_mb = max(256, int(memory_mb * 0.75))
    return [
        "docker", "run", "--rm", "--init", "--name", container_name,
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--pids-limit", str(pids_limit),
        "--memory", f"{memory_mb}m",
        "--memory-swap", f"{memory_mb}m",
        "--cpus", str(cpus),
        "--ulimit", f"nproc={pids_limit}:{pids_limit}",
        "--ulimit", "nofile=512:512",
        "--user", "65534:65534",
        "--tmpfs", f"/work:rw,nosuid,nodev,size={tmpfs_mb}m,mode=1777",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=128m,mode=1777",
        "--mount", _mount(repository, "/repo"),
        "--mount", _mount(job_dir, "/job"),
        "--env", "HOME=/tmp",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "--env", "PYTHONHASHSEED=0",
        "--env", "OMP_NUM_THREADS=1",
        "--env", "OPENBLAS_NUM_THREADS=1",
        "--env", "MKL_NUM_THREADS=1",
        "--env", "NUMEXPR_NUM_THREADS=1",
        "--env", "MALLOC_ARENA_MAX=2",
        "--env", "TZ=UTC",
        "--env", "LC_ALL=C.UTF-8",
        image_id,
        "/job/job.json",
    ]


def _verify_supply(report_path: Path, manifest: Path, archives: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "CoQTokV7MutationSupplyAuditV1":
        raise MutationContractError("wrong mutation supply schema")
    if report.get("candidate_manifest_sha256") != sha256_file(manifest):
        raise MutationContractError("candidate manifest hash drifted from supply receipt")
    if Path(report.get("archives_directory", "")).resolve() != archives.resolve():
        raise MutationContractError("archives directory drifted from supply receipt")
    return report


def _archive_for_jobs(jobs: list[dict[str, Any]], archives: Path) -> Path:
    names = {job["archive"] for job in jobs}
    hashes = {job["archive_sha256"] for job in jobs}
    if len(names) != 1 or len(hashes) != 1:
        raise MutationContractError("one repo batch must bind exactly one frozen archive")
    archive = (archives / next(iter(names))).resolve()
    if archive.parent != archives.resolve() or not archive.is_file():
        raise MutationContractError("frozen archive is missing or escaped its root")
    actual = sha256_file(archive)
    if actual != next(iter(hashes)):
        raise MutationContractError("frozen archive hash mismatch")
    return archive


def _write_job_inputs(
    job: dict[str, Any],
    repository: Path,
    directory: Path,
    *,
    timeout_s: float,
    output_limit: int,
) -> dict[str, Any]:
    verify_selected_members(repository, job)
    source = repository.joinpath(*PurePosixPath(job["source_member"]).parts)
    materialized = materialize_mutation(source.read_bytes(), job)
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write_text(directory / "original.py", materialized.original_roundtrip)
    atomic_write_text(directory / "mutant.py", materialized.mutant)
    contract = {
        "schema": "CoQTokV7ContainerJobV1",
        "source_member": job["source_member"],
        "tests": job["selected_test_members"],
        "timeout_seconds": timeout_s,
        "output_limit_bytes": output_limit,
    }
    atomic_write_text(directory / "job.json", json.dumps(contract, sort_keys=True) + "\n")
    return {
        "method": "Python ast.parse + one audited AST change + ast.unparse",
        "original_roundtrip_sha256": materialized.original_roundtrip_sha256,
        "mutant_sha256": materialized.mutant_sha256,
        "unified_diff": materialized.unified_diff,
    }


def _runner_failure(raw_stdout: bytes, raw_stderr: bytes, code: int, timed_out: bool) -> dict[str, Any]:
    def part(raw: bytes) -> dict[str, Any]:
        return {
            "sha256": sha256_bytes(raw), "bytes": len(raw),
            "truncated": len(raw) > 16_384,
            "head": raw[:16_384].decode("utf-8", errors="replace"),
        }
    return {
        "exit_code": code,
        "timed_out": timed_out,
        "stdout": part(raw_stdout),
        "stderr": part(raw_stderr),
    }


def execute_job(
    job: dict[str, Any],
    *,
    repository: Path,
    scratch: Path,
    row_dir: Path,
    image: dict[str, Any],
    timeout_s: float,
    output_limit: int,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
) -> dict[str, Any]:
    job_dir = scratch / job["job_id"]
    started = time.monotonic()
    try:
        materialization = _write_job_inputs(
            job, repository, job_dir, timeout_s=timeout_s, output_limit=output_limit
        )
    except MutationContractError as exc:
        row: dict[str, Any] = {
            "schema": EXECUTION_SCHEMA,
            "created_utc": now_utc(),
            "candidate": job,
            "decision": "REJECT_MUTATION_MATERIALIZATION",
            "execution_admitted": False,
            "training_admitted": False,
            "materialization": None,
            "sandbox": {"image_id": image["id"], "execution_started": False},
            "phases": {},
            "runner_failure": {"error": str(exc)},
            "wall_seconds": round(time.monotonic() - started, 6),
        }
        row["execution_receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
        atomic_write_text(
            row_dir / f"{job['job_id']}.json",
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
        )
        return row
    name = f"pqode-v7-bulk-{job['job_id'][:20]}"
    command = docker_job_command(
        image_id=image["id"], container_name=name, repository=repository,
        job_dir=job_dir, cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
    )
    outer_timeout = timeout_s * 4 + 120
    timed_out = False
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=outer_timeout)
        stdout, stderr, code = result.stdout, result.stderr, int(result.returncode)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout, stderr, code = exc.stdout or b"", exc.stderr or b"", 124
        subprocess.run(
            ["docker", "rm", "--force", name], capture_output=True,
            check=False, timeout=15,
        )
    if code == 0 and not timed_out:
        try:
            payload = json.loads(stdout.decode("utf-8"))
            if payload.get("schema") != "CoQTokV7ContainerPhasesV1":
                raise ValueError("wrong container phase schema")
            phases = payload["phases"]
            repo_overlay = payload.get("repo_overlay")
            if repo_overlay is not None and not isinstance(repo_overlay, dict):
                raise ValueError("invalid repo overlay receipt")
            decision = classify_execution(phases)
            runner_failure = None
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError, MutationContractError) as exc:
            phases = {}
            repo_overlay = None
            decision = "REJECT_SANDBOX_RUNNER_PROTOCOL"
            runner_failure = {"error": str(exc), **_runner_failure(stdout, stderr, code, False)}
    else:
        phases = {}
        repo_overlay = None
        decision = "REJECT_SANDBOX_RUNNER_TIMEOUT" if timed_out else "REJECT_SANDBOX_RUNNER_ERROR"
        runner_failure = _runner_failure(stdout, stderr, code, timed_out)
    row: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA,
        "created_utc": now_utc(),
        "candidate": job,
        "decision": decision,
        "execution_admitted": decision == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL",
        "training_admitted": False,
        "materialization": materialization,
        "sandbox": {
            "backend": "docker-hard-one-container-four-reset-trees",
            "image_id": image["id"],
            "network": "none",
            "read_only_root": True,
            "capabilities": "ALL_DROPPED",
            "no_new_privileges": True,
            "host_mounts": "repository+job inputs read-only",
            "cpus": cpus,
            "memory_mb": memory_mb,
            "pids_limit": pids_limit,
            "timeout_seconds_per_phase": timeout_s,
            "repo_overlay": repo_overlay,
        },
        "phases": phases,
        "runner_failure": runner_failure,
        "wall_seconds": round(time.monotonic() - started, 6),
    }
    row["execution_receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    atomic_write_text(
        row_dir / f"{job['job_id']}.json",
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
    )
    return row


def _read_valid_row(path: Path, expected_job_id: str, image_id: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    saved = row.pop("execution_receipt_sha256", None)
    actual = sha256_bytes(canonical_json(row).encode("utf-8"))
    row["execution_receipt_sha256"] = saved
    if saved != actual:
        raise MutationContractError(f"row receipt hash mismatch: {path}")
    if row.get("candidate", {}).get("job_id") != expected_job_id:
        raise MutationContractError(f"row job identity mismatch: {path}")
    if row.get("sandbox", {}).get("image_id") != image_id:
        raise MutationContractError(f"row image identity mismatch: {path}")
    if row.get("decision") in {
        "REJECT_SANDBOX_RUNNER_ERROR",
        "REJECT_SANDBOX_RUNNER_TIMEOUT",
        "REJECT_SANDBOX_RUNNER_PROTOCOL",
    }:
        return None
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--supply-report", type=Path, default=DEFAULT_SUPPLY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpus-per-job", type=float, default=1.0)
    parser.add_argument("--memory-mb", type=int, default=1536)
    parser.add_argument("--pids-limit", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output-limit-bytes", type=int, default=16_384)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be non-negative and limit positive")
    if not 1 <= args.workers <= 8 or not 0.25 <= args.cpus_per_job <= 2:
        parser.error("workers must be 1..8 and cpus-per-job 0.25..2")
    if not 512 <= args.memory_mb <= 4096 or not 16 <= args.pids_limit <= 512:
        parser.error("memory/pids bounds are invalid")
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be 1..600 seconds")

    supply = _verify_supply(args.supply_report, args.manifest, args.archives)
    all_jobs = load_candidate_jobs(args.manifest, repo=args.repo)
    selected = all_jobs[args.offset:]
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        raise SystemExit("selected mutation batch is empty")
    archive = _archive_for_jobs(selected, args.archives)
    image = resolve_image(args.image)
    label_repo = image["labels"].get("org.pqode.repo")
    if label_repo != args.repo:
        raise MutationContractError(f"image repo label {label_repo!r} != requested {args.repo!r}")

    output_dir = args.output_root / args.repo
    row_dir = output_dir / "rows"
    row_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "schema": "CoQTokV7MutationBulkContractV1",
        "repo": args.repo,
        "candidate_manifest_sha256": sha256_file(args.manifest),
        "supply_report_sha256": sha256_file(args.supply_report),
        "archive": archive.name,
        "archive_sha256": sha256_file(archive),
        "image": image,
        "selection": {
            "offset": args.offset,
            "limit": args.limit,
            "selected_jobs": len(selected),
            "first_job_id": selected[0]["job_id"],
            "last_job_id": selected[-1]["job_id"],
        },
        "resources": {
            "workers": args.workers,
            "cpus_per_job": args.cpus_per_job,
            "memory_mb": args.memory_mb,
            "pids_limit": args.pids_limit,
            "timeout_seconds_per_phase": args.timeout,
        },
    }
    contract_path = output_dir / "run_contract.json"
    if contract_path.is_file():
        prior = json.loads(contract_path.read_text(encoding="utf-8"))
        if prior != contract:
            raise MutationContractError("existing bulk run contract differs; use a different output root")
    else:
        atomic_write_text(contract_path, json.dumps(contract, indent=2, sort_keys=True) + "\n")

    rows: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for job in selected:
        row = _read_valid_row(row_dir / f"{job['job_id']}.json", job["job_id"], image["id"])
        if row is None:
            pending.append(job)
        else:
            rows[job["job_id"]] = row
    print(
        f"{args.repo}: selected={len(selected)} resumed={len(rows)} pending={len(pending)} "
        f"workers={args.workers} image={image['id']}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix=f"pqode_v7_bulk_{args.repo}_") as scratch_name:
        scratch = Path(scratch_name)
        repository = scratch / "repo"
        extraction = safe_extract_archive(archive, repository)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_jobs = {
                pool.submit(
                    execute_job,
                    job,
                    repository=repository,
                    scratch=scratch / "jobs",
                    row_dir=row_dir,
                    image=image,
                    timeout_s=args.timeout,
                    output_limit=args.output_limit_bytes,
                    cpus=args.cpus_per_job,
                    memory_mb=args.memory_mb,
                    pids_limit=args.pids_limit,
                ): job
                for job in pending
            }
            completed = len(rows)
            for future in as_completed(future_jobs):
                job = future_jobs[future]
                row = future.result()
                rows[job["job_id"]] = row
                completed += 1
                print(
                    f"[{completed}/{len(selected)}] {job['job_id'][:12]} {row['decision']} "
                    f"wall={row['wall_seconds']:.1f}s",
                    flush=True,
                )

    ordered = [rows[job["job_id"]] for job in selected]
    output_text = jsonl_text(ordered)
    output_path = output_dir / "executions.jsonl"
    atomic_write_text(output_path, output_text)
    decisions = Counter(row["decision"] for row in ordered)
    receipt = {
        "schema": "CoQTokV7MutationBulkReceiptV1",
        "created_utc": now_utc(),
        "status": "EXECUTION_COMPLETE_NOT_TRAINING_ADMITTED",
        "contract": str(contract_path.resolve()),
        "contract_sha256": sha256_file(contract_path),
        "supply_status": supply.get("status"),
        "extraction": extraction,
        "jobs": len(ordered),
        "decisions": dict(sorted(decisions.items())),
        "execution_admitted": sum(bool(row["execution_admitted"]) for row in ordered),
        "training_admitted": 0,
        "output": str(output_path.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
    }
    atomic_write_text(output_dir / "receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
