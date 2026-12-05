#!/usr/bin/env python3
"""Execute a resumable, grouped Full-v7 mutation batch for one repo.

Groups candidates that share the same baseline (archive, source file, tests,
source hash) and runs original_before/original_after only once per group.
Batches multiple groups into a single Docker container to amortise container
lifecycle overhead.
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
    build_group_key,
    canonical_json,
    classify_grouped_execution,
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
DEFAULT_ROOT = ROOT / "results" / "m2_2arm_40m" / "mutation_bulk_v7_grouped"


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


GROUP_PHASE_RUNNER = (
    Path(__file__).resolve().parents[1]
    / "docker" / "coqtok_v7_mutation_bulk" / "group_phase_runner.py"
)


def docker_batch_command(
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
    runner = GROUP_PHASE_RUNNER.resolve()
    if not runner.is_file():
        raise MutationContractError(f"group_phase_runner.py not found: {runner}")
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
        "--mount", _mount(runner, "/opt/pqode_group_phase_runner.py"),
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
        "--entrypoint", "python",
        image_id,
        "/opt/pqode_group_phase_runner.py",
        "/job/batch.json",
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


def build_groups(jobs: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], list[dict[str, Any]]]:
    """Partition jobs into groups sharing the same baseline."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        groups[build_group_key(job)].append(job)
    return dict(groups)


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


def _materialize_group(
    group_jobs: list[dict[str, Any]],
    repository: Path,
    batch_dir: Path,
    group_index: int,
) -> dict[str, Any]:
    """Materialize all candidates in a group and write input files.

    Returns a group contract dict for the container.
    """
    first_job = group_jobs[0]
    verify_selected_members(repository, first_job)

    source = repository.joinpath(*PurePosixPath(first_job["source_member"]).parts)
    raw = source.read_bytes()

    # Materialize all candidates and verify original roundtrip consistency
    materializations: dict[str, dict[str, Any]] = {}
    original_sha: str | None = None
    mutants_contract: list[dict[str, Any]] = []

    for i, job in enumerate(group_jobs):
        materialized = materialize_mutation(raw, job)
        if original_sha is None:
            original_sha = materialized.original_roundtrip_sha256
            # Write original once per group
            atomic_write_text(
                batch_dir / f"group_{group_index}_original.py",
                materialized.original_roundtrip,
            )
        elif materialized.original_roundtrip_sha256 != original_sha:
            raise MutationContractError(
                f"original roundtrip SHA256 inconsistency within group: "
                f"{original_sha} != {materialized.original_roundtrip_sha256}"
            )

        mutant_filename = f"group_{group_index}_mutant_{i}.py"
        atomic_write_text(batch_dir / mutant_filename, materialized.mutant)

        materializations[job["job_id"]] = {
            "method": "Python ast.parse + one audited AST change + ast.unparse",
            "original_roundtrip_sha256": materialized.original_roundtrip_sha256,
            "mutant_sha256": materialized.mutant_sha256,
            "unified_diff": materialized.unified_diff,
        }
        mutants_contract.append({
            "job_id": job["job_id"],
            "index": i,
            "filename": mutant_filename,
        })

    group_contract = {
        "group_id": f"group_{group_index}",
        "source_member": first_job["source_member"],
        "tests": first_job["selected_test_members"],
        "original_file": f"group_{group_index}_original.py",
        "mutants": mutants_contract,
    }
    return {
        "contract": group_contract,
        "materializations": materializations,
        "jobs": group_jobs,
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


def _make_reject_row(
    job: dict[str, Any],
    decision: str,
    image_id: str,
    *,
    materialization: dict[str, Any] | None = None,
    sandbox_extra: dict[str, Any] | None = None,
    phases: dict[str, Any] | None = None,
    runner_failure: dict[str, Any] | None = None,
    wall_seconds: float = 0.0,
    cpus: float = 0.0,
    memory_mb: int = 0,
    pids_limit: int = 0,
    timeout_s: float = 0.0,
) -> dict[str, Any]:
    sandbox = {
        "backend": "docker-hard-batch-container-grouped-reset-trees",
        "image_id": image_id,
        "network": "none",
        "read_only_root": True,
        "capabilities": "ALL_DROPPED",
        "no_new_privileges": True,
        "host_mounts": "repository+job inputs read-only",
        "cpus": cpus,
        "memory_mb": memory_mb,
        "pids_limit": pids_limit,
        "timeout_seconds_per_phase": timeout_s,
        **(sandbox_extra or {}),
    }
    row: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA,
        "created_utc": now_utc(),
        "candidate": job,
        "decision": decision,
        "execution_admitted": decision == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL",
        "training_admitted": False,
        "materialization": materialization,
        "sandbox": sandbox,
        "phases": phases or {},
        "runner_failure": runner_failure,
        "wall_seconds": round(wall_seconds, 6),
    }
    row["execution_receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    return row


def execute_batch(
    batch_groups: list[dict[str, Any]],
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
    batch_index: int,
) -> list[dict[str, Any]]:
    """Execute a batch of groups in a single Docker container."""
    batch_dir = scratch / f"batch_{batch_index}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    all_rows: list[dict[str, Any]] = []

    # Materialize all groups
    prepared_groups: list[dict[str, Any]] = []
    for gi, group_data in enumerate(batch_groups):
        group_jobs = group_data["jobs"]
        try:
            prepared = _materialize_group(group_jobs, repository, batch_dir, gi)
            prepared_groups.append(prepared)
        except MutationContractError as exc:
            # All candidates in this group fail materialization
            for job in group_jobs:
                row = _make_reject_row(
                    job, "REJECT_MUTATION_MATERIALIZATION", image["id"],
                    runner_failure={"error": str(exc)},
                    wall_seconds=time.monotonic() - started,
                    cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
                    timeout_s=timeout_s,
                )
                atomic_write_text(
                    row_dir / f"{job['job_id']}.json",
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
                )
                all_rows.append(row)

    if not prepared_groups:
        return all_rows

    # Build batch contract
    batch_contract = {
        "schema": "CoQTokV7ContainerBatchJobV1",
        "timeout_seconds": timeout_s,
        "output_limit_bytes": output_limit,
        "groups": [pg["contract"] for pg in prepared_groups],
    }
    atomic_write_text(
        batch_dir / "batch.json",
        json.dumps(batch_contract, sort_keys=True) + "\n",
    )

    # Calculate outer timeout
    total_candidates = sum(len(pg["jobs"]) for pg in prepared_groups)
    total_phases = len(prepared_groups) * 2 + total_candidates * 2  # baselines + mutants
    outer_timeout = total_phases * timeout_s + 120

    name = f"pqode-v7-grp-{batch_index}-{int(time.time()) % 100000}"
    command = docker_batch_command(
        image_id=image["id"], container_name=name, repository=repository,
        job_dir=batch_dir, cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
    )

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

    wall = time.monotonic() - started

    if code != 0 or timed_out:
        # Container-level failure: reject all candidates in all groups
        decision = "REJECT_SANDBOX_RUNNER_TIMEOUT" if timed_out else "REJECT_SANDBOX_RUNNER_ERROR"
        failure = _runner_failure(stdout, stderr, code, timed_out)
        for pg in prepared_groups:
            for job in pg["jobs"]:
                mat = pg["materializations"].get(job["job_id"])
                row = _make_reject_row(
                    job, decision, image["id"],
                    materialization=mat,
                    sandbox_extra={"execution_started": True},
                    runner_failure=failure,
                    wall_seconds=wall,
                    cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
                    timeout_s=timeout_s,
                )
                atomic_write_text(
                    row_dir / f"{job['job_id']}.json",
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
                )
                all_rows.append(row)
        return all_rows

    # Parse container output
    try:
        payload = json.loads(stdout.decode("utf-8"))
        if payload.get("schema") != "CoQTokV7ContainerBatchPhasesV1":
            raise ValueError("wrong container batch phase schema")
        group_results = payload["groups"]
        if len(group_results) != len(prepared_groups):
            raise ValueError(
                f"group count mismatch: expected {len(prepared_groups)}, "
                f"got {len(group_results)}"
            )
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        # Protocol error: reject all
        decision = "REJECT_SANDBOX_RUNNER_PROTOCOL"
        failure = {"error": str(exc), **_runner_failure(stdout, stderr, code, False)}
        for pg in prepared_groups:
            for job in pg["jobs"]:
                mat = pg["materializations"].get(job["job_id"])
                row = _make_reject_row(
                    job, decision, image["id"],
                    materialization=mat,
                    runner_failure=failure,
                    wall_seconds=wall,
                    cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
                    timeout_s=timeout_s,
                )
                atomic_write_text(
                    row_dir / f"{job['job_id']}.json",
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
                )
                all_rows.append(row)
        return all_rows

    # Process each group result
    for pg, group_result in zip(prepared_groups, group_results):
        original_before = group_result["original_before"]
        original_after = group_result["original_after"]
        skipped = group_result.get("original_skipped_mutants", False)
        mutant_phases = group_result.get("mutant_phases", {})
        repo_overlay = group_result.get("repo_overlay")

        for job in pg["jobs"]:
            job_id = job["job_id"]
            mat = pg["materializations"].get(job_id)

            if skipped:
                # Baseline failed — classify using dummy mutant phases
                # (classify_grouped_execution handles the original fail)
                dummy_phase = {"exit_code": -1, "timed_out": False}
                decision = classify_grouped_execution(
                    original_before, original_after, dummy_phase, dummy_phase,
                )
                phases = {
                    "original_before": original_before,
                    "original_after": original_after,
                }
            else:
                candidate_mutant = mutant_phases.get(job_id, {})
                mutant_first = candidate_mutant.get("first", {"exit_code": -1, "timed_out": False})
                mutant_repeat = candidate_mutant.get("repeat", {"exit_code": -1, "timed_out": False})
                decision = classify_grouped_execution(
                    original_before, original_after, mutant_first, mutant_repeat,
                )
                phases = {
                    "original_before": original_before,
                    "mutant_first": mutant_first,
                    "mutant_repeat": mutant_repeat,
                    "original_after": original_after,
                }

            sandbox_extra = {
                "repo_overlay": repo_overlay,
            }
            row = _make_reject_row(
                job, decision, image["id"],
                materialization=mat,
                sandbox_extra=sandbox_extra,
                phases=phases,
                wall_seconds=wall,
                cpus=cpus, memory_mb=memory_mb, pids_limit=pids_limit,
                timeout_s=timeout_s,
            )
            atomic_write_text(
                row_dir / f"{job_id}.json",
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
            )
            all_rows.append(row)

    return all_rows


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
    parser.add_argument("--groups-per-container", type=int, default=20)
    parser.add_argument("--cpus-per-job", type=float, default=1.0)
    parser.add_argument("--memory-mb", type=int, default=1536)
    parser.add_argument("--pids-limit", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output-limit-bytes", type=int, default=16_384)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be non-negative and limit positive")
    if not 1 <= args.workers <= 16 or not 0.25 <= args.cpus_per_job <= 2:
        parser.error("workers must be 1..16 and cpus-per-job 0.25..2")
    if not 512 <= args.memory_mb <= 4096 or not 16 <= args.pids_limit <= 512:
        parser.error("memory/pids bounds are invalid")
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be 1..600 seconds")
    if not 1 <= args.groups_per_container <= 100:
        parser.error("groups-per-container must be 1..100")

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

    # Build groups
    groups = build_groups(selected)
    group_list = sorted(groups.items(), key=lambda kv: kv[0])

    contract = {
        "schema": "CoQTokV7MutationBulkContractV2",
        "repo": args.repo,
        "candidate_manifest_sha256": sha256_file(args.manifest),
        "supply_report_sha256": sha256_file(args.supply_report),
        "archive": archive.name,
        "archive_sha256": sha256_file(archive),
        "image": image,
        "grouping": "baseline-shared",
        "selection": {
            "offset": args.offset,
            "limit": args.limit,
            "selected_jobs": len(selected),
            "groups": len(group_list),
            "groups_per_container": args.groups_per_container,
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
        prior_cmp = {k: v for k, v in prior.items() if k != "resources"}
        contract_cmp = {k: v for k, v in contract.items() if k != "resources"}
        prior_res = {k: v for k, v in prior.get("resources", {}).items() if k != "workers"}
        contract_res = {k: v for k, v in contract.get("resources", {}).items() if k != "workers"}
        if prior_cmp != contract_cmp or prior_res != contract_res:
            raise MutationContractError("existing bulk run contract differs; use a different output root")
    else:
        atomic_write_text(contract_path, json.dumps(contract, indent=2, sort_keys=True) + "\n")

    # Check resumability: which groups are already complete?
    rows: dict[str, dict[str, Any]] = {}
    pending_groups: list[tuple[tuple[str, str, str, str], list[dict[str, Any]]]] = []
    for key, group_jobs in group_list:
        all_done = True
        for job in group_jobs:
            row = _read_valid_row(row_dir / f"{job['job_id']}.json", job["job_id"], image["id"])
            if row is None:
                all_done = False
            else:
                rows[job["job_id"]] = row
        if not all_done:
            # Re-run entire group if any job is incomplete
            for job in group_jobs:
                rows.pop(job["job_id"], None)
            pending_groups.append((key, group_jobs))

    print(
        f"{args.repo}: selected={len(selected)} groups={len(group_list)} "
        f"resumed_groups={len(group_list) - len(pending_groups)} "
        f"pending_groups={len(pending_groups)} "
        f"workers={args.workers} groups_per_container={args.groups_per_container} "
        f"image={image['id']}",
        flush=True,
    )

    # Batch pending groups into container-sized batches
    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []
    for _key, group_jobs in pending_groups:
        current_batch.append({"jobs": group_jobs})
        if len(current_batch) >= args.groups_per_container:
            batches.append(current_batch)
            current_batch = []
    if current_batch:
        batches.append(current_batch)

    print(
        f"{args.repo}: pending_batches={len(batches)} "
        f"(avg {len(pending_groups) / max(len(batches), 1):.1f} groups/batch)",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix=f"pqode_v7_grp_{args.repo}_") as scratch_name:
        scratch = Path(scratch_name)
        repository = scratch / "repo"
        extraction = safe_extract_archive(archive, repository)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_batches = {
                pool.submit(
                    execute_batch,
                    batch,
                    repository=repository,
                    scratch=scratch / "batches",
                    row_dir=row_dir,
                    image=image,
                    timeout_s=args.timeout,
                    output_limit=args.output_limit_bytes,
                    cpus=args.cpus_per_job,
                    memory_mb=args.memory_mb,
                    pids_limit=args.pids_limit,
                    batch_index=bi,
                ): (bi, batch)
                for bi, batch in enumerate(batches)
            }
            completed_batches = 0
            for future in as_completed(future_batches):
                bi, batch = future_batches[future]
                batch_rows = future.result()
                for row in batch_rows:
                    jid = row["candidate"]["job_id"]
                    rows[jid] = row
                completed_batches += 1
                n_admitted = sum(1 for r in batch_rows if r["execution_admitted"])
                n_groups_in_batch = len(batch)
                print(
                    f"[batch {completed_batches}/{len(batches)}] "
                    f"groups={n_groups_in_batch} jobs={len(batch_rows)} "
                    f"admitted={n_admitted}",
                    flush=True,
                )

    # Deduplicate by job_id (should already be unique)
    seen_ids: set[str] = set()
    ordered: list[dict[str, Any]] = []
    for job in selected:
        jid = job["job_id"]
        if jid in seen_ids:
            continue
        seen_ids.add(jid)
        if jid in rows:
            ordered.append(rows[jid])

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
        "groups": len(group_list),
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
