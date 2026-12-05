#!/usr/bin/env python3
"""Run hermetic Mutation V2 preflight, cheap screen, or strict certification.

Every phase is a separate ``docker run`` with a fresh tmpfs.  V1 result roots
are never read as resumable V2 rows and are never written.  Full phase logs are
content-addressed on drive D; JSON rows contain hashes and blob paths only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import (  # noqa: E402
    MutationContractError,
    atomic_write_text,
    build_group_key,
    canonical_json,
    safe_extract_archive,
    sha256_bytes,
    sha256_file,
)
from train.coqtok_v7_mutation_v2 import (  # noqa: E402
    PHASE_SCHEMA_V2,
    STRICT_PHASE_ORDER,
    MutationMaterializationV2,
    MutationV2ContractError,
    build_execution_row,
    classify_screen_phase,
    classify_strict_execution,
    decode_phase_stream,
    materialize_mutation_v2,
    preflight_passes,
    validate_candidate_v2,
    validate_execution_row,
)


DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
DEFAULT_MANIFEST = Path(r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply\candidate_jobs_v2.jsonl")
DEFAULT_ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2")
STRICT_RUNNER = ROOT / "docker" / "coqtok_v7_mutation_v2" / "strict_phase_runner.py"
HOST_ORCHESTRATOR = Path(__file__).resolve()
HOST_MATERIALIZER = ROOT / "train" / "coqtok_v7_mutation_v2.py"
HOST_V1_PRIMITIVES = ROOT / "train" / "coqtok_v7_mutation.py"
HEX64 = set("0123456789abcdef")
ATOMIC_BYTES_LOCK = threading.Lock()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_write_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ATOMIC_BYTES_LOCK:
        if path.is_file():
            if sha256_file(path) != sha256_bytes(raw) or path.stat().st_size != len(raw):
                raise MutationV2ContractError(f"existing atomic byte target is corrupt: {path}")
            return
        temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()


def atomic_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def load_jobs(path: Path, *, repo: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                job = json.loads(line)
                validate_candidate_v2(job)
            except (json.JSONDecodeError, MutationContractError) as exc:
                raise MutationV2ContractError(f"{path}:{line_number}: {exc}") from exc
            job_id = str(job["job_id"])
            if job_id in seen:
                raise MutationV2ContractError(f"duplicate candidate job_id: {job_id}")
            seen.add(job_id)
            if job.get("repo") == repo:
                jobs.append(job)
    if not jobs:
        raise MutationV2ContractError(f"manifest has no candidates for {repo}")
    return jobs


def checked_output(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
    if result.returncode:
        raise MutationV2ContractError(
            f"command failed ({result.returncode}): {command!r}\n{result.stderr[-4000:]}"
        )
    return result.stdout


def resolve_image(reference: str, *, repo: str) -> dict[str, Any]:
    raw = checked_output(["docker", "image", "inspect", reference])
    rows = json.loads(raw)
    if len(rows) != 1:
        raise MutationV2ContractError("docker image reference is ambiguous")
    item = rows[0]
    image_id = item.get("Id")
    labels = ((item.get("Config") or {}).get("Labels") or {})
    if not isinstance(image_id, str) or not image_id.startswith("sha256:"):
        raise MutationV2ContractError("docker image has no immutable sha256 ID")
    if labels.get("org.pqode.repo") != repo:
        raise MutationV2ContractError("docker image repo label mismatch")
    if labels.get("org.pqode.mutation.schema") != "v2":
        raise MutationV2ContractError("docker image is not labelled for Mutation V2")
    expected_runner = sha256_file(STRICT_RUNNER)
    if labels.get("org.pqode.runner.sha256") != expected_runner:
        raise MutationV2ContractError("docker image strict-runner hash label mismatch")
    return {
        "reference": reference,
        "id": image_id,
        "repo": repo,
        "labels": dict(sorted(labels.items())),
        "repo_digests": sorted(item.get("RepoDigests") or []),
        "created": item.get("Created"),
    }


def archive_for_jobs(jobs: Sequence[dict[str, Any]], archives: Path) -> Path:
    names = {str(job["archive"]) for job in jobs}
    hashes = {str(job["archive_sha256"]) for job in jobs}
    if len(names) != 1 or len(hashes) != 1:
        raise MutationV2ContractError("one repository selection must bind one frozen archive")
    archive = archives / next(iter(names))
    if not archive.is_file():
        raise MutationV2ContractError(f"frozen archive is missing: {archive}")
    if sha256_file(archive) != next(iter(hashes)):
        raise MutationV2ContractError("frozen archive hash drift")
    return archive


def mount_argument(source: Path, target: str) -> str:
    return f"type=bind,source={source.resolve()},target={target},readonly"


def docker_phase_command(
    *,
    image_id: str,
    name: str,
    repository: Path,
    job_dir: Path,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    work_mb: int,
) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--user",
        "65534:65534",
        "--cpus",
        str(cpus),
        "--memory",
        f"{memory_mb}m",
        "--memory-swap",
        f"{memory_mb}m",
        "--pids-limit",
        str(pids_limit),
        "--ulimit",
        "nofile=65536:65536",
        "--tmpfs",
        # Docker Desktop defaults tmpfs mounts to noexec.  Frozen repositories
        # such as pandas load audited native extension modules from /work/tree,
        # so explicitly permit executable mappings while retaining the rest of
        # the hard sandbox (network=none, non-root, cap-drop, read-only root).
        f"/work:rw,exec,nosuid,nodev,size={work_mb}m,mode=1777",
        "--mount",
        mount_argument(repository, "/repo"),
        "--mount",
        mount_argument(job_dir, "/job"),
        "--env",
        "OPENBLAS_NUM_THREADS=1",
        "--env",
        "OMP_NUM_THREADS=1",
        "--env",
        "MKL_NUM_THREADS=1",
        image_id,
        "/job/phase.json",
    ]


def _stream_blob(
    stream: dict[str, Any],
    *,
    log_root: Path,
) -> dict[str, Any]:
    raw = decode_phase_stream(stream)
    digest = str(stream.get("retained_sha256") or stream["sha256"])
    blob = log_root / digest[:2] / f"{digest}.bin"
    if blob.is_file():
        if sha256_file(blob) != digest or blob.stat().st_size != len(raw):
            raise MutationV2ContractError(f"existing log blob is corrupt: {blob}")
    else:
        atomic_write_bytes(blob, raw)
    return {
        "sha256": stream["sha256"],
        "bytes": int(stream["bytes"]),
        "retained_sha256": digest,
        "retained_bytes": int(stream["retained_bytes"]),
        "overflow": bool(stream["overflow"]),
        "blob": str(blob.resolve()),
    }


def persist_phase_result(
    result: dict[str, Any],
    *,
    receipt_path: Path,
    contract: dict[str, Any],
    image: dict[str, Any],
    log_root: Path,
) -> dict[str, Any]:
    stored = dict(result)
    stored["stdout"] = _stream_blob(result["stdout"], log_root=log_root)
    stored["stderr"] = _stream_blob(result["stderr"], log_root=log_root)
    coverage = result.get("coverage")
    if isinstance(coverage, dict) and isinstance(coverage.get("base64"), str):
        raw = base64.b64decode(coverage["base64"], validate=True)
        if sha256_bytes(raw) != coverage.get("sha256") or len(raw) != coverage.get("bytes"):
            raise MutationV2ContractError("coverage payload hash mismatch")
        blob = log_root / "coverage" / f"{coverage['sha256']}.json"
        if not blob.is_file():
            atomic_write_bytes(blob, raw)
        stored["coverage"] = {
            "sha256": coverage["sha256"],
            "bytes": coverage["bytes"],
            "blob": str(blob.resolve()),
        }
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7StrictPhaseReceiptV2",
        "contract": contract,
        "contract_sha256": sha256_bytes(canonical_json(contract).encode("utf-8")),
        "image": image,
        "result": stored,
    }
    receipt["phase_receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    atomic_json(receipt_path, receipt)
    return stored


def hydrate_phase(receipt: dict[str, Any]) -> dict[str, Any]:
    stored = dict(receipt["result"])
    for name in ("stdout", "stderr"):
        surface = dict(stored[name])
        blob = Path(surface["blob"])
        raw = blob.read_bytes()
        if sha256_bytes(raw) != surface["retained_sha256"] or len(raw) != surface["retained_bytes"]:
            raise MutationV2ContractError(f"phase log blob failed validation: {blob}")
        surface["base64"] = base64.b64encode(raw).decode("ascii")
        stored[name] = surface
    return stored


def read_phase_receipt(
    path: Path,
    *,
    expected_contract: dict[str, Any],
    image_id: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        saved = receipt.pop("phase_receipt_sha256")
        if saved != sha256_bytes(canonical_json(receipt).encode("utf-8")):
            raise MutationV2ContractError("phase receipt hash mismatch")
        receipt["phase_receipt_sha256"] = saved
        if receipt.get("schema") != "CoQTokV7StrictPhaseReceiptV2":
            raise MutationV2ContractError("wrong phase receipt schema")
        if receipt.get("contract") != expected_contract:
            raise MutationV2ContractError("phase contract mismatch on resume")
        if (receipt.get("image") or {}).get("id") != image_id:
            raise MutationV2ContractError("phase image mismatch on resume")
        result = hydrate_phase(receipt)
        if result.get("schema") != PHASE_SCHEMA_V2:
            raise MutationV2ContractError("wrong phase result schema")
        return receipt["result"], result
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise MutationV2ContractError(f"invalid resumable phase receipt {path}: {exc}") from exc


def execute_phase(
    *,
    phase: str,
    sequence_index: int,
    replacement_file: str,
    replacement_sha256: str,
    job: dict[str, Any],
    materialization: MutationMaterializationV2,
    job_dir: Path,
    repository: Path,
    phase_receipt_dir: Path,
    log_root: Path,
    image: dict[str, Any],
    timeout_s: float,
    output_limit: int,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    work_mb: int,
    collect_coverage: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    contract = {
        "schema": "CoQTokV7StrictPhaseJobV2",
        "job_id": job["job_id"],
        "phase": phase,
        "sequence_index": sequence_index,
        "source_member": job["source_member"],
        "tests": job["selected_test_members"],
        "replacement_file": replacement_file,
        "expected_seed_source_sha256": materialization.original_sha256,
        "expected_replacement_sha256": replacement_sha256,
        "timeout_seconds": timeout_s,
        "output_limit_bytes": output_limit,
        "collect_coverage": collect_coverage,
    }
    receipt_path = phase_receipt_dir / f"{sequence_index}_{phase}.json"
    resumed = read_phase_receipt(
        receipt_path,
        expected_contract=contract,
        image_id=image["id"],
    )
    if resumed is not None:
        return resumed

    atomic_json(job_dir / "phase.json", contract)
    name = f"pqode-mutv2-{str(job['job_id'])[:10]}-{sequence_index}-{uuid.uuid4().hex[:8]}"
    command = docker_phase_command(
        image_id=image["id"],
        name=name,
        repository=repository,
        job_dir=job_dir,
        cpus=cpus,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        work_mb=work_mb,
    )
    outer_timeout = timeout_s + 180
    try:
        process = subprocess.run(command, capture_output=True, check=False, timeout=outer_timeout)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "--force", name], capture_output=True, check=False, timeout=30)
        raise MutationV2ContractError(
            f"outer Docker timeout in {phase}; stdout={bytes(exc.stdout or b'')[:1000]!r}"
        ) from exc
    if process.returncode != 0:
        raise MutationV2ContractError(
            f"strict phase container failed ({process.returncode}) in {phase}: "
            f"{process.stderr.decode('utf-8', errors='replace')[-4000:]}"
        )
    try:
        result = json.loads(process.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MutationV2ContractError(f"strict phase returned invalid JSON in {phase}") from exc
    if result.get("schema") != PHASE_SCHEMA_V2:
        raise MutationV2ContractError(f"strict phase returned wrong schema in {phase}")
    if result.get("contract_sha256") != sha256_file(job_dir / "phase.json"):
        raise MutationV2ContractError("in-container phase contract hash mismatch")
    stored = persist_phase_result(
        result,
        receipt_path=receipt_path,
        contract=contract,
        image=image,
        log_root=log_root,
    )
    return stored, result


def materialize_job_inputs(
    *,
    job: dict[str, Any],
    repository: Path,
    job_dir: Path,
) -> MutationMaterializationV2:
    source = repository.joinpath(*str(job["source_member"]).split("/"))
    if not source.is_file():
        raise MutationV2ContractError(f"candidate source missing from archive: {job['source_member']}")
    materialization = materialize_mutation_v2(source.read_bytes(), job)
    job_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(job_dir / "original.py", materialization.original)
    atomic_write_bytes(job_dir / "mutant.py", materialization.mutant)
    return materialization


def _stored_phase_hash_valid(row: dict[str, Any]) -> bool:
    for stream_name in ("stdout", "stderr"):
        stream = row.get(stream_name)
        if not isinstance(stream, dict):
            return False
        path = Path(str(stream.get("blob", "")))
        if not path.is_file() or sha256_file(path) != stream.get("retained_sha256"):
            return False
    return True


def read_execution_row(
    path: Path,
    *,
    job_id: str,
    image_id: str,
    run_contract_sha256: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        validate_execution_row(row)
        if (row.get("candidate") or {}).get("job_id") != job_id:
            raise MutationV2ContractError("execution row candidate mismatch")
        if (row.get("image") or {}).get("id") != image_id:
            raise MutationV2ContractError("execution row image mismatch")
        if row.get("run_contract_sha256") != run_contract_sha256:
            raise MutationV2ContractError("execution row run contract mismatch")
        if not all(_stored_phase_hash_valid(phase) for phase in row.get("phases") or []):
            raise MutationV2ContractError("execution row log blob mismatch")
        return row
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise MutationV2ContractError(f"invalid resumable execution row {path}: {exc}") from exc


def read_screen_row(
    path: Path,
    *,
    job_id: str,
    image_id: str,
    run_contract_sha256: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        saved = row.pop("screen_receipt_sha256")
        valid = saved == sha256_bytes(canonical_json(row).encode("utf-8"))
        row["screen_receipt_sha256"] = saved
        phase = row.get("phase") or {}
        if not valid or row.get("schema") != "CoQTokV7MutationScreenV2":
            raise MutationV2ContractError("screen row receipt/schema mismatch")
        if (row.get("candidate") or {}).get("job_id") != job_id:
            raise MutationV2ContractError("screen row candidate mismatch")
        if (row.get("image") or {}).get("id") != image_id:
            raise MutationV2ContractError("screen row image mismatch")
        if row.get("run_contract_sha256") != run_contract_sha256:
            raise MutationV2ContractError("screen row run contract mismatch")
        if not _stored_phase_hash_valid(phase):
            raise MutationV2ContractError("screen row log blob mismatch")
        return row
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise MutationV2ContractError(f"invalid resumable screen row {path}: {exc}") from exc


def preflight_group_id(job: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json(build_group_key(job)).encode("utf-8"))


def preflight_row_valid(
    path: Path,
    *,
    group_id: str,
    image_id: str,
    job: dict[str, Any],
) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        saved = row.pop("receipt_sha256")
        valid_hash = saved == sha256_bytes(canonical_json(row).encode("utf-8"))
        row["receipt_sha256"] = saved
        return bool(
            valid_hash
            and row.get("schema") == "CoQTokV7MutationPreflightV2"
            and row.get("group_id") == group_id
            and row.get("status") == "BASELINE_HERMETIC_3_OF_3"
            and (row.get("image") or {}).get("id") == image_id
            and row.get("group_key") == list(build_group_key(job))
        )
    except (OSError, json.JSONDecodeError, KeyError, ValueError):
        return False


def execute_certification_job(
    job: dict[str, Any],
    *,
    repository: Path,
    scratch_jobs: Path,
    output_dir: Path,
    preflight_dir: Path,
    image: dict[str, Any],
    run_contract_sha256: str,
    timeout_s: float,
    output_limit: int,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    work_mb: int,
) -> dict[str, Any]:
    row_path = output_dir / "rows" / f"{job['job_id']}.json"
    resumed = read_execution_row(
        row_path,
        job_id=job["job_id"],
        image_id=image["id"],
        run_contract_sha256=run_contract_sha256,
    )
    if resumed is not None:
        return resumed
    group_id = preflight_group_id(job)
    if not preflight_row_valid(
        preflight_dir / "rows" / f"{group_id}.json",
        group_id=group_id,
        image_id=image["id"],
        job=job,
    ):
        raise MutationV2ContractError(f"candidate {job['job_id']} lacks matching 3/3 preflight")

    job_dir = scratch_jobs / str(job["job_id"])
    materialization = materialize_job_inputs(job=job, repository=repository, job_dir=job_dir)
    phase_receipt_dir = output_dir / "phase_receipts" / str(job["job_id"])
    log_root = output_dir.parent.parent / "full_logs"
    stored_phases: list[dict[str, Any]] = []
    hydrated_phases: list[dict[str, Any]] = []
    for sequence_index, phase in enumerate(STRICT_PHASE_ORDER, 1):
        is_original = phase in {"original_before", "original_after"}
        stored, hydrated = execute_phase(
            phase=phase,
            sequence_index=sequence_index,
            replacement_file="original.py" if is_original else "mutant.py",
            replacement_sha256=(
                materialization.original_sha256 if is_original else materialization.mutant_sha256
            ),
            job=job,
            materialization=materialization,
            job_dir=job_dir,
            repository=repository,
            phase_receipt_dir=phase_receipt_dir,
            log_root=log_root,
            image=image,
            timeout_s=timeout_s,
            output_limit=output_limit,
            cpus=cpus,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            work_mb=work_mb,
        )
        stored_phases.append(stored)
        hydrated_phases.append(hydrated)
    classification = classify_strict_execution(job, hydrated_phases)
    row = build_execution_row(
        job,
        materialization,
        stored_phases,
        classification,
        image=image,
        run_contract_sha256=run_contract_sha256,
    )
    atomic_json(row_path, row)
    return row


def execute_screen_job(
    job: dict[str, Any],
    *,
    repository: Path,
    scratch_jobs: Path,
    output_dir: Path,
    preflight_dir: Path,
    image: dict[str, Any],
    run_contract_sha256: str,
    timeout_s: float,
    output_limit: int,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    work_mb: int,
) -> dict[str, Any]:
    row_path = output_dir / "rows" / f"{job['job_id']}.json"
    resumed = read_screen_row(
        row_path,
        job_id=job["job_id"],
        image_id=image["id"],
        run_contract_sha256=run_contract_sha256,
    )
    if resumed is not None:
        return resumed
    group_id = preflight_group_id(job)
    if not preflight_row_valid(
        preflight_dir / "rows" / f"{group_id}.json",
        group_id=group_id,
        image_id=image["id"],
        job=job,
    ):
        raise MutationV2ContractError(f"candidate {job['job_id']} lacks matching 3/3 preflight")

    job_dir = scratch_jobs / str(job["job_id"])
    materialization = materialize_job_inputs(job=job, repository=repository, job_dir=job_dir)
    stored, hydrated = execute_phase(
        phase="mutant_first",
        sequence_index=1,
        replacement_file="mutant.py",
        replacement_sha256=materialization.mutant_sha256,
        job=job,
        materialization=materialization,
        job_dir=job_dir,
        repository=repository,
        phase_receipt_dir=output_dir / "phase_receipts" / str(job["job_id"]),
        log_root=output_dir.parent.parent / "full_logs",
        image=image,
        timeout_s=timeout_s,
        output_limit=output_limit,
        cpus=cpus,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        work_mb=work_mb,
    )
    classification = classify_screen_phase(job, hydrated)
    row: dict[str, Any] = {
        "schema": "CoQTokV7MutationScreenV2",
        "candidate": job,
        "materialization": {
            "original_sha256": materialization.original_sha256,
            "mutant_sha256": materialization.mutant_sha256,
            "semantic_site_sha256": materialization.semantic_site_sha256,
        },
        "phase": stored,
        "classification": classification,
        "status": classification["status"],
        "screen_selected": bool(classification["screen_selected"]),
        "execution_admitted": False,
        "training_admitted": False,
        "image": image,
        "run_contract_sha256": run_contract_sha256,
    }
    row["screen_receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    atomic_json(row_path, row)
    return row


def execute_preflight_group(
    job: dict[str, Any],
    *,
    repository: Path,
    scratch_jobs: Path,
    output_dir: Path,
    image: dict[str, Any],
    timeout_s: float,
    output_limit: int,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    work_mb: int,
) -> dict[str, Any]:
    group_id = preflight_group_id(job)
    row_path = output_dir / "rows" / f"{group_id}.json"
    if row_path.is_file():
        existing = json.loads(row_path.read_text(encoding="utf-8"))
        saved = existing.pop("receipt_sha256", None)
        valid = saved == sha256_bytes(canonical_json(existing).encode("utf-8"))
        existing["receipt_sha256"] = saved
        if not valid or existing.get("group_key") != list(build_group_key(job)) or (existing.get("image") or {}).get("id") != image["id"]:
            raise MutationV2ContractError(f"preflight resume contract mismatch: {row_path}")
        return existing

    job_dir = scratch_jobs / f"preflight_{group_id}"
    materialization = materialize_job_inputs(job=job, repository=repository, job_dir=job_dir)
    receipt_dir = output_dir / "phase_receipts" / group_id
    log_root = output_dir / "logs"
    stored_phases: list[dict[str, Any]] = []
    hydrated_phases: list[dict[str, Any]] = []
    for index in range(1, 4):
        phase = f"preflight_{index}"
        stored, hydrated = execute_phase(
            phase=phase,
            sequence_index=index,
            replacement_file="original.py",
            replacement_sha256=materialization.original_sha256,
            job=job,
            materialization=materialization,
            job_dir=job_dir,
            repository=repository,
            phase_receipt_dir=receipt_dir,
            log_root=log_root,
            image=image,
            timeout_s=timeout_s,
            output_limit=output_limit,
            cpus=cpus,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            work_mb=work_mb,
        )
        stored_phases.append(stored)
        hydrated_phases.append(hydrated)
    passed = preflight_passes(hydrated_phases, job_id=job["job_id"])
    row: dict[str, Any] = {
        "schema": "CoQTokV7MutationPreflightV2",
        "created_utc": now_utc(),
        "group_id": group_id,
        "group_key": list(build_group_key(job)),
        "representative_job_id": job["job_id"],
        "repo": job["repo"],
        "source_member": job["source_member"],
        "selected_test_members": job["selected_test_members"],
        "image": image,
        "phases": stored_phases,
        "status": "BASELINE_HERMETIC_3_OF_3" if passed else "ENV_BLOCKED_OR_FLAKY",
    }
    row["receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    atomic_json(row_path, row)
    return row


def write_final_receipt(
    *,
    mode: str,
    output_dir: Path,
    contract_path: Path,
    rows: Sequence[dict[str, Any]],
    expected: int,
    extraction: dict[str, int],
) -> dict[str, Any]:
    if len(rows) != expected:
        raise MutationV2ContractError(f"row closure failed: {len(rows)} != {expected}")
    ordered = sorted(rows, key=lambda row: str(
        (row.get("candidate") or {}).get("job_id") or row.get("group_id")
    ))
    output_name = {
        "preflight": "preflight.jsonl",
        "screen": "screen.jsonl",
        "certify": "executions.jsonl",
    }[mode]
    output_path = output_dir / output_name
    output_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered)
    atomic_write_text(output_path, output_text)
    decisions = Counter(
        str(row.get("decision") or row.get("status"))
        for row in ordered
    )
    receipt = {
        "schema": "CoQTokV7MutationV2RunReceipt",
        "created_utc": now_utc(),
        "mode": mode,
        "status": "COMPLETE_NOT_TRAINING_ADMITTED",
        "contract": str(contract_path.resolve()),
        "contract_sha256": sha256_file(contract_path),
        "archive_extraction": extraction,
        "expected_rows": expected,
        "completed_rows": len(ordered),
        "decisions": dict(sorted(decisions.items())),
        "execution_admitted": sum(bool(row.get("execution_admitted")) for row in ordered),
        "screen_selected": sum(bool(row.get("screen_selected")) for row in ordered),
        "training_admitted": 0,
        "output": str(output_path.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    receipt_path = output_dir / "receipt.json"
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        saved = prior.pop("receipt_sha256", None)
        if saved != sha256_bytes(canonical_json(prior).encode("utf-8")):
            raise MutationV2ContractError("existing final receipt hash mismatch")
        candidate = dict(receipt)
        candidate.pop("receipt_sha256")
        candidate.pop("created_utc")
        prior_without_time = dict(prior)
        prior_without_time.pop("created_utc")
        if prior_without_time != candidate:
            raise MutationV2ContractError("existing final receipt differs from closed run")
        prior["receipt_sha256"] = saved
        return prior
    atomic_json(receipt_path, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "screen", "certify"), required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_ROOT / "scratch")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpus-per-phase", type=float, default=1.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--work-mb", type=int, default=2048)
    parser.add_argument("--pids-limit", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-limit-bytes", type=int, default=4 << 20)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be non-negative and limit positive")
    if not 1 <= args.workers <= 16:
        parser.error("workers must be 1..16")
    if not 0.25 <= args.cpus_per_phase <= 4:
        parser.error("cpus-per-phase must be 0.25..4")
    if not 512 <= args.memory_mb <= 16384 or not 512 <= args.work_mb <= 16384:
        parser.error("memory/work tmpfs bounds are invalid")
    if not 32 <= args.pids_limit <= 2048 or not 1 <= args.timeout <= 1800:
        parser.error("pids/timeout bounds are invalid")
    if not 4096 <= args.output_limit_bytes <= 16 << 20:
        parser.error("output-limit-bytes must be 4KiB..16MiB")
    if not STRICT_RUNNER.is_file():
        raise MutationV2ContractError(f"strict runner missing: {STRICT_RUNNER}")

    jobs = load_jobs(args.manifest, repo=args.repo)
    jobs = jobs[args.offset:]
    if args.limit is not None:
        jobs = jobs[:args.limit]
    if not jobs:
        raise MutationV2ContractError("selected V2 job set is empty")
    archive = archive_for_jobs(jobs, args.archives)
    image = resolve_image(args.image, repo=args.repo)

    if args.mode == "preflight":
        representatives: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for job in jobs:
            representatives.setdefault(build_group_key(job), job)
        work_items = list(representatives.values())
        output_dir = args.output_root / "02_preflight" / args.repo
    elif args.mode == "screen":
        work_items = jobs
        output_dir = args.output_root / "04_screen" / args.repo
    else:
        work_items = jobs
        output_dir = args.output_root / "05_certification" / args.repo
    output_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)

    contract = {
        "schema": "CoQTokV7MutationV2RunContract",
        "mode": args.mode,
        "repo": args.repo,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "archive": str(archive.resolve()),
        "archive_sha256": sha256_file(archive),
        "strict_runner_sha256": sha256_file(STRICT_RUNNER),
        "host_code_sha256": {
            "orchestrator": sha256_file(HOST_ORCHESTRATOR),
            "materializer_v2": sha256_file(HOST_MATERIALIZER),
            "mutation_primitives_v1": sha256_file(HOST_V1_PRIMITIVES),
        },
        "image": image,
        "selection": {
            "offset": args.offset,
            "limit": args.limit,
            "candidate_jobs": len(jobs),
            "work_items": len(work_items),
            "first_job_id": jobs[0]["job_id"],
            "last_job_id": jobs[-1]["job_id"],
        },
        "resources": {
            "cpus_per_phase": args.cpus_per_phase,
            "memory_mb": args.memory_mb,
            "work_mb": args.work_mb,
            "pids_limit": args.pids_limit,
            "timeout_seconds": args.timeout,
            "output_limit_bytes": args.output_limit_bytes,
        },
        "phase_isolation": "one fresh docker container per phase",
        "network": "none",
    }
    contract_path = output_dir / "run_contract.json"
    if contract_path.is_file():
        prior = json.loads(contract_path.read_text(encoding="utf-8"))
        prior_workers = (prior.get("resources") or {}).pop("workers", None)
        del prior_workers
        if prior != contract:
            raise MutationV2ContractError("existing V2 run contract differs; use a new output root")
    else:
        atomic_json(contract_path, contract)
    run_contract_sha256 = sha256_file(contract_path)

    print(
        f"Mutation V2 {args.mode}: repo={args.repo} jobs={len(jobs)} "
        f"work_items={len(work_items)} workers={args.workers} image={image['id']}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"mutv2_{args.repo}_", dir=args.scratch_root) as scratch_name:
        scratch = Path(scratch_name)
        repository = scratch / "repository"
        extraction = safe_extract_archive(archive, repository)
        scratch_jobs = scratch / "jobs"
        scratch_jobs.mkdir()

        def run_item(job: dict[str, Any]) -> dict[str, Any]:
            if args.mode == "preflight":
                return execute_preflight_group(
                    job,
                    repository=repository,
                    scratch_jobs=scratch_jobs,
                    output_dir=output_dir,
                    image=image,
                    timeout_s=args.timeout,
                    output_limit=args.output_limit_bytes,
                    cpus=args.cpus_per_phase,
                    memory_mb=args.memory_mb,
                    pids_limit=args.pids_limit,
                    work_mb=args.work_mb,
                )
            if args.mode == "screen":
                return execute_screen_job(
                    job,
                    repository=repository,
                    scratch_jobs=scratch_jobs,
                    output_dir=output_dir,
                    preflight_dir=args.output_root / "02_preflight" / args.repo,
                    image=image,
                    run_contract_sha256=run_contract_sha256,
                    timeout_s=args.timeout,
                    output_limit=args.output_limit_bytes,
                    cpus=args.cpus_per_phase,
                    memory_mb=args.memory_mb,
                    pids_limit=args.pids_limit,
                    work_mb=args.work_mb,
                )
            return execute_certification_job(
                job,
                repository=repository,
                scratch_jobs=scratch_jobs,
                output_dir=output_dir,
                preflight_dir=args.output_root / "02_preflight" / args.repo,
                image=image,
                run_contract_sha256=run_contract_sha256,
                timeout_s=args.timeout,
                output_limit=args.output_limit_bytes,
                cpus=args.cpus_per_phase,
                memory_mb=args.memory_mb,
                pids_limit=args.pids_limit,
                work_mb=args.work_mb,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_item, job): job for job in work_items}
            for index, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    raise MutationV2ContractError(
                        f"V2 {args.mode} stopped at job {job['job_id']}: {exc}"
                    ) from exc
                rows.append(row)
                if index == 1 or index % 10 == 0 or index == len(work_items):
                    elapsed = max(time.monotonic() - started, 1e-9)
                    rate = index / elapsed
                    eta = (len(work_items) - index) / max(rate, 1e-9)
                    print(
                        f"[{index}/{len(work_items)}] {rate:.3f} items/s "
                        f"eta={eta / 60:.1f}m latest={job['job_id'][:12]}",
                        flush=True,
                    )

    receipt = write_final_receipt(
        mode=args.mode,
        output_dir=output_dir,
        contract_path=contract_path,
        rows=rows,
        expected=len(work_items),
        extraction=extraction,
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
