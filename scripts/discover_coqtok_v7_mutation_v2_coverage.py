#!/usr/bin/env python3
"""Discover hermetic source-line coverage for Mutation V2 candidates.

Each probe runs one selected test file against the unmodified frozen source in
one fresh hard-sandboxed Docker container.  The trusted runner's built-in line
tracer records only the target source member, so this surface has no pytest-cov
or repository-plugin dependency.  Probe rows are evidence, never Gold or
training admission.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_coqtok_v7_mutation_v2 import (  # noqa: E402
    HOST_MATERIALIZER,
    HOST_V1_PRIMITIVES,
    STRICT_RUNNER,
    archive_for_jobs,
    atomic_json,
    execute_phase,
    load_jobs,
    materialize_job_inputs,
    now_utc,
    resolve_image,
)
from train.coqtok_v7_mutation import (  # noqa: E402
    atomic_write_text,
    canonical_json,
    safe_extract_archive,
    sha256_bytes,
    sha256_file,
)
from train.coqtok_v7_mutation_v2 import (  # noqa: E402
    MutationV2ContractError,
    failure_fingerprint,
)


DEFAULT_ARCHIVES = Path(
    r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives"
)
DEFAULT_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2.jsonl"
)
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\coverage_discovery")
DEFAULT_SCRATCH = Path(r"D:\PQode\M2Data\mutation_gold_v2\scratch")


def probe_identity(job: dict[str, Any], test_member: str) -> tuple[str, dict[str, Any]]:
    payload = {
        "schema": "CoQTokV7CoverageProbeIdentityV2",
        "repo": job["repo"],
        "archive_sha256": job["archive_sha256"],
        "source_member": job["source_member"],
        "source_sha256": job["source_sha256"],
        "test_member": test_member,
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8")), payload


def build_probes(
    jobs: Sequence[dict[str, Any]],
    *,
    max_tests_per_source: int,
) -> list[tuple[str, dict[str, Any], str, dict[str, Any]]]:
    sources: dict[tuple[str, str], dict[str, Any]] = {}
    for job in jobs:
        sources.setdefault((job["source_sha256"], job["source_member"]), job)
    probes: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
    for _, job in sorted(sources.items(), key=lambda item: item[0]):
        for test_member in job["selected_test_members"][:max_tests_per_source]:
            probe_id, identity = probe_identity(job, test_member)
            probes.append((probe_id, job, test_member, identity))
    return probes


def parse_coverage(result: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    coverage = result.get("coverage")
    if not isinstance(coverage, dict) or not isinstance(coverage.get("base64"), str):
        return None, str(result.get("coverage_error") or "coverage payload missing")
    try:
        raw = base64.b64decode(coverage["base64"], validate=True)
        if len(raw) != coverage.get("bytes") or sha256_bytes(raw) != coverage.get("sha256"):
            raise ValueError("coverage bytes/hash mismatch")
        payload = json.loads(raw)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if payload.get("schema") != "CoQTokV7TargetLineCoverageV2":
        return None, "coverage payload schema mismatch"
    lines = payload.get("executed_lines")
    if not isinstance(lines, list) or any(
        not isinstance(line, int) or line <= 0 for line in lines
    ):
        return None, "coverage executed_lines invalid"
    return payload, None


def row_valid(
    path: Path,
    *,
    probe_id: str,
    image_id: str,
    run_contract_sha256: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        saved = row.pop("receipt_sha256")
        if saved != sha256_bytes(canonical_json(row).encode("utf-8")):
            raise MutationV2ContractError("coverage row receipt hash mismatch")
        row["receipt_sha256"] = saved
        if row.get("schema") != "CoQTokV7MutationCoverageProbeV2":
            raise MutationV2ContractError("coverage row schema mismatch")
        if row.get("probe_id") != probe_id:
            raise MutationV2ContractError("coverage row probe mismatch")
        if (row.get("image") or {}).get("id") != image_id:
            raise MutationV2ContractError("coverage row image mismatch")
        if row.get("run_contract_sha256") != run_contract_sha256:
            raise MutationV2ContractError("coverage row run contract mismatch")
        phase = row.get("phase") or {}
        for stream_name in ("stdout", "stderr"):
            stream = phase.get(stream_name) or {}
            blob = Path(str(stream.get("blob", "")))
            if not blob.is_file() or sha256_file(blob) != stream.get("retained_sha256"):
                raise MutationV2ContractError("coverage row log blob mismatch")
        coverage = row.get("coverage")
        if isinstance(coverage, dict) and coverage.get("blob"):
            blob = Path(coverage["blob"])
            if not blob.is_file() or sha256_file(blob) != coverage.get("sha256"):
                raise MutationV2ContractError("coverage row evidence blob mismatch")
        return row
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise MutationV2ContractError(f"invalid coverage resume row {path}: {exc}") from exc


def write_receipt(
    *,
    output_dir: Path,
    contract_path: Path,
    rows: Sequence[dict[str, Any]],
    expected: int,
    extraction: dict[str, int],
) -> dict[str, Any]:
    if len(rows) != expected:
        raise MutationV2ContractError(f"coverage row closure failed: {len(rows)} != {expected}")
    ordered = sorted(rows, key=lambda row: row["probe_id"])
    output_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered
    )
    output_path = output_dir / "coverage_probes.jsonl"
    atomic_write_text(output_path, output_text)
    decisions = Counter(row["status"] for row in ordered)
    receipt = {
        "schema": "CoQTokV7MutationCoverageRunReceiptV2",
        "created_utc": now_utc(),
        "status": "COMPLETE_NOT_EXECUTION_OR_TRAINING_ADMITTED",
        "contract": str(contract_path.resolve()),
        "contract_sha256": sha256_file(contract_path),
        "archive_extraction": extraction,
        "expected_probes": expected,
        "completed_probes": len(ordered),
        "decisions": dict(sorted(decisions.items())),
        "coverage_passes": decisions.get("BASELINE_PASS_COVERAGE_CAPTURED", 0),
        "execution_admitted": 0,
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
            raise MutationV2ContractError("existing coverage final receipt hash mismatch")
        candidate = dict(receipt)
        candidate.pop("receipt_sha256")
        candidate.pop("created_utc")
        prior_without_time = dict(prior)
        prior_without_time.pop("created_utc")
        if prior_without_time != candidate:
            raise MutationV2ContractError("existing coverage final receipt differs from closed run")
        prior["receipt_sha256"] = saved
        return prior
    atomic_json(receipt_path, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--limit-jobs", type=int, default=None)
    parser.add_argument("--max-tests-per-source", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpus-per-phase", type=float, default=1.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--work-mb", type=int, default=2048)
    parser.add_argument("--pids-limit", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output-limit-bytes", type=int, default=4 << 20)
    args = parser.parse_args()
    if not 1 <= args.max_tests_per_source <= 8 or not 1 <= args.workers <= 16:
        parser.error("test/worker bounds are invalid")
    if not 0.25 <= args.cpus_per_phase <= 4:
        parser.error("cpus-per-phase must be 0.25..4")

    jobs = load_jobs(args.manifest, repo=args.repo)
    if args.limit_jobs is not None:
        if args.limit_jobs <= 0:
            parser.error("limit-jobs must be positive")
        jobs = jobs[:args.limit_jobs]
    probes = build_probes(jobs, max_tests_per_source=args.max_tests_per_source)
    if not probes:
        raise MutationV2ContractError("coverage probe selection is empty")
    archive = archive_for_jobs(jobs, args.archives)
    image = resolve_image(args.image, repo=args.repo)
    output_dir = args.output_root / args.repo
    output_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)

    contract = {
        "schema": "CoQTokV7MutationCoverageRunContractV2",
        "repo": args.repo,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "archive": str(archive.resolve()),
        "archive_sha256": sha256_file(archive),
        "image": image,
        "host_code_sha256": {
            "coverage_orchestrator": sha256_file(Path(__file__).resolve()),
            "phase_orchestrator": sha256_file(ROOT / "scripts" / "run_coqtok_v7_mutation_v2.py"),
            "strict_runner": sha256_file(STRICT_RUNNER),
            "materializer_v2": sha256_file(HOST_MATERIALIZER),
            "mutation_primitives_v1": sha256_file(HOST_V1_PRIMITIVES),
        },
        "selection": {
            "limit_jobs": args.limit_jobs,
            "max_tests_per_source": args.max_tests_per_source,
            "selected_jobs": len(jobs),
            "unique_source_test_probes": len(probes),
        },
        "resources": {
            "cpus_per_phase": args.cpus_per_phase,
            "memory_mb": args.memory_mb,
            "work_mb": args.work_mb,
            "pids_limit": args.pids_limit,
            "timeout_seconds": args.timeout,
            "output_limit_bytes": args.output_limit_bytes,
        },
        "phase_isolation": "one fresh docker container per source/test probe",
        "network": "none",
        "coverage_engine": "trusted target-only sys.settrace tracer baked into strict runner",
    }
    contract_path = output_dir / "run_contract.json"
    if contract_path.is_file():
        if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
            raise MutationV2ContractError("coverage run contract differs; use a new output root")
    else:
        atomic_json(contract_path, contract)
    run_contract_sha256 = sha256_file(contract_path)

    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix=f"mutv2_cov_{args.repo}_",
        dir=args.scratch_root,
    ) as scratch_name:
        scratch = Path(scratch_name)
        repository = scratch / "repository"
        extraction = safe_extract_archive(archive, repository)
        scratch_jobs = scratch / "jobs"
        scratch_jobs.mkdir()

        def run_probe(item: tuple[str, dict[str, Any], str, dict[str, Any]]) -> dict[str, Any]:
            probe_id, representative, test_member, identity = item
            row_path = output_dir / "rows" / f"{probe_id}.json"
            resumed = row_valid(
                row_path,
                probe_id=probe_id,
                image_id=image["id"],
                run_contract_sha256=run_contract_sha256,
            )
            if resumed is not None:
                return resumed
            probe_job = dict(representative)
            probe_job["job_id"] = probe_id
            probe_job["selected_test_members"] = [test_member]
            job_dir = scratch_jobs / probe_id
            materialization = materialize_job_inputs(
                job=probe_job,
                repository=repository,
                job_dir=job_dir,
            )
            stored, hydrated = execute_phase(
                phase="coverage_discovery",
                sequence_index=1,
                replacement_file="original.py",
                replacement_sha256=materialization.original_sha256,
                job=probe_job,
                materialization=materialization,
                job_dir=job_dir,
                repository=repository,
                phase_receipt_dir=output_dir / "phase_receipts" / probe_id,
                log_root=output_dir / "logs",
                image=image,
                timeout_s=args.timeout,
                output_limit=args.output_limit_bytes,
                cpus=args.cpus_per_phase,
                memory_mb=args.memory_mb,
                pids_limit=args.pids_limit,
                work_mb=args.work_mb,
                collect_coverage=True,
            )
            coverage_payload, coverage_error = parse_coverage(hydrated)
            fingerprint = failure_fingerprint(hydrated)
            if (
                hydrated["exit_code"] == 0
                and not hydrated["timed_out"]
                and not hydrated["output_overflow"]
                and coverage_payload is not None
            ):
                status = "BASELINE_PASS_COVERAGE_CAPTURED"
            elif hydrated["timed_out"]:
                status = "ENV_BLOCKED_TIMEOUT"
            elif fingerprint.infrastructure_signatures:
                status = "ENV_BLOCKED_INFRASTRUCTURE"
            elif hydrated["exit_code"] == 5:
                status = "ENV_BLOCKED_NO_TESTS_COLLECTED"
            elif coverage_payload is None and hydrated["exit_code"] == 0:
                status = "COVERAGE_INSTRUMENTATION_ERROR"
            else:
                status = "BASELINE_TEST_FAILURE"
            stored_coverage: dict[str, Any] | None = None
            if coverage_payload is not None:
                coverage_blob = (stored.get("coverage") or {}).get("blob")
                stored_coverage = {
                    "schema": coverage_payload["schema"],
                    "source_member": coverage_payload["source_member"],
                    "executed_line_count": len(coverage_payload["executed_lines"]),
                    "sha256": (stored.get("coverage") or {}).get("sha256"),
                    "bytes": (stored.get("coverage") or {}).get("bytes"),
                    "blob": coverage_blob,
                }
            row = {
                "schema": "CoQTokV7MutationCoverageProbeV2",
                "created_utc": now_utc(),
                "probe_id": probe_id,
                "probe_identity": identity,
                "representative_candidate_job_id": representative["job_id"],
                "repo": representative["repo"],
                "source_member": representative["source_member"],
                "source_sha256": representative["source_sha256"],
                "test_member": test_member,
                "image": image,
                "run_contract_sha256": run_contract_sha256,
                "phase": stored,
                "coverage": stored_coverage,
                "coverage_error": coverage_error,
                "failure_fingerprint": fingerprint.as_dict(),
                "status": status,
                "execution_admitted": False,
                "training_admitted": False,
            }
            row["receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
            atomic_json(row_path, row)
            return row

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_probe, probe): probe[0] for probe in probes}
            for completed, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                if completed == 1 or completed % 10 == 0 or completed == len(probes):
                    rate = completed / max(time.monotonic() - started, 1e-9)
                    eta = (len(probes) - completed) / max(rate, 1e-9) / 60
                    print(
                        f"[{completed}/{len(probes)}] {rate:.3f} probes/s "
                        f"eta={eta:.1f}m latest={row['probe_id'][:12]} {row['status']}",
                        flush=True,
                    )

    receipt = write_receipt(
        output_dir=output_dir,
        contract_path=contract_path,
        rows=rows,
        expected=len(probes),
        extraction=extraction,
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
