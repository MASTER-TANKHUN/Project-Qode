#!/usr/bin/env python3
"""Audit every static cap candidate against the V2 materializer.

This is a host-only semantic gate: source bytes are read directly from the
frozen tar archives, no repository code is imported or executed, and no mutant
is written into a repository tree.  The report is immutable evidence that the
entire candidate supply can be materialized to the exact audited AST target
before expensive Docker certification begins.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import (  # noqa: E402
    atomic_write_text,
    canonical_json,
    safe_member_path,
    sha256_bytes,
    sha256_file,
)
from train.coqtok_v7_mutation_v2 import (  # noqa: E402
    MutationV2ContractError,
    materialize_mutation_v2,
    validate_candidate_v2,
)


DEFAULT_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2.jsonl"
)
DEFAULT_ARCHIVES = Path(
    r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives"
)
DEFAULT_REPORT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\materialization_audit_static_cap50.json"
)
MATERIALIZER = ROOT / "train" / "coqtok_v7_mutation_v2.py"
V1_PRIMITIVES = ROOT / "train" / "coqtok_v7_mutation.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_jobs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_candidate_v2(row)
            except (json.JSONDecodeError, MutationV2ContractError) as exc:
                raise MutationV2ContractError(
                    f"invalid candidate at line {line_number}: {exc}"
                ) from exc
            job_id = row["job_id"]
            if job_id in seen:
                raise MutationV2ContractError(f"duplicate job_id: {job_id}")
            seen.add(job_id)
            rows.append(row)
    if not rows:
        raise MutationV2ContractError("candidate manifest is empty")
    return rows


def source_bytes_for_repo(
    archive: Path,
    jobs: list[dict[str, Any]],
) -> dict[str, bytes]:
    expected_archive_hashes = {row["archive_sha256"] for row in jobs}
    if len(expected_archive_hashes) != 1:
        raise MutationV2ContractError(f"archive hash drift for {jobs[0]['repo']}")
    expected_archive_hash = next(iter(expected_archive_hashes))
    actual_archive_hash = sha256_file(archive)
    if actual_archive_hash != expected_archive_hash:
        raise MutationV2ContractError(
            f"archive hash mismatch: {archive.name} {actual_archive_hash}"
        )

    wanted = {row["source_member"] for row in jobs}
    found: dict[str, bytes] = {}
    with tarfile.open(archive, "r") as bundle:
        members: dict[str, tarfile.TarInfo] = {}
        for member in bundle.getmembers():
            normalized = safe_member_path(member.name.rstrip("/"), field="tar member")
            if normalized in members:
                raise MutationV2ContractError(f"duplicate tar member: {normalized}")
            members[normalized] = member
        for name in sorted(wanted):
            member = members.get(name)
            if member is None or not member.isfile():
                raise MutationV2ContractError(f"source member missing: {name}")
            stream = bundle.extractfile(member)
            if stream is None:
                raise MutationV2ContractError(f"source member unreadable: {name}")
            with stream:
                found[name] = stream.read()
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--expected-jobs", type=int, default=64_956)
    parser.add_argument("--progress-every", type=int, default=2_500)
    parser.add_argument("--print-failures", type=int, default=25)
    parser.add_argument("--stop-after-failures", type=int, default=0)
    args = parser.parse_args()

    started_utc = utc_now()
    started = time.monotonic()
    jobs = load_jobs(args.manifest)
    if args.expected_jobs and len(jobs) != args.expected_jobs:
        raise MutationV2ContractError(
            f"candidate count mismatch: expected {args.expected_jobs}, found {len(jobs)}"
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in jobs:
        grouped[row["repo"]].append(row)

    audited = 0
    failures: list[dict[str, Any]] = []
    by_repo: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    fallback_by_repo: Counter[str] = Counter()
    fallback_by_kind: Counter[str] = Counter()
    unique_mutants: dict[str, str] = {}
    duplicate_mutant_byte_identities = 0

    for repo in sorted(grouped):
        repo_jobs = grouped[repo]
        archive_names = {row["archive"] for row in repo_jobs}
        if len(archive_names) != 1:
            raise MutationV2ContractError(f"archive name drift for {repo}")
        archive = args.archives / next(iter(archive_names))
        if not archive.is_file():
            raise MutationV2ContractError(f"archive missing: {archive}")
        sources = source_bytes_for_repo(archive, repo_jobs)
        expected_source_hashes: dict[str, str] = {}
        for row in repo_jobs:
            name = row["source_member"]
            prior = expected_source_hashes.setdefault(name, row["source_sha256"])
            if prior != row["source_sha256"]:
                raise MutationV2ContractError(f"source hash drift within manifest: {name}")
        for name, expected_hash in expected_source_hashes.items():
            if sha256_bytes(sources[name]) != expected_hash:
                raise MutationV2ContractError(f"source hash mismatch: {repo}:{name}")

        for row in repo_jobs:
            kind = row["mutation"]["kind"]
            try:
                materialized = materialize_mutation_v2(sources[row["source_member"]], row)
                if materialized.mutant_sha256 in unique_mutants:
                    duplicate_mutant_byte_identities += 1
                else:
                    unique_mutants[materialized.mutant_sha256] = row["job_id"]
                if any(edit.reason == "binary_operator_precedence_safe" for edit in materialized.edits):
                    fallback_by_repo[repo] += 1
                    fallback_by_kind[kind] += 1
            except MutationV2ContractError as exc:
                failure = {
                    "job_id": row["job_id"],
                    "repo": repo,
                    "source_member": row["source_member"],
                    "mutation": row["mutation"],
                    "error": str(exc),
                }
                failures.append(failure)
                if len(failures) <= args.print_failures:
                    print("MATERIALIZATION_FAILURE " + canonical_json(failure), flush=True)
            audited += 1
            by_repo[repo] += 1
            by_kind[kind] += 1
            if args.progress_every and audited % args.progress_every == 0:
                print(
                    f"materialization audit {audited}/{len(jobs)} failures={len(failures)}",
                    flush=True,
                )
            if args.stop_after_failures and len(failures) >= args.stop_after_failures:
                break
        if args.stop_after_failures and len(failures) >= args.stop_after_failures:
            break

    elapsed = time.monotonic() - started
    report = {
        "schema": "CoQTokV7MutationV2MaterializationAudit",
        "status": "PASS" if not failures else "FAIL",
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "elapsed_seconds": elapsed,
        "inputs": {
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "archives": str(args.archives.resolve()),
            "audit_script_sha256": sha256_file(Path(__file__).resolve()),
            "materializer_v2_sha256": sha256_file(MATERIALIZER),
            "mutation_primitives_v1_sha256": sha256_file(V1_PRIMITIVES),
        },
        "counts": {
            "candidate_jobs": len(jobs),
            "audited_jobs": audited,
            "successful_materializations": audited - len(failures),
            "failures": len(failures),
            "unique_mutant_byte_identities": len(unique_mutants),
            "duplicate_mutant_byte_identities": duplicate_mutant_byte_identities,
            "precedence_safe_fallbacks": sum(fallback_by_repo.values()),
            "by_repo": dict(sorted(by_repo.items())),
            "by_kind": dict(sorted(by_kind.items())),
            "fallback_by_repo": dict(sorted(fallback_by_repo.items())),
            "fallback_by_kind": dict(sorted(fallback_by_kind.items())),
            "early_stop_requested": args.stop_after_failures,
            "complete_manifest_audit": audited == len(jobs),
        },
        "failures": failures,
    }
    report["evidence_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        args.report,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(
        f"{report['status']}: {audited - len(failures)}/{audited} materialized "
        f"in {elapsed:.2f}s; report={args.report}",
        flush=True,
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
