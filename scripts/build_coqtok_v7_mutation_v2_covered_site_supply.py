#!/usr/bin/env python3
"""Regenerate Mutation V2 supply from mutation sites proven executable by tests.

The static cap-50 manifest selected mutation sites before dynamic coverage was
known.  Filtering that manifest therefore throws away most jobs even when the
same source file has many other mutable sites on lines that were executed.
This builder reverses that order without weakening any execution gate:

1. verify closed coverage receipts and every referenced evidence blob;
2. enumerate all deterministic mutation sites from the frozen source bytes;
3. retain only sites whose first source line was executed by a passing probe;
4. deterministically select up to ``--mutations-per-module`` covered sites;
5. emit V2 candidates carrying the exact causal coverage receipts.

The output remains candidate supply.  It is neither execution-admitted nor
training-admitted and must still pass preflight, screen and strict A/B/C/D.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_coqtok_v7_mutation_supply import (  # noqa: E402
    deterministic_pick,
    exclude_semantic_noop_sites,
    mutation_sites,
)
from scripts.build_coqtok_v7_mutation_v2_grounded_candidates import (  # noqa: E402
    load_candidates,
    load_coverage_root,
)
from train.coqtok_v7_mutation import (  # noqa: E402
    atomic_write_text,
    canonical_json,
    sha256_bytes,
    sha256_file,
)
from train.coqtok_v7_mutation_v2 import (  # noqa: E402
    CANDIDATE_SCHEMA_V2,
    CANDIDATE_STATUS_V2,
    MutationV2ContractError,
    validate_candidate_v2,
)


DEFAULT_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2_nodes2.jsonl"
)
DEFAULT_COVERAGE = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\coverage_full_v2_exec_nodes2_t30_w10"
)
DEFAULT_ARCHIVES = Path(
    r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives"
)
DEFAULT_OUTPUT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_covered_sites_cap100_v2.jsonl"
)


SourceKey = tuple[str, str, str]
ProbeKey = tuple[str, str, str, str]


def source_representatives(
    manifest: Path,
) -> tuple[dict[SourceKey, dict[str, Any]], int]:
    sources: dict[SourceKey, dict[str, Any]] = {}
    input_jobs = 0
    for job in load_candidates(manifest):
        input_jobs += 1
        key = (str(job["repo"]), str(job["source_member"]), str(job["source_sha256"]))
        prior = sources.setdefault(key, job)
        stable_fields = (
            "repo",
            "archive",
            "archive_sha256",
            "module",
            "source_member",
            "source_sha256",
            "selected_test_members",
        )
        if any(prior.get(field) != job.get(field) for field in stable_fields):
            raise MutationV2ContractError(f"source candidate identity drift: {key}")
    return sources, input_jobs


def read_frozen_sources(
    representatives: dict[SourceKey, dict[str, Any]],
    archives_root: Path,
) -> dict[SourceKey, bytes]:
    by_archive: dict[str, list[tuple[SourceKey, dict[str, Any]]]] = defaultdict(list)
    for key, job in representatives.items():
        by_archive[str(job["archive"])].append((key, job))

    sources: dict[SourceKey, bytes] = {}
    for archive_name, members in sorted(by_archive.items()):
        archive = archives_root / archive_name
        if not archive.is_file():
            raise MutationV2ContractError(f"frozen archive is missing: {archive}")
        expected_archive_hashes = {str(job["archive_sha256"]) for _, job in members}
        if len(expected_archive_hashes) != 1 or sha256_file(archive) not in expected_archive_hashes:
            raise MutationV2ContractError(f"frozen archive hash drift: {archive}")
        with tarfile.open(archive, "r") as bundle:
            for key, job in members:
                try:
                    member = bundle.getmember(str(job["source_member"]))
                except KeyError as exc:
                    raise MutationV2ContractError(
                        f"source member missing from archive: {archive_name}:{job['source_member']}"
                    ) from exc
                if not member.isfile():
                    raise MutationV2ContractError(
                        f"source member is not a regular file: {archive_name}:{member.name}"
                    )
                handle = bundle.extractfile(member)
                if handle is None:
                    raise MutationV2ContractError(
                        f"source member cannot be read: {archive_name}:{member.name}"
                    )
                try:
                    raw = handle.read()
                finally:
                    handle.close()
                if sha256_bytes(raw) != job["source_sha256"]:
                    raise MutationV2ContractError(
                        f"source member hash drift: {archive_name}:{member.name}"
                    )
                sources[key] = raw
    if set(sources) != set(representatives):
        raise MutationV2ContractError("frozen source closure mismatch")
    return sources


def candidate_id(job: dict[str, Any], mutation: dict[str, Any]) -> str:
    identity = {
        "archive_sha256": job["archive_sha256"],
        "source_sha256": job["source_sha256"],
        "module": job["module"],
        "mutation": mutation,
    }
    return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


def coverage_for_source(
    key: SourceKey,
    representative: dict[str, Any],
    probes: dict[ProbeKey, dict[str, Any]],
) -> list[dict[str, Any]]:
    repo, source_member, source_sha = key
    result: list[dict[str, Any]] = []
    for test_member in representative["selected_test_members"]:
        probe = probes.get((repo, source_member, source_sha, str(test_member)))
        if probe is not None:
            result.append(probe)
    return result


def build_candidate(
    representative: dict[str, Any],
    mutation: dict[str, Any],
    causal: list[dict[str, Any]],
    *,
    cap: int,
    seed: int,
) -> dict[str, Any]:
    candidate = dict(representative)
    candidate["schema"] = CANDIDATE_SCHEMA_V2
    candidate["status"] = CANDIDATE_STATUS_V2
    candidate["job_id"] = candidate_id(representative, mutation)
    candidate["mutation"] = mutation
    candidate["selected_test_members"] = [str(item["test_member"]) for item in causal]
    candidate["coverage_evidence"] = {
        "schema": "CoQTokV7MutationCoverageEvidenceV2",
        "source_member": representative["source_member"],
        "source_sha256": representative["source_sha256"],
        "covered_lines": sorted(
            {int(line) for item in causal for line in item["executed_lines"]}
        ),
        "test_members": candidate["selected_test_members"],
        "coverage_receipt_sha256": causal[0]["coverage_run_receipt_sha256"],
        "probes": [
            {
                "probe_id": item["probe_id"],
                "probe_receipt_sha256": item["probe_receipt_sha256"],
                "coverage_sha256": item["coverage_sha256"],
                "test_member": item["test_member"],
                "image_id": item["image_id"],
            }
            for item in causal
        ],
    }
    candidate["coverage_conditioned_supply"] = {
        "schema": "CoQTokV7CoveredSiteSupplyV2",
        "selection_order": "coverage_then_deterministic_site_rank",
        "configured_cap_per_module": cap,
        "seed": seed,
    }
    validate_candidate_v2(candidate, allow_v1=False)
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--coverage-root", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mutations-per-module", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260822)
    args = parser.parse_args()
    if args.mutations_per_module <= 0:
        parser.error("mutations-per-module must be positive")

    manifest_sha = sha256_file(args.manifest)
    probes, repo_receipts = load_coverage_root(
        args.coverage_root,
        manifest_sha256=manifest_sha,
    )
    representatives, input_jobs = source_representatives(args.manifest)
    frozen_sources = read_frozen_sources(representatives, args.archives)

    output_rows: list[dict[str, Any]] = []
    candidates_by_repo: Counter[str] = Counter()
    sources_by_repo: Counter[str] = Counter()
    sites_by_repo: Counter[str] = Counter()
    covered_sites_by_repo: Counter[str] = Counter()
    parse_errors: Counter[str] = Counter()
    semantic_noops_excluded = 0
    sources_without_passing_probe = 0
    sources_without_covered_site = 0

    for key in sorted(representatives):
        representative = representatives[key]
        source_probes = coverage_for_source(key, representative, probes)
        if not source_probes:
            sources_without_passing_probe += 1
            continue
        repo = str(representative["repo"])
        sources_by_repo[repo] += 1
        sites, error = mutation_sites(frozen_sources[key])
        if error:
            parse_errors[repo] += 1
            continue
        sites, excluded = exclude_semantic_noop_sites(frozen_sources[key], sites)
        semantic_noops_excluded += excluded
        sites_by_repo[repo] += len(sites)
        causal_by_site: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
        for site in sites:
            causal = [
                probe for probe in source_probes
                if int(site["line"]) in probe["executed_lines"]
            ]
            if not causal:
                continue
            canonical = canonical_json(site)
            causal_by_site[canonical] = (site, causal)
        covered_sites_by_repo[repo] += len(causal_by_site)
        if not causal_by_site:
            sources_without_covered_site += 1
            continue
        selected_sites = deterministic_pick(
            [item[0] for item in causal_by_site.values()],
            repo=repo,
            module=str(representative["module"]),
            seed=args.seed,
            count=args.mutations_per_module,
        )
        for site in selected_sites:
            causal = causal_by_site[canonical_json(site)][1]
            output_rows.append(
                build_candidate(
                    representative,
                    site,
                    causal,
                    cap=args.mutations_per_module,
                    seed=args.seed,
                )
            )
            candidates_by_repo[repo] += 1

    ordered = sorted(output_rows, key=lambda row: str(row["job_id"]))
    job_ids = [str(row["job_id"]) for row in ordered]
    if len(job_ids) != len(set(job_ids)):
        raise MutationV2ContractError("covered-site supply contains duplicate job IDs")
    output_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered
    )
    atomic_write_text(args.output, output_text)
    report = {
        "schema": "CoQTokV7CoveredSiteSupplyBuildV2",
        "status": "COVERAGE_CONDITIONED_CANDIDATES_AWAITING_PREFLIGHT_SCREEN_CERTIFICATION",
        "inputs": {
            "static_manifest": str(args.manifest.resolve()),
            "static_manifest_sha256": manifest_sha,
            "coverage_root": str(args.coverage_root.resolve()),
            "archives_root": str(args.archives.resolve()),
            "repo_receipts": repo_receipts,
            "builder_sha256": sha256_file(Path(__file__).resolve()),
        },
        "selection": {
            "mutations_per_module": args.mutations_per_module,
            "seed": args.seed,
            "semantic_noops": "excluded_before_selection",
            "site_gate": "mutation.line must occur in a passing probe's executed_lines",
        },
        "counts": {
            "input_static_candidates": input_jobs,
            "unique_input_sources": len(representatives),
            "sources_with_passing_probes": sum(sources_by_repo.values()),
            "sources_without_passing_probe": sources_without_passing_probe,
            "sources_without_covered_site": sources_without_covered_site,
            "all_mutation_sites_in_covered_sources": sum(sites_by_repo.values()),
            "coverage_executed_mutation_sites": sum(covered_sites_by_repo.values()),
            "selected_candidates": len(ordered),
            "semantic_noops_excluded": semantic_noops_excluded,
            "parse_errors": sum(parse_errors.values()),
            "selected_candidates_by_repo": dict(sorted(candidates_by_repo.items())),
            "covered_sites_by_repo": dict(sorted(covered_sites_by_repo.items())),
            "sources_by_repo": dict(sorted(sources_by_repo.items())),
            "parse_errors_by_repo": dict(sorted(parse_errors.items())),
        },
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
        "execution_admitted": 0,
        "training_admitted": 0,
    }
    report["evidence_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    receipt_path = args.output.with_suffix(".receipt.json")
    atomic_write_text(
        receipt_path,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
