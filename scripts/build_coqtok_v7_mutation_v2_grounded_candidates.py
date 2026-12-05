#!/usr/bin/env python3
"""Build coverage-grounded Mutation V2 candidates from immutable probe receipts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import (
    CANDIDATE_SCHEMA_V2,
    CANDIDATE_STATUS_V2,
    MutationV2ContractError,
    validate_candidate_v2,
)


DEFAULT_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2_nodes.jsonl"
)
DEFAULT_COVERAGE = Path(r"D:\PQode\M2Data\mutation_gold_v2\coverage_discovery_nodes_w10")
DEFAULT_OUTPUT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_coverage_grounded_v2.jsonl"
)


def verified_json_receipt(path: Path, *, hash_field: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    saved = payload.pop(hash_field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"receipt hash mismatch: {path}")
    payload[hash_field] = saved
    return payload


def verified_coverage_payload(surface: dict[str, Any]) -> dict[str, Any]:
    blob = Path(str(surface.get("blob", "")))
    if not blob.is_file():
        raise MutationV2ContractError(f"coverage blob is missing: {blob}")
    raw = blob.read_bytes()
    if sha256_bytes(raw) != surface.get("sha256") or len(raw) != surface.get("bytes"):
        raise MutationV2ContractError(f"coverage blob hash/length mismatch: {blob}")
    payload = json.loads(raw)
    lines = payload.get("executed_lines")
    if (
        payload.get("schema") != "CoQTokV7TargetLineCoverageV2"
        or not isinstance(lines, list)
        or any(not isinstance(line, int) or line <= 0 for line in lines)
    ):
        raise MutationV2ContractError(f"coverage payload contract mismatch: {blob}")
    return payload


def verified_phase_blobs(row: dict[str, Any]) -> None:
    phase = row.get("phase") or {}
    for stream_name in ("stdout", "stderr"):
        stream = phase.get(stream_name) or {}
        blob = Path(str(stream.get("blob", "")))
        if (
            not blob.is_file()
            or sha256_file(blob) != stream.get("retained_sha256")
            or blob.stat().st_size != stream.get("retained_bytes")
        ):
            raise MutationV2ContractError(
                f"coverage phase {stream_name} blob mismatch: {blob}"
            )


def load_coverage_root(
    root: Path,
    *,
    manifest_sha256: str,
) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], dict[str, Any]]:
    probes: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    repo_receipts: dict[str, Any] = {}
    for repo_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        receipt_path = repo_dir / "receipt.json"
        rows_path = repo_dir / "coverage_probes.jsonl"
        contract_path = repo_dir / "run_contract.json"
        if not receipt_path.is_file():
            continue
        receipt = verified_json_receipt(receipt_path, hash_field="receipt_sha256")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if (
            receipt.get("schema") != "CoQTokV7MutationCoverageRunReceiptV2"
            or receipt.get("status") != "COMPLETE_NOT_EXECUTION_OR_TRAINING_ADMITTED"
            or receipt.get("contract_sha256") != sha256_file(contract_path)
            or contract.get("manifest_sha256") != manifest_sha256
        ):
            raise MutationV2ContractError(f"coverage run contract mismatch: {repo_dir}")
        if (
            not rows_path.is_file()
            or sha256_file(rows_path) != receipt.get("output_sha256")
            or Path(str(receipt.get("output", ""))).resolve() != rows_path.resolve()
        ):
            raise MutationV2ContractError(f"coverage output closure mismatch: {repo_dir}")

        decisions: Counter[str] = Counter()
        row_count = 0
        seen_probe_ids: set[str] = set()
        with rows_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                saved = row.pop("receipt_sha256", None)
                if saved != sha256_bytes(canonical_json(row).encode("utf-8")):
                    raise MutationV2ContractError(
                        f"coverage row hash mismatch: {rows_path}:{line_number}"
                    )
                row["receipt_sha256"] = saved
                probe_id = str(row.get("probe_id", ""))
                if probe_id in seen_probe_ids:
                    raise MutationV2ContractError(f"duplicate coverage probe_id: {probe_id}")
                seen_probe_ids.add(probe_id)
                if (
                    row.get("schema") != "CoQTokV7MutationCoverageProbeV2"
                    or row.get("run_contract_sha256") != receipt["contract_sha256"]
                    or row.get("repo") != repo_dir.name
                ):
                    raise MutationV2ContractError(
                        f"coverage row identity mismatch: {rows_path}:{line_number}"
                    )
                verified_phase_blobs(row)
                row_count += 1
                decisions[str(row.get("status"))] += 1
                if row.get("status") != "BASELINE_PASS_COVERAGE_CAPTURED":
                    continue
                coverage = row.get("coverage")
                if not isinstance(coverage, dict):
                    raise MutationV2ContractError("passing coverage row has no evidence")
                payload = verified_coverage_payload(coverage)
                key = (
                    str(row["repo"]),
                    str(row["source_member"]),
                    str(row["source_sha256"]),
                    str(row["test_member"]),
                )
                if key in probes:
                    raise MutationV2ContractError(f"duplicate source/test coverage probe: {key}")
                if payload.get("source_member") != row["source_member"]:
                    raise MutationV2ContractError("coverage payload source member drift")
                probes[key] = {
                    "probe_id": probe_id,
                    "probe_receipt_sha256": saved,
                    "coverage_sha256": coverage["sha256"],
                    "executed_lines": payload["executed_lines"],
                    "test_member": row["test_member"],
                    "image_id": (row.get("image") or {}).get("id"),
                    "coverage_run_receipt_sha256": receipt["receipt_sha256"],
                }
        if (
            row_count != receipt.get("completed_probes")
            or row_count != receipt.get("expected_probes")
            or dict(sorted(decisions.items())) != receipt.get("decisions")
        ):
            raise MutationV2ContractError(f"coverage decision/count closure mismatch: {repo_dir}")
        repo_receipts[repo_dir.name] = {
            "path": str(receipt_path.resolve()),
            "sha256": sha256_file(receipt_path),
            "receipt_sha256": receipt["receipt_sha256"],
            "image_id": (contract.get("image") or {}).get("id"),
            "probes": row_count,
            "passes": decisions.get("BASELINE_PASS_COVERAGE_CAPTURED", 0),
        }
    if not repo_receipts:
        raise MutationV2ContractError(f"coverage root has no closed repo receipts: {root}")
    return probes, repo_receipts


def ground_candidate(
    candidate: dict[str, Any],
    probes: dict[tuple[str, str, str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    mutation_line = int(candidate["mutation"]["line"])
    causal: list[dict[str, Any]] = []
    for test_member in candidate["selected_test_members"]:
        key = (
            str(candidate["repo"]),
            str(candidate["source_member"]),
            str(candidate["source_sha256"]),
            str(test_member),
        )
        probe = probes.get(key)
        if probe is not None and mutation_line in probe["executed_lines"]:
            causal.append(probe)
    if not causal:
        return None
    grounded = dict(candidate)
    grounded["schema"] = CANDIDATE_SCHEMA_V2
    grounded["status"] = CANDIDATE_STATUS_V2
    grounded["selected_test_members"] = [str(item["test_member"]) for item in causal]
    grounded["coverage_evidence"] = {
        "schema": "CoQTokV7MutationCoverageEvidenceV2",
        "source_member": candidate["source_member"],
        "source_sha256": candidate["source_sha256"],
        "covered_lines": sorted(
            {int(line) for item in causal for line in item["executed_lines"]}
        ),
        "test_members": grounded["selected_test_members"],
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
    validate_candidate_v2(grounded, allow_v1=False)
    return grounded


def load_candidates(path: Path) -> Iterable[dict[str, Any]]:
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_candidate_v2(row)
            job_id = str(row["job_id"])
            if job_id in seen:
                raise MutationV2ContractError(f"duplicate candidate at line {line_number}: {job_id}")
            seen.add(job_id)
            yield row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--coverage-root", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    manifest_sha = sha256_file(args.manifest)
    probes, repo_receipts = load_coverage_root(
        args.coverage_root,
        manifest_sha256=manifest_sha,
    )
    grounded: list[dict[str, Any]] = []
    static_counts: Counter[str] = Counter()
    grounded_counts: Counter[str] = Counter()
    for candidate in load_candidates(args.manifest):
        repo = str(candidate["repo"])
        static_counts[repo] += 1
        converted = ground_candidate(candidate, probes)
        if converted is not None:
            grounded.append(converted)
            grounded_counts[repo] += 1
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in grounded
    )
    atomic_write_text(args.output, text)
    report = {
        "schema": "CoQTokV7MutationCoverageGroundedBuildV2",
        "status": "COVERAGE_GROUNDED_CANDIDATES_AWAITING_SCREEN_AND_CERTIFICATION",
        "inputs": {
            "static_manifest": str(args.manifest.resolve()),
            "static_manifest_sha256": manifest_sha,
            "coverage_root": str(args.coverage_root.resolve()),
            "repo_receipts": repo_receipts,
            "builder_sha256": sha256_file(Path(__file__).resolve()),
        },
        "counts": {
            "static_candidates": sum(static_counts.values()),
            "coverage_grounded_candidates": len(grounded),
            "discarded_without_line_coverage": sum(static_counts.values()) - len(grounded),
            "static_by_repo": dict(sorted(static_counts.items())),
            "coverage_grounded_by_repo": dict(sorted(grounded_counts.items())),
        },
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(text.encode("utf-8")),
        "execution_admitted": 0,
        "training_admitted": 0,
    }
    report["evidence_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    report_path = args.output.with_suffix(".receipt.json")
    atomic_write_text(
        report_path,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
