#!/usr/bin/env python3
"""Prove that a filtered Mutation V2 manifest inherits a complete parent audit.

The expensive materialization property depends only on the frozen source bytes,
source member, source hash, and mutation description.  Test selection does not
participate in materialization.  This audit therefore permits a child manifest
to inherit a prior full PASS only when every child job is an exact subset on
those semantic inputs and all parent evidence/code hashes still verify.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import MutationV2ContractError, validate_candidate_v2


DEFAULT_PARENT_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2.jsonl"
)
DEFAULT_CHILD_MANIFEST = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_static_cap50_v2_collectable.jsonl"
)
DEFAULT_PARENT_REPORT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\materialization_audit_static_cap50.json"
)
DEFAULT_REPORT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\materialization_audit_static_cap50_v2_collectable_subset.json"
)
FULL_AUDITOR = ROOT / "scripts" / "audit_coqtok_v7_mutation_v2_materialization.py"
MATERIALIZER = ROOT / "train" / "coqtok_v7_mutation_v2.py"
V1_PRIMITIVES = ROOT / "train" / "coqtok_v7_mutation.py"
SEMANTIC_FIELDS = ("repo", "archive", "archive_sha256", "source_member", "source_sha256", "mutation")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_candidate_v2(row)
            except (json.JSONDecodeError, MutationV2ContractError) as exc:
                raise MutationV2ContractError(f"{path}:{line_number}: {exc}") from exc
            job_id = str(row["job_id"])
            if job_id in rows:
                raise MutationV2ContractError(f"duplicate job_id in {path}: {job_id}")
            rows[job_id] = row
    if not rows:
        raise MutationV2ContractError(f"manifest is empty: {path}")
    return rows


def verified_parent_report(path: Path, parent_manifest: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    saved = report.pop("evidence_sha256", None)
    if saved != sha256_bytes(canonical_json(report).encode("utf-8")):
        raise MutationV2ContractError("parent materialization report evidence hash mismatch")
    report["evidence_sha256"] = saved
    counts = report.get("counts") or {}
    inputs = report.get("inputs") or {}
    if (
        report.get("schema") != "CoQTokV7MutationV2MaterializationAudit"
        or report.get("status") != "PASS"
        or counts.get("failures") != 0
        or not counts.get("complete_manifest_audit")
        or counts.get("audited_jobs") != counts.get("candidate_jobs")
    ):
        raise MutationV2ContractError("parent materialization report is not a complete PASS")
    expected_hashes = {
        "manifest_sha256": sha256_file(parent_manifest),
        "audit_script_sha256": sha256_file(FULL_AUDITOR),
        "materializer_v2_sha256": sha256_file(MATERIALIZER),
        "mutation_primitives_v1_sha256": sha256_file(V1_PRIMITIVES),
    }
    for field, actual in expected_hashes.items():
        if inputs.get(field) != actual:
            raise MutationV2ContractError(
                f"parent report {field} drift: {inputs.get(field)!r} != {actual!r}"
            )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--child-manifest", type=Path, default=DEFAULT_CHILD_MANIFEST)
    parser.add_argument("--parent-report", type=Path, default=DEFAULT_PARENT_REPORT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    parent_report = verified_parent_report(args.parent_report, args.parent_manifest)
    parent = load_manifest(args.parent_manifest)
    child = load_manifest(args.child_manifest)
    if len(parent) != int(parent_report["counts"]["candidate_jobs"]):
        raise MutationV2ContractError("parent manifest count disagrees with full audit")

    mismatches: list[dict[str, Any]] = []
    selected_tests_changed = 0
    for job_id, child_row in child.items():
        parent_row = parent.get(job_id)
        if parent_row is None:
            mismatches.append({"job_id": job_id, "reason": "not_in_parent"})
            continue
        changed = [field for field in SEMANTIC_FIELDS if child_row.get(field) != parent_row.get(field)]
        if changed:
            mismatches.append({
                "job_id": job_id,
                "reason": "semantic_materialization_input_drift",
                "fields": changed,
            })
        if child_row.get("selected_test_members") != parent_row.get("selected_test_members"):
            selected_tests_changed += 1
    if mismatches:
        raise MutationV2ContractError(
            f"child manifest is not an exact materialization subset; mismatches={len(mismatches)}"
        )

    by_repo = Counter(str(row["repo"]) for row in child.values())
    by_kind = Counter(str(row["mutation"]["kind"]) for row in child.values())
    report = {
        "schema": "CoQTokV7MutationV2MaterializationSubsetAudit",
        "status": "PASS_INHERITED_EXACT_SEMANTIC_SUBSET",
        "created_utc": utc_now(),
        "parent": {
            "manifest": str(args.parent_manifest.resolve()),
            "manifest_sha256": sha256_file(args.parent_manifest),
            "full_audit_report": str(args.parent_report.resolve()),
            "full_audit_report_sha256": sha256_file(args.parent_report),
            "full_audit_evidence_sha256": parent_report["evidence_sha256"],
            "fully_materialized_jobs": len(parent),
        },
        "child": {
            "manifest": str(args.child_manifest.resolve()),
            "manifest_sha256": sha256_file(args.child_manifest),
            "inherited_materialization_passes": len(child),
            "removed_parent_jobs": len(parent) - len(child),
            "selected_test_lists_changed": selected_tests_changed,
            "semantic_field_mismatches": 0,
            "by_repo": dict(sorted(by_repo.items())),
            "by_kind": dict(sorted(by_kind.items())),
        },
        "proof_contract": {
            "semantic_fields_compared": list(SEMANTIC_FIELDS),
            "test_selection_affects_materialization": False,
            "full_auditor_sha256": sha256_file(FULL_AUDITOR),
            "materializer_v2_sha256": sha256_file(MATERIALIZER),
            "mutation_primitives_v1_sha256": sha256_file(V1_PRIMITIVES),
            "subset_auditor_sha256": sha256_file(Path(__file__).resolve()),
        },
        "execution_performed": False,
        "execution_admitted": 0,
        "training_admitted": 0,
    }
    report["evidence_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        args.report,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
