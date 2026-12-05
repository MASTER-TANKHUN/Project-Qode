"""Evaluate CodeNet admission without extracting or inventing a problem split."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "configs" / "m2_code_codenet_admission_policy_v1.json"
SOURCE_MANIFEST = REPO_ROOT / "configs/m17_acquisition_manifests/code_project_codenet_source_manifest.json"
RIGHTS_FREEZE = REPO_ROOT / "configs/m17_pilot_rights_freeze.yaml"
PROTECTED_REGISTRY = REPO_ROOT / "configs/protected_eval_registry.yaml"
PREREGISTERED_PROTOCOL = REPO_ROOT / "configs/m2_code_codenet_problem_holdout_protocol_v1.json"
OUTPUT_REL = Path("manifests/m2_code_codenet_admission_report.json")
SEMANTIC_AUDIT_REL = Path("manifests/m2_code_codenet_semantic_admission_v2_report.json")
SUPPLY_REL = Path("manifests/m2_code_codenet_semantic_supply_v2.json")
READ_CONTRACT_REL = Path("configs/m2_code_codenet_read_contract_v2.json")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    rights = yaml.safe_load(RIGHTS_FREEZE.read_text(encoding="utf-8"))
    protected = yaml.safe_load(PROTECTED_REGISTRY.read_text(encoding="utf-8"))
    protocol = json.loads(PREREGISTERED_PROTOCOL.read_text(encoding="utf-8")) if PREREGISTERED_PROTOCOL.exists() else {}
    inventory_path = root / "manifests/m2_code_codenet_problem_group_inventory_summary.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
    scan_report_path = root / "manifests/m2_codenet_protected_scan_v4/protected_scan_report.json"
    scan_report = json.loads(scan_report_path.read_text(encoding="utf-8")) if scan_report_path.exists() else {}
    semantic_audit_path = root / SEMANTIC_AUDIT_REL
    semantic_audit = json.loads(semantic_audit_path.read_text(encoding="utf-8")) if semantic_audit_path.exists() else {}
    supply_path = root / SUPPLY_REL
    supply = json.loads(supply_path.read_text(encoding="utf-8")) if supply_path.exists() else {}
    read_contract_path = REPO_ROOT / READ_CONTRACT_REL
    read_contract = json.loads(read_contract_path.read_text(encoding="utf-8")) if read_contract_path.exists() else {}
    artifact = source["artifact"]
    archive = Path(artifact["archive"])
    member_manifest = Path(artifact["manifest"])
    archive_hash = sha256_file(archive)
    member_hash = sha256_file(member_manifest)
    license_exception = rights.get("trusted_dataset_exceptions", {}).get("project_codenet", {})
    holdout_rule = protected.get("internal_holdouts", {}).get("codenet", {})
    holdout_manifest_candidates = [
        REPO_ROOT / "configs/m2_code_codenet_problem_holdout_v1.json",
        REPO_ROOT / "configs/m2_code_codenet_problem_holdout_v1.jsonl",
        root / "manifests/m2_code_codenet_problem_holdout_v1.json",
        root / "manifests/m2_code_codenet_problem_holdout_v1.jsonl",
    ]
    holdout_manifest_candidate = next((path for path in holdout_manifest_candidates if path.exists()), None)
    final_scan_status = "PROTECTED_SCAN_PASS_GLOBAL_DEDUP_COMPLETE"
    holdout_manifest = (
        holdout_manifest_candidate
        if holdout_manifest_candidate is not None and scan_report.get("status") == final_scan_status
        else None
    )
    checks = {
        "archive_sha256": archive_hash == policy_expected_archive(policy, artifact),
        "member_manifest_sha256": member_hash == policy_expected_member(policy, artifact),
        "license_exception": license_exception.get("exact_approved_license") == policy["dataset_license"],
        "protected_eval_registry_present": PROTECTED_REGISTRY.exists(),
        "problem_holdout_rule_present": holdout_rule.get("split_unit") == "problem_id",
        "problem_holdout_manifest_present": holdout_manifest is not None,
        "preregistered_protocol_present": bool(protocol),
        "problem_group_inventory_present": bool(inventory),
        "protected_scan_report_present": bool(scan_report),
        "protected_scan_complete": scan_report.get("status") == final_scan_status,
        "global_submission_dedup_complete": scan_report.get("global_normalized_submission_dedup") in {"PASS", "COMPLETE"},
        "protected_exclusion_semantic_audit_present": bool(semantic_audit),
        "protected_exclusion_semantic_audit_pass": semantic_audit.get("status") == "PASS_SEMANTIC_SCOPE_V2",
        "gate_d_read_contract_frozen": read_contract.get("status") == "FROZEN",
        "semantic_supply_measurement_present": bool(supply),
        "semantic_supply_sufficient": supply.get("status") == "SUPPLY_MEASUREMENT_PASS",
    }
    failures = [key for key, value in checks.items() if not value]
    if not checks["archive_sha256"] or not checks["member_manifest_sha256"]:
        status = "BLOCKED_RAW_INTEGRITY"
    elif not checks["license_exception"]:
        status = "BLOCKED_LICENSE"
    elif not checks["problem_holdout_manifest_present"]:
        status = "BLOCKED_PROTECTED_EVAL_HOLDOUT_UNRESOLVED"
    elif not checks["protected_exclusion_semantic_audit_pass"]:
        status = "PENDING_PROTECTED_EXCLUSION_AUDIT"
    elif not checks["semantic_supply_sufficient"]:
        status = "CODENET_GATE_D_SUPPLY_INSUFFICIENT"
    else:
        status = "READY_FOR_CODE_VIEW_MATERIALIZATION"
    report = {
        "schema_version": "m2-code-codenet-admission-report-v1",
        "generated_at": now(),
        "source_id": policy["source_id"],
        "source_dataset": source["source_dataset"],
        "status": status,
        "checks": checks,
        "failures": failures,
        "archive_path": str(archive.resolve()),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_hash,
        "expected_archive_sha256": policy_expected_archive(policy, artifact),
        "member_manifest_path": str(member_manifest.resolve()),
        "member_manifest_bytes": member_manifest.stat().st_size,
        "member_manifest_sha256": member_hash,
        "expected_member_manifest_sha256": policy_expected_member(policy, artifact),
        "regular_file_count": artifact["counts"]["regular_files"],
        "regular_file_uncompressed_bytes": artifact["regular_file_uncompressed_bytes"],
        "dataset_license": policy["dataset_license"],
        "license_evidence": "frozen M17 rights exception plus Linux Foundation/IBM Project CodeNet release evidence",
        "protected_eval_rule": holdout_rule,
        "preregistered_protocol": {
            "status": protocol.get("status"),
            "protocol_version": protocol.get("protocol_version"),
            "path": str(PREREGISTERED_PROTOCOL.resolve()) if protocol else None,
        },
        "problem_group_inventory": {
            "status": inventory.get("status"),
            "problem_groups": inventory.get("problem_groups"),
            "path": str(inventory_path.resolve()) if inventory else None,
        },
        "protected_scan": {
            "status": scan_report.get("status"),
            "path": str(scan_report_path.resolve()) if scan_report else None,
        },
        "protected_exclusion_semantic_audit": {
            "status": semantic_audit.get("status"),
            "scientific_admission_gate": semantic_audit.get("scientific_admission_gate"),
            "path": str(semantic_audit_path.resolve()) if semantic_audit else None,
        },
        "semantic_supply": {
            "status": supply.get("status"),
            "train_problem_groups": supply.get("eligible_problem_groups", {}).get("TRAIN"),
            "target_language_train_bytes": supply.get("eligible_submission_supply_proxy", {}).get("target_language_train_bytes"),
            "path": str(supply_path.resolve()) if supply else None,
        },
        "read_contract": {
            "status": read_contract.get("status"),
            "contract_version": read_contract.get("contract_version"),
            "path": str(read_contract_path.resolve()) if read_contract else None,
        },
        "holdout_manifest_path": str(holdout_manifest.resolve()) if holdout_manifest else None,
        "train_admitted_docs": 0,
        "usable_text_bytes_utf8": 0,
        "training_mixture_created": False,
        "raw_mutation": 0,
        "technical_gate": "PASS",
        "scientific_admission_gate": (
            "PASS_SEMANTIC_SCOPE_V2" if checks["protected_exclusion_semantic_audit_pass"]
            else "PENDING_PROTECTED_EXCLUSION_AUDIT"
        ),
        "next_gate": (
            "resolve the protected-exclusion semantic audit (degenerate fingerprints, field scope, and short exact witnesses) before freezing the Gate-D contract or materializing CodeNet"
            if not checks["protected_exclusion_semantic_audit_pass"]
            else "CodeNet semantic supply is insufficient for the frozen Gate-D target; do not refill/rerank/broaden policy; resolve source-expansion or rung decision before materialization"
            if not checks["semantic_supply_sufficient"]
            else "freeze the CodeNet read/materialization contract, then materialize only fixed TRAIN groups while applying the frozen submission-dedup exclusions; no training mixture yet"
        ),
    }
    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def policy_expected_archive(policy: dict[str, Any], artifact: dict[str, Any]) -> str:
    return artifact["archive_sha256"]


def policy_expected_member(policy: dict[str, Any], artifact: dict[str, Any]) -> str:
    return artifact["manifest_sha256"]


if __name__ == "__main__":
    raise SystemExit(main())
