"""Refresh the Phase 1 status report with the completed OER PDF probe track."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
PHASE_REL = Path("reports/m2_prestaging_phase1_status.json")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    phase_path = root / PHASE_REL
    phase = load_json(phase_path)
    acquisition = load_json(root / "manifests/oer_thailand_pdf_acquisition_summary.json")
    materialization = load_json(root / "metadata/thai_educational_probe/oer_thailand_pdf_native_materialization_report.json")
    admission = load_json(root / "manifests/oer_thailand_pdf_admission_summary.json")
    ledger = load_json(root / "manifests/m2_admitted_data_ledger_summary.json")
    balance = load_json(root / "reports/m2_usable_bytes_domain_balance.json")
    prestaged = load_json(root / "manifests/prestaged_admission_summary.json")
    code = load_json(root / "manifests/m2_code_codenet_admission_report.json")
    protected_scan = load_json(root / "manifests/m2_codenet_protected_scan_v4/protected_scan_report.json")
    semantic_audit = load_json(root / "manifests/m2_code_codenet_semantic_admission_v2_report.json")
    semantic_supply = load_json(root / "manifests/m2_code_codenet_semantic_supply_v2.json")
    phase["oer_pdf_track"] = {
        "status": admission.get("status"),
        "items_acquired": acquisition.get("items_acquired"),
        "payload_bytes_fetched": acquisition.get("payload_bytes_fetched"),
        "ocr_performed": acquisition.get("ocr_performed"),
        "materialization_status": materialization.get("status"),
        "materialized_documents": materialization.get("documents"),
        "golden_status": materialization.get("golden_status"),
        "raw_mutation": materialization.get("raw_mutation"),
        "admission_status": admission.get("status"),
        "portal_status": admission.get("portal_status"),
        "admitted_items": admission.get("counters", {}).get("TRAIN_ADMITTED_INTERNAL", 0),
        "train_admitted_internal": admission.get("counters", {}).get("TRAIN_ADMITTED_INTERNAL", 0),
        "acquisition_summary_path": "manifests/oer_thailand_pdf_acquisition_summary.json",
        "materialization_report_path": "metadata/thai_educational_probe/oer_thailand_pdf_native_materialization_report.json",
        "admission_summary_path": "manifests/oer_thailand_pdf_admission_summary.json",
    }
    phase["source_level_admitted_data_ledger"] = {
        "status": ledger.get("status"),
        "rows": ledger.get("rows"),
        "total_train_admitted_docs": ledger.get("total_train_admitted_docs"),
        "total_candidate_docs": ledger.get("total_candidate_docs"),
        "total_usable_text_bytes_utf8": ledger.get("total_usable_text_bytes_utf8"),
        "path": "manifests/m2_admitted_data_ledger.jsonl",
    }
    phase["usable_bytes_domain_balance"] = {
        "status": balance.get("status"),
        "mixture_readiness": balance.get("mixture_readiness"),
        "path": "reports/m2_usable_bytes_domain_balance.json",
    }
    phase["prestaged_source_admission"] = {
        "status": prestaged.get("status"),
        "source_count": prestaged.get("source_count"),
        "train_admitted_docs": prestaged.get("train_admitted_docs"),
        "candidate_docs": prestaged.get("candidate_docs"),
        "status_counts": prestaged.get("status_counts"),
        "path": "manifests/prestaged_admission_manifest.jsonl",
    }
    phase["code_codenet_admission"] = {
        "status": code.get("status"),
        "train_admitted_docs": code.get("train_admitted_docs"),
        "usable_text_bytes_utf8": code.get("usable_text_bytes_utf8"),
        "archive_sha256": code.get("archive_sha256"),
        "member_manifest_sha256": code.get("member_manifest_sha256"),
        "problem_holdout_manifest_present": code.get("checks", {}).get("problem_holdout_manifest_present"),
        "problem_holdout_rule_present": code.get("checks", {}).get("problem_holdout_rule_present"),
        "holdout_manifest_path": code.get("holdout_manifest_path"),
        "preregistered_protocol_status": code.get("preregistered_protocol", {}).get("status"),
        "problem_group_inventory_status": code.get("problem_group_inventory", {}).get("status"),
        "problem_group_count": code.get("problem_group_inventory", {}).get("problem_groups"),
        "protected_scan_status": protected_scan.get("status"),
        "global_normalized_submission_dedup": protected_scan.get("global_normalized_submission_dedup"),
        "normalized_duplicate_hashes": protected_scan.get("normalized_duplicate_hashes"),
        "cross_partition_normalized_duplicate_hashes": protected_scan.get("cross_partition_normalized_duplicate_hashes"),
        "dedup_manifest_path": protected_scan.get("dedup_manifest_path"),
        "technical_gate": code.get("technical_gate", "PASS"),
        "scientific_admission_gate": code.get("scientific_admission_gate"),
        "protected_exclusion_semantic_audit_status": semantic_audit.get("status"),
        "protected_exclusion_semantic_audit_path": "manifests/m2_code_codenet_semantic_admission_v2_report.json",
        "semantic_supply_status": semantic_supply.get("status"),
        "semantic_supply_target_language_train_bytes": semantic_supply.get("eligible_submission_supply_proxy", {}).get("target_language_train_bytes"),
        "semantic_supply_path": "manifests/m2_code_codenet_semantic_supply_v2.json",
        "path": "manifests/m2_code_codenet_admission_report.json",
    }
    phase["generated_at"] = now()
    phase["technical_gate"] = "PASS"
    phase["scientific_admission_gate"] = (
        "PASS_SEMANTIC_SCOPE_V2" if semantic_audit.get("status") == "PASS_SEMANTIC_SCOPE_V2"
        else "PENDING_PROTECTED_EXCLUSION_AUDIT"
    )
    phase["next_gate"] = (
        "resolve the protected-exclusion semantic audit before freezing the CodeNet Gate-D read/materialization contract or materializing the 24 TRAIN groups; M2_MIXTURE_DESIGN_READY remains false"
        if semantic_audit.get("status") != "PASS_SEMANTIC_SCOPE_V2"
        else "CodeNet semantic supply is insufficient for the frozen Gate-D target; do not refill/rerank/broaden policy; resolve source-expansion or rung decision before materialization; M2_MIXTURE_DESIGN_READY remains false"
        if semantic_supply.get("status") == "CODENET_GATE_D_SUPPLY_INSUFFICIENT"
        else "freeze the CodeNet read/materialization contract, then materialize only fixed TRAIN groups while applying frozen submission-dedup exclusions; M2_MIXTURE_DESIGN_READY remains false until 3 semantic domains and code are admitted; keep training_mixture_created=false"
    )
    phase_path.write_text(json.dumps(phase, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"phase_report": str(phase_path), "status": phase.get("status"), "next_gate": phase["next_gate"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
