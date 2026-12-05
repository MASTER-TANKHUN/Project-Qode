"""Create the MODE B Wikibooks internal-admission layer.

This script sits above the frozen canonical and training-view contracts.  It
does not rewrite either artifact and it does not create a training mixture.
Under evidence-limited policy, missing history/discussion evidence is not an
automatic import signal; explicit import/attribution signals still quarantine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "configs" / "m2_thai_wikibooks_rights_policy_v1.json"
CANONICAL_REL = Path("metadata/thai_educational_probe/thai_wikibooks_canonical_documents.jsonl")
RIGHTS_AUDIT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_rights_audit.jsonl")
IMPORT_AUDIT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_imported_evidence_audit.jsonl")
VIEW_REL = Path("metadata/thai_educational_probe/thai_wikibooks_training_view_candidates.jsonl")
VIEW_REPORT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_training_view_report.json")
MANIFEST_REL = Path("manifests/thai_wikibooks_internal_admission_manifest.jsonl")
DECISIONS_REL = Path("manifests/thai_wikibooks_admission_decisions.jsonl")
SUMMARY_REL = Path("manifests/thai_wikibooks_internal_admission_summary.json")

POLICY_VERSION = "m2-thai-wikibooks-rights-policy-v1"
RIGHTS_SCAN_VERSION = "m2-thai-wikibooks-rights-audit-v1"
IMPORT_DETECTOR_VERSION = "m2-thai-wikibooks-import-risk-detector-v1"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()

    policy = load_json(POLICY_PATH)
    if policy.get("status") != "FROZEN" or policy.get("formal_training_policy", {}).get("decision") != "EVIDENCE_LIMITED_INTERNAL_TRAINING":
        raise RuntimeError("MODE B policy is not FROZEN")

    canonical_path = root / CANONICAL_REL
    rights_path = root / RIGHTS_AUDIT_REL
    import_path = root / IMPORT_AUDIT_REL
    view_path = root / VIEW_REL
    view_report = load_json(root / VIEW_REPORT_REL)
    if view_report.get("status") != "PASS" or view_report.get("golden_status") != "PASS" or view_report.get("raw_mutation") != 0:
        raise RuntimeError("training-view gates are not PASS")

    canonical = load_jsonl(canonical_path)
    rights = {row["canonical_document_id"]: row for row in load_jsonl(rights_path)}
    import_rows = {row["canonical_document_id"]: row for row in load_jsonl(import_path)}
    views = load_jsonl(view_path)
    view_by_canonical = {row["canonical_document_id"]: row for row in views}

    if len(canonical) != len(rights) or len(canonical) != len(import_rows):
        raise RuntimeError("canonical, rights, and import audit rows do not align")

    decisions = []
    admitted = []
    counts = {
        "TOTAL_CANONICAL_DOCS": 0,
        "AUTO_RIGHTS_PASS": 0,
        "AUTO_RIGHTS_BLOCKED": 0,
        "RIGHTS_UNKNOWN": 0,
        "NO_IMPORT_RISK_SIGNAL": 0,
        "IMPORT_ATTRIBUTION_RESOLVED": 0,
        "ATTRIBUTION_REVIEW_REQUIRED": 0,
        "EXCLUDED_NON_THAI": 0,
        "TRAIN_ADMITTED_INTERNAL": 0,
        "THAI_TRAIN_ADMITTED_INTERNAL": 0,
    }

    for doc in canonical:
        canonical_id = doc["document_id"]
        right = rights[canonical_id]
        imported = import_rows[canonical_id]
        view = view_by_canonical.get(canonical_id)
        counts["TOTAL_CANONICAL_DOCS"] += 1

        rights_status = right["admission_status"]
        if rights_status == "AUTO_RIGHTS_PASS":
            counts["AUTO_RIGHTS_PASS"] += 1
        elif rights_status == "AUTO_RIGHTS_BLOCKED":
            counts["AUTO_RIGHTS_BLOCKED"] += 1
        else:
            counts["RIGHTS_UNKNOWN"] += 1

        explicit_import_rules = {
            "external_origin_or_attribution_marker_in_canonical_text",
            "import_marker_in_pinned_revision_comment",
        }
        import_signal = [reason for reason in imported.get("reasons", []) if reason.get("rule") in explicit_import_rules]
        import_status = "IMPORT_ATTRIBUTION_REVIEW_REQUIRED" if import_signal else "NO_IMPORT_RISK_SIGNAL"
        if import_status == "NO_IMPORT_RISK_SIGNAL":
            counts["NO_IMPORT_RISK_SIGNAL"] += 1
        else:
            counts["ATTRIBUTION_REVIEW_REQUIRED"] += 1

        is_thai = bool(view and view.get("metadata", {}).get("title") and view.get("document_id"))
        # The frozen training view already applies the Thai-text selection and
        # rights filter.  Its presence is therefore the authoritative view gate.
        if rights_status != "AUTO_RIGHTS_PASS":
            decision = "QUARANTINE_RIGHTS_UNKNOWN" if rights_status == "QUARANTINE_RIGHTS_UNKNOWN" else "AUTO_RIGHTS_BLOCKED"
            reasons = ["automatic rights screen did not pass"]
        elif import_status == "IMPORT_ATTRIBUTION_REVIEW_REQUIRED":
            decision = "QUARANTINE_ATTRIBUTION_REVIEW"
            reasons = ["explicit import/additional-attribution signal detected"]
        elif not is_thai:
            decision = "EXCLUDED_NON_THAI"
            reasons = ["not present in frozen Thai-text training view"]
            counts["EXCLUDED_NON_THAI"] += 1
        else:
            decision = "TRAIN_ADMITTED_INTERNAL"
            reasons = ["MODE B policy pass", "AUTO_RIGHTS_PASS", "NO_IMPORT_RISK_SIGNAL", "Thai-text training view present", "training-view golden PASS"]
            counts["TRAIN_ADMITTED_INTERNAL"] += 1
            counts["THAI_TRAIN_ADMITTED_INTERNAL"] += 1

        view_provenance = (view or {}).get("provenance", {})
        row = {
            "schema_version": "m2-thai-wikibooks-admission-decision-v1",
            "document_id": (view or {}).get("document_id"),
            "canonical_document_id": canonical_id,
            "page_title": doc["metadata"]["title"],
            "page_id": str(doc["metadata"]["page_id"]),
            "revision_id": str(doc["metadata"]["revision_id"]),
            "canonical_hash": doc["text_sha256"],
            "training_view_hash": (view or {}).get("text_sha256"),
            "source_id": doc["provenance"]["source_id"],
            "source_revision": doc["provenance"]["source_revision"],
            "license_baseline": policy["evidence_baseline"]["license_identifier"],
            "rights_scan_version": RIGHTS_SCAN_VERSION,
            "import_risk_detector_version": IMPORT_DETECTOR_VERSION,
            "rights_scan_decision": rights_status,
            "import_risk_decision": import_status,
            "admission_decision": decision,
            "decision_reason": reasons,
            "attribution_provenance_pointer": {
                "rights_audit_path": str(rights_path),
                "rights_audit_canonical_document_id": canonical_id,
                "import_audit_path": str(import_path),
                "import_audit_canonical_document_id": canonical_id,
                "training_view_path": str(view_path) if view else None,
                "training_view_document_id": (view or {}).get("document_id"),
                "page_url": doc["provenance"]["source_url"],
                "required_notice": view_provenance.get("required_notice") or right.get("attribution", {}).get("required_notice"),
            },
            "policy_version": POLICY_VERSION,
            "policy_mode": "EVIDENCE_LIMITED_INTERNAL_TRAINING",
            "training_view_transform_id": view_provenance.get("transform_id"),
            "training_view_contract_sha256": view_provenance.get("transform_contract_sha256"),
            "media_reference_observed": view_provenance.get("media_reference_observed"),
            "release_license_impact_unresolved": True,
            "formal_legal_clearance": False,
        }
        decisions.append(row)
        if decision == "TRAIN_ADMITTED_INTERNAL":
            admitted.append(row)

    explicit_signal_view_count = sum(
        1
        for view_row in views
        if any(
            reason.get("rule") in {"external_origin_or_attribution_marker_in_canonical_text", "import_marker_in_pinned_revision_comment"}
            for reason in import_rows[view_row["canonical_document_id"]].get("reasons", [])
        )
    )
    expected_admitted = len(views) - explicit_signal_view_count
    if counts["TRAIN_ADMITTED_INTERNAL"] != expected_admitted:
        raise RuntimeError(f"admission/view mismatch: admitted={counts['TRAIN_ADMITTED_INTERNAL']} expected={expected_admitted} view_docs={len(views)}")

    manifest_path = root / MANIFEST_REL
    decisions_path = root / DECISIONS_REL
    summary_path = root / SUMMARY_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in admitted:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with decisions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in decisions:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": "m2-thai-wikibooks-internal-admission-summary-v1",
        "generated_at": now(),
        "status": "PASS_MODE_B_INTERNAL_ADMISSION_MANIFEST",
        "policy_version": POLICY_VERSION,
        "policy_mode": "EVIDENCE_LIMITED_INTERNAL_TRAINING",
        "policy_sha256": sha256_bytes(POLICY_PATH.read_bytes()),
        "canonical_path": str(canonical_path),
        "canonical_sha256": sha256_bytes(canonical_path.read_bytes()),
        "training_view_path": str(view_path),
        "training_view_sha256": sha256_bytes(view_path.read_bytes()),
        "training_view_report": str(root / VIEW_REPORT_REL),
        "counters": counts,
        "admission_manifest_path": str(manifest_path),
        "admission_manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "decision_manifest_path": str(decisions_path),
        "decision_manifest_sha256": sha256_bytes(decisions_path.read_bytes()),
        "release_policy": {
            "MODEL_WEIGHTS_REVIEW_REQUIRED": True,
            "CHECKPOINT_RELEASE_REVIEW_REQUIRED": True,
            "DERIVED_CORPUS_RELEASE_REVIEW_REQUIRED": True,
            "weights_are_BY_SA": "UNKNOWN",
            "weights_are_not_BY_SA": "UNKNOWN",
        },
        "training_mixture_created": False,
        "raw_mutation": 0,
        "formal_legal_clearance": False,
        "status_note": "internal project-policy admission only; not exhaustive legal clearance and not a release authorization",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
