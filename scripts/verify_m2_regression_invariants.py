"""Verify frozen M2 accounting invariants before changing corpus state."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PATH = REPO_ROOT / "configs" / "m2_regression_invariants_v1.json"
WIKI_REL = Path("manifests/thai_wikibooks_internal_admission_summary.json")
OER_REL = Path("manifests/oer_thailand_text_bearing_metadata_summary.json")
OER_PDF_REL = Path("manifests/oer_thailand_pdf_admission_summary.json")
OER_PDF_MANIFEST_REL = Path("manifests/oer_thailand_pdf_admission_manifest.jsonl")
CODE_REL = Path("manifests/m2_code_codenet_admission_report.json")
REPORT_REL = Path("reports/m2_regression_invariants_report.json")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    expected = load_json(EXPECTED_PATH)
    wiki = load_json(root / WIKI_REL)
    oer = load_json(root / OER_REL)
    oer_pdf = load_json(root / OER_PDF_REL)
    oer_pdf_rows = load_jsonl(root / OER_PDF_MANIFEST_REL)
    code = load_json(root / CODE_REL)
    failures: list[str] = []

    wiki_observed = wiki.get("counters", {})
    wiki_expected = expected["wikibooks"]
    for key, value in wiki_expected.items():
        if wiki_observed.get(key) != value:
            failures.append(f"wikibooks:{key}: expected {value}, observed {wiki_observed.get(key)}")
    wiki_reconciled = (
        wiki_observed.get("RIGHTS_UNKNOWN", 0)
        + wiki_observed.get("ATTRIBUTION_REVIEW_REQUIRED", 0)
        + wiki_observed.get("EXCLUDED_NON_THAI", 0)
        + wiki_observed.get("TRAIN_ADMITTED_INTERNAL", 0)
    )
    if wiki_reconciled != wiki_observed.get("TOTAL_CANONICAL_DOCS"):
        failures.append(f"wikibooks:reconciliation: {wiki_reconciled} != {wiki_observed.get('TOTAL_CANONICAL_DOCS')}")
    if wiki_observed.get("AUTO_RIGHTS_PASS", 0) + wiki_observed.get("RIGHTS_UNKNOWN", 0) + wiki_observed.get("AUTO_RIGHTS_BLOCKED", 0) != wiki_observed.get("TOTAL_CANONICAL_DOCS"):
        failures.append("wikibooks:rights counter reconciliation failed")

    oer_counts = oer.get("status_counts", {})
    oer_expected = expected["oer_metadata_probe"]
    if oer.get("detail_pages_probed") != oer_expected["detail_pages_probed"]:
        failures.append(f"oer:detail_pages_probed: expected {oer_expected['detail_pages_probed']}, observed {oer.get('detail_pages_probed')}")
    for key in ("NON_TEXT_IMAGE_CANDIDATE", "PAYLOAD_TYPE_UNKNOWN", "TEXT_BEARING_LICENSE_CANDIDATE_NOT_TRAIN_ADMITTED"):
        if oer_counts.get(key) != oer_expected[key]:
            failures.append(f"oer:{key}: expected {oer_expected[key]}, observed {oer_counts.get(key)}")
    oer_reconciled = sum(oer_counts.get(key, 0) for key in oer_expected if key != "detail_pages_probed")
    if oer_reconciled != oer.get("detail_pages_probed"):
        failures.append(f"oer:reconciliation: {oer_reconciled} != {oer.get('detail_pages_probed')}")

    oer_pdf_expected = expected["oer_pdf_item_policy"]
    oer_pdf_counts = oer_pdf.get("counters", {})
    for key in ("ITEMS_TOTAL", "TRAIN_ADMITTED_INTERNAL", "BLOCKED", "QUARANTINE_RIGHTS_UNKNOWN"):
        if oer_pdf_counts.get(key) != oer_pdf_expected[key]:
            failures.append(f"oer_pdf:{key}: expected {oer_pdf_expected[key]}, observed {oer_pdf_counts.get(key)}")
    if oer_pdf.get("portal_status") != oer_pdf_expected["portal_status"]:
        failures.append(f"oer_pdf:portal_status: expected {oer_pdf_expected['portal_status']}, observed {oer_pdf.get('portal_status')}")
    expected_items = {"32809", "32941"}
    observed_items = {row.get("source_item_id") for row in oer_pdf_rows}
    if observed_items != expected_items:
        failures.append(f"oer_pdf:item_identity: expected {sorted(expected_items)}, observed {sorted(observed_items)}")
    if any(row.get("admission_decision") != "TRAIN_ADMITTED_INTERNAL" for row in oer_pdf_rows):
        failures.append("oer_pdf:item_admission: a pinned item is not TRAIN_ADMITTED_INTERNAL")

    code_expected = expected["code_codenet"]
    for key in ("status", "train_admitted_docs", "archive_sha256", "member_manifest_sha256"):
        if code.get(key) != code_expected[key]:
            failures.append(f"code_codenet:{key}: expected {code_expected[key]}, observed {code.get(key)}")

    report = {
        "schema_version": "m2-regression-invariants-report-v1",
        "generated_at": now(),
        "expected_path": str(EXPECTED_PATH.resolve()),
        "checks": {
            "wikibooks_reconciliation": wiki_reconciled == wiki_observed.get("TOTAL_CANONICAL_DOCS"),
            "wikibooks_rights_reconciliation": wiki_observed.get("AUTO_RIGHTS_PASS", 0) + wiki_observed.get("RIGHTS_UNKNOWN", 0) + wiki_observed.get("AUTO_RIGHTS_BLOCKED", 0) == wiki_observed.get("TOTAL_CANONICAL_DOCS"),
            "oer_reconciliation": oer_reconciled == oer.get("detail_pages_probed"),
            "oer_pdf_item_policy": not any(value.startswith("oer_pdf:") for value in failures),
            "code_codenet_holdout_fail_closed": not any(value.startswith("code_codenet:") for value in failures),
        },
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }
    output_path = root / REPORT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
