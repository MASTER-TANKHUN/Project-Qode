"""Measure usable bytes and domain coverage from the source-level ledger."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
LEDGER_REL = Path("manifests/m2_admitted_data_ledger.jsonl")
OUTPUT_REL = Path("reports/m2_usable_bytes_domain_balance.json")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    rows = load_jsonl(root / LEDGER_REL)
    admitted = [row for row in rows if row.get("train_admitted_docs", 0) > 0]
    candidate_only = [row for row in rows if row.get("train_admitted_docs", 0) == 0 and row.get("candidate_docs", 0) > 0]
    admitted_bytes = sum(row.get("usable_text_bytes_utf8", 0) for row in admitted)
    domain_bytes: dict[str, int] = defaultdict(int)
    domain_docs: dict[str, int] = defaultdict(int)
    for row in admitted:
        domain = row.get("domain_class") or row.get("domain", "UNKNOWN")
        domain_bytes[domain] += row.get("usable_text_bytes_utf8", 0)
        domain_docs[domain] += row.get("train_admitted_docs", 0)
    languages = {str(row.get("language", "")).lower() for row in admitted}
    domains = set(domain_bytes)
    code_docs = sum(row.get("train_admitted_docs", 0) for row in admitted if row.get("domain_class") == "code" or "code" in str(row.get("domain", "")).lower())
    readiness_checks = {
        "at_least_two_languages": len(languages & {"th", "en"}) >= 2,
        "at_least_three_semantic_domains": len(domains) >= 3,
        "code_admitted_gt_zero": code_docs > 0,
        "thai_admitted_gt_zero": any(row.get("train_admitted_docs", 0) > 0 and str(row.get("language", "")).lower() == "th" for row in admitted),
        "english_admitted_gt_zero": any(row.get("train_admitted_docs", 0) > 0 and str(row.get("language", "")).lower() == "en" for row in admitted),
        "admitted_byte_ledger_complete": all(row.get("raw_sha256") and row.get("canonical_contract_version") and row.get("admission_policy_version") for row in admitted),
        "eval_exclusion_active": all(row.get("eval_exclusion_status") in {None, "ACTIVE_FAIL_CLOSED_REGISTRY"} for row in admitted),
    }
    mixture_ready = all(readiness_checks.values())
    report = {
        "schema_version": "m2-usable-bytes-domain-balance-v1",
        "generated_at": now(),
        "ledger_path": str((root / LEDGER_REL).resolve()),
        "admitted_source_count": len(admitted),
        "candidate_only_source_count": len(candidate_only),
        "train_admitted_docs": sum(row.get("train_admitted_docs", 0) for row in rows),
        "candidate_docs_including_admitted_sources": sum(row.get("candidate_docs", 0) for row in rows),
        "usable_text_bytes_utf8": admitted_bytes,
        "usable_text_mib": round(admitted_bytes / (1024 * 1024), 6),
        "admitted_domain_balance": [
            {
                "domain": domain,
                "docs": domain_docs[domain],
                "usable_text_bytes_utf8": domain_bytes[domain],
                "byte_fraction": round(domain_bytes[domain] / admitted_bytes, 6) if admitted_bytes else 0.0,
            }
            for domain in sorted(domain_bytes)
        ],
        "candidate_only": [
            {
                "source_id": row["source_id"],
                "candidate_docs": row.get("candidate_docs", 0),
                "usable_text_bytes_utf8": row.get("usable_text_bytes_utf8", 0),
                "admission_status": row.get("admission_status"),
            }
            for row in candidate_only
        ],
        "languages_admitted": sorted(languages),
        "semantic_domains_admitted": sorted(domains),
        "code_admitted_docs": code_docs,
        "readiness_checks": readiness_checks,
        "mixture_readiness": "M2_MIXTURE_DESIGN_READY" if mixture_ready else "NOT_READY",
        "training_mixture_created": False,
        "status": "PASS_DIAGNOSTIC_ONLY",
    }
    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
