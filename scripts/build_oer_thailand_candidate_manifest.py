"""Build an item-level, metadata-only OER Thailand candidate manifest."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
PROBE_REL = Path("metadata/thai_educational_probe/oer_metadata_probe.json")
MANIFEST_REL = Path("manifests/oer_thailand_item_candidates.jsonl")
SUMMARY_REL = Path("manifests/oer_thailand_item_candidates_summary.json")
HEADER_PROBE_REL = Path("metadata/thai_educational_probe/oer_payload_header_probe.jsonl")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def classify(item: dict, observed_decision: str | None, payload_headers: list[dict]) -> tuple[str, str]:
    licenses = [str(value).lower() for value in item.get("license_urls", [])]
    ownership = item.get("payload_ownership_observed")
    if not licenses:
        return "QUARANTINE_MISSING_LICENSE", "no explicit item-level license observed"
    if any(marker in value for value in licenses for marker in ("-nc", "-nd", "noncommercial", "no-derivatives")):
        return "BLOCKED_RESTRICTED_LICENSE", "item-level license is non-commercial, no-derivatives, or otherwise restricted"
    allowlisted = all(
        any(marker in value for marker in ("creativecommons.org/licenses/by/", "creativecommons.org/licenses/by-sa/"))
        for value in licenses
    )
    if ownership in {"external_or_mixed", "unknown"}:
        return "QUARANTINE_PAYLOAD_OWNERSHIP_UNRESOLVED", "payload endpoint ownership is external, mixed, or unknown"
    if allowlisted:
        content_types = {str(row.get("content_type")).lower() for row in payload_headers if row.get("content_type")}
        filenames = {str(row.get("content_disposition")).lower() for row in payload_headers if row.get("content_disposition")}
        if any(value.startswith("image/") for value in content_types) or any(marker in value for value in filenames for marker in (".jpg", ".jpeg", ".png", ".gif")):
            return "CANDIDATE_ALLOWLIST_MATCH_NON_TEXT_PAYLOAD", "explicit item-level CC BY/CC BY-SA observed; payload is an image and is not a text-corpus candidate"
        return "CANDIDATE_ALLOWLIST_MATCH_NOT_TRAIN_ADMITTED", "explicit item-level CC BY/CC BY-SA observed; payload type still requires inspection"
    return "QUARANTINE_UNKNOWN_LICENSE", f"license did not match the approved allowlist; observed probe decision={observed_decision}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    probe_path = root / PROBE_REL
    manifest_path = root / MANIFEST_REL
    summary_path = root / SUMMARY_REL
    header_probe_path = root / HEADER_PROBE_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    decisions = probe.get("license_scope", {}).get("sample_item_decisions", {})
    header_rows = []
    if header_probe_path.exists():
        with header_probe_path.open("r", encoding="utf-8") as handle:
            header_rows = [json.loads(line) for line in handle if line.strip()]
    headers_by_url = {row.get("request_url"): row for row in header_rows}
    rows = []
    counts: dict[str, int] = {}
    for item in probe.get("items", []):
        payload_headers = [headers_by_url[url] for url in item.get("download_urls_observed", []) if url in headers_by_url]
        admission_status, reason = classify(item, decisions.get(str(item["item_id"])), payload_headers)
        observed_content_types = sorted({row.get("content_type") for row in payload_headers if row.get("content_type")})
        declared_sizes = sorted({row.get("content_length_bytes") for row in payload_headers if row.get("content_length_bytes") is not None})
        row = {
            "schema_version": "m2-oer-thailand-item-candidate-v1",
            "source_id": "thai-oer-learn-in",
            "item_id": str(item["item_id"]),
            "title": item.get("title"),
            "owner": item.get("owner_urls", []),
            "canonical_url": item.get("detail_url"),
            "payload_url": item.get("download_urls_observed", []),
            "license": item.get("license_urls", []),
            "license_evidence": item.get("license_urls", []),
            "license_scope": item.get("license_scope_observed"),
            "content_type": sorted(set(item.get("content_type_candidates", ["unknown"]) + observed_content_types)),
            "declared_size_bytes": declared_sizes[0] if len(declared_sizes) == 1 else None,
            "payload_header_probe": payload_headers,
            "payload_type_status": "HEAD_CONFIRMED" if observed_content_types else "UNKNOWN_FROM_HEADERS",
            "payload_ownership": item.get("payload_ownership_observed"),
            "admission_status": admission_status,
            "admission_reason": reason,
            "payload_fetched": False,
            "page_sha256": item.get("page_sha256"),
            "metadata_probe_http_status": item.get("http_status"),
        }
        rows.append(row)
        counts[admission_status] = counts.get(admission_status, 0) + 1

    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": "m2-oer-thailand-item-candidate-summary-v1",
        "generated_at": now(),
        "source_id": "thai-oer-learn-in",
        "probe_path": str(probe_path),
        "header_probe_path": str(header_probe_path) if header_probe_path.exists() else None,
        "manifest_path": str(manifest_path),
        "items": len(rows),
        "status_counts": counts,
        "text_corpus_candidate_count": sum(1 for row in rows if row["admission_status"] == "CANDIDATE_ALLOWLIST_MATCH_NOT_TRAIN_ADMITTED"),
        "non_text_payload_candidate_count": sum(1 for row in rows if row["admission_status"] == "CANDIDATE_ALLOWLIST_MATCH_NON_TEXT_PAYLOAD"),
        "payload_downloads_performed": 0,
        "payload_header_requests_performed": len(header_rows),
        "payload_content_types_observed": sorted({row.get("content_type") for row in header_rows if row.get("content_type")}),
        "training_mixture_created": False,
        "corpus_wide_admission": False,
        "status": "PASS_METADATA_ONLY_CANDIDATE_MANIFEST",
        "next_gate": "sampled payloads are non-text images; decide whether image/OCR acquisition is in scope and resolve image-level attribution before any bounded download",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
