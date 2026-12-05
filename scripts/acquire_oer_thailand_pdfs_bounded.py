"""Acquire the two pinned OER Thailand PDF candidates without broad crawling."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "m2_oer_thailand_pdf_read_contract_v1.json"
CANDIDATE_REL = Path("manifests/oer_thailand_text_bearing_metadata_candidates.jsonl")
OUTPUT_REL = Path("manifests/oer_thailand_pdf_acquisition_manifest.jsonl")
SUMMARY_REL = Path("manifests/oer_thailand_pdf_acquisition_summary.json")
USER_AGENT = "PQode-M2-OER-PDF-Bounded-Acquisition/1.0"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def safe_filename(value: str, fallback: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", value).strip(" .")
    if not value.lower().endswith(".pdf"):
        value += ".pdf"
    return value or fallback


def choose_pdf_header(row: dict[str, Any]) -> dict[str, Any]:
    headers = row.get("payload_headers", [])
    candidates = [
        header
        for header in headers
        if (header.get("content_type") or "").lower().split(";", 1)[0].strip() == "application/pdf"
        and header.get("status") == 200
        and header.get("final_url")
    ]
    candidates.sort(key=lambda header: ("ZipDownload" not in header["final_url"], header["final_url"]))
    if not candidates:
        raise RuntimeError(f"no bounded PDF header for item {row.get('item_id')}")
    return candidates[0]


def download(url: str, target: Path, expected_bytes: int | None, max_bytes: int) -> tuple[str, int, str, str]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content_type = (response.headers.get("Content-Type") or "").lower().split(";", 1)[0].strip()
        final_url = response.geturl()
        declared_length = response.headers.get("Content-Length")
        if declared_length and declared_length.isdigit() and int(declared_length) > max_bytes:
            raise RuntimeError(f"payload exceeds max bytes: {declared_length}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing_hash = sha256_file(target)
            existing_size = target.stat().st_size
            if expected_bytes is not None and existing_size != expected_bytes:
                raise RuntimeError(f"immutable target exists with unexpected size: {target}")
            if not target.read_bytes()[:5] == b"%PDF-":
                raise RuntimeError(f"immutable target is not a PDF: {target}")
            return existing_hash, existing_size, content_type, final_url
        digest = hashlib.sha256()
        total = 0
        with target.open("xb") as handle:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(f"payload exceeded max bytes while downloading: {url}")
                digest.update(chunk)
                handle.write(chunk)
        if expected_bytes is not None and total != expected_bytes:
            raise RuntimeError(f"content length mismatch for {url}: expected {expected_bytes}, got {total}")
        if not target.read_bytes()[:5] == b"%PDF-":
            raise RuntimeError(f"payload does not have PDF magic: {url}")
        return digest.hexdigest(), total, content_type, final_url


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--snapshot-id", default="20260813")
    parser.add_argument("--max-bytes-per-item", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()
    root = args.output_root.resolve()
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if contract.get("status") != "FROZEN" or contract.get("scope", {}).get("ocr_enabled") is not False:
        raise RuntimeError("OER PDF contract must be frozen with OCR disabled")
    candidates = {
        row["item_id"]: row
        for row in load_jsonl(root / CANDIDATE_REL)
        if row.get("item_id") in set(contract["scope"]["item_ids"])
    }
    if set(candidates) != set(contract["scope"]["item_ids"]):
        raise RuntimeError("candidate manifest does not contain exactly the two pinned PDF items")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item_id in contract["scope"]["item_ids"]:
        candidate = candidates[item_id]
        header = choose_pdf_header(candidate)
        expected_bytes = header.get("content_length_bytes")
        disposition = header.get("content_disposition") or ""
        filename_match = re.search(r"filename\s*=\s*([^;]+)", disposition, flags=re.I)
        filename = safe_filename(filename_match.group(1).strip().strip('"') if filename_match else f"item-{item_id}.pdf", f"item-{item_id}.pdf")
        target = root / "raw" / "thai" / "thai-oer-learn-in" / f"item-{item_id}" / f"snapshot-{args.snapshot_id}" / filename
        try:
            raw_sha256, payload_bytes, content_type, final_url = download(header["final_url"], target, expected_bytes, args.max_bytes_per_item)
            license_urls = candidate.get("license_urls", [])
            rows.append({
                "schema_version": "m2-oer-thailand-pdf-acquisition-v1",
                "source_id": "thai-oer-learn-in",
                "item_id": item_id,
                "title": candidate.get("title"),
                "detail_url": candidate.get("detail_url"),
                "owner_urls": candidate.get("owner_urls", []),
                "license_scope": candidate.get("license_scope"),
                "license_urls": license_urls,
                "license_identifier": "CC-BY-3.0-TH" if any("creativecommons.org/licenses/by/3.0/th" in value.lower() for value in license_urls) else "UNKNOWN",
                "license_evidence_sha256": candidate.get("detail_sha256"),
                "payload_url": header["request_url"],
                "final_payload_url": final_url,
                "content_type": content_type,
                "expected_bytes": expected_bytes,
                "payload_bytes": payload_bytes,
                "raw_path": str(target.resolve()),
                "raw_sha256": raw_sha256,
                "snapshot_id": args.snapshot_id,
                "acquired_at": now(),
                "payload_body_fetched": True,
                "ocr_performed": False,
                "status": "PASS_BOUNDED_RAW_ACQUISITION",
            })
        except Exception as exc:
            errors.append({"item_id": item_id, "error": f"{type(exc).__name__}: {exc}"})

    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "schema_version": "m2-oer-thailand-pdf-acquisition-summary-v1",
        "generated_at": now(),
        "source_id": "thai-oer-learn-in",
        "contract_path": str(CONTRACT_PATH.resolve()),
        "contract_version": contract["contract_version"],
        "items_expected": len(contract["scope"]["item_ids"]),
        "items_acquired": len(rows),
        "payload_bodies_fetched": bool(rows),
        "payload_bytes_fetched": sum(row["payload_bytes"] for row in rows),
        "ocr_performed": False,
        "errors": errors,
        "status": "PASS_BOUNDED_RAW_ACQUISITION" if len(rows) == len(contract["scope"]["item_ids"]) and not errors else "FAILED_BOUNDED_RAW_ACQUISITION",
        "output_path": str(output_path),
    }
    (root / SUMMARY_REL).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["status"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
