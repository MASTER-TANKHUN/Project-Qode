"""Bounded OER Thailand metadata discovery for text-bearing payloads only.

Fetches result/detail HTML and HEAD metadata.  It never reads payload bodies,
does not OCR, and does not admit anything to training.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
SEARCH_URL = "https://oer.learn.in.th/search/allQuery"
OUTPUT_REL = Path("manifests/oer_thailand_text_bearing_metadata_candidates.jsonl")
SUMMARY_REL = Path("manifests/oer_thailand_text_bearing_metadata_summary.json")
USER_AGENT = "PQode-M2-OER-Text-Metadata-Discovery/1.0"
MAX_METADATA_BYTES = 10 * 1024 * 1024


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch(url: str, method: str = "GET") -> tuple[bytes, dict[str, str], int, str]:
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json,*/*"})
    with urllib.request.urlopen(request, timeout=45) as response:
        body = response.read(MAX_METADATA_BYTES + 1) if method != "HEAD" else b""
        if len(body) > MAX_METADATA_BYTES:
            raise RuntimeError(f"metadata response exceeded limit: {url}")
        return body, {key.lower(): value for key, value in response.headers.items()}, response.status, response.geturl()


def extract_urls(text: str, pattern: str) -> list[str]:
    return list(dict.fromkeys(html.unescape(value) for value in re.findall(pattern, text, flags=re.I)))


def parse_item(item_id: str, text: str, url: str, http_status: int) -> dict:
    all_license_urls = extract_urls(text, r'<a[^>]+rel=["\']license["\'][^>]+href=["\']([^"\']+)') + extract_urls(text, r'<a[^>]+href=["\']([^"\']+)["\'][^>]+rel=["\']license["\']')
    all_license_urls = list(dict.fromkeys(all_license_urls))
    item_license_urls = all_license_urls[:1]
    download_urls = extract_urls(text, r'href=["\']([^"\']*(?:ZipDownload|fdownload)[^"\']*)')
    download_urls = [urljoin(url, value) for value in download_urls]
    owner_urls = extract_urls(text, r'href=["\']([^"\']*/authors/authorDetail/[^"\']*)')
    title_match = re.search(r'<title[^>]*>(.*?)</title>', text, flags=re.I | re.S)
    title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", title_match.group(1))).strip()) if title_match else None
    return {
        "item_id": item_id,
        "title": title,
        "detail_url": url,
        "detail_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "license_urls": sorted(set(item_license_urls)),
        "license_scope": "item_level_explicit" if item_license_urls else "missing_or_unknown",
        "owner_urls": sorted(set(owner_urls)),
        "payload_urls": sorted(set(download_urls)),
        "detail_http_status": http_status,
    }


def classify_header(header: dict) -> str:
    content_type = (header.get("content_type") or "").lower().split(";", 1)[0].strip()
    disposition = (header.get("content_disposition") or "").lower()
    text_types = {"text/plain", "text/html", "text/csv", "text/xml", "application/pdf", "application/epub+zip", "application/rtf", "application/msword", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/json", "application/xml"}
    if content_type in text_types or content_type.startswith("text/"):
        return "TEXT_BEARING_HEADER"
    if content_type.startswith("image/") or any(marker in disposition for marker in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif")):
        return "NON_TEXT_IMAGE_HEADER"
    if any(marker in disposition for marker in (".pdf", ".epub", ".txt", ".html", ".htm", ".doc", ".docx", ".rtf", ".xml", ".json", ".srt", ".vtt")):
        return "TEXT_BEARING_FILENAME"
    return "UNKNOWN_PAYLOAD_TYPE"


def head_probe(url: str) -> dict:
    try:
        _, headers, status, final_url = fetch(url, method="HEAD")
        return {
            "request_url": url,
            "final_url": final_url,
            "status": status,
            "content_type": headers.get("content-type"),
            "content_length_bytes": int(headers["content-length"]) if headers.get("content-length", "").isdigit() else None,
            "content_disposition": headers.get("content-disposition"),
            "payload_bytes_fetched": 0,
            "classification": classify_header({"content_type": headers.get("content-type"), "content_disposition": headers.get("content-disposition")}),
        }
    except urllib.error.HTTPError as exc:
        return {"request_url": url, "final_url": exc.geturl(), "status": exc.code, "content_type": None, "content_length_bytes": None, "content_disposition": None, "payload_bytes_fetched": 0, "classification": "HEAD_HTTP_ERROR", "error": str(exc)}
    except Exception as exc:
        return {"request_url": url, "final_url": None, "status": None, "content_type": None, "content_length_bytes": None, "content_disposition": None, "payload_bytes_fetched": 0, "classification": "HEAD_PROBE_ERROR", "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    root = args.output_root.resolve()
    output_path = root / OUTPUT_REL
    summary_path = root / SUMMARY_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)

    search_body, _, search_status, search_final_url = fetch(SEARCH_URL)
    search_text = search_body.decode("utf-8")
    ids = list(dict.fromkeys(re.findall(r"/search_detail/result/(\d+)", search_text, flags=re.I)))[: args.limit]
    rows = []
    for item_id in ids:
        detail_url = f"https://oer.learn.in.th/search_detail/result/{item_id}"
        try:
            body, _, status, final_url = fetch(detail_url)
            item = parse_item(item_id, body.decode("utf-8"), final_url, status)
        except Exception as exc:
            rows.append({"item_id": item_id, "detail_url": detail_url, "status": "DETAIL_PROBE_ERROR", "error": f"{type(exc).__name__}: {exc}"})
            continue
        headers = [head_probe(url) for url in item["payload_urls"]]
        content_classes = sorted({header["classification"] for header in headers})
        licenses = [value.lower() for value in item["license_urls"]]
        allowlisted = bool(licenses) and all(any(marker in value for marker in ("creativecommons.org/licenses/by/", "creativecommons.org/licenses/by-sa/")) for value in licenses)
        text_bearing = any(value in {"TEXT_BEARING_HEADER", "TEXT_BEARING_FILENAME"} for value in content_classes)
        if text_bearing and allowlisted:
            admission_status = "TEXT_BEARING_LICENSE_CANDIDATE_NOT_TRAIN_ADMITTED"
        elif any(value == "NON_TEXT_IMAGE_HEADER" for value in content_classes):
            admission_status = "NON_TEXT_IMAGE_CANDIDATE"
        elif not allowlisted:
            admission_status = "LICENSE_REVIEW_REQUIRED"
        else:
            admission_status = "PAYLOAD_TYPE_UNKNOWN"
        rows.append({
            "schema_version": "m2-oer-thailand-text-bearing-metadata-candidate-v1",
            **item,
            "payload_headers": headers,
            "payload_classes": content_classes,
            "admission_status": admission_status,
            "payload_bodies_fetched": False,
            "payload_bytes_fetched": 0,
            "training_admitted": False,
        })

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    counts: dict[str, int] = {}
    for row in rows:
        key = row.get("admission_status", "ERROR")
        counts[key] = counts.get(key, 0) + 1
    summary = {
        "schema_version": "m2-oer-thailand-text-bearing-metadata-summary-v1",
        "generated_at": now(),
        "source_id": "thai-oer-learn-in",
        "search_url": SEARCH_URL,
        "search_http_status": search_status,
        "search_final_url": search_final_url,
        "bounded_detail_limit": args.limit,
        "detail_pages_probed": len(rows),
        "unique_payload_urls_head_probed": len({url for row in rows for url in row.get("payload_urls", [])}),
        "payload_bodies_fetched": False,
        "payload_bytes_fetched": 0,
        "status_counts": counts,
        "text_bearing_license_candidates": sum(value == "TEXT_BEARING_LICENSE_CANDIDATE_NOT_TRAIN_ADMITTED" for value in (row.get("admission_status") for row in rows)),
        "output_path": str(output_path),
        "status": "PASS_BOUNDED_METADATA_ONLY",
        "next_gate": "inspect only text-bearing candidates with bounded payload acquisition; keep images on OCR/multimodal track and do not add either track to mixture automatically",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
