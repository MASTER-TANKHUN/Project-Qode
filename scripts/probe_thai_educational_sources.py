"""Metadata/license probes for Thai Wikibooks and OER Thailand.

The probe intentionally fetches only dump indexes/status JSON and OER HTML
metadata pages. It never follows a payload download URL.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
USER_AGENT = "PQode-M2-Thai-Educational-Probe/1.0"
MAX_METADATA_BYTES = 10 * 1024 * 1024


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch(url: str) -> tuple[str, dict[str, str], int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json,*/*"})
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(MAX_METADATA_BYTES + 1)
        if len(data) > MAX_METADATA_BYTES:
            raise RuntimeError(f"metadata response exceeded {MAX_METADATA_BYTES} bytes: {url}")
        headers = {key.lower(): value for key, value in response.headers.items()}
        return data.decode("utf-8", errors="strict"), headers, response.status


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def probe_wikibooks(root: Path) -> dict:
    index_url = "https://dumps.wikimedia.org/thwikibooks/"
    index_text, index_headers, index_status = fetch(index_url)
    dates = sorted(set(re.findall(r'href=["\'](\d{8})/["\']', index_text)))
    if not dates:
        raise RuntimeError("no thwikibooks dump date found")
    snapshot_date = dates[-1]
    snapshot_url = f"https://dumps.wikimedia.org/thwikibooks/{snapshot_date}/"
    status_url = snapshot_url + "dumpstatus.json"
    status_text, status_headers, status_code = fetch(status_url)
    status = json.loads(status_text)

    files: dict[str, dict] = {}

    def walk(value: object) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("url"), str) and isinstance(value.get("size"), int):
                files[Path(value["url"]).name] = {
                    "file_name": Path(value["url"]).name,
                    "relative_url": value["url"],
                    "size_bytes": value["size"],
                    "md5": value.get("md5"),
                    "sha1": value.get("sha1"),
                }
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(status)
    prefix = f"thwikibooks-{snapshot_date}-"
    selected_names = [
        prefix + "pages-articles.xml.bz2",
        prefix + "pages-articles-multistream.xml.bz2",
        prefix + "pages-articles-multistream-index.txt.bz2",
        prefix + "all-titles-in-ns0.gz",
        prefix + "siteinfo2-namespacesv2.json.gz",
        prefix + "redirect.sql.gz",
    ]
    selected = []
    missing = []
    for name in selected_names:
        if name not in files:
            missing.append(name)
            continue
        row = dict(files[name])
        row["download_url"] = urljoin(snapshot_url, row["relative_url"])
        selected.append(row)
    articles = next((row for row in selected if row["file_name"] == prefix + "pages-articles.xml.bz2"), None)
    if articles is None:
        raise RuntimeError("canonical pages-articles dump missing")
    return {
        "schema_version": "m2-thai-wikibooks-probe-v1",
        "probe_timestamp": now(),
        "network_policy": {
            "declared_ceiling": "2 metadata GETs; no payload URL fetched",
            "payload_downloads_performed": 0,
            "metadata_bytes_limit_per_response": MAX_METADATA_BYTES,
        },
        "source_id": "thai-wikibooks",
        "source_type": "Wikimedia open textbook/manual project",
        "canonical_source_url": "https://th.wikibooks.org/wiki/หน้าหลัก",
        "canonical_dump_endpoint": snapshot_url,
        "snapshot_date": snapshot_date,
        "revision_identity": f"thwikibooks-{snapshot_date}",
        "index_probe": {"url": index_url, "http_status": index_status, "sha256": sha256_text(index_text), "bytes": len(index_text.encode("utf-8")), "observed_dates": dates},
        "dumpstatus_probe": {"url": status_url, "http_status": status_code, "sha256": sha256_text(status_text), "bytes": len(status_text.encode("utf-8")), "status": status.get("status")},
        "license": {
            "text_license": "CC BY-SA 4.0 project-level baseline; verify page/media exceptions before admission",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "evidence_url": "https://meta.wikimedia.org/wiki/Wikibooks",
            "attribution": "preserve page URL, revision/contributor attribution, license link, and change notice",
            "share_alike": True,
            "fail_closed_rule": "non-text media and pages with non-baseline licensing are excluded or quarantined",
        },
        "payload_identity": {
            "selected_text_payload": articles,
            "expected_compressed_bytes": articles["size_bytes"],
            "expected_uncompressed_bytes": None,
            "checksum_source": "Wikimedia dumpstatus.json",
        },
        "namespace_policy": {
            "allow_namespace_ids": [0],
            "allow_reason": "main namespace text only",
            "exclude": ["talk", "user", "user talk", "project", "project talk", "file/media", "template", "help", "category", "module", "special", "all other non-main namespaces"],
            "redirects": "exclude pages with a redirect element",
            "media_file_pages": "exclude by namespace; do not fetch media objects",
        },
        "deterministic_extraction_contract": {
            "input": "pages-articles.xml.bz2",
            "record": "one page in XML namespace 0 with at least one revision/text node",
            "text": "latest/current page text supplied by the articles dump",
            "markup": "preserve wikitext in canonical v1; no HTML rendering or media dereference",
            "encoding": "UTF-8 strict; malformed XML/text page quarantined",
            "unicode": "NFC; CRLF/CR to LF; trim trailing spaces before LF",
            "ordering": "lexicographic normalized page title after filtering",
            "document_id": "SHA-256(source_id, snapshot revision, page_id/title, raw payload SHA-256)",
            "parser_version": "m2_thai_wikibooks_xml_v1",
        },
        "selected_supporting_files": selected,
        "missing_expected_files": missing,
        "status": "READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
        "promotion_gate": ["LICENSE_VERIFIED", "PAYLOAD_IDENTIFIED", "READ_CONTRACT_FROZEN", "BOUNDED_ACQUISITION_READY"],
    }


def first_result_ids(search_html: str, limit: int) -> list[str]:
    ids = re.findall(r"/search_detail/result/(\d+)", search_html)
    return list(dict.fromkeys(ids))[:limit]


def extract_urls(text: str, pattern: str) -> list[str]:
    return list(dict.fromkeys(html.unescape(value) for value in re.findall(pattern, text, flags=re.I)))


def oer_detail(item_id: str, text: str, url: str) -> dict:
    all_license_urls = extract_urls(text, r'<a[^>]+rel=["\']license["\'][^>]+href=["\']([^"\']+)',) + extract_urls(text, r'<a[^>]+href=["\']([^"\']+)["\'][^>]+rel=["\']license["\']',)
    all_license_urls = list(dict.fromkeys(all_license_urls))
    # The portal footer carries its own CC notice. The first rel=license
    # anchor is the item notice; retain the rest as secondary/footer evidence.
    item_license_urls = all_license_urls[:1]
    download_urls = extract_urls(text, r'href=["\']([^"\']*(?:ZipDownload|fdownload)[^"\']*)')
    owner_urls = extract_urls(text, r'href=["\']([^"\']*/authors/authorDetail/[^"\']*)')
    title_match = re.search(r'<title[^>]*>(.*?)</title>', text, flags=re.I | re.S)
    title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", title_match.group(1))).strip()) if title_match else None
    parsed_downloads = [urljoin(url, value) for value in download_urls]
    hosts = {urlparse(value).netloc for value in parsed_downloads}
    payload_ownership = "portal_hosted_endpoint" if hosts and hosts == {urlparse(url).netloc} else ("external_or_mixed" if hosts else "unknown")
    return {
        "item_id": item_id,
        "detail_url": url,
        "page_sha256": sha256_text(text),
        "page_bytes": len(text.encode("utf-8")),
        "title": title,
        "license_scope_observed": "item_level_explicit" if item_license_urls else "missing_or_unknown",
        "license_urls": sorted(set(item_license_urls)),
        "secondary_or_footer_license_urls": sorted(set(all_license_urls[1:])),
        "owner_urls": sorted(set(owner_urls)),
        "content_type_candidates": ["unknown_from_server_html"],
        "content_type_resolution": "server-rendered HTML does not expose the Angular item type value in the probe response; do not infer it from global navigation labels",
        "download_urls_observed": parsed_downloads,
        "payload_ownership_observed": payload_ownership,
        "payload_fetched": False,
    }


def probe_oer(root: Path) -> dict:
    search_url = "https://oer.learn.in.th/search/allQuery"
    search_text, search_headers, search_status = fetch(search_url)
    ids = first_result_ids(search_text, limit=5)
    result_count_match = re.search(r"([\d,]+)\s*ผลลัพธ์การค้นหา", search_text)
    catalog_result_count = int(result_count_match.group(1).replace(",", "")) if result_count_match else None
    items = []
    for item_id in ids:
        detail_url = f"https://oer.learn.in.th/search_detail/result/{item_id}"
        detail_text, _, detail_status = fetch(detail_url)
        item = oer_detail(item_id, detail_text, detail_url)
        item["http_status"] = detail_status
        items.append(item)
    license_urls = sorted({url for item in items for url in item["license_urls"]})
    missing_license_items = sorted(item["item_id"] for item in items if not item["license_urls"])
    allowlisted_markers = ("creativecommons.org/licenses/by/", "creativecommons.org/licenses/by-sa/")
    item_license_decisions = {}
    for item in items:
        urls = [url.lower() for url in item["license_urls"]]
        if not urls:
            decision = "QUARANTINE_MISSING_LICENSE"
        elif any("nc" in url or "nd" in url for url in urls):
            decision = "BLOCKED_RESTRICTED_LICENSE"
        elif all(any(marker in url for marker in allowlisted_markers) for url in urls):
            decision = "CANDIDATE_ALLOWLIST_MATCH_NOT_TRAIN_ADMITTED"
        else:
            decision = "QUARANTINE_UNKNOWN_LICENSE"
        item_license_decisions[item["item_id"]] = decision
    return {
        "schema_version": "m2-oer-thailand-metadata-probe-v1",
        "probe_timestamp": now(),
        "network_policy": {
            "declared_ceiling": "1 search HTML GET + 5 detail HTML GETs; no ZipDownload/fdownload payload URL fetched",
            "detail_page_limit": 5,
            "payload_downloads_performed": 0,
            "metadata_bytes_limit_per_response": MAX_METADATA_BYTES,
        },
        "source_id": "thai-oer-learn-in",
        "canonical_source_url": "https://oer.learn.in.th/",
        "machine_acquisition": {
            "catalog_url": search_url,
            "catalog_result_count_observed": catalog_result_count,
            "stable_detail_pattern": "https://oer.learn.in.th/search_detail/result/{item_id}",
            "download_pattern_observed": "https://oer.learn.in.th/search_detail/ZipDownload/{item_id}",
            "api_observed": False,
            "interactive_or_stable_url": "stable item detail and download endpoints observed; payload not fetched",
        },
        "license_scope": {
            "site_wide": "not_claimed",
            "collection_level": "not_claimed",
            "item_level": "observed; each sampled detail page must carry explicit license evidence",
            "sample_license_urls": license_urls,
            "missing_license_items": missing_license_items,
            "sample_item_decisions": item_license_decisions,
            "admission_rule": {
                "allow_only": ["CC0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "public_domain"],
                "unknown_or_missing": "QUARANTINE",
                "NC_or_restricted": "BLOCKED",
                "external_or_mixed_payload": "QUARANTINE until owner and license are resolved",
            },
        },
        "payload_ownership": {
            "sample_observation": sorted({item["payload_ownership_observed"] for item in items}),
            "rule": "portal-hosted download URL is not proof that OER Thailand owns the content; preserve item owner and license separately",
        },
        "items": items,
        "status": "READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
        "promotion_gate": ["LICENSE_VERIFIED", "PAYLOAD_IDENTIFIED", "READ_CONTRACT_FROZEN", "BOUNDED_ACQUISITION_READY"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    out = root / "metadata" / "thai_educational_probe"
    out.mkdir(parents=True, exist_ok=True)
    wikibooks = probe_wikibooks(root)
    oer = probe_oer(root)
    summary = {
        "schema_version": "m2-thai-educational-probe-summary-v1",
        "generated_at": now(),
        "thai_wikibooks": {"status": wikibooks["status"], "snapshot_date": wikibooks["snapshot_date"], "selected_payload": wikibooks["payload_identity"]["selected_text_payload"], "payload_downloads": wikibooks["network_policy"]["payload_downloads_performed"]},
        "oer_thailand": {"status": oer["status"], "sampled_detail_pages": len(oer["items"]), "sample_license_urls": oer["license_scope"]["sample_license_urls"], "payload_downloads": oer["network_policy"]["payload_downloads_performed"]},
        "overall": "PASS_METADATA_ONLY",
        "promotion": "not promoted; both sources remain READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
    }
    (out / "thai_wikibooks_probe.json").write_text(json.dumps(wikibooks, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "oer_metadata_probe.json").write_text(json.dumps(oer, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "thai_educational_probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
