"""Acquisition, extraction, QA, deduplication and dataset emission."""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .deny_registry import DenyRegistry, normalize_text, sha256_text, shingles
from .manifest import APPROVED, ManifestError, load_jsonl, validate_manifest, write_jsonl


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "nav", "footer", "header"}:
            self.skip += 1
        elif self.skip == 0 and tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "nav", "footer", "header"} and self.skip:
            self.skip -= 1
        elif self.skip == 0 and tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip == 0:
            self.parts.append(data)


def _extract_bytes(data: bytes, suffix: str, content_type: str | None = None) -> tuple[str, str]:
    suffix = suffix.lower()
    if suffix in {".html", ".htm", ".xhtml"} or "html" in (content_type or ""):
        parser = _HTMLText()
        parser.feed(data.decode("utf-8", errors="replace"))
        return "".join(parser.parts), "html"
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
            import io
            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages), "pdf"
        except Exception:
            return data.decode("utf-8", errors="replace"), "pdf_unparsed"
    return data.decode("utf-8", errors="replace"), suffix.lstrip(".") or "text"


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def quality_scores(text: str) -> dict[str, Any]:
    lowered = text.casefold()
    words = re.findall(r"\b\w+\b", text, re.UNICODE)
    signals = {
        "definitions": len(re.findall(r"\b(definition|defined as|means|นิยาม|หมายถึง)\b", lowered)),
        "explanations": len(re.findall(r"\b(because|therefore|why|explain|intuition|เพราะ|ดังนั้น)\b", lowered)),
        "proofs": len(re.findall(r"\b(proof|theorem|lemma|พิสูจน์|ทฤษฎีบท)\b", lowered)),
        "worked_examples": len(re.findall(r"\b(example|worked example|ตัวอย่าง)\b", lowered)),
        "equations": len(re.findall(r"(?:\\\(|\\\[|\$\$|\$[^$]+\$|\b(?:x|y|f)\s*[=≤≥])", text)),
    }
    reasoning = sum(signals[key] for key in ("definitions", "explanations", "proofs", "worked_examples"))
    score = min(1.0, (reasoning / max(1, len(words) / 250)) * 0.55 + min(1.0, len(words) / 600) * 0.45)
    return {
        "word_count": len(words),
        "token_count_proxy": max(1, round(len(words) * 1.33)) if words else 0,
        "reasoning_density": round(score, 4),
        "has_equations": signals["equations"] > 0,
        "signals": signals,
        "quality_score": round(score, 4),
    }


def download_approved(manifest_path: str | Path, output_root: str | Path, *, timeout: int = 30) -> dict[str, Any]:
    rows = validate_manifest(load_jsonl(manifest_path))
    approved = [row for row in rows if row["status"] == APPROVED and row.get("acquisition_ready") is True]
    blocked_by_version = sum(row["status"] == APPROVED and row.get("acquisition_ready") is not True for row in rows)
    root = Path(output_root)
    acquired: list[dict[str, Any]] = []
    for row in approved:
        url = row.get("canonical_url")
        if not url:
            raise ManifestError(f"{row['source_id']}: APPROVED source has no URL")
        request = urllib.request.Request(str(url), headers={"User-Agent": "PQode-educational-corpus/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit manifest URL
            payload = response.read()
            content_type = response.headers.get("Content-Type")
            final_url = response.geturl()
        digest = hashlib.sha256(payload).hexdigest()
        source_dir = root / "raw" / row["source_id"]
        source_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".html" if "html" in (content_type or "") else ".bin"
        snapshot = source_dir / f"snapshot-{digest[:16]}{suffix}"
        if snapshot.exists() and hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest:
            raise ManifestError(f"immutable snapshot hash conflict: {snapshot}")
        if not snapshot.exists():
            snapshot.write_bytes(payload)
        metadata = {
            "source_id": row["source_id"], "source_url": url, "final_url": final_url,
            "snapshot_path": str(snapshot), "snapshot_sha256": digest,
            "content_type": content_type, "raw_bytes": len(payload), "immutable": True,
        }
        (source_dir / "snapshot.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        acquired.append(metadata)
    path = root / "manifests" / "acquisition_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "educational-acquisition-v1", "sources": acquired}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"acquired_sources": len(acquired), "blocked_by_version_lock": blocked_by_version, "bytes": sum(row["raw_bytes"] for row in acquired), "manifest": str(path)}


def process_snapshots(output_root: str | Path, deny_registry_path: str | Path, *, max_tokens: int = 20_000_000) -> dict[str, Any]:
    root = Path(output_root)
    acquisition_path = root / "manifests" / "acquisition_manifest.json"
    if not acquisition_path.exists():
        raise ManifestError("acquisition manifest is missing; run download after the master manifest")
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    source_rows = {row["source_id"]: row for row in load_jsonl(root / "sources" / "source_manifest.jsonl")}
    registry = DenyRegistry.from_json(deny_registry_path)
    extracted: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    dataset: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    seen_shingles: dict[str, set[str]] = {}
    total_tokens = 0
    for snapshot in acquisition.get("sources", []):
        source = source_rows[snapshot["source_id"]]
        path = Path(snapshot["snapshot_path"])
        raw = path.read_bytes()
        text, extraction_format = _extract_bytes(raw, path.suffix, snapshot.get("content_type"))
        text = clean_text(text)
        document_id = hashlib.sha256(f"{source['source_id']}\0{snapshot['snapshot_sha256']}".encode()).hexdigest()[:24]
        scores = quality_scores(text)
        record = {
            "document_id": document_id, "source_id": source["source_id"], "title": source["title"],
            "domain": source["domain"], "language": source["language"], "educational_level": source["educational_level"],
            "content_type": source["content_type"], "license": source["license_id"], "source_url": source["canonical_url"],
            "version": source["version"], "section": None, "text": text,
            "has_equations": scores["has_equations"], "reasoning_density": scores["reasoning_density"],
            "quality_score": scores["quality_score"], "token_count_proxy": scores["token_count_proxy"],
            "benchmark_risk": source["benchmark_risk"],
            "content_hash": sha256_text(text), "raw_snapshot_sha256": snapshot["snapshot_sha256"],
            "extraction_format": extraction_format, "provenance": source["provenance"],
        }
        extracted.append(record)
        if not text or scores["word_count"] < 20:
            continue
        match = registry.check(text, source_url=source.get("canonical_url"), title=source.get("title"))
        if match:
            record["benchmark_risk"] = "blocked"
            # A contaminated document may be audited by hash/match metadata,
            # but its payload must not be copied into the reserve artifact.
            record["text"] = None
            record["redacted_for_reserve"] = True
            reserve.append({"document_id": document_id, "source_id": source["source_id"], "match": match, "content_hash": record["content_hash"]})
            continue
        normalized_hash = sha256_text(normalize_text(text))
        if normalized_hash in seen_hashes:
            record["dedup_relation"] = "normalized_duplicate"
            continue
        document_shingles = shingles(text)
        near_duplicate = None
        for previous_id, previous_shingles in seen_shingles.items():
            score = len(document_shingles & previous_shingles) / max(1, len(document_shingles | previous_shingles))
            if score >= 0.80:
                near_duplicate = (previous_id, score)
                break
        if near_duplicate:
            record["dedup_relation"] = "near_duplicate"
            record["dedup_of"] = near_duplicate[0]
            continue
        record["dedup_relation"] = "canonical"
        seen_hashes[normalized_hash] = document_id
        seen_shingles[document_id] = document_shingles
        token_count = scores["token_count_proxy"]
        if total_tokens + token_count > max_tokens:
            record["rejection_reason"] = "pilot_token_budget_exceeded"
            continue
        total_tokens += token_count
        clean.append(record)
        dataset.append(record)
    extracted_path = root / "extracted" / "documents.jsonl"
    clean_path = root / "clean" / "educational.jsonl"
    reserve_path = root / "reserve" / "benchmark_fingerprints.jsonl"
    write_jsonl(extracted, extracted_path)
    write_jsonl(clean, clean_path)
    write_jsonl(reserve, reserve_path)
    write_jsonl(dataset, root / "clean" / "dataset.jsonl")
    summary = {
        "schema_version": "educational-corpus-v1", "documents_extracted": len(extracted),
        "documents_clean": len(clean), "documents_reserved": len(reserve), "clean_tokens": total_tokens,
        "max_tokens": max_tokens, "dataset_path": str(root / "clean" / "dataset.jsonl"),
    }
    (root / "manifests" / "extraction_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "manifests" / "corpus_manifest.json").write_text(json.dumps({
        "schema_version": "educational-corpus-card-v1",
        "clean_token_count": total_tokens,
        "documents": len(dataset),
        "sources": sorted({row["source_id"] for row in dataset}),
        "licenses": sorted({row["license"] for row in dataset}),
        "benchmark_policy": "exact, normalized and fuzzy matches are reserved outside training",
        "limitations": ["token count is a word-count proxy until the frozen PQode tokenizer is wired", "source-level licenses do not replace title/file evidence"],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "extraction_qa.md").write_text(
        "# Extraction QA\n\n"
        f"- Extracted documents: {len(extracted)}\n- Clean documents: {len(clean)}\n"
        f"- Benchmark-reserved documents: {len(reserve)}\n- Clean token proxy: {total_tokens}\n"
        "- Equation signal and extraction format are stored per document.\n",
        encoding="utf-8",
    )
    (reports / "dedup_report.md").write_text(
        "# Deduplication report\n\n"
        f"- Canonical clean documents: {len(dataset)}\n"
        "- Normalized/near duplicates and budget rejects remain in extracted/documents.jsonl with reasons.\n",
        encoding="utf-8",
    )
    return summary
