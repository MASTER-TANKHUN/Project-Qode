"""Build a curated developer-fundamentals view from the pinned Python docs.

No network access is used here. Files are copied byte-for-byte from the
already acquired official CPython Doc source view. The view targets the docs
developers commonly use for syntax, semantics, standard-library behavior,
and practical Python programming patterns.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


RAW_ROOT = Path(r"D:\PQode\M2Data\work\PYTHON_DOCS_CORPUS_V1\materialized_source")
RAW_MANIFEST = Path(r"D:\PQode\M2Data\manifests\PYTHON_DOCS_CORPUS_V1\python_docs_file_manifest_v1.jsonl")
VIEW_ROOT = Path(r"D:\PQode\M2Data\work\PYTHON_DOCS_CORPUS_V1\developer_fundamentals_source")
VIEW_MANIFEST = Path(r"D:\PQode\M2Data\manifests\PYTHON_DOCS_CORPUS_V1\python_developer_fundamentals_manifest_v1.jsonl")
VIEW_REPORT = Path(r"D:\PQode\M2Data\manifests\PYTHON_DOCS_CORPUS_V1\python_developer_fundamentals_report_v1.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category(path: str) -> str | None:
    normalized = path.replace("\\", "/")
    if normalized == "Doc/glossary.rst":
        return "glossary"
    if normalized == "Doc/contents.rst":
        return "contents"
    if normalized == "Doc/faq/programming.rst":
        return "programming_faq"
    for prefix, label in (
        ("Doc/tutorial", "tutorial_syntax"),
        ("Doc/reference", "language_reference_semantics"),
        ("Doc/library", "standard_library"),
        ("Doc/howto", "howto_practical_patterns"),
        ("Doc/using", "using_python"),
    ):
        if normalized == prefix + ".rst" or normalized.startswith(prefix + "/"):
            return label
    return None


def safe_copy(source: Path, destination: Path) -> None:
    source_root = RAW_ROOT.resolve()
    resolved_source = source.resolve()
    if source_root not in resolved_source.parents:
        raise RuntimeError(f"source escaped raw root: {resolved_source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    if not RAW_ROOT.exists() or not RAW_MANIFEST.exists():
        raise SystemExit("pinned Python docs source view is missing; run acquire_python_docs_corpus_v1.py first")
    if VIEW_ROOT.exists():
        view_root = VIEW_ROOT.resolve()
        owned_root = RAW_ROOT.parent.resolve()
        if view_root == owned_root or owned_root not in view_root.parents:
            raise SystemExit(f"refusing to remove view outside owned root: {view_root}")
        shutil.rmtree(VIEW_ROOT)

    records = []
    for line in RAW_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw_record = json.loads(line)
        label = category(raw_record["path"])
        if label is None:
            continue
        source = RAW_ROOT / raw_record["path"]
        if not source.is_file():
            raise RuntimeError(f"manifest source file missing: {source}")
        destination = VIEW_ROOT / raw_record["path"]
        safe_copy(source, destination)
        copied_sha = sha256_file(destination)
        if copied_sha != raw_record["content_sha256"]:
            raise RuntimeError(f"byte/hash mismatch after copy: {raw_record['path']}")
        record = dict(raw_record)
        record.update({
            "view": "PYTHON_DEVELOPER_FUNDAMENTALS_SOURCE_V1",
            "view_category": label,
            "source_view_transform": "BYTE_EXACT_COPY",
            "admission_status": "CANDIDATE_ONLY_NOT_ADMITTED",
        })
        records.append(record)

    VIEW_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    VIEW_MANIFEST.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    by_category = {}
    for record in records:
        item = by_category.setdefault(record["view_category"], {"files": 0, "bytes": 0})
        item["files"] += 1
        item["bytes"] += record["file_bytes"]
    report = {
        "schema_version": "python-developer-fundamentals-view-v1",
        "view": "PYTHON_DEVELOPER_FUNDAMENTALS_SOURCE_V1",
        "source_manifest": str(RAW_MANIFEST),
        "materialized_path": str(VIEW_ROOT),
        "document_unit": "one exact CPython documentation source file",
        "included_categories": [
            "tutorial_syntax",
            "language_reference_semantics",
            "standard_library",
            "howto_practical_patterns",
            "using_python",
            "programming_faq",
            "glossary",
            "contents",
        ],
        "transform": "BYTE_EXACT_COPY; no RST stripping or rewriting",
        "training_admission": "NOT_ADMITTED",
        "files": len(records),
        "bytes": sum(record["file_bytes"] for record in records),
        "by_category": by_category,
        "raw_mutation": 0,
        "manifest": str(VIEW_MANIFEST),
    }
    VIEW_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "files": report["files"], "bytes": report["bytes"], "report": str(VIEW_REPORT)}, indent=2))


if __name__ == "__main__":
    main()
