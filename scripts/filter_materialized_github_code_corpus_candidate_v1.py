"""Filter/hash the pinned GitHub source views for CODE_CORPUS_CANDIDATE_V1.

All transforms in this script are accounting diagnostics.  The primary source
bytes are copied byte-for-byte from the materialized tree; no formatter,
comment stripper, AST rewrite, or identifier normalization is applied.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


FETCH_REPORT = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\github_fetch_materialization_report_v1.json")
MANIFEST_PATH = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1\github_source_file_manifest_v1.jsonl")
REPORT_PATH = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1\code_corpus_candidate_v1_report.json")

TARGET_LANGUAGES = ["C++", "Python", "C", "Java", "C#", "Rust", "Go", "JavaScript"]
LANGUAGE_BY_EXTENSION = {
    ".c": "C",
    ".cc": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".h": "C",
    ".hh": "C++",
    ".hpp": "C++",
    ".hxx": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".java": "Java",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".py": "Python",
    ".pyi": "Python",
    ".rs": "Rust",
}
RAW_LANGUAGE_BY_EXTENSION = {**LANGUAGE_BY_EXTENSION, ".ts": "TypeScript", ".tsx": "TypeScript"}
SECONDARY_EXTENSIONS = {".cfg", ".cmake", ".ini", ".json", ".md", ".rst", ".toml", ".txt", ".xml", ".yaml", ".yml"}
BINARY_EXTENSIONS = {
    ".7z", ".a", ".avi", ".bin", ".class", ".dll", ".dylib", ".exe", ".gif", ".gz", ".ico", ".jar",
    ".jpeg", ".jpg", ".lib", ".mov", ".mp3", ".mp4", ".npy", ".o", ".pdf", ".png", ".so", ".tar",
    ".tgz", ".wasm", ".wav", ".webp", ".whl", ".xz", ".zip",
}
EXCLUDED_COMPONENTS = {
    ".git", ".hg", ".svn", "vendor", "vendors", "third_party", "third-party", "generated", "build", "dist",
    "node_modules", "__pycache__", ".cache", "cache", "caches",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_probe(path: Path) -> tuple[bool, bytes]:
    with path.open("rb") as handle:
        probe = handle.read(128 * 1024)
    return b"\x00" not in probe, probe


def license_evidence(repo_root: Path) -> dict[str, Any]:
    candidates = [path for path in repo_root.rglob("*") if path.is_file() and re.search(r"(^|/)(license|copying|notice)(\.|$)", path.as_posix(), re.I)]
    if not candidates:
        return {"status": "LICENSE_FILE_NOT_FOUND", "paths": [], "evidence_sha256": []}
    records = []
    for path in candidates[:20]:
        raw = path.read_bytes()
        sample = raw[:200_000].decode("utf-8", errors="replace")
        upper = sample.upper()
        if "APACHE LICENSE" in upper and "VERSION 2.0" in upper:
            label = "Apache-2.0-EVIDENCE"
        elif "MIT LICENSE" in upper or "PERMISSION IS HEREBY GRANTED" in upper:
            label = "MIT-EVIDENCE"
        elif "BSD" in upper and "REDISTRIBUTION" in upper:
            label = "BSD-FAMILY-EVIDENCE"
        elif "MOZILLA PUBLIC LICENSE" in upper:
            label = "MPL-EVIDENCE"
        else:
            label = "LICENSE_FILE_PRESENT_UNCLASSIFIED"
        records.append({"path": path.relative_to(repo_root).as_posix(), "evidence_sha256": hashlib.sha256(raw).hexdigest(), "evidence_label": label})
    return {"status": "LICENSE_FILE_PRESENT_NOT_LEGAL_CLEARANCE", "paths": records}


def disposition(path: Path, root: Path, text: bool, probe: bytes) -> tuple[str, str | None, str | None]:
    rel = path.relative_to(root).as_posix()
    parts = {part.lower() for part in Path(rel).parts}
    suffix = path.suffix.lower()
    lower = rel.lower()
    if parts & EXCLUDED_COMPONENTS:
        return "EXCLUDED_VENDOR_GENERATED_BUILD_CACHE", RAW_LANGUAGE_BY_EXTENSION.get(suffix), None
    if suffix in BINARY_EXTENSIONS or not text:
        return "EXCLUDED_BINARY_OR_DATA_DUMP", RAW_LANGUAGE_BY_EXTENSION.get(suffix), None
    if path.name.lower().endswith(".min.js"):
        return "EXCLUDED_MINIFIED", RAW_LANGUAGE_BY_EXTENSION.get(suffix), None
    if any(token in lower for token in ("/test/", "/tests/", "/fixture", "/fixtures/", "/example", "/examples/")):
        return "SECONDARY_TEST_EXAMPLE", RAW_LANGUAGE_BY_EXTENSION.get(suffix), LANGUAGE_BY_EXTENSION.get(suffix)
    if path.name.lower() in {"makefile", "dockerfile", "jenkinsfile"} or suffix in SECONDARY_EXTENSIONS:
        return "SECONDARY_CONFIG_BUILD_DOC", RAW_LANGUAGE_BY_EXTENSION.get(suffix), LANGUAGE_BY_EXTENSION.get(suffix)
    if suffix in LANGUAGE_BY_EXTENSION:
        return "PRIMARY_SOURCE", LANGUAGE_BY_EXTENSION[suffix], LANGUAGE_BY_EXTENSION[suffix]
    return "IGNORED_NON_TARGET_SOURCE", RAW_LANGUAGE_BY_EXTENSION.get(suffix), None


def whitespace_normalized_hash(raw: bytes) -> str:
    # Diagnostic-only identity.  This is not materialized training content.
    normalized = re.sub(rb"\s+", b" ", raw.replace(b"\r\n", b"\n")).strip()
    return hashlib.sha256(normalized).hexdigest()


def main() -> None:
    fetch = json.loads(FETCH_REPORT.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    repo_summary: dict[str, dict[str, Any]] = {}
    language_summary: dict[str, dict[str, int]] = {language: {"bytes": 0, "files": 0} for language in TARGET_LANGUAGES}
    primary_hashes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    normalized_hashes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    disposition_counts: Counter[str] = Counter()

    with MANIFEST_PATH.open("w", encoding="utf-8") as manifest:
        for fetch_row in fetch["rows"]:
            if fetch_row["status"] != "FETCHED_AND_MATERIALIZED":
                continue
            repo_name = fetch_row["repo"]
            repo_root = Path(fetch_row["materialized_path"])
            evidence = license_evidence(repo_root)
            repo_primary_bytes = 0
            repo_primary_files = 0
            repo_secondary_bytes = 0
            repo_secondary_files = 0
            repo_excluded_bytes = 0
            repo_excluded_files = 0
            for path in sorted(repo_root.rglob("*")):
                if not path.is_file():
                    continue
                raw_bytes = path.read_bytes()
                text, probe = text_probe(path)
                disp, language_raw, language_canonical = disposition(path, repo_root, text, probe)
                digest = hashlib.sha256(raw_bytes).hexdigest()
                normalized_digest = whitespace_normalized_hash(raw_bytes) if text and len(raw_bytes) <= 8 * 1024 * 1024 else None
                rel = path.relative_to(repo_root).as_posix()
                record = {
                    "repo": repo_name,
                    "commit_sha": fetch_row["commit_sha"],
                    "license": evidence["status"],
                    "license_evidence": evidence["paths"],
                    "path": rel,
                    "language_raw": language_raw,
                    "language_canonical": language_canonical,
                    "file_bytes": len(raw_bytes),
                    "content_sha256": digest,
                    "normalized_diagnostic_sha256": normalized_digest,
                    "source_revision": fetch_row["commit_sha"],
                    "provenance": f"github:{fetch_row['remote_origin']}@{fetch_row['commit_sha']}:{rel}",
                    "generated_vendor_disposition": disp,
                    "training_content_rewritten": False,
                    "admission_status": "CANDIDATE_ONLY_NOT_ADMITTED",
                }
                manifest.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                rows.append(record)
                disposition_counts[disp] += 1
                if disp == "PRIMARY_SOURCE" and language_canonical in TARGET_LANGUAGES:
                    repo_primary_bytes += len(raw_bytes)
                    repo_primary_files += 1
                    language_summary[language_canonical]["bytes"] += len(raw_bytes)
                    language_summary[language_canonical]["files"] += 1
                    primary_hashes[digest].append(record)
                    if normalized_digest:
                        normalized_hashes[normalized_digest].append(record)
                elif disp.startswith("SECONDARY"):
                    repo_secondary_bytes += len(raw_bytes)
                    repo_secondary_files += 1
                else:
                    repo_excluded_bytes += len(raw_bytes)
                    repo_excluded_files += 1
            repo_summary[repo_name] = {
                "commit_sha": fetch_row["commit_sha"],
                "remote_origin": fetch_row["remote_origin"],
                "license": evidence,
                "materialized_files": fetch_row["materialized_file_count"],
                "materialized_bytes": fetch_row["materialized_bytes"],
                "primary_source_files": repo_primary_files,
                "primary_source_bytes": repo_primary_bytes,
                "secondary_view_files": repo_secondary_files,
                "secondary_view_bytes": repo_secondary_bytes,
                "excluded_or_ignored_files": repo_excluded_files,
                "excluded_or_ignored_bytes": repo_excluded_bytes,
            }

    primary_bytes = sum(item["bytes"] for item in language_summary.values())
    primary_files = sum(item["files"] for item in language_summary.values())
    exact_groups = [items for items in primary_hashes.values() if len(items) > 1]
    exact_duplicate_files = sum(len(items) - 1 for items in exact_groups)
    exact_duplicate_bytes = sum(sum(item["file_bytes"] for item in items[1:]) for items in exact_groups)
    exact_unique_bytes = primary_bytes - exact_duplicate_bytes
    normalized_groups = [items for items in normalized_hashes.values() if len(items) > 1]
    normalized_duplicate_files = sum(len(items) - 1 for items in normalized_groups)
    normalized_duplicate_bytes = sum(sum(item["file_bytes"] for item in items[1:]) for items in normalized_groups)
    repo_bytes = {repo: data["primary_source_bytes"] for repo, data in repo_summary.items()}
    language_bytes = {language: data["bytes"] for language, data in language_summary.items()}
    largest_repo = max(repo_bytes.items(), key=lambda item: item[1], default=(None, 0))
    largest_language = max(language_bytes.items(), key=lambda item: item[1], default=(None, 0))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["status"] = "EXISTING_CODE_CORPUS_INVENTORY_COMPLETE"
    report["fetch_materialization"] = fetch
    report["layers"] = {
        "TRAIN_CANDIDATE": [
            "10 pinned GitHub source views after exact-commit materialization",
            "Project_CodeNet Gate-D specialized candidate remains separately gated",
        ],
        "PROTECTED_OR_EVAL_ONLY": [
            "protected evaluation fingerprint caches",
            "benchmark test splits pending separate admission",
        ],
        "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN": [
            "CodeContests",
            "APPS",
            "RunBugRun",
            "SWE-Gym",
            "CodeNet raw archive outside its Gate-D view",
        ],
    }
    report["github_repositories"] = {
        "repo_count": len(repo_summary),
        "complete_local_commits": len(repo_summary),
        "materialized_source_view": True,
        "general_train_candidate_bytes": primary_bytes,
        "by_repository": repo_summary,
        "reason": "All ten exact pinned commits were fetched through the existing promisor remotes and materialized locally; no floating ref was fetched.",
    }
    report["general_train_candidate"] = {
        "usable_bytes": primary_bytes,
        "files": primary_files,
        "repos": sum(value["primary_source_files"] > 0 for value in repo_summary.values()),
        "by_language": language_summary,
        "by_repository": repo_summary,
        "license_status": "LICENSE_EVIDENCE_RETAINED_NOT_LEGAL_CLEARANCE",
        "post_filter_estimate": primary_bytes,
        "post_dedup_estimate": exact_unique_bytes,
        "post_normalized_diagnostic_estimate": primary_bytes - normalized_duplicate_bytes,
    }
    report["concentration"] = {
        "largest_repo": {"repo": largest_repo[0], "bytes": largest_repo[1], "share": largest_repo[1] / primary_bytes if primary_bytes else 0.0},
        "largest_language": {"language": largest_language[0], "bytes": largest_language[1], "share": largest_language[1] / primary_bytes if primary_bytes else 0.0},
        "bytes_by_repository": repo_bytes,
        "bytes_by_language": language_bytes,
    }
    report["dedup_diagnostics"] = {
        "exact_duplicate_files": exact_duplicate_files,
        "exact_duplicate_bytes": exact_duplicate_bytes,
        "exact_unique_bytes_estimate": exact_unique_bytes,
        "whitespace_normalized_duplicate_files_diagnostic": normalized_duplicate_files,
        "whitespace_normalized_duplicate_bytes_diagnostic": normalized_duplicate_bytes,
        "likely_vendored_or_mirrored_duplication": "path-filtered and exact/whitespace-normalized diagnostics only; no training content rewrite",
        "disposition_counts": dict(disposition_counts),
    }
    report["gate_d"] = {
        **report.get("gate_d", {}),
        "general_source_code_supply_bytes": primary_bytes,
        "post_exact_dedup_general_source_bytes": exact_unique_bytes,
        "supply": "SUFFICIENT" if exact_unique_bytes >= 700_000_000 else "INSUFFICIENT",
        "reason": "General source-code view after path/language filtering and exact dedup.",
    }
    nonzero_languages = [language for language, values in language_summary.items() if values["bytes"] > 0]
    largest_language_share = largest_language[1] / primary_bytes if primary_bytes else 0.0
    m2_code_diversity_sufficient = (
        exact_unique_bytes >= 700_000_000
        and len(nonzero_languages) >= 4
        and largest_language_share <= 0.90
    )
    report["m2_pretraining"] = {
        **report.get("m2_pretraining", {}),
        "scope": "code-corpus-only readiness check; non-code M2 sources are not counted here",
        "diversity": "SUFFICIENT" if m2_code_diversity_sufficient else "NEED_SOURCE_EXPANSION",
        "missing_languages_or_domains": {
            "languages": [language for language, values in language_summary.items() if values["bytes"] == 0],
            "domains": ["non-code knowledge/educational mixture not measured by this code pass"],
        },
    }
    report["artifacts"]["github_source_file_manifest"] = str(MANIFEST_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "primary_source_bytes": primary_bytes,
        "primary_source_files": primary_files,
        "exact_unique_bytes": exact_unique_bytes,
        "gate_d": report["gate_d"]["supply"],
        "m2_pretraining": report["m2_pretraining"]["diversity"],
    }, indent=2))


if __name__ == "__main__":
    main()
