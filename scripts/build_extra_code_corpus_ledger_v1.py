"""Build an evidence-backed ledger for acquired ExtraCodeCorpus source views."""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ACQUISITION_SCRIPT = Path(r"C:\Users\OS\3D Objects\Project Qode\pqode\scripts\acquire_extra_code_corpus_v1.py")
EXTRA_MANIFEST = Path(r"D:\PQode\M2Data\manifests\EXTRA_CODE_CORPUS_V1\extra_code_corpus_file_manifest_v1.jsonl")
EXTRA_STATE = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\state\acquisition_state_v1.json")
EXISTING_MANIFEST = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1\github_source_file_manifest_v1.jsonl")
EXISTING_REPORT = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1\code_corpus_candidate_v1_report.json")
PYTHON_DOC_REPORT = Path(r"D:\PQode\M2Data\manifests\PYTHON_DOCS_CORPUS_V1\python_developer_fundamentals_report_v1.json")
OUTPUT = Path(r"D:\PQode\M2Data\manifests\EXTRA_CODE_CORPUS_V1\extra_code_corpus_ledger_v1.json")

TARGET_LANGUAGES = ["C++", "Python", "C", "Java", "C#", "Rust", "Go", "JavaScript"]


def load_acquisition_module() -> Any:
    spec = importlib.util.spec_from_file_location("extra_acquisition", ACQUISITION_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import acquisition program")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stats(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    return {"files": len(rows), "bytes": sum(row["file_bytes"] for row in rows)}


def by_key(rows: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get(key) or "UNKNOWN")].append(row)
    return {name: stats(bucket) for name, bucket in sorted(buckets.items())}


def exact_dedup(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_hash[row["content_sha256"]].append(row)
    unique_rows = [bucket[0] for bucket in by_hash.values()]
    duplicate_rows = [row for bucket in by_hash.values() for row in bucket[1:]]
    cross_repo = [bucket for bucket in by_hash.values() if len({row["repository"] for row in bucket}) > 1]
    return {
        "input": stats(rows),
        "exact_unique": stats(unique_rows),
        "exact_duplicate_files": len(duplicate_rows),
        "exact_duplicate_bytes": sum(row["file_bytes"] for row in duplicate_rows),
        "cross_repository_duplicate_hashes": len(cross_repo),
        "cross_repository_duplicate_bytes_beyond_first": sum(sum(row["file_bytes"] for row in bucket[1:]) for bucket in cross_repo),
    }


def concentration(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped = by_key(rows, key)
    total = sum(item["bytes"] for item in grouped.values())
    ordered = sorted(grouped.items(), key=lambda item: item[1]["bytes"], reverse=True)
    if not ordered or total == 0:
        return {"largest": None, "largest_share": 0.0, "by_key": grouped}
    name, item = ordered[0]
    return {"largest": name, "largest_share": item["bytes"] / total, "by_key": grouped}


def main() -> None:
    acquisition = load_acquisition_module()
    registry = {item["repository"]: item for item in acquisition.load_registry()}
    state = json.loads(EXTRA_STATE.read_text(encoding="utf-8"))
    extra_rows = read_jsonl(EXTRA_MANIFEST)
    existing_rows = [
        row for row in read_jsonl(EXISTING_MANIFEST)
        if row.get("generated_vendor_disposition") == "PRIMARY_SOURCE"
    ]

    normalized_extra = []
    for row in extra_rows:
        state_row = state["repos"].get(row["repository"], {})
        repo_config = registry[row["repository"]]
        normalized = dict(row)
        normalized.update({
            "corpus_origin": "EXTRACODECORPUS_WAVE_ACQUIRED",
            "partition": state_row.get("partition", "UNKNOWN"),
            "language_primary": repo_config.get("language_primary"),
            "domain": repo_config.get("domain", []),
            "license_status": state_row.get("license_probe", {}).get("status", "UNKNOWN"),
            "license_expected": state_row.get("expected_license", row.get("license_expected")),
        })
        normalized_extra.append(normalized)

    normalized_existing = []
    for row in existing_rows:
        normalized = dict(row)
        provenance = row.get("provenance", "")
        remote = provenance.removeprefix("github:").split("@", 1)[0] if provenance.startswith("github:") else None
        repository = remote.removeprefix("https://github.com/").removesuffix(".git") if remote else row.get("repo", "UNKNOWN")
        normalized.update({
            "repository": repository,
            "remote": remote,
            "corpus_origin": "EXISTING_GITHUB_CANDIDATE_V1",
            "partition": "permissive_candidate",
            "domain": ["existing_project_source"],
            "license_status": "LICENSE_FILE_PRESENT_NOT_LEGAL_CLEARANCE",
        })
        normalized_existing.append(normalized)

    all_rows = normalized_existing + normalized_extra
    general_rows = [row for row in all_rows if row["partition"] == "permissive_candidate"]
    copyleft_rows = [row for row in normalized_extra if row["partition"] == "copyleft_review"]

    repo_ledger = {}
    for repository, repo_rows in sorted({
        repo: [row for row in all_rows if row["repository"] == repo]
        for repo in {row["repository"] for row in all_rows}
    }.items()):
        config = registry.get(repository, {})
        repo_state = state["repos"].get(repository, {})
        repo_ledger[repository] = {
            "partition": repo_rows[0]["partition"],
            "remote": repo_rows[0].get("remote") or repo_rows[0].get("provenance", "").split("@")[0].removeprefix("github:"),
            "commit_sha": repo_rows[0].get("commit_sha"),
            "tree_sha": repo_rows[0].get("tree_sha"),
            "language_primary": config.get("language_primary"),
            "domain": config.get("domain", ["existing_project_source"]),
            "license_expected": repo_state.get("expected_license", repo_rows[0].get("license_expected")),
            "license_status": repo_rows[0].get("license_status"),
            "candidate": stats(repo_rows),
            "by_language": by_key(repo_rows, "language_canonical"),
            "raw_mutation": repo_state.get("raw_mutation", 0),
        }

    exact_general = exact_dedup(general_rows)
    exact_all = exact_dedup(all_rows)
    by_language_general = by_key(general_rows, "language_canonical")
    missing_languages = [language for language in TARGET_LANGUAGES if by_language_general.get(language, {}).get("bytes", 0) == 0]
    general_unique_bytes = exact_general["exact_unique"]["bytes"]
    docs = json.loads(PYTHON_DOC_REPORT.read_text(encoding="utf-8")) if PYTHON_DOC_REPORT.exists() else None

    report = {
        "schema_version": "extra-code-corpus-ledger-v1",
        "status": "EXISTING_CODE_CORPUS_INVENTORY_COMPLETE",
        "source_manifests": {
            "extra_code": str(EXTRA_MANIFEST),
            "existing_github": str(EXISTING_MANIFEST),
            "python_developer_fundamentals": str(PYTHON_DOC_REPORT),
        },
        "acquisition": {
            "extra_registry_repositories": len(registry),
            "extra_materialized_repositories": sum(row.get("status") == "FETCHED_AND_MATERIALIZED" for row in state["repos"].values()),
            "extra_manifest_rows": len(extra_rows),
            "raw_mutation_rows": sum(row.get("raw_mutation", 0) for row in state["repos"].values()),
            "lz4_registry_reconciled": "lz4/lz4" in registry,
        },
        "layers": {
            "TRAIN_CANDIDATE": {
                "status": "CANDIDATE_ONLY_NOT_ADMITTED",
                "scope": "existing permissive GitHub source views plus ExtraCodeCorpus permissive candidate partition",
                "repositories": sorted({row["repository"] for row in general_rows}),
                "stats": stats(general_rows),
            },
            "PROTECTED_OR_EVAL_ONLY": {
                "status": "SEPARATE_FROM_THIS_GENERAL_SOURCE_LEDGER",
                "sources": ["CodeNet protected/eval semantics", "benchmark evaluation caches"],
            },
            "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN": {
                "status": "SEPARATE_FROM_THIS_GENERAL_SOURCE_LEDGER",
                "sources": ["CodeContests", "APPS", "RunBugRun", "SWE-Gym", "CodeNet non-Gate-D views"],
            },
            "COPYLEFT_REVIEW": {
                "status": "SEPARATE_PARTITION_NOT_IN_GENERAL_POOL",
                "repositories": sorted({row["repository"] for row in copyleft_rows}),
                "stats": stats(copyleft_rows),
            },
        },
        "general_train_candidate": {
            "post_filter": stats(general_rows),
            "post_exact_dedup": exact_general["exact_unique"],
            "by_language": by_language_general,
            "by_repository": concentration(general_rows, "repository"),
            "by_corpus_origin": by_key(general_rows, "corpus_origin"),
            "by_license_status": by_key(general_rows, "license_status"),
            "by_domain": {
                domain: stats([row for row in general_rows if domain in row.get("domain", [])])
                for domain in sorted({domain for row in general_rows for domain in row.get("domain", [])})
            },
        },
        "dedup_diagnostics": {
            "general_candidate": exact_general,
            "all_candidate_including_copyleft": exact_all,
            "normalized_dedup": "NOT_RUN; exact hashes only in this ledger",
        },
        "gate_d_700mb_supply": {
            "basis": "general candidate exact-unique source bytes; benchmark/specialized/copleft excluded",
            "bytes": general_unique_bytes,
            "threshold_bytes": 700000000,
            "status": "SUFFICIENT" if general_unique_bytes >= 700000000 else "INSUFFICIENT",
        },
        "m2_pretraining_diversity": {
            "status": "SUFFICIENT" if len(by_language_general) >= 2 and len({domain for row in general_rows for domain in row.get("domain", [])}) >= 3 else "NEED_SOURCE_EXPANSION",
            "languages_present": sorted(by_language_general),
            "domains_present": sorted({domain for row in general_rows for domain in row.get("domain", [])}),
            "missing_target_languages": missing_languages,
        },
        "concentration": {
            "largest_repository": concentration(general_rows, "repository")["largest"],
            "largest_repository_share": concentration(general_rows, "repository")["largest_share"],
            "largest_language": concentration(general_rows, "language_canonical")["largest"],
            "largest_language_share": concentration(general_rows, "language_canonical")["largest_share"],
        },
        "python_developer_fundamentals": {
            "status": "SEPARATE_DOCUMENT_CORPUS_SOURCE_VIEW",
            "files": docs.get("files") if docs else None,
            "bytes": docs.get("bytes") if docs else None,
            "categories": docs.get("by_category") if docs else None,
            "training_admission": "NOT_ADMITTED",
        },
        "repositories": repo_ledger,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "extra_repositories": report["acquisition"]["extra_materialized_repositories"],
        "general_candidate_bytes": report["general_train_candidate"]["post_filter"]["bytes"],
        "general_exact_unique_bytes": general_unique_bytes,
        "gate_d_700mb_supply": report["gate_d_700mb_supply"]["status"],
        "python_fundamentals_bytes": report["python_developer_fundamentals"]["bytes"],
        "output": str(OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
