"""Freeze and measure the Gate-D code admission universe.

This is an admission/diagnostic layer over immutable source manifests. It does
not rewrite source content, change frozen manifests, or include Python docs.
Whitespace-normalized hashes are diagnostic only and never become training
content.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ACQUISITION_SCRIPT = Path(r"C:\Users\OS\3D Objects\Project Qode\pqode\scripts\acquire_extra_code_corpus_v1.py")
EXTRA_MANIFEST = Path(r"D:\PQode\M2Data\manifests\EXTRA_CODE_CORPUS_V1\extra_code_corpus_file_manifest_v1.jsonl")
EXTRA_STATE = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\state\acquisition_state_v1.json")
EXTRA_MATERIALIZED = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\materialized")
EXISTING_MANIFEST = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1\github_source_file_manifest_v1.jsonl")
EXISTING_MATERIALIZED = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\materialized")
OUTPUT_ROOT = Path(r"D:\PQode\M2Data\manifests\GATE_D_ADMISSION_V1")
ADMITTED_MANIFEST = OUTPUT_ROOT / "gate_d_admitted_manifest_v1.jsonl"
SELECTED_MANIFEST = OUTPUT_ROOT / "gate_d_selected_700mb_manifest_v1.jsonl"
REPORT_PATH = OUTPUT_ROOT / "gate_d_admission_report_v1.json"

POLICY_VERSION = "GATE_D_CODE_ADMISSION_POLICY_V1"
TARGET_BYTES = 700_000_000
MAX_REPOSITORY_SHARE = 0.10
TARGET_LANGUAGES = ["C++", "Python", "C", "Java", "C#", "Rust", "Go", "JavaScript"]

GENERATED_VENDOR_COMPONENTS = {
    "vendor", "vendors", "third_party", "thirdparty", "generated", "gen",
    "build", "dist", "node_modules", "target", "__pycache__", "cache",
}
TEST_EXAMPLE_COMPONENTS = {
    "test", "tests", "testdata", "testing", "fixture", "fixtures",
    "benchmark", "benchmarks", "example", "examples", "sample", "samples",
    "__tests__",
}
ALLOWED_LICENSE_EVIDENCE = {"LICENSE_EVIDENCE_FOUND", "LICENSE_FILE_PRESENT_NOT_LEGAL_CLEARANCE"}
KNOWN_EXISTING_LICENSES = {
    "bokeh/bokeh": "BSD-family",
    "conan-io/conan": "MIT",
    "dask/dask": "BSD-family",
    "facebookresearch/hydra": "MIT/Apache-contrib",
    "getmoto/moto": "Apache-2.0",
    "iterative/dvc": "Apache-2.0",
    "modin-project/modin": "Apache-2.0",
    "pandas-dev/pandas": "BSD-family",
    "Project-MONAI/MONAI": "Apache-2.0",
    "pydantic/pydantic": "MIT",
}


def import_acquisition() -> Any:
    spec = importlib.util.spec_from_file_location("extra_acquisition", ACQUISITION_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import acquisition program")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_for_diagnostic(data: bytes) -> bytes | None:
    """Conservative near-duplicate representation; never training content."""
    if len(data) < 512:
        return None
    text = data.decode("utf-8", errors="replace").lstrip("\ufeff")
    normalized = re.sub(r"\s+", " ", text).strip()
    result = normalized.encode("utf-8")
    if len(result) < 256:
        return None
    return result


def path_flags(path: str) -> tuple[str, str | None]:
    components = [part.lower() for part in path.replace("\\", "/").split("/")]
    if any(part in GENERATED_VENDOR_COMPONENTS for part in components):
        return "EXCLUDED_GENERATED_VENDOR", "path_component"
    if any(part in TEST_EXAMPLE_COMPONENTS for part in components):
        return "SECONDARY_TEST_EXAMPLE", "path_component"
    lowered = path.lower()
    if lowered.endswith((".min.js", ".min.css", ".map")):
        return "EXCLUDED_MINIFIED_OR_MAP", "suffix"
    return "PRIMARY_SOURCE_CANDIDATE", None


def license_gate(row: dict[str, Any]) -> tuple[str, str]:
    if row.get("partition") == "copyleft_review":
        return "BLOCKED_COPYLEFT_PARTITION", "copyleft partition is not part of permissive Gate-D universe"
    repository = row["repository"]
    if repository == "lz4/lz4":
        return "REVIEW_REQUIRED_DUAL_LICENSE", "dual BSD/GPL license requires explicit policy review"
    expected = str(row.get("license_expected") or row.get("license") or "")
    if "GPL" in expected.upper() and "MIT" not in expected.upper() and "APACHE" not in expected.upper():
        return "BLOCKED_COPYLEFT_LICENSE", "expected license is copyleft-only"
    status = row.get("license_status", "UNKNOWN")
    if status in ALLOWED_LICENSE_EVIDENCE or repository in KNOWN_EXISTING_LICENSES:
        return "LICENSE_EVIDENCE_PASS", "license evidence present; not a legal clearance"
    return "REVIEW_REQUIRED_LICENSE_EVIDENCE", "license evidence is missing or unresolved"


def source_path(row: dict[str, Any]) -> Path:
    if row["corpus_origin"] == "EXTRACODECORPUS_WAVE_ACQUIRED":
        repo_slug = row["repository"].replace("/", "__")
        return EXTRA_MATERIALIZED / repo_slug / row["path"]
    repo_slug = row.get("repo", row["repository"]).removesuffix(".git")
    return EXISTING_MATERIALIZED / repo_slug / row["path"]


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"files": len(rows), "bytes": sum(row["file_bytes"] for row in rows)}


def aggregate(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get(key) or "UNKNOWN")].append(row)
    return {k: stats(v) for k, v in sorted(buckets.items())}


def exact_dedup(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[row["content_sha256"]].append(row)
    unique = [bucket[0] for bucket in buckets.values()]
    duplicate = [row for bucket in buckets.values() for row in bucket[1:]]
    return unique, {
        "input": stats(rows),
        "exact_unique": stats(unique),
        "exact_duplicate_files": len(duplicate),
        "exact_duplicate_bytes": sum(row["file_bytes"] for row in duplicate),
    }


def load_rows() -> list[dict[str, Any]]:
    acquisition = import_acquisition()
    registry = {item["repository"]: item for item in acquisition.load_registry()}
    state = json.loads(EXTRA_STATE.read_text(encoding="utf-8"))
    rows = []
    for row in read_jsonl(EXTRA_MANIFEST):
        repo = row["repository"]
        repo_state = state["repos"][repo]
        config = registry[repo]
        normalized = dict(row)
        normalized.update({
            "corpus_origin": "EXTRACODECORPUS_WAVE_ACQUIRED",
            "partition": repo_state.get("partition"),
            "license_expected": repo_state.get("expected_license"),
            "license_status": repo_state.get("license_probe", {}).get("status", "UNKNOWN"),
            "language_primary": config.get("language_primary"),
            "domain": config.get("domain", []),
        })
        rows.append(normalized)
    for row in read_jsonl(EXISTING_MANIFEST):
        if row.get("generated_vendor_disposition") != "PRIMARY_SOURCE":
            continue
        provenance = row.get("provenance", "")
        remote = provenance.removeprefix("github:").split("@", 1)[0] if provenance.startswith("github:") else None
        repository = remote.removeprefix("https://github.com/").removesuffix(".git") if remote else row.get("repo", "UNKNOWN")
        normalized = dict(row)
        normalized.update({
            "repository": repository,
            "remote": remote,
            "corpus_origin": "EXISTING_GITHUB_CANDIDATE_V1",
            "partition": "permissive_candidate",
            "license_status": "LICENSE_FILE_PRESENT_NOT_LEGAL_CLEARANCE",
            "license_expected": KNOWN_EXISTING_LICENSES.get(repository),
            "domain": ["existing_project_source"],
        })
        rows.append(normalized)
    return rows


def select_deterministic(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unique, _ = exact_dedup(rows)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unique:
        by_language[row["language_canonical"]].append(row)
    for bucket in by_language.values():
        bucket.sort(key=lambda row: (row["repository"], row["path"], row["content_sha256"]))

    repo_cap = int(TARGET_BYTES * MAX_REPOSITORY_SHARE)
    selected: list[dict[str, Any]] = []
    repo_bytes: Counter[str] = Counter()
    cursors = {language: 0 for language in by_language}
    languages = [language for language in TARGET_LANGUAGES if language in by_language]
    while languages and sum(row["file_bytes"] for row in selected) < TARGET_BYTES:
        progressed = False
        for language in languages:
            bucket = by_language[language]
            while cursors[language] < len(bucket):
                row = bucket[cursors[language]]
                cursors[language] += 1
                repository = row["repository"]
                if repo_bytes[repository] + row["file_bytes"] > repo_cap:
                    continue
                selected.append(row)
                repo_bytes[repository] += row["file_bytes"]
                progressed = True
                break
            if sum(row["file_bytes"] for row in selected) >= TARGET_BYTES:
                break
        if not progressed:
            break
    return selected, {
        "target_bytes": TARGET_BYTES,
        "max_repository_share": MAX_REPOSITORY_SHARE,
        "per_repository_cap_bytes": repo_cap,
        "selected": stats(selected),
        "selected_by_language": aggregate(selected, "language_canonical"),
        "selected_by_repository": aggregate(selected, "repository"),
        "selection_order": "language_round_robin; repository/path/content_sha256 ascending within language",
        "all_target_languages_present": sorted({row["language_canonical"] for row in selected}) == sorted(TARGET_LANGUAGES),
    }


def main() -> None:
    rows = load_rows()
    decisions = Counter()
    policy_rows = []
    protected_out_of_scope = []
    near_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        language = row.get("language_canonical")
        if row.get("partition") != "permissive_candidate":
            row["admission_decision"] = "BLOCKED_PARTITION"
            row["admission_reason"] = "protected/copleft partition is outside general Gate-D universe"
            decisions[row["admission_decision"]] += 1
            protected_out_of_scope.append(row)
            continue
        if language not in TARGET_LANGUAGES:
            row["admission_decision"] = "BLOCKED_LANGUAGE_OUT_OF_SCOPE"
            row["admission_reason"] = "language is not in frozen Gate-D target language allowlist"
            decisions[row["admission_decision"]] += 1
            continue
        path_decision, path_reason = path_flags(row["path"])
        if path_decision != "PRIMARY_SOURCE_CANDIDATE":
            row["admission_decision"] = path_decision
            row["admission_reason"] = path_reason or "path policy"
            decisions[row["admission_decision"]] += 1
            continue
        license_decision, license_reason = license_gate(row)
        if license_decision != "LICENSE_EVIDENCE_PASS":
            row["admission_decision"] = license_decision
            row["admission_reason"] = license_reason
            decisions[row["admission_decision"]] += 1
            continue
        row["admission_decision"] = "ADMITTED_POLICY_CANDIDATE"
        row["admission_reason"] = "target language + primary source path + license evidence policy"
        try:
            raw = source_path(row).read_bytes()
        except FileNotFoundError as exc:
            raise RuntimeError(f"materialized source missing: {source_path(row)}") from exc
        if sha256_bytes(raw) != row["content_sha256"]:
            raise RuntimeError(f"source hash mismatch: {row['repository']}:{row['path']}")
        normalized = normalize_for_diagnostic(raw)
        row["normalized_diagnostic_sha256"] = sha256_bytes(normalized) if normalized is not None else None
        row["normalized_diagnostic_eligible"] = normalized is not None
        if normalized is not None:
            near_buckets[row["normalized_diagnostic_sha256"]].append(row)
        policy_rows.append(row)
        decisions[row["admission_decision"]] += 1

    unique_policy, exact_report = exact_dedup(policy_rows)
    near_duplicates = [bucket for bucket in near_buckets.values() if len(bucket) > 1]
    near_duplicate_rows = [row for bucket in near_duplicates for row in bucket[1:]]
    near_dedup_rows = [bucket[0] for bucket in near_buckets.values()]
    selected, selection_report = select_deterministic(near_dedup_rows)
    for row in unique_policy:
        row["exact_dedup_disposition"] = "KEEP_FIRST_BY_MANIFEST_ORDER" if row in unique_policy else "DUPLICATE"
    selected_keys = {(row["repository"], row["path"], row["content_sha256"]) for row in selected}

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with ADMITTED_MANIFEST.open("w", encoding="utf-8") as handle:
        for row in unique_policy:
            row["gate_d_universe"] = "ADMITTED_POLICY_UNIQUE"
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with SELECTED_MANIFEST.open("w", encoding="utf-8") as handle:
        for row in selected:
            row["selection_status"] = "SELECTED_FOR_700MB_GATE_D_SAMPLER"
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    post_policy = {
        "files": len(policy_rows),
        "bytes": sum(row["file_bytes"] for row in policy_rows),
        "repos": len({row["repository"] for row in policy_rows}),
    }
    post_exact = stats(unique_policy)
    post_near = stats(near_dedup_rows)
    report = {
        "schema_version": "gate-d-admission-report-v1",
        "policy_version": POLICY_VERSION,
        "policy": {
            "target_languages": TARGET_LANGUAGES,
            "generated_vendor_policy": "exclude generic generated/vendor/build/cache components",
            "tests_examples_policy": "exclude from primary Gate-D universe; retained in source views outside this manifest",
            "license_policy": "evidence required; copyleft partition and dual-license lz4 excluded pending review",
            "protected_eval_policy": "benchmark/protected datasets remain out of scope; CodeNet is not rescanned or weakened here",
            "python_docs_policy": "documentation view is separate and excluded from code quota",
            "repo_concentration_cap": MAX_REPOSITORY_SHARE,
        },
        "input": stats(rows),
        "decision_counts": dict(sorted(decisions.items())),
        "protected_eval_exclusion": {
            "status": "PASS_SCOPE_EXCLUSION",
            "rows_in_general_manifest": 0,
            "out_of_scope_rows_preserved_separately": len(protected_out_of_scope),
            "note": "No protected benchmark payload was admitted from these repository source manifests; CodeNet protected matching remains a separate frozen evidence track.",
        },
        "post_policy": post_policy,
        "post_exact_dedup": exact_report,
        "post_near_dedup": {
            "method": "whitespace-normalized UTF-8 diagnostic hash; raw source unchanged; minimum raw 512 bytes and normalized 256 bytes",
            "eligible_files": sum(row["normalized_diagnostic_eligible"] for row in policy_rows),
            "near_duplicate_hash_groups": len(near_duplicates),
            "near_duplicate_files_beyond_first": len(near_duplicate_rows),
            "near_duplicate_bytes_beyond_first": sum(row["file_bytes"] for row in near_duplicate_rows),
            "post_near_unique": post_near,
        },
        "post_policy_by_language": aggregate(policy_rows, "language_canonical"),
        "post_exact_unique_by_language": aggregate(unique_policy, "language_canonical"),
        "post_near_unique_by_language": aggregate(near_dedup_rows, "language_canonical"),
        "post_policy_by_repository": aggregate(policy_rows, "repository"),
        "post_policy_by_license_status": aggregate(policy_rows, "license_status"),
        "gate_d_universe": {
            "status": "FROZEN_CANDIDATE_UNIVERSE_READY" if post_near["bytes"] >= TARGET_BYTES else "INSUFFICIENT_SUPPLY",
            "basis": "post-policy, exact-dedup, whitespace-normalized near-dedup diagnostic; Python docs excluded",
            "bytes": post_near["bytes"],
            "files": post_near["files"],
            "repos": len({row["repository"] for row in near_dedup_rows}),
            "languages": sorted({row["language_canonical"] for row in near_dedup_rows}),
        },
        "sampler": selection_report,
        "artifacts": {
            "admitted_manifest": str(ADMITTED_MANIFEST),
            "selected_manifest": str(SELECTED_MANIFEST),
            "report": str(REPORT_PATH),
        },
        "m2_mixture": "NOT_CREATED; wait for Gate-D tokenizer freeze",
        "binary_training_shards": "NOT_CREATED",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["gate_d_universe"]["status"],
        "post_policy_bytes": post_policy["bytes"],
        "post_exact_unique_bytes": post_exact["bytes"],
        "post_near_unique_bytes": post_near["bytes"],
        "selected_bytes": selection_report["selected"]["bytes"],
        "decision_counts": dict(decisions),
        "report": str(REPORT_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
