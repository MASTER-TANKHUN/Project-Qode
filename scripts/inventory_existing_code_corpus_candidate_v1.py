"""Offline inventory for the existing code payloads.

This pass is deliberately acquisition-free.  It never fetches, clones, or
updates a repository.  Git inspection is run with GIT_NO_LAZY_FETCH=1 so a
promisor repository cannot silently obtain missing blobs from the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\swe_gym_license_audit\repos")
OUT_ROOT = Path(r"D:\PQode\M2Data\manifests\CODE_CORPUS_CANDIDATE_V1")
CODE_NET_SUPPLY = Path(r"D:\PQode\M2Data\manifests\m2_code_codenet_semantic_supply_v2.json")
CODE_NET_ADMISSION = Path(r"D:\PQode\M2Data\manifests\m2_code_codenet_admission_report.json")
CODE_NET_MANIFEST = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\manifests\codenet.acquisition.json"
)
APPS_MANIFEST = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\manifests\apps.acquisition.json"
)
CONTESTS_MANIFEST = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\manifests\codecontests.acquisition.json"
)
RUNBUGRUN_MANIFEST = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\runbugrun\v2\acquisition-manifest.json"
)
SWE_GYM_MANIFEST = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\swe_gym_safe_yield\acquisition-manifest.json"
)
DEDUP_DB = Path(
    r"D:\PQode\M2Data\manifests\m2_codenet_protected_scan_v4\global_normalized_code_dedup.sqlite3"
)

TARGET_LANGUAGES = ["C++", "Python", "C", "Java", "C#", "Rust", "Go", "JavaScript"]

# These commits are the first locally discoverable commit objects found by the
# previous offline fsck pass.  They are not fetched refs; each is verified
# again below before being used as evidence.
REPO_COMMITS = {
    "bokeh_bokeh.git": "ca55dcb3d7e7c84de42363c860225d40cd864ec3",
    "conan-io_conan.git": "a3d2fbcefe1cbdff55efb085d7c177c3d1e32dc8",
    "dask_dask.git": "7ace31f93ddc0b879f14bb54755b9f547bf60188d",
    "facebookresearch_hydra.git": "2f0edb7f7fdf5261afeb6367487c6625a9fba05b",
    "getmoto_moto.git": "98ad497eb4de25943ceadabe7c2c5c73cc810e27",
    "iterative_dvc.git": "ec92cc14d13d273634cc6a5af9ac392be5e0f115",
    "modin-project_modin.git": "9fa326f6fd53eb0e3192b3eca72382a6388117fe",
    "pandas-dev_pandas.git": "ab8541ce51b70a8be728e8a15d78f7a5f82b62de",
    "Project-MONAI_MONAI.git": "a052c4435a088a1e87f2d41279822109edbd59fd",
    "pydantic_pydantic.git": "e58134b876a340863ea417f6c7967c9ed14ec03b",
}

EXCLUDED_COMPONENTS = {
    ".git",
    ".hg",
    ".svn",
    "vendor",
    "vendors",
    "third_party",
    "third-party",
    "generated",
    "build",
    "dist",
    "node_modules",
    "__pycache__",
    ".cache",
    "cache",
    "caches",
}
BINARY_EXTENSIONS = {
    ".7z",
    ".a",
    ".avi",
    ".bin",
    ".class",
    ".dll",
    ".dylib",
    ".exe",
    ".gif",
    ".gz",
    ".ico",
    ".jar",
    ".jpeg",
    ".jpg",
    ".lib",
    ".mov",
    ".mp3",
    ".mp4",
    ".npy",
    ".o",
    ".pdf",
    ".png",
    ".so",
    ".tar",
    ".tgz",
    ".wasm",
    ".wav",
    ".webp",
    ".whl",
    ".xz",
    ".zip",
}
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
SOURCE_EXTENSIONS = set(LANGUAGE_BY_EXTENSION)
SECONDARY_EXTENSIONS = {
    ".cfg",
    ".cmake",
    ".ini",
    ".json",
    ".md",
    ".rst",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


def run_git(git_dir: Path, args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", f"--git-dir={git_dir}", *args],
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_tree_entries(git_dir: Path, commit: str) -> list[dict[str, Any]]:
    proc = run_git(git_dir, ["ls-tree", "-r", "-l", commit])
    entries: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        match = re.match(r"^\d+\s+blob\s+([0-9a-f]{40})\s+([^\t]+)\t(.*)$", line)
        if not match:
            continue
        reported = match.group(2)
        entries.append(
            {
                "oid": match.group(1),
                "reported_size": int(reported) if reported.isdigit() else None,
                "path": match.group(3),
            }
        )
    return entries


def local_blob_status(git_dir: Path, oids: Iterable[str]) -> dict[str, int]:
    unique_oids = list(dict.fromkeys(oids))
    if not unique_oids:
        return {"present": 0, "missing": 0, "present_bytes": 0, "present_oids": []}
    proc = run_git(git_dir, ["cat-file", "--batch-check"], input_text="\n".join(unique_oids) + "\n")
    present = 0
    missing = 0
    present_bytes = 0
    present_oids: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "blob":
            present += 1
            present_bytes += int(parts[2])
            present_oids.append(parts[0])
        elif len(parts) >= 2 and parts[1] == "missing":
            missing += 1
    return {"present": present, "missing": missing, "present_bytes": present_bytes, "present_oids": present_oids}


def object_type_counts(git_dir: Path) -> dict[str, int]:
    proc = run_git(git_dir, ["cat-file", "--batch-all-objects", "--batch-check"])
    counts: Counter[str] = Counter()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            counts[parts[1]] += 1
    return dict(counts)


def blob_bytes(git_dir: Path, oid: str) -> bytes | None:
    proc = run_git(git_dir, ["cat-file", "blob", oid])
    if proc.returncode != 0:
        return None
    return proc.stdout.encode("utf-8", errors="surrogateescape")


def language_for(path: str) -> str | None:
    return LANGUAGE_BY_EXTENSION.get(Path(path).suffix.lower())


def path_disposition(path: str) -> str:
    parts = {part.lower() for part in Path(path).parts}
    lower = path.lower()
    if parts & EXCLUDED_COMPONENTS:
        return "EXCLUDED_VENDOR_GENERATED_BUILD_CACHE"
    if Path(path).name.lower().endswith(".min.js"):
        return "EXCLUDED_MINIFIED"
    if Path(path).suffix.lower() in BINARY_EXTENSIONS:
        return "EXCLUDED_BINARY"
    if any(token in lower for token in ("/test/", "/tests/", "/fixture", "/fixtures/", "/example", "/examples/")):
        return "SECONDARY_TEST_EXAMPLE"
    if Path(path).name.lower() in {"makefile", "dockerfile", "jenkinsfile"} or Path(path).suffix.lower() in SECONDARY_EXTENSIONS:
        return "SECONDARY_CONFIG_BUILD_DOC"
    if language_for(path):
        return "PRIMARY_SOURCE"
    return "IGNORED_NON_TARGET_SOURCE"


def repo_inventory(repo_name: str, commit: str) -> dict[str, Any]:
    git_dir = REPO_ROOT / repo_name
    remote = run_git(git_dir, ["config", "--get", "remote.origin.url"]).stdout.strip()
    filter_spec = run_git(git_dir, ["config", "--get", "remote.origin.partialclonefilter"]).stdout.strip() or None
    commit_check = run_git(git_dir, ["cat-file", "-e", f"{commit}^{{commit}}"])
    commit_ok = commit_check.returncode == 0
    commit_meta = run_git(git_dir, ["show", "-s", "--format=%H%x09%ct%x09%P%x09%s", commit]).stdout.strip()
    entries = git_tree_entries(git_dir, commit) if commit_ok else []
    status = local_blob_status(git_dir, [entry["oid"] for entry in entries])
    license_paths = [
        entry["path"]
        for entry in entries
        if re.search(r"(^|/)(license|copying|notice)(\.|$)", entry["path"], re.IGNORECASE)
    ][:20]
    pack_dir = git_dir / "objects" / "pack"
    pack_bytes = sum(path.stat().st_size for path in pack_dir.glob("*") if path.is_file())
    object_counts = object_type_counts(git_dir)
    complete = commit_ok and status["missing"] == 0 and bool(entries)
    license_oids = {entry["oid"] for entry in entries if entry["path"] in license_paths}
    license_present = bool(license_oids & set(status["present_oids"]))
    return {
        "repo": repo_name,
        "remote_origin": remote,
        "partial_clone_filter": filter_spec,
        "candidate_commit_sha": commit,
        "commit_object_present": commit_ok,
        "commit_metadata": commit_meta,
        "tree_entries": len(entries),
        "unique_blob_objects": len(set(entry["oid"] for entry in entries)),
        "local_blob_objects_present": status["present"],
        "local_blob_objects_missing": status["missing"],
        "local_present_blob_bytes": status["present_bytes"],
        "object_pack_bytes": pack_bytes,
        "object_type_counts": object_counts,
        "license_paths": license_paths,
        "license_status": "LICENSE_BLOB_READABLE" if license_paths and complete else (
            "LICENSE_BLOB_PRESENT_REPO_INCOMPLETE" if license_present else (
                "LICENSE_PATH_PRESENT_BLOB_MISSING" if license_paths else "LICENSE_PATH_NOT_FOUND_IN_TREE"
            )
        ),
        "materialization_status": "MATERIALIZED_ELIGIBLE" if complete else "BLOCKED_NO_COMPLETE_LOCAL_COMMIT",
        "general_train_candidate_bytes": 0,
        "source_file_manifest_rows": 0,
        "note": "No network fetch attempted; promisor/partial repositories are not treated as complete source corpora.",
    }


def payload_inventory() -> list[dict[str, Any]]:
    codenet = read_json(CODE_NET_MANIFEST)
    apps = read_json(APPS_MANIFEST)
    contests = read_json(CONTESTS_MANIFEST)
    runbugrun = read_json(RUNBUGRUN_MANIFEST)
    swe_gym = read_json(SWE_GYM_MANIFEST)
    supply = read_json(CODE_NET_SUPPLY)
    admission = read_json(CODE_NET_ADMISSION)
    apps_objects = {item["name"]: item for item in apps["objects"]}
    contests_by_split: Counter[str] = Counter()
    contests_bytes_by_split: Counter[str] = Counter()
    for item in contests["objects"]:
        split = "train" if "train" in item["name"] else "valid" if "valid" in item["name"] else "test"
        contests_by_split[split] += 1
        contests_bytes_by_split[split] += int(item["size"])
    return [
        {
            "source": "Project_CodeNet",
            "layer": "TRAIN_CANDIDATE",
            "specialization": "competitive_programming_gate_d_only",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\payload\codenet\Project_CodeNet.tar.gz",
            "raw_bytes": int(codenet["size"]),
            "raw_sha256": admission.get("archive_sha256"),
            "license_status": admission.get("dataset_license", "LICENSE_NOT_RECORDED"),
            "provenance": {"upstream_revision": codenet.get("upstream_revision"), "release": codenet.get("release")},
            "split_semantics": {"train_problem_groups": supply["eligible_problem_groups"]["TRAIN"], "holdout_problem_groups": supply["eligible_problem_groups"]["HOLDOUT"]},
            "post_policy_target_language_train_bytes_proxy": supply["eligible_submission_supply_proxy"]["target_language_train_bytes"],
            "post_filter_estimate": "23,012,913 bytes proxy before accepted-status and submission dedup; admitted bytes 0",
            "status": admission["status"],
            "note": "Do not rescan or mutate frozen CodeNet manifests; this is a Gate-D specialized candidate, not general pretraining supply.",
        },
        {
            "source": "CodeContests",
            "layer": "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN",
            "specialization": "competitive_programming_benchmark",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\payload\codecontests",
            "raw_bytes": int(contests["total_size"]),
            "raw_sha256": None,
            "license_status": "NOT_CLAIMED_SEPARATE_RIGHTS_REVIEW",
            "provenance": {"upstream_revision": contests.get("upstream_revision"), "bucket": contests.get("bucket")},
            "split_semantics": {"file_counts": dict(contests_by_split), "bytes": dict(contests_bytes_by_split)},
            "status": "RAW_LOCAL_SPLITS_PRESENT_SEPARATE_ADMISSION_REQUIRED",
            "note": "Train/valid/test are not interchangeable; test remains evaluation-protected until a separate policy closes.",
        },
        {
            "source": "APPS",
            "layer": "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN",
            "specialization": "competitive_programming_benchmark",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition\payload\apps",
            "raw_bytes": int(apps["total_size"]),
            "raw_sha256": None,
            "license_status": "NOT_CLAIMED_SEPARATE_RIGHTS_REVIEW",
            "provenance": {"repository": apps.get("repository"), "revision": apps.get("revision")},
            "split_semantics": {"train_bytes": int(apps_objects["train.jsonl"]["size"]), "test_bytes": int(apps_objects["test.jsonl"]["size"])},
            "status": "RAW_LOCAL_SPLITS_PRESENT_SEPARATE_ADMISSION_REQUIRED",
            "note": "Benchmark/problem data; do not use test split or benchmark statements to silently fill general-code quota.",
        },
        {
            "source": "RunBugRun",
            "layer": "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN",
            "specialization": "bug_repair_execution",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\runbugrun\v2\runbugrun.sql.lrz",
            "raw_bytes": int(runbugrun["expected_size_bytes"]),
            "raw_sha256": runbugrun["sha256"],
            "license_status": "NOT_CLAIMED_SEPARATE_RIGHTS_REVIEW",
            "provenance": {"release_commit": runbugrun["release_commit"], "source_url": runbugrun["source_url"]},
            "split_semantics": "not unpacked by acquisition policy",
            "status": runbugrun["status"],
            "note": "Keep for future repair/execution view; not general source-code accounting.",
        },
        {
            "source": "SWE-Gym",
            "layer": "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN",
            "specialization": "software_engineering_task_repair",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\swe_gym_safe_yield\payload\data\train-00000-of-00001.parquet",
            "raw_bytes": int(swe_gym["expected_size_bytes"]),
            "raw_sha256": swe_gym["sha256"],
            "license_status": "NOT_CLAIMED_SEPARATE_RIGHTS_REVIEW",
            "provenance": {"repository": swe_gym["repository"], "revision": swe_gym["revision"]},
            "split_semantics": "bounded safe-yield train artifact; restricted/task fields require a separate view contract",
            "status": swe_gym["status"],
            "note": "Task/repair corpus, not a general repository source corpus.",
        },
        {
            "source": "Protected evaluation caches",
            "layer": "PROTECTED_OR_EVAL_ONLY",
            "specialization": "evaluation_fingerprints",
            "general_pretraining_admissible": False,
            "payload_path": r"D:\PQode\M17Pilot\raw_cache\protected_eval_fingerprint_build",
            "raw_bytes": 107649787,
            "raw_sha256": None,
            "license_status": "EVAL_ONLY_NOT_TRAIN_LICENSE_GATE",
            "provenance": {"families": ["ARC", "BBH", "BigCodeBench", "DROP", "DS-1000", "GSM8K", "HellaSwag", "HumanEval", "LAMBADA", "MBPP", "MMLU", "MMLU-Pro", "PIQA"]},
            "split_semantics": "protected evaluation only",
            "status": "EVAL_ONLY",
            "note": "Never count toward training supply.",
        },
    ]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    repo_rows = [repo_inventory(name, commit) for name, commit in REPO_COMMITS.items()]
    write_json(OUT_ROOT / "github_repo_inventory_v1.json", repo_rows)
    with (OUT_ROOT / "github_source_file_manifest_v1.jsonl").open("w", encoding="utf-8") as handle:
        # No complete local commit exists in this pass.  Keep the file as an
        # explicit empty source-view manifest rather than implying raw packs
        # are already training documents.
        pass

    supply = read_json(CODE_NET_SUPPLY)
    repo_complete = [row for row in repo_rows if row["materialization_status"] == "MATERIALIZED_ELIGIBLE"]
    report = {
        "schema_version": "code-corpus-candidate-v1",
        "status": "EXISTING_CODE_CORPUS_INVENTORY_COMPLETE",
        "acquisition_policy": {"downloads": 0, "network_fetches": 0, "frozen_manifests_mutated": 0, "git_no_lazy_fetch": True},
        "layers": {
            "TRAIN_CANDIDATE": ["Project_CodeNet Gate-D specialized candidate", "GitHub repositories only if a complete local commit can be materialized"],
            "PROTECTED_OR_EVAL_ONLY": ["protected evaluation fingerprint caches", "benchmark test splits pending separate admission"],
            "DERIVED_SPECIALIZED_NOT_GENERAL_PRETRAIN": ["CodeContests", "APPS", "RunBugRun", "SWE-Gym", "CodeNet raw archive outside its Gate-D view", "GitHub partial object stores until materialized"],
        },
        "payload_inventory": payload_inventory(),
        "github_repositories": {
            "repo_count": len(repo_rows),
            "complete_local_commits": len(repo_complete),
            "materialized_source_view": False,
            "general_train_candidate_bytes": 0,
            "by_repository": {row["repo"]: {"object_pack_bytes": row["object_pack_bytes"], "materialization_status": row["materialization_status"], "candidate_commit_sha": row["candidate_commit_sha"], "license_status": row["license_status"]} for row in repo_rows},
            "reason": "All ten repositories are partial/promisor stores; nine have no local blobs at the selected commit and MONAI has only a tiny partial blob subset. No complete offline source view exists.",
        },
        "general_train_candidate": {
            "usable_bytes": 0,
            "files": 0,
            "repos": 0,
            "by_language": {language: {"bytes": 0, "files": 0} for language in TARGET_LANGUAGES},
            "by_repository": {},
            "license_status": "NO_GENERAL_SOURCE_FILES_MATERIALIZED",
            "post_filter_estimate": 0,
            "post_dedup_estimate": "NOT_CLAIMED; no complete source view was available",
        },
        "gate_d": {
            "target_bytes": 700_000_000,
            "general_source_code_supply_bytes": 0,
            "codenet_target_language_train_proxy_bytes": supply["eligible_submission_supply_proxy"]["target_language_train_bytes"],
            "codenet_status": "CODENET_GATE_D_SUPPLY_INSUFFICIENT",
            "supply": "INSUFFICIENT",
            "reason": "The only measured CodeNet Gate-D proxy is 23,012,913 bytes before accepted-status and frozen submission dedup; GitHub source files cannot be materialized offline.",
        },
        "m2_pretraining": {
            "diversity": "NEED_SOURCE_EXPANSION",
            "reason": "No general repository source bytes were available locally; remaining payloads are benchmark, bug/repair, SWE-task, or protected-eval specialized data.",
            "missing_languages_or_domains": {"languages": TARGET_LANGUAGES, "domains": ["general high-quality repositories", "complete GitHub source views", "license-readable pinned commits"]},
        },
        "dedup_diagnostics": {
            "general_source_exact_duplicate_files_observed": 0,
            "general_source_exact_duplicate_bytes_observed": 0,
            "likely_vendored_or_mirrored_duplication": "NOT_MEASURED; source blobs are not locally complete",
            "existing_codenet_normalized_dedup_db": {"path": str(DEDUP_DB), "unique_hash_rows": 12284754, "used_to_claim_general_post_dedup_supply": False},
            "note": "The existing CodeNet dedup database remains evidence/infrastructure; this pass does not mutate or reinterpret frozen v1 manifests.",
        },
        "artifacts": {
            "github_repo_inventory": str(OUT_ROOT / "github_repo_inventory_v1.json"),
            "github_source_file_manifest": str(OUT_ROOT / "github_source_file_manifest_v1.jsonl"),
            "report": str(OUT_ROOT / "code_corpus_candidate_v1_report.json"),
        },
    }
    write_json(OUT_ROOT / "code_corpus_candidate_v1_report.json", report)
    print(json.dumps({
        "status": report["status"],
        "github_repos": len(repo_rows),
        "complete_local_commits": len(repo_complete),
        "general_train_candidate_bytes": report["general_train_candidate"]["usable_bytes"],
        "gate_d_supply": report["gate_d"]["supply"],
        "m2_pretraining_diversity": report["m2_pretraining"]["diversity"],
    }, indent=2))


if __name__ == "__main__":
    main()
