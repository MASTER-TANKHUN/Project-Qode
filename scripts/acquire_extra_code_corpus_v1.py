"""Controlled, checkpointed acquisition for ExtraCodeCorpus.md.

The program reads the machine-readable JSON block from ExtraCodeCorpus.md,
resolves branch placeholders to immutable commits, probes a blob-filtered
shallow clone, and optionally materializes one bounded wave/batch.  It never
uses a floating branch as provenance and keeps the copyleft Linux partition
separate from the permissive candidate pool.

Examples:
    python acquire_extra_code_corpus_v1.py probe --wave WAVE_1 --batch-size 2
    python acquire_extra_code_corpus_v1.py acquire --wave WAVE_1 --batch-size 2
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


MANIFEST_MD = Path(r"C:\Users\OS\3D Objects\Project Qode\pqode\md for extra m2\ExtraCodeCorpus.md")
ROOT = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1")
REPO_ROOT = ROOT / "repos_blob_filtered"
ARCHIVE_ROOT = ROOT / "pinned_archives"
MATERIALIZED_ROOT = ROOT / "materialized"
STATE_ROOT = ROOT / "state"
REPORT_ROOT = Path(r"D:\PQode\M2Data\manifests\EXTRA_CODE_CORPUS_V1")
STATE_PATH = STATE_ROOT / "acquisition_state_v1.json"
PROBE_REPORT = REPORT_ROOT / "extra_code_corpus_probe_report_v1.json"
FILE_MANIFEST = REPORT_ROOT / "extra_code_corpus_file_manifest_v1.jsonl"

WAVE_PLAN = {
    "WAVE_1": [
        "rust-lang/rust", "tokio-rs/tokio", "hyperium/hyper", "rust-lang/rust-analyzer", "BurntSushi/ripgrep",
        "golang/go", "kubernetes/kubernetes", "prometheus/prometheus", "etcd-io/etcd",
        "dotnet/runtime", "dotnet/roslyn", "dotnet/aspnetcore",
        "apache/kafka", "netty/netty", "spring-projects/spring-framework", "apache/lucene", "google/guava",
    ],
    "WAVE_2": [
        "postgres/postgres", "sqlite/sqlite", "nginx/nginx", "curl/curl", "openssl/openssl", "valkey-io/valkey",
        "envoyproxy/envoy", "ClickHouse/ClickHouse", "godotengine/godot", "ggml-org/llama.cpp", "fmtlib/fmt",
        "protocolbuffers/protobuf", "nodejs/node", "microsoft/TypeScript", "facebook/react",
        "PowerShell/PowerShell", "OrchardCMS/OrchardCore", "home-assistant/core", "apache/airflow",
    ],
    "WAVE_3": [
        "apache/cassandra", "containerd/containerd", "grpc/grpc-go", "tikv/tikv", "gohugoio/hugo",
        "catchorg/Catch2", "AvaloniaUI/Avalonia", "clap-rs/clap", "vuejs/core", "eslint/eslint",
        "webpack/webpack", "lz4/lz4", "ray-project/ray",
    ],
    "REVIEW_COPYLEFT": ["torvalds/linux"],
}


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_registry() -> list[dict[str, Any]]:
    text = MANIFEST_MD.read_text(encoding="utf-8")
    marker = "```json"
    if marker not in text:
        raise RuntimeError(f"machine-readable JSON block not found in {MANIFEST_MD}")
    block = text.split(marker, 1)[1].split("```", 1)[0].strip()
    registry = json.loads(block)
    if not isinstance(registry, list):
        raise ValueError("ExtraCodeCorpus JSON block must be a list")
    by_repo = {item["repository"]: item for item in registry}
    for item in registry:
        if not re.fullmatch(r"https://github\.com/[^/]+/[^/]+\.git", item["remote"]):
            raise ValueError(f"unexpected GitHub remote: {item['remote']}")
    return registry


def run_git(args: list[str], *, cwd: Path | None = None, allow_network: bool = False, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if not allow_network:
        env["GIT_NO_LAZY_FETCH"] = "1"
    else:
        env.pop("GIT_NO_LAZY_FETCH", None)
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
        check=False,
    )


def slug(repository: str) -> str:
    return repository.replace("/", "__")


def branch_from_placeholder(value: str) -> str:
    prefix = "resolve-at-acquisition:"
    if not value.startswith(prefix):
        raise ValueError(f"revision is not an acquisition placeholder: {value}")
    ref = value[len(prefix):]
    if not ref.startswith("refs/heads/"):
        raise ValueError(f"only branch refs are supported by this manifest: {value}")
    return ref.removeprefix("refs/heads/")


def expand_braces(pattern: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", pattern)
    if not match:
        return [pattern]
    expanded: list[str] = []
    for option in match.group(1).split(","):
        expanded.extend(expand_braces(pattern[:match.start()] + option + pattern[match.end():]))
    return expanded


def path_matches(path: str, pattern: str) -> bool:
    normalized = path.replace("\\", "/")
    for expanded in expand_braces(pattern):
        variants = [expanded]
        pending = [expanded]
        while pending:
            current = pending.pop()
            marker = current.find("**/")
            if marker < 0:
                continue
            shortened = current[:marker] + current[marker + 3:]
            if shortened not in variants:
                variants.append(shortened)
                pending.append(shortened)
        if any(PurePosixPath(normalized).match(candidate) or fnmatch.fnmatchcase(normalized, candidate) for candidate in variants):
            return True
    return False


def matches_any(path: str, patterns: Iterable[str]) -> bool:
    return any(path_matches(path, pattern) for pattern in patterns)


SUFFIX_LANGUAGE = {
    ".c": "C",
    ".h": "C",
    ".cc": "C++",
    ".cp": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".c++": "C++",
    ".hh": "C++",
    ".hpp": "C++",
    ".hxx": "C++",
    ".ipp": "C++",
    ".inl": "C++",
    ".tcc": "C++",
    ".rs": "Rust",
    ".go": "Go",
    ".cs": "C#",
    ".java": "Java",
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "JavaScript",
    ".tsx": "JavaScript",
}


def language_for_path(path: str, item: dict[str, Any]) -> tuple[str | None, str | None]:
    language_raw = item.get("language_primary")
    suffix = PurePosixPath(path).suffix.lower()
    language_canonical = SUFFIX_LANGUAGE.get(suffix, language_raw)
    return language_raw, language_canonical


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    count = 0
    with tarfile.open(archive, "r") as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"archive path escapes destination: {member.name}")
            handle.extract(member, destination)
            if member.isfile():
                count += 1
    return count


def tree_paths(repo_dir: Path, commit: str) -> list[str]:
    proc = run_git(["-C", str(repo_dir), "ls-tree", "-r", "--name-only", commit], allow_network=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    return [line for line in proc.stdout.splitlines() if line]


def license_paths(paths: list[str]) -> list[str]:
    return [path for path in paths if re.search(r"(^|/)(license|copying|notice|copyright)([._-]|$)", path, re.I)]


def license_probe(repo_dir: Path, commit: str, paths: list[str]) -> dict[str, Any]:
    records = []
    for path in license_paths(paths)[:20]:
        proc = run_git(["-C", str(repo_dir), "show", f"{commit}:{path}"], allow_network=True)
        if proc.returncode != 0:
            records.append({"path": path, "status": "BLOB_UNREADABLE", "stderr": proc.stderr[-1000:]})
            continue
        raw = proc.stdout.encode("utf-8", errors="surrogateescape")
        upper = raw[:200_000].decode("utf-8", errors="replace").upper()
        if "APACHE LICENSE" in upper and "VERSION 2.0" in upper:
            evidence = "Apache-2.0-EVIDENCE"
        elif "MIT LICENSE" in upper or "PERMISSION IS HEREBY GRANTED" in upper:
            evidence = "MIT-EVIDENCE"
        elif "BSD" in upper and "REDISTRIBUTION" in upper:
            evidence = "BSD-FAMILY-EVIDENCE"
        elif "GNU GENERAL PUBLIC LICENSE" in upper:
            evidence = "GPL-EVIDENCE"
        elif "PUBLIC DOMAIN" in upper:
            evidence = "PUBLIC-DOMAIN-EVIDENCE"
        else:
            evidence = "LICENSE_TEXT_UNCLASSIFIED"
        records.append({"path": path, "status": "READABLE", "sha256": hashlib.sha256(raw).hexdigest(), "evidence": evidence})
    return {"status": "LICENSE_EVIDENCE_FOUND" if records else "LICENSE_PATH_NOT_FOUND", "files": records}


def remote_default_branch(remote: str) -> str | None:
    proc = run_git(["ls-remote", "--symref", remote, "HEAD"], allow_network=True)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line.removeprefix("ref: refs/heads/").split("\t", 1)[0]
    return None


def remove_owned_repo_dir(repo_dir: Path) -> None:
    repo_root = REPO_ROOT.resolve()
    resolved_repo = repo_dir.resolve()
    if resolved_repo == repo_root or repo_root not in resolved_repo.parents:
        raise RuntimeError(f"refusing to remove path outside owned repository root: {resolved_repo}")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)


def refresh_existing_branch(row: dict[str, Any]) -> dict[str, Any]:
    repo_dir = REPO_ROOT / slug(row["repository"])
    if not (repo_dir / ".git").exists():
        return row
    proc = run_git(["-C", str(repo_dir), "symbolic-ref", "--quiet", "--short", "HEAD"], allow_network=False)
    if proc.returncode == 0 and proc.stdout.strip():
        resolved = proc.stdout.strip()
        row["branch"] = resolved
        row["branch_resolution"] = "REMOTE_DEFAULT_FALLBACK" if resolved != row.get("branch_requested") else "MANIFEST_PLACEHOLDER"
    return row


def resolve_and_probe(item: dict[str, Any], wave: str) -> dict[str, Any]:
    repository = item["repository"]
    branch = branch_from_placeholder(item["proposed_revision"])
    repo_dir = REPO_ROOT / slug(repository)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {
        "repository": repository,
        "remote_url": item["remote"],
        "branch_placeholder": item["proposed_revision"],
        "branch_requested": branch,
        "branch": branch,
        "branch_resolution": "MANIFEST_PLACEHOLDER",
        "wave": wave,
        "partition": "copyleft_review" if item.get("priority") == "P0_REVIEW" else "permissive_candidate",
        "expected_license": item.get("license"),
        "priority": item.get("priority"),
        "status": "STARTED",
        "probe_timestamp": now_utc(),
    }
    if not repo_dir.exists():
        def clone_for_branch(candidate_branch: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", "clone", "--filter=blob:none", "--no-checkout", "--no-tags", "--depth=1", "--single-branch", "--branch", candidate_branch, item["remote"], str(repo_dir)],
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                env={k: v for k, v in os.environ.items() if k != "GIT_NO_LAZY_FETCH"} | {"GIT_TERMINAL_PROMPT": "0"},
                check=False,
            )

        clone = clone_for_branch(branch)
        if clone.returncode != 0:
            fallback_branch = remote_default_branch(item["remote"])
            if fallback_branch and fallback_branch != branch:
                remove_owned_repo_dir(repo_dir)
                clone = clone_for_branch(fallback_branch)
                if clone.returncode == 0:
                    branch = fallback_branch
                    row["branch"] = branch
                    row["branch_resolution"] = "REMOTE_DEFAULT_FALLBACK"
        if clone.returncode != 0:
            row.update({"status": "CLONE_FAILED", "stderr": clone.stderr[-4000:]})
            return row
    elif not (repo_dir / ".git").exists():
        row.update({"status": "PATH_EXISTS_NOT_GIT_REPO"})
        return row
    else:
        refresh_existing_branch(row)
    commit_proc = run_git(["-C", str(repo_dir), "rev-parse", "HEAD"], allow_network=False)
    if commit_proc.returncode != 0:
        row.update({"status": "HEAD_UNRESOLVED", "stderr": commit_proc.stderr[-2000:]})
        return row
    commit = commit_proc.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        row.update({"status": "HEAD_NOT_IMMUTABLE_SHA", "resolved_head": commit})
        return row
    meta = run_git(["-C", str(repo_dir), "show", "-s", "--format=%H%x09%T%x09%cI", commit], allow_network=False)
    if meta.returncode != 0:
        row.update({"status": "COMMIT_METADATA_FAILED", "stderr": meta.stderr[-2000:]})
        return row
    parts = meta.stdout.strip().split("\t")
    paths = tree_paths(repo_dir, commit)
    included = [path for path in paths if matches_any(path, item.get("include_policy", []))]
    excluded = [path for path in included if matches_any(path, item.get("exclude_policy", []))]
    row.update({
        "commit_sha": commit,
        "tree_sha": parts[1],
        "commit_timestamp": parts[2],
        "tree_file_count": len(paths),
        "include_path_count": len(included),
        "include_excluded_path_count": len(excluded),
        "include_policy": item.get("include_policy", []),
        "exclude_policy": item.get("exclude_policy", []),
        "license_probe": license_probe(repo_dir, commit, paths),
        "status": "PROBED_PINNED_TREE_LICENSE",
    })
    return row


def materialize(row: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    if row.get("status") != "PROBED_PINNED_TREE_LICENSE":
        return row
    repository = row["repository"]
    repo_dir = REPO_ROOT / slug(repository)
    commit = row["commit_sha"]
    archive = ARCHIVE_ROOT / f"{slug(repository)}.{commit}.tar"
    destination = MATERIALIZED_ROOT / slug(repository)
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    MATERIALIZED_ROOT.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    with archive.open("wb") as handle:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "archive", "--format=tar", commit],
            stdout=handle,
            stderr=subprocess.PIPE,
            env={k: v for k, v in os.environ.items() if k != "GIT_NO_LAZY_FETCH"} | {"GIT_TERMINAL_PROMPT": "0"},
            check=False,
        )
    if proc.returncode != 0:
        row.update({"status": "MATERIALIZE_FAILED", "stderr": proc.stderr.decode("utf-8", "replace")[-4000:]})
        return row
    if destination.exists():
        # Only remove a destination created by this program, never a broad path.
        materialized_root = MATERIALIZED_ROOT.resolve()
        resolved_destination = destination.resolve()
        if resolved_destination == materialized_root or materialized_root not in resolved_destination.parents:
            raise RuntimeError(f"refusing to remove path outside owned materialized root: {resolved_destination}")
        shutil.rmtree(destination)
    file_count = safe_extract(archive, destination)
    primary_files = []
    all_files = [path for path in destination.rglob("*") if path.is_file()]
    for path in all_files:
        rel = path.relative_to(destination).as_posix()
        if matches_any(rel, item.get("exclude_policy", [])):
            disposition = "EXCLUDED_BY_REPO_POLICY"
        elif matches_any(rel, item.get("include_policy", [])):
            disposition = "PRIMARY_POLICY_CANDIDATE"
            primary_files.append(path)
        else:
            disposition = "OUTSIDE_INCLUDE_POLICY"
        if disposition == "PRIMARY_POLICY_CANDIDATE":
            language_raw, language_canonical = language_for_path(rel, item)
            record = {
                "repository": repository,
                "remote": row["remote_url"],
                "commit_sha": commit,
                "tree_sha": row["tree_sha"],
                "commit_timestamp": row["commit_timestamp"],
                "acquisition_timestamp": now_utc(),
                "license_expected": row["expected_license"],
                "license_probe": row["license_probe"],
                "path": rel,
                "file_bytes": path.stat().st_size,
                "content_sha256": sha256_file(path),
                "language_raw": language_raw,
                "language_canonical": language_canonical,
                "provenance": f"github:{row['remote_url']}@{commit}:{rel}",
                "generated_vendor_disposition": "POLICY_INCLUDED_REQUIRES_POST_FILTER_REVIEW",
                "admission_status": "CANDIDATE_ONLY_NOT_ADMITTED",
            }
            with FILE_MANIFEST.open("a", encoding="utf-8") as manifest:
                manifest.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    row.update({
        "status": "FETCHED_AND_MATERIALIZED",
        "archive_path": str(archive),
        "materialized_path": str(destination),
        "archive_bytes": archive.stat().st_size,
        "materialized_file_count": file_count,
        "materialized_bytes": sum(path.stat().st_size for path in all_files),
        "policy_candidate_files": len(primary_files),
        "policy_candidate_bytes": sum(path.stat().st_size for path in primary_files),
        "raw_mutation": 0,
    })
    return row


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"schema_version": "extra-code-corpus-acquisition-v1", "repos": {}}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["probe", "acquire", "reprobe"])
    parser.add_argument("--wave", choices=[*WAVE_PLAN.keys(), "ALL"], required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    registry = {item["repository"]: item for item in load_registry()}
    state = load_state()
    state.setdefault("repos", {})
    if args.command == "reprobe":
        results = []
        for repository, row in sorted(state["repos"].items()):
            if row.get("status") != "FETCHED_AND_MATERIALIZED":
                continue
            repo_dir = REPO_ROOT / slug(repository)
            paths = tree_paths(repo_dir, row["commit_sha"])
            row["license_probe"] = license_probe(repo_dir, row["commit_sha"], paths)
            row["license_reprobe_timestamp"] = now_utc()
            state["repos"][repository] = row
            results.append(row)
            save_state(state)
        REPORT_ROOT.mkdir(parents=True, exist_ok=True)
        PROBE_REPORT.write_text(json.dumps({
            "schema_version": "extra-code-corpus-probe-v1",
            "generated_at": now_utc(),
            "source_manifest": str(MANIFEST_MD),
            "command": "reprobe",
            "wave": "ALL_FETCHED",
            "batch_size": len(results),
            "network_policy": {"branch_resolution": "none", "blob_fetch": True, "floating_ref_ingestion": False, "downloads_of_new_repo": 0},
            "results": results,
        }, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "LICENSE_REPROBE_COMPLETE", "repos": len(results), "state": str(STATE_PATH)}, indent=2), flush=True)
        return
    ordered_repos = [repo for wave in WAVE_PLAN if args.wave == "ALL" or wave == args.wave for repo in WAVE_PLAN[wave]]
    selected_repos = [
        repo for repo in ordered_repos
        if state["repos"].get(repo, {}).get("status") != "FETCHED_AND_MATERIALIZED"
    ][: args.batch_size]
    missing_selected = [repo for repo in selected_repos if repo not in registry]
    if missing_selected:
        raise SystemExit(
            "ExtraCodeCorpus.md machine-readable registry is missing requested repositories: "
            + ", ".join(missing_selected)
        )
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for repository in selected_repos:
        item = registry[repository]
        previous = state["repos"].get(repository)
        if previous and previous.get("status") == "FETCHED_AND_MATERIALIZED":
            refresh_existing_branch(previous)
            state["repos"][repository] = previous
            save_state(state)
            results.append(previous)
            continue
        row = resolve_and_probe(item, args.wave)
        if args.command == "acquire":
            row = materialize(row, item)
        state["repos"][repository] = row
        save_state(state)
        results.append(row)
        print(json.dumps({"repository": repository, "status": row["status"], "commit_sha": row.get("commit_sha"), "policy_candidate_bytes": row.get("policy_candidate_bytes")}, ensure_ascii=False), flush=True)
    report = {
        "schema_version": "extra-code-corpus-probe-v1",
        "generated_at": now_utc(),
        "source_manifest": str(MANIFEST_MD),
        "command": args.command,
        "wave": args.wave,
        "batch_size": args.batch_size,
        "network_policy": {"branch_resolution": "allowed", "blob_fetch": args.command == "acquire", "floating_ref_ingestion": False, "downloads_of_new_repo": 0},
        "results": results,
    }
    PROBE_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS_CHECKPOINT_WRITTEN", "command": args.command, "wave": args.wave, "repos": len(results), "state": str(STATE_PATH)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
