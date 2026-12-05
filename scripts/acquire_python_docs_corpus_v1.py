"""Acquire the official Python documentation source as a pinned corpus.

This keeps Python documentation separate from the general source-code pool.
The source view preserves the exact reStructuredText/include/text payload at
one immutable CPython commit; a future training-view parser may strip markup
under a separately versioned contract.

Example:
    python acquire_python_docs_corpus_v1.py acquire
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REMOTE = "https://github.com/python/cpython.git"
REPOSITORY = "python/cpython"
EXPECTED_LICENSE = "PSF-2.0"
MANIFEST_MD = Path(r"C:\Users\OS\3D Objects\Project Qode\pqode\md for extra m2\ExtraCodeCorpus.md")
ROOT = Path(r"D:\PQode\M2Data\work\PYTHON_DOCS_CORPUS_V1")
REPO_DIR = ROOT / "repo_blob_filtered"
ARCHIVE_PATH = ROOT / "pinned_python_docs.tar"
MATERIALIZED_ROOT = ROOT / "materialized_source"
STATE_PATH = ROOT / "state" / "acquisition_state_v1.json"
REPORT_ROOT = Path(r"D:\PQode\M2Data\manifests\PYTHON_DOCS_CORPUS_V1")
REPORT_PATH = REPORT_ROOT / "python_docs_corpus_report_v1.json"
FILE_MANIFEST = REPORT_ROOT / "python_docs_file_manifest_v1.jsonl"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_git(args: list[str], *, cwd: Path | None = None, allow_network: bool = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if not allow_network:
        env["GIT_NO_LAZY_FETCH"] = "1"
    else:
        env.pop("GIT_NO_LAZY_FETCH", None)
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
        check=False,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_branch() -> str:
    proc = run_git(["ls-remote", "--symref", REMOTE, "HEAD"], allow_network=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    for line in proc.stdout.splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line.removeprefix("ref: refs/heads/").split("\t", 1)[0]
    raise RuntimeError("could not resolve python/cpython default branch")


def safe_remove(path: Path, owned_root: Path) -> None:
    root = owned_root.resolve()
    target = path.resolve()
    if target == root or root not in target.parents:
        raise RuntimeError(f"refusing to remove path outside owned root: {target}")
    if path.exists():
        shutil.rmtree(path)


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


def is_doc_payload(path: str) -> bool:
    normalized = path.replace("\\", "/")
    if not normalized.startswith("Doc/"):
        return False
    return normalized.lower().endswith((".rst", ".inc", ".txt"))


def section_for(path: str) -> str:
    parts = path.split("/")
    return parts[1] if len(parts) > 2 else "top_level"


def license_evidence(repo_dir: Path, commit: str) -> dict[str, Any]:
    candidates = ["LICENSE", "LICENSE.txt", "Doc/license.rst"]
    rows = []
    for path in candidates:
        proc = run_git(["-C", str(repo_dir), "show", f"{commit}:{path}"], allow_network=True)
        if proc.returncode != 0:
            continue
        raw = proc.stdout.encode("utf-8", errors="surrogateescape")
        upper = raw[:200_000].decode("utf-8", errors="replace").upper()
        if "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" in upper or "PSF LICENSE" in upper:
            evidence = "PSF-2.0-EVIDENCE"
        else:
            evidence = "LICENSE_TEXT_UNCLASSIFIED"
        rows.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "evidence": evidence})
    return {"status": "LICENSE_EVIDENCE_FOUND" if rows else "LICENSE_PATH_UNREADABLE", "files": rows}


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"schema_version": "python-docs-corpus-acquisition-v1", "status": "NOT_STARTED"}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def acquire() -> dict[str, Any]:
    state = load_state()
    if state.get("status") == "FETCHED_AND_MATERIALIZED":
        return state

    ROOT.mkdir(parents=True, exist_ok=True)
    branch = state.get("branch") or default_branch()
    row: dict[str, Any] = {
        "repository": REPOSITORY,
        "remote": REMOTE,
        "requested_branch": branch,
        "expected_license": EXPECTED_LICENSE,
        "source_policy": "Doc/**/*.rst, Doc/**/*.inc, Doc/**/*.txt; exact source view",
        "document_unit": "one documentation source file",
        "training_view": "NOT_CREATED; RST/include parsing is a separate future contract",
        "acquisition_timestamp": now_utc(),
        "status": "STARTED",
    }
    if not REPO_DIR.exists():
        clone = subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", "--no-tags", "--depth=1", "--single-branch", "--branch", branch, REMOTE, str(REPO_DIR)],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            env={k: v for k, v in os.environ.items() if k != "GIT_NO_LAZY_FETCH"} | {"GIT_TERMINAL_PROMPT": "0"},
            check=False,
        )
        if clone.returncode != 0:
            row.update({"status": "CLONE_FAILED", "stderr": clone.stderr[-4000:]})
            save_state(row)
            raise RuntimeError(row["stderr"])

    commit_proc = run_git(["-C", str(REPO_DIR), "rev-parse", "HEAD"], allow_network=False)
    if commit_proc.returncode != 0:
        raise RuntimeError(commit_proc.stderr[-2000:])
    commit = commit_proc.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"non-immutable CPython revision: {commit}")
    meta = run_git(["-C", str(REPO_DIR), "show", "-s", "--format=%H%x09%T%x09%cI", commit], allow_network=False)
    if meta.returncode != 0:
        raise RuntimeError(meta.stderr[-2000:])
    _, tree_sha, commit_timestamp = meta.stdout.strip().split("\t")
    paths_proc = run_git(["-C", str(REPO_DIR), "ls-tree", "-r", "--name-only", commit, "Doc"], allow_network=False)
    if paths_proc.returncode != 0:
        raise RuntimeError(paths_proc.stderr[-2000:])
    doc_paths = [path for path in paths_proc.stdout.splitlines() if is_doc_payload(path)]
    license_info = license_evidence(REPO_DIR, commit)
    row.update({
        "branch": branch,
        "commit_sha": commit,
        "tree_sha": tree_sha,
        "commit_timestamp": commit_timestamp,
        "doc_path_count": len(doc_paths),
        "license_probe": license_info,
        "status": "PROBED_PINNED_TREE_LICENSE",
    })
    save_state(row)

    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE_PATH.open("wb") as handle:
        archive_proc = subprocess.run(
            ["git", "-C", str(REPO_DIR), "archive", "--format=tar", commit, "--", "Doc"],
            stdout=handle,
            stderr=subprocess.PIPE,
            env={k: v for k, v in os.environ.items() if k != "GIT_NO_LAZY_FETCH"} | {"GIT_TERMINAL_PROMPT": "0"},
            check=False,
        )
    if archive_proc.returncode != 0:
        row.update({"status": "ARCHIVE_FAILED", "stderr": archive_proc.stderr.decode("utf-8", "replace")[-4000:]})
        save_state(row)
        raise RuntimeError(row["stderr"])

    if MATERIALIZED_ROOT.exists():
        safe_remove(MATERIALIZED_ROOT, ROOT)
    file_count = safe_extract(ARCHIVE_PATH, MATERIALIZED_ROOT)
    records = []
    for path in sorted(MATERIALIZED_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(MATERIALIZED_ROOT).as_posix()
        if not is_doc_payload(rel):
            continue
        record = {
            "repository": REPOSITORY,
            "remote": REMOTE,
            "commit_sha": commit,
            "tree_sha": tree_sha,
            "commit_timestamp": commit_timestamp,
            "acquisition_timestamp": now_utc(),
            "license_expected": EXPECTED_LICENSE,
            "license_probe": license_info,
            "path": rel,
            "section": section_for(rel),
            "file_bytes": path.stat().st_size,
            "content_sha256": sha256_file(path),
            "document_id": f"python-docs:{commit}:{rel}",
            "content_semantics": "EXACT_RST_SOURCE_VIEW",
            "admission_status": "CANDIDATE_ONLY_NOT_ADMITTED",
        }
        records.append(record)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with FILE_MANIFEST.open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    total_bytes = sum(record["file_bytes"] for record in records)
    row.update({
        "status": "FETCHED_AND_MATERIALIZED",
        "archive_path": str(ARCHIVE_PATH),
        "archive_sha256": sha256_file(ARCHIVE_PATH),
        "archive_bytes": ARCHIVE_PATH.stat().st_size,
        "materialized_path": str(MATERIALIZED_ROOT),
        "materialized_file_count": file_count,
        "doc_file_count": len(records),
        "doc_bytes": total_bytes,
        "raw_mutation": 0,
        "file_manifest": str(FILE_MANIFEST),
    })
    save_state(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["probe", "acquire"])
    args = parser.parse_args()
    if args.command == "probe":
        # The full acquisition path intentionally performs the probe first and
        # persists it in the checkpoint before fetching documentation blobs.
        print(json.dumps({"status": "USE_ACQUIRE_FOR_PINNED_PROBE_AND_FETCH", "state": str(STATE_PATH)}, indent=2))
        return
    row = acquire()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "schema_version": "python-docs-corpus-report-v1",
        "generated_at": now_utc(),
        "source": {"repository": REPOSITORY, "remote": REMOTE, "path": "Doc/"},
        "read_contract": {
            "document_unit": "one .rst/.inc/.txt source file",
            "content": "exact source payload; no markup stripping in source view",
            "future_training_view": "separate versioned RST materialization contract",
        },
        "result": row,
    }, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": row["status"], "commit_sha": row.get("commit_sha"), "doc_file_count": row.get("doc_file_count"), "doc_bytes": row.get("doc_bytes"), "state": str(STATE_PATH)}, indent=2))


if __name__ == "__main__":
    main()
