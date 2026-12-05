#!/usr/bin/env python3
"""Materialize and audit only SWE-Gym candidate commits, authorities, and headers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import quote

import pyarrow.parquet as pq
import requests

from measure_m17_swe_gym_safe_yield import (
    ALLOWED_REPOSITORIES, BLOCKED_PATH, FROZEN_REVISION, FROZEN_SHA256,
    diff_paths, sha256_file, training_payload,
)

LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.txt", "COPYING.md", "NOTICE")
METADATA_NAMES = ("pyproject.toml", "setup.cfg", "package.json")
EXPECTED = {
    "Project-MONAI/MONAI": "Apache-2.0", "bokeh/bokeh": "BSD-3-Clause",
    "conan-io/conan": "MIT", "dask/dask": "BSD-3-Clause",
    "facebookresearch/hydra": "MIT", "getmoto/moto": "Apache-2.0",
    "iterative/dvc": "Apache-2.0", "modin-project/modin": "Apache-2.0",
    "pandas-dev/pandas": "BSD-3-Clause", "pydantic/pydantic": "MIT",
}
SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([^\s*]+)", re.I)


def run(args: list[str], *, cwd: Path | None = None, stdin: bytes | None = None) -> bytes:
    process = subprocess.run(args, cwd=cwd, input=stdin, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, check=False)
    if process.returncode:
        raise RuntimeError(f"command failed ({process.returncode}): {' '.join(args)}\n{process.stderr.decode(errors='replace')[-4000:]}")
    return process.stdout


def chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for index in range(0, len(values), size):
        yield values[index:index + size]


def ensure_commits(cache: Path, repo: str, commits: set[str]) -> Path:
    git_dir = cache / "repos" / (repo.replace("/", "_") + ".git")
    if not git_dir.exists():
        git_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "init", "--bare", str(git_dir)])
        run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=git_dir)
        run(["git", "config", "remote.origin.promisor", "true"], cwd=git_dir)
        run(["git", "config", "remote.origin.partialclonefilter", "blob:none"], cwd=git_dir)
    missing = []
    for commit in sorted(commits):
        test = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=git_dir)
        if test.returncode:
            missing.append(commit)
    for batch in chunks(missing, 32):
        run(["git", "fetch", "--no-tags", "--depth=1", "--filter=blob:none", "origin", *batch], cwd=git_dir)
    return git_dir


def authority_candidates(commit: str, path: str) -> list[str]:
    parent = PurePosixPath(path).parent
    dirs = [PurePosixPath(".")]
    if str(parent) != ".":
        parts = parent.parts
        dirs += [PurePosixPath(*parts[:index]) for index in range(1, len(parts) + 1)]
    result = []
    for directory in reversed(dirs):
        prefix = "" if str(directory) == "." else str(directory) + "/"
        result.extend(f"{commit}:{prefix}{name}" for name in (*LICENSE_NAMES, *METADATA_NAMES))
    return result


def batch_check(git_dir: Path, specs: list[str]) -> dict[str, tuple[str, int]]:
    unique = list(dict.fromkeys(specs))
    output = run(["git", "cat-file", "--batch-check"], cwd=git_dir,
                 stdin=("\n".join(unique) + "\n").encode()).decode(errors="replace").splitlines()
    result = {}
    for spec, line in zip(unique, output, strict=True):
        parts = line.rsplit(" ", 2)
        if line.endswith(" missing") or len(parts) != 3:
            continue
        result[spec] = (parts[0], int(parts[2]))
    return result


def selected_tree_objects(git_dir: Path, wanted: dict[str, set[str]]) -> dict[str, tuple[str, int]]:
    """Resolve present paths from local trees without promisor probes for misses."""
    result: dict[str, tuple[str, int]] = {}
    for commit in sorted(wanted):
        output = run(["git", "ls-tree", "-rz", "--full-tree", commit], cwd=git_dir)
        for entry in output.split(b"\0"):
            if not entry: continue
            metadata, raw_path = entry.split(b"\t", 1)
            _mode, kind, oid = metadata.decode().split()
            path = raw_path.decode("utf-8", "surrogateescape")
            if kind == "blob" and path in wanted[commit]:
                result[f"{commit}:{path}"] = (oid, 0)
    return result


def batch_blobs(git_dir: Path, object_ids: set[str], limit: int = 32768) -> dict[str, bytes]:
    result = {}
    ordered = sorted(object_ids)
    for subset in chunks(ordered, 128):
        raw = run(["git", "cat-file", "--batch"], cwd=git_dir,
                  stdin=("\n".join(subset) + "\n").encode())
        stream = __import__("io").BytesIO(raw)
        for oid in subset:
            header = stream.readline().decode().strip().split()
            if len(header) != 3 or header[1] != "blob":
                raise RuntimeError(f"unexpected cat-file header for {oid}: {header}")
            size = int(header[2]); body = stream.read(size)
            if stream.read(1) != b"\n": raise RuntimeError("cat-file framing error")
            result[oid] = body[:limit]
    return result


def range_headers(cache: Path, repo: str, specs: set[str]) -> dict[str, bytes]:
    """Cache exact-commit 32 KiB headers without materializing whole Git blobs."""
    database = cache / "header-cache.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS headers (repository TEXT, commit_sha TEXT, path TEXT, "
        "status INTEGER, etag TEXT, total_size INTEGER, body BLOB, PRIMARY KEY(repository,commit_sha,path))"
    )
    result: dict[str, bytes] = {}
    missing = []
    for spec in sorted(specs):
        commit, path = spec.split(":", 1)
        row = connection.execute(
            "SELECT status,body FROM headers WHERE repository=? AND commit_sha=? AND path=?",
            (repo, commit, path),
        ).fetchone()
        if row is None: missing.append((spec, commit, path))
        elif row[0] in (200, 206, 416): result[spec] = bytes(row[1])

    def fetch(item: tuple[str, str, str]):
        spec, commit, path = item
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/" + quote(path, safe="/")
        response = requests.get(url, headers={"Range": "bytes=0-32767", "Accept-Encoding": "identity"}, timeout=60)
        content_range = response.headers.get("Content-Range", "")
        total = int(content_range.rsplit("/", 1)[-1]) if "/" in content_range else len(response.content)
        if response.status_code not in (200, 206, 404, 416): response.raise_for_status()
        if response.status_code == 416:
            total = 0
            response._content = b""
        return spec, commit, path, response.status_code, response.headers.get("ETag"), total, response.content

    with ThreadPoolExecutor(max_workers=16) as pool:
        pending = {pool.submit(fetch, item): item for item in missing}
        for future in as_completed(pending):
            spec, commit, path, status, etag, total, body = future.result()
            connection.execute(
                "INSERT OR REPLACE INTO headers VALUES (?,?,?,?,?,?,?)",
                (repo, commit, path, status, etag, total, body),
            )
            if status in (200, 206, 416): result[spec] = body
    connection.commit(); connection.close()
    return result


def classify(text: str) -> str | None:
    match = SPDX_RE.search(text[:8192])
    if match:
        value = match.group(1).strip()
        return value if value in {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"} else f"DISALLOWED:{value}"
    lower = text.lower()
    if "apache license" in lower and "version 2.0" in lower: return "Apache-2.0"
    if "permission is hereby granted, free of charge" in lower: return "MIT"
    if "redistribution and use in source and binary forms" in lower:
        return "BSD-3-Clause" if "neither the name" in lower else "BSD-2-Clause"
    if "permission to use, copy, modify, and/or distribute" in lower: return "ISC"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.parquet) != FROZEN_SHA256:
        raise RuntimeError("SWE-Gym frozen artifact SHA256 mismatch")
    rows = pq.read_table(args.parquet).to_pylist()
    candidates = []
    scopes: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in rows:
        paths = set(diff_paths(row["patch"]) + diff_paths(row["test_patch"]))
        if row["repo"] not in ALLOWED_REPOSITORIES or any(BLOCKED_PATH.search(path) for path in paths):
            continue
        candidates.append((row, paths))
        scopes[str(row["repo"])][str(row["base_commit"])].update(paths)
    audits: dict[tuple[str, str, str], dict[str, Any]] = {}
    evidence_files = []
    for repo in sorted(scopes):
        git_dir = ensure_commits(args.cache, repo, set(scopes[repo]))
        specs = []
        wanted: dict[str, set[str]] = defaultdict(set)
        for commit, paths in scopes[repo].items():
            for path in paths:
                specs.append(f"{commit}:{path}")
                specs.extend(authority_candidates(commit, path))
        for spec in specs:
            commit, path = spec.split(":", 1); wanted[commit].add(path)
        checked = selected_tree_objects(git_dir, wanted)
        object_ids = {oid for oid, _size in checked.values()}
        blobs = range_headers(args.cache, repo, set(checked))
        for commit, paths in scopes[repo].items():
            for path in paths:
                authority = None; authority_license = None; conflict = None
                for spec in authority_candidates(commit, path):
                    if spec not in checked or spec not in blobs: continue
                    body = blobs[spec].decode("utf-8", "replace")
                    detected = classify(body)
                    if detected and detected.startswith("DISALLOWED:"):
                        conflict = detected; authority = spec.split(":", 1)[1]; break
                    if detected:
                        authority = spec.split(":", 1)[1]; authority_license = detected; break
                file_spec = f"{commit}:{path}"
                header_license = None
                if file_spec in checked and file_spec in blobs:
                    header_license = classify(blobs[file_spec].decode("utf-8", "replace"))
                    if header_license and header_license.startswith("DISALLOWED:"): conflict = header_license
                expected = EXPECTED[repo]
                normalized = header_license or authority_license
                allowed = not conflict and normalized == expected
                audits[(repo, commit, path)] = {
                    "repository": repo, "base_commit": commit, "path": path,
                    "authority": authority, "authority_license": authority_license,
                    "file_header_license": header_license, "expected_license": expected,
                    "confidence": "exact_commit_path_and_header" if file_spec in checked else "unresolved_file_at_base_commit",
                    "code_strict_v1": "PASS" if allowed else "FAIL_CLOSED",
                    "reason": "allowed_exact_authority" if allowed else (conflict or "missing_or_nonmatching_authority"),
                }
        evidence_files.append({"repository": repo, "git_dir": str(git_dir),
                               "commit_count": len(scopes[repo]), "object_count": len(object_ids)})
    admitted = []
    for row, paths in candidates:
        if paths and all(audits[(str(row["repo"]), str(row["base_commit"]), path)]["code_strict_v1"] == "PASS" for path in paths):
            admitted.append((row, training_payload(row)))
    seen = set(); exact_bytes = 0; exact_rows = 0
    for _row, payload in admitted:
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if digest not in seen:
            seen.add(digest); exact_bytes += len(payload.encode()); exact_rows += 1
    audit_rows = [audits[key] for key in sorted(audits)]
    audit_path = args.cache / "path-license-audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in audit_rows: handle.write(json.dumps(row, sort_keys=True) + "\n")
    result = {
        "schema_version": "1.0", "freeze": "M17_SWE_GYM_EXACT_SELECTIVE_LICENSE_AUDIT",
        "swe_gym_revision": FROZEN_REVISION, "artifact_sha256": FROZEN_SHA256,
        "candidate_rows": len(candidates), "repo_commit_pairs": sum(len(v) for v in scopes.values()),
        "repo_commit_paths": len(audit_rows), "pass_paths": sum(r["code_strict_v1"] == "PASS" for r in audit_rows),
        "fail_closed_paths": sum(r["code_strict_v1"] != "PASS" for r in audit_rows),
        "admitted_rows": len(admitted), "post_internal_exact_dedup_rows": exact_rows,
        "licensed_candidate_bytes": sum(len(p.encode()) for _, p in admitted),
        "post_internal_exact_dedup_bytes": exact_bytes,
        "audit_jsonl": str(audit_path), "audit_jsonl_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "repository_evidence": evidence_files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
