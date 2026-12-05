"""Fetch and materialize the already-pinned GitHub repos.

The repositories are existing local promisor/bare stores.  This script does
not fetch a branch, tag, or latest revision.  It asks Git to archive one exact
commit; Git's promisor mechanism then obtains only the missing objects needed
by that pinned tree.  The archive and extracted source view are kept outside
the bare repositories.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\swe_gym_license_audit\repos")
OUT_ROOT = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1")
MATERIALIZED_ROOT = OUT_ROOT / "materialized"
ARCHIVE_ROOT = OUT_ROOT / "pinned_archives"
REPORT_PATH = OUT_ROOT / "github_fetch_materialization_report_v1.json"

COMMITS = {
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


def git(repo: Path, args: list[str], *, no_lazy_fetch: bool = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Explicitly remove the guard for archive: the archive operation is the
    # controlled, user-authorized fetch of missing blobs for this exact tree.
    if no_lazy_fetch:
        env["GIT_NO_LAZY_FETCH"] = "1"
    else:
        env.pop("GIT_NO_LAZY_FETCH", None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", f"--git-dir={repo}", *args],
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


def safe_extract(archive: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    root = destination.resolve()
    with tarfile.open(archive, "r") as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"archive path escapes destination: {member.name}")
            handle.extract(member, destination)
            if member.isfile():
                count += 1
    return count


def main() -> None:
    MATERIALIZED_ROOT.mkdir(parents=True, exist_ok=True)
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, (repo_name, commit) in enumerate(COMMITS.items(), start=1):
        repo = REPO_ROOT / repo_name
        stem = repo_name.removesuffix(".git")
        destination = MATERIALIZED_ROOT / stem
        archive = ARCHIVE_ROOT / f"{stem}.{commit}.tar"
        print(f"[{index}/{len(COMMITS)}] {repo_name} commit={commit}", flush=True)
        row: dict[str, Any] = {
            "repo": repo_name,
            "remote_origin": git(repo, ["config", "--get", "remote.origin.url"], no_lazy_fetch=True).stdout.strip(),
            "commit_sha": commit,
            "archive_path": str(archive),
            "materialized_path": str(destination),
            "fetch_mode": "exact_commit_git_archive_promisor_fetch",
            "network_fetch_authorized": True,
        }
        check = git(repo, ["cat-file", "-e", f"{commit}^{{commit}}"], no_lazy_fetch=True)
        if check.returncode != 0:
            row.update({"status": "FAILED_COMMIT_NOT_LOCAL", "stderr": check.stderr[-2000:]})
            rows.append(row)
            print("  FAILED commit not local", flush=True)
            continue
        if archive.exists():
            archive.unlink()
        destination.mkdir(parents=True, exist_ok=True)
        with archive.open("wb") as handle:
            proc = subprocess.run(
                ["git", f"--git-dir={repo}", "archive", "--format=tar", commit],
                stdout=handle,
                stderr=subprocess.PIPE,
                env={k: v for k, v in os.environ.items() if k != "GIT_NO_LAZY_FETCH"} | {"GIT_TERMINAL_PROMPT": "0"},
                check=False,
            )
        if proc.returncode != 0:
            row.update({"status": "FAILED_ARCHIVE", "stderr": proc.stderr.decode("utf-8", "replace")[-4000:]})
            rows.append(row)
            print("  FAILED archive", flush=True)
            continue
        file_count = safe_extract(archive, destination)
        materialized_files = [path for path in destination.rglob("*") if path.is_file()]
        materialized_bytes = sum(path.stat().st_size for path in materialized_files)
        row.update(
            {
                "status": "FETCHED_AND_MATERIALIZED",
                "archive_bytes": archive.stat().st_size,
                "file_count_from_archive": file_count,
                "materialized_file_count": len(materialized_files),
                "materialized_bytes": materialized_bytes,
                "archive_stderr": proc.stderr.decode("utf-8", "replace")[-2000:],
            }
        )
        rows.append(row)
        print(f"  PASS files={len(materialized_files)} bytes={materialized_bytes}", flush=True)
    report = {
        "schema_version": "github-fetch-materialization-v1",
        "status": "COMPLETE" if all(row["status"] == "FETCHED_AND_MATERIALIZED" for row in rows) else "PARTIAL_FAILURE",
        "downloads": "authorized_exact_commit_blob_fetches_only",
        "floating_refs_fetched": False,
        "rows": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "repos": len(rows), "materialized": sum(row["status"] == "FETCHED_AND_MATERIALIZED" for row in rows)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
