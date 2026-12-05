#!/usr/bin/env python3
"""Resume, verify, and atomically publish explicitly authorized evidence files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


CHUNK = 8 << 20


def digests(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            sha.update(block); md5.update(block)
    return sha.hexdigest(), md5.hexdigest()


def transfer(url: str, target: Path, size: int, *, sha256: str | None = None,
             md5: str | None = None) -> dict[str, object]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        observed_sha, observed_md5 = digests(target)
        if target.stat().st_size == size and (not sha256 or sha256 == observed_sha) and (not md5 or md5 == observed_md5):
            return {"path": str(target), "bytes": size, "sha256": observed_sha, "reused": True}
        raise RuntimeError(f"existing unverified artifact refuses overwrite: {target}")
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise RuntimeError(f"oversized partial refuses overwrite: {partial}")
    if offset == size:
        observed_sha, observed_md5 = digests(partial)
        if sha256 and observed_sha != sha256:
            raise RuntimeError(f"SHA256 mismatch for {partial}")
        if md5 and observed_md5 != md5:
            raise RuntimeError(f"MD5 mismatch for {partial}")
        os.replace(partial, target)
        return {"path": str(target), "bytes": size, "sha256": observed_sha, "reused": False}
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(60, 600), allow_redirects=True) as response:
        if offset and response.status_code != 206:
            raise RuntimeError(f"server refused resume for {target}: {response.status_code}")
        response.raise_for_status()
        with partial.open("ab" if offset else "wb") as handle:
            for block in response.iter_content(CHUNK):
                if block:
                    handle.write(block)
    if partial.stat().st_size != size:
        raise RuntimeError(f"size mismatch for {target}: {partial.stat().st_size} != {size}")
    observed_sha, observed_md5 = digests(partial)
    if sha256 and observed_sha != sha256:
        raise RuntimeError(f"SHA256 mismatch for {target}")
    if md5 and observed_md5 != md5:
        raise RuntimeError(f"MD5 mismatch for {target}")
    os.replace(partial, target)
    return {"path": str(target), "bytes": size, "sha256": observed_sha, "reused": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--payload-dir", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=["apps", "codecontests", "triviaqa", "codenet"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = []
    for group in args.groups:
        manifest = json.loads((args.manifest_dir / f"{group}.acquisition.json").read_text())
        if group in {"apps", "codecontests"}:
            for row in manifest["objects"]:
                jobs.append((group, row["download_url"], args.payload_dir / group / row["name"], row["size"], row.get("sha256"), row.get("md5_hex")))
        else:
            filename = "triviaqa-unfiltered.tar.gz" if group == "triviaqa" else "Project_CodeNet.tar.gz"
            jobs.append((group, manifest["url"], args.payload_dir / group / filename, manifest["size"], None, None))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(transfer, url, path, size, sha256=sha, md5=md5): (group, path)
                   for group, url, path, size, sha, md5 in jobs}
        for future in as_completed(pending):
            group, path = pending[future]
            result = future.result(); result["group"] = group
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: row["path"])
    report = {"schema_version": "1.0", "results": results,
              "total_bytes": sum(row["bytes"] for row in results),
              "new_bytes": sum(row["bytes"] for row in results if not row["reused"])}
    report_path = args.manifest_dir / "acquisition-results.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
