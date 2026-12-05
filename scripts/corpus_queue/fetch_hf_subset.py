#!/usr/bin/env python3
"""Budgeted, resumable subset download of one Hugging Face dataset repo.

Why not ``datasets.load_dataset``: it wants the whole config, decides its own
cache layout, and gives no way to stop at N bytes.  Every source in
``dataset_lang.md`` / ``dataset_knowledge.md`` / ``dataset_code.md`` is far
larger than this project can use (FineWeb-Edu alone is 1.3T tokens), so the
acquisition unit here is *a bounded, named, hashed slice*, not "the dataset".

Contract:

* files are taken in a **deterministic order** (sorted by repo path), so the
  same ``--budget-bytes`` always yields the same slice — re-running is a no-op,
  and raising the budget only appends.
* the budget is checked **before** each file is started, and a file that would
  overshoot is skipped rather than truncated: a half-written parquet is not a
  smaller dataset, it is a corrupt one.
* every completed job writes a receipt with per-file size + sha256 and the
  resolved repo revision, so the slice can be re-identified later even if the
  dataset's ``main`` moves.
* resume is by (path, size) match against what is already on disk; a size
  mismatch re-downloads.

The receipt is the artifact.  Bytes without a receipt cannot enter a corpus
build, because we would not be able to say what they are.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def matches(path: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, help="job id; names the receipt")
    ap.add_argument("--repo", required=True, help="HF dataset repo id")
    ap.add_argument("--out", required=True, type=Path, help="destination directory")
    ap.add_argument("--allow", action="append", default=[], help="glob to include (repeatable)")
    ap.add_argument("--deny", action="append", default=[], help="glob to exclude (repeatable)")
    ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--receipt-dir", type=Path, default=Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1"))
    ap.add_argument("--hash", action="store_true", help="sha256 every downloaded file (slow on TB-scale)")
    ap.add_argument("--list-only", action="store_true", help="resolve and print the slice, download nothing")
    args = ap.parse_args()

    api = HfApi()
    started = time.time()

    try:
        info = api.dataset_info(args.repo, revision=args.revision)
        commit = info.sha
    except Exception as exc:  # noqa: BLE001 - the message matters more than the type
        print(f"[{args.job}] FATAL cannot resolve {args.repo}@{args.revision}: {exc}", flush=True)
        return 2

    print(f"[{args.job}] repo={args.repo} revision={args.revision} commit={commit}", flush=True)

    try:
        tree = list(api.list_repo_tree(args.repo, repo_type="dataset", revision=args.revision, recursive=True))
    except Exception as exc:  # noqa: BLE001
        print(f"[{args.job}] FATAL cannot list tree: {exc}", flush=True)
        return 2

    candidates: list[tuple[str, int]] = []
    for entry in tree:
        size = getattr(entry, "size", None)
        if size is None:  # a directory
            continue
        path = entry.path
        if not matches(path, args.allow):
            continue
        if args.deny and matches(path, args.deny):
            continue
        candidates.append((path, int(size)))

    candidates.sort(key=lambda item: item[0])
    if not candidates:
        print(f"[{args.job}] FATAL no files matched allow={args.allow} deny={args.deny}", flush=True)
        return 3

    total_available = sum(size for _, size in candidates)
    print(
        f"[{args.job}] {len(candidates):,} files matched, {human(total_available)} available, "
        f"budget {human(args.budget_bytes)}",
        flush=True,
    )

    selected: list[tuple[str, int]] = []
    running = 0
    for path, size in candidates:
        if running + size > args.budget_bytes:
            continue  # skip, do not truncate; keeps the slice deterministic
        selected.append((path, size))
        running += size

    if not selected:
        smallest = min(size for _, size in candidates)
        print(
            f"[{args.job}] FATAL budget {human(args.budget_bytes)} is below the smallest "
            f"file ({human(smallest)}); nothing can be admitted",
            flush=True,
        )
        return 3

    print(f"[{args.job}] selected {len(selected):,} files = {human(running)}", flush=True)

    if args.list_only:
        for path, size in selected[:20]:
            print(f"    {human(size):>12}  {path}")
        if len(selected) > 20:
            print(f"    ... and {len(selected) - 20:,} more")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    args.receipt_dir.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []
    downloaded_bytes = 0
    reused_bytes = 0
    failures: list[dict[str, str]] = []

    for index, (path, size) in enumerate(selected, start=1):
        local = args.out / path
        if local.is_file() and local.stat().st_size == size:
            reused_bytes += size
            record = {"path": path, "bytes": size, "state": "reused"}
        else:
            try:
                got = hf_hub_download(
                    repo_id=args.repo,
                    filename=path,
                    repo_type="dataset",
                    revision=commit,  # pin the resolved commit, never the moving branch
                    local_dir=str(args.out),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[{args.job}] {index}/{len(selected)} FAIL {path}: {exc}", flush=True)
                failures.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
                continue
            local = Path(got)
            actual = local.stat().st_size
            if actual != size:
                print(
                    f"[{args.job}] {index}/{len(selected)} SIZE MISMATCH {path}: "
                    f"{actual:,} != {size:,} declared",
                    flush=True,
                )
                failures.append({"path": path, "error": f"size {actual} != declared {size}"})
                continue
            downloaded_bytes += size
            record = {"path": path, "bytes": size, "state": "downloaded"}
            elapsed = max(time.time() - started, 1e-9)
            print(
                f"[{args.job}] {index}/{len(selected)} {human(size):>10}  {path}   "
                f"[{human(downloaded_bytes)} new @ {human(downloaded_bytes / elapsed)}/s]",
                flush=True,
            )

        if args.hash:
            record["sha256"] = sha256_file(local)
        files.append(record)

    elapsed = time.time() - started
    receipt = {
        "job": args.job,
        "status": "PASS" if not failures else "PARTIAL",
        "repo_id": args.repo,
        "repo_type": "dataset",
        "requested_revision": args.revision,
        "resolved_commit": commit,
        "allow": args.allow,
        "deny": args.deny,
        "budget_bytes": args.budget_bytes,
        "files_available": len(candidates),
        "bytes_available": total_available,
        "files_selected": len(selected),
        "bytes_selected": running,
        "files_present": len(files),
        "bytes_downloaded_this_run": downloaded_bytes,
        "bytes_reused": reused_bytes,
        "failures": failures,
        "out_dir": str(args.out),
        "hashed": bool(args.hash),
        "started_utc": now_utc(),
        "elapsed_seconds": round(elapsed, 2),
        "files": files,
    }
    receipt_path = args.receipt_dir / f"{args.job}.receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[{args.job}] {receipt['status']}  present {len(files):,}/{len(selected):,} files  "
        f"new {human(downloaded_bytes)}  reused {human(reused_bytes)}  "
        f"{elapsed / 60:.1f} min  -> {receipt_path}",
        flush=True,
    )
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
