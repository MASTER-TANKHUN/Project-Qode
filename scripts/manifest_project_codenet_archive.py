#!/usr/bin/env python3
"""Stream Project CodeNet once to build a safe deterministic member/content manifest."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sqlite3
import tarfile
from pathlib import Path, PurePosixPath


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: str) -> bool:
    path = PurePosixPath(value.replace("\\", "/"))
    return not path.is_absolute() and ".." not in path.parts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    archive_sha = sha256_file(args.archive)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    partial = args.manifest.with_name(args.manifest.name + ".part")
    counts = {"members": 0, "regular_files": 0, "directories": 0, "links": 0, "other": 0}
    regular_bytes = 0; unsafe = 0; duplicates = 0
    args.index.parent.mkdir(parents=True, exist_ok=True)
    if args.index.exists(): args.index.unlink()
    database = sqlite3.connect(args.index)
    database.execute("PRAGMA journal_mode=OFF")
    database.execute("PRAGMA synchronous=OFF")
    database.execute("CREATE TABLE paths (sha256 BLOB PRIMARY KEY) WITHOUT ROWID")
    with partial.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
        with tarfile.open(args.archive, mode="r|gz") as archive:
            for ordinal, member in enumerate(archive):
                # TarFile retains every TarInfo even in streaming mode.  CodeNet has
                # millions of members, so discard already-processed headers and keep
                # only the deterministic on-disk SQLite path index.
                archive.members.clear()
                counts["members"] += 1
                canonical = member.name.replace("\\", "/")
                unsafe += int(not safe_name(canonical))
                digest_path = hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).digest()
                inserted = database.execute("INSERT OR IGNORE INTO paths VALUES (?)", (digest_path,)).rowcount
                duplicates += int(inserted == 0)
                if ordinal and ordinal % 10000 == 0:
                    database.commit()
                row = {
                    "index": ordinal, "path": canonical, "size": member.size,
                    "type": "file" if member.isfile() else "directory" if member.isdir() else "link" if (member.issym() or member.islnk()) else "other",
                    "mode": member.mode, "uid": member.uid, "gid": member.gid,
                    "mtime": member.mtime, "linkname": member.linkname or None,
                    "archive_offset": member.offset, "data_offset": member.offset_data,
                }
                if member.isfile():
                    counts["regular_files"] += 1; regular_bytes += member.size
                    digest = hashlib.sha256(); extracted = archive.extractfile(member)
                    if extracted is None: raise RuntimeError(f"failed to read {canonical}")
                    observed = 0
                    for block in iter(lambda: extracted.read(1 << 20), b""):
                        digest.update(block); observed += len(block)
                    if observed != member.size: raise RuntimeError(f"member size mismatch: {canonical}")
                    row["sha256"] = digest.hexdigest()
                elif member.isdir(): counts["directories"] += 1
                elif member.issym() or member.islnk(): counts["links"] += 1
                else: counts["other"] += 1
                zipped.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
    database.commit(); database.close()
    os.replace(partial, args.manifest)
    summary = {
        "schema_version": "1.0", "freeze": "PROJECT_CODENET_1.0.0_STREAMING_CONTENT_MANIFEST",
        "archive": str(args.archive), "archive_bytes": args.archive.stat().st_size,
        "archive_sha256": archive_sha, "manifest": str(args.manifest),
        "manifest_bytes": args.manifest.stat().st_size, "manifest_sha256": sha256_file(args.manifest),
        "counts": counts, "regular_file_uncompressed_bytes": regular_bytes,
        "unsafe_member_paths": unsafe, "duplicate_member_paths": duplicates,
        "full_archive_extracted": False, "per_file_content_hashes": True,
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
