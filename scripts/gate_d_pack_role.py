"""Pack a frozen role manifest into one sequential blob, once.

Resolving a role manifest to text is disk-bound, not CPU-bound: `lm_train` alone
is 141,467 documents, of which 52,163 are individual code files scattered across
materialized repository trees.  On NTFS the per-file open dominates, and the
first attempt at the token census spent ten minutes at 5% CPU with nothing to
show for it.

Doing that once per tokenizer arm would repeat the cost eight times.  So it is
done once, into a flat blob plus an index, and every later pass streams the blob
sequentially.  The blob is a cache, not an artifact: it is fully derived from the
frozen manifest, every document is verified against its recorded
`document_sha256` while packing, and the index records the manifest's own hash so
a stale cache cannot be silently reused.

Progress is printed while packing, because a long silent stage is
indistinguishable from a hung one.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate_d_corpus_loader import (CODE_SELECTED, ENGLISH_DIR,  # noqa: E402
                                  EXISTING_MATERIALIZED,
                                  EXTRA_MATERIALIZED, THAI_DIR, load_role,
                                  sha256_hex)


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def code_path_map(wanted: set[str], verbose: bool = True) -> dict[str, Path]:
    out: dict[str, Path] = {}
    with CODE_SELECTED.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["content_sha256"] not in wanted:
                continue
            if r.get("corpus_origin") == "EXTRACODECORPUS_WAVE_ACQUIRED":
                p = EXTRA_MATERIALIZED / r["repository"].replace("/", "__") / r["path"]
            else:
                slug = r.get("repo", r["repository"])
                if slug.endswith(".git"):
                    slug = slug[:-4]
                p = EXISTING_MATERIALIZED / slug / r["path"]
            out[r["content_sha256"]] = p
    if verbose:
        print("    resolved %d code paths" % len(out), flush=True)
    return out


def shard_map(shard_dir: Path, wanted: set[str], label: str) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    shards = sorted(shard_dir.glob("*.jsonl.gz"))
    t0 = time.perf_counter()
    for n, shard in enumerate(shards, 1):
        with gzip.open(shard, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["id"] in wanted:
                    out[rec["id"]] = rec["text"].encode("utf-8")
        print("    %s shard %d/%d  %d/%d docs  %.0fs"
              % (label, n, len(shards), len(out), len(wanted),
                 time.perf_counter() - t0), flush=True)
        if len(out) == len(wanted):
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = load_role(args.role)
    manifest_sha = digest_file(args.role)
    print("packing %s: %d documents, %d bytes"
          % (args.role.name, len(rows), sum(r["canonical_bytes"] for r in rows)),
          flush=True)

    by_domain: dict[str, set[str]] = {"thai": set(), "english": set(), "code": set()}
    for r in rows:
        by_domain[r["domain"]].add(r["document_id"])
    for d, s in by_domain.items():
        print("    %-8s %d documents" % (d, len(s)), flush=True)

    text: dict[str, bytes] = {}
    if by_domain["thai"]:
        text.update(shard_map(THAI_DIR, by_domain["thai"], "thai"))
    if by_domain["english"]:
        text.update(shard_map(ENGLISH_DIR, by_domain["english"], "english"))
    if by_domain["code"]:
        paths = code_path_map(by_domain["code"])
        t0, done = time.perf_counter(), 0
        for sha, p in paths.items():
            text[sha] = p.read_bytes()
            done += 1
            if done % 5000 == 0:
                print("    code %d/%d files  %.0fs"
                      % (done, len(paths), time.perf_counter() - t0), flush=True)

    missing = [r["document_id"] for r in rows if r["document_id"] not in text]
    if missing:
        raise SystemExit(f"{len(missing)} documents unresolved; first {missing[:3]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    blob_path = args.out.with_suffix(".bin")
    idx_path = args.out.with_suffix(".idx.json")
    index, offset, bad = [], 0, []
    t0 = time.perf_counter()
    with blob_path.open("wb") as fh:
        for n, r in enumerate(rows, 1):
            data = text[r["document_id"]]
            if sha256_hex(data) != r["document_sha256"] or len(data) != r["canonical_bytes"]:
                bad.append(r["document_id"])
                continue
            fh.write(data)
            index.append({"id": r["document_id"], "domain": r["domain"],
                          "offset": offset, "length": len(data)})
            offset += len(data)
            if n % 20000 == 0:
                print("    wrote %d/%d  %.1f MB  %.0fs"
                      % (n, len(rows), offset / 1e6, time.perf_counter() - t0),
                      flush=True)
    if bad:
        blob_path.unlink(missing_ok=True)
        raise SystemExit(f"HASH MISMATCH on {len(bad)} documents; first {bad[:3]}")

    idx_path.write_text(json.dumps({
        "role_manifest": args.role.name,
        "role_manifest_sha256": manifest_sha,
        "documents": len(index), "bytes": offset,
        "blob": blob_path.name,
        "blob_sha256": digest_file(blob_path),
        "note": "derived cache; every document verified against document_sha256",
        "index": index,
    }), encoding="utf-8")
    print("packed %d documents, %d bytes -> %s"
          % (len(index), offset, blob_path.name), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
