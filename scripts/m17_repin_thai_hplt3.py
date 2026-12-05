"""Re-pin ``thai_hplt3`` from the HF pointer repo to the official HPLT payload.

The old manifest was not stale — its revision still matched HEAD. It was
pointing at the wrong kind of thing: `HPLT/HPLT3.0` on HuggingFace is a card and
a `.gitattributes`, while the payload the card itself points to lives on the
project's own datalake. This rewrites the manifest to the six official Thai
shards and assigns the bounded adapter.

What deliberately does not change: all six quality bins stay in, because
selecting only the small top bin would change the corpus's quality distribution;
the sampling unit, the rank rule and the target bytes are untouched.

Identity is written to say exactly what it is. The publisher offers no
checksums, and its ETag is the httpd `size-mtime` form — for `10_1` the ETag's
first field is `0xb08d498`, which *is* `Content-Length` — so it is recorded as
evidence of the same class as `Content-Length` + `Last-Modified`, never as a
strong object pin. No object-level cryptographic identity is claimed at all;
the only cryptographic identity this source can have is prefix-scoped, and it is
produced at acquisition time by the adapter that consumes the prefix.

Headers only: this script downloads no payload.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = "https://data.hplt-project.org/three/sorted/tha_Thai"
SHARDS = ["10_1", "9_1", "8_1", "7_1", "6_1", "5_1"]
MANIFEST = ROOT / "configs" / "m17_acquisition_manifests" / "thai_hplt3.json"
INDEX_URL = f"{BASE}/"


def observe(shard: str) -> dict[str, object]:
    """One HEAD per shard, recording only what the response actually said."""

    url = f"{BASE}/{shard}.jsonl.zst"
    response = requests.head(url, timeout=60)
    response.raise_for_status()
    headers = response.headers
    if headers.get("Accept-Ranges") != "bytes":
        raise SystemExit(f"{url}: no Accept-Ranges: bytes, so the bounded adapter cannot apply")
    return {
        "key": f"{shard}.jsonl.zst",
        "url": url,
        "size": int(headers["Content-Length"]),
        "last_modified": headers.get("Last-Modified"),
        # Recorded as evidence, not as identity. See module docstring.
        "etag": headers.get("ETag"),
        "etag_class": "size-mtime; not a content hash",
        "accept_ranges": headers.get("Accept-Ranges"),
        "content_type": headers.get("Content-Type"),
        "quality_bin": int(shard.split("_")[0]),
    }


def main() -> int:
    objects = [observe(shard) for shard in SHARDS]
    total = sum(int(row["size"]) for row in objects)

    # A manifest revision, not an object hash: it is a digest over the identity
    # rows this manifest pins, so it changes when the publisher's metadata
    # changes and stays stable otherwise. Naming it after what it covers keeps
    # anyone from reading it as a content hash of 88 GB of payload.
    identity_rows = [
        {"key": row["key"], "size": row["size"], "last_modified": row["last_modified"]}
        for row in objects
    ]
    digest = hashlib.sha256(json.dumps(identity_rows, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    revision = f"hplt3-tha_Thai-manifest-{digest[:16]}"

    previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest = {
        "allocation_id": "thai_hplt3",
        "manifest_kind": "http_object_manifest",
        "schema_version": "1.0",
        "metadata_only": True,
        "locator": INDEX_URL,
        "source_dataset": "hplt_3_thai_residual",
        "source_revision": revision,
        "acquisition_adapter": "http_range_snapshot",
        "reader_family": "jsonl_zst",
        "object_count": len(objects),
        "objects": objects,
        "total_size": total,
        "selection": dict(previous.get("selection") or {}),
        "remote_object_identity": {
            "fields": ["key", "size", "last_modified", "etag", "publisher_index"],
            "etag_class": "size-mtime; evidence only, not a content hash",
            "publisher_index": INDEX_URL,
            "publisher_checksums": None,
            "note": "the publisher offers no checksums; 404 on checksums.txt, "
                    "sha256sums.txt, SHA256SUMS, md5sums.txt and <shard>.sha256",
        },
        "cryptographic_identity": {
            "scope": "FETCHED_PREFIX_ONLY",
            "kind": "PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY",
            "binds": ["unit_key", "byte_range", "compressed_prefix_sha256",
                      "content_range_total", "last_modified", "parser_version"],
            "sha256": None,
            "note": "no object-level cryptographic identity is claimed. Computing one "
                    "would mean transferring 88.3 GB for a manifest field; the identity "
                    "that matters is over the bytes actually admitted, and the adapter "
                    "produces it at acquisition time",
        },
        "supersedes": {
            "manifest_kind": previous.get("manifest_kind"),
            "locator": previous.get("locator"),
            "source_revision": previous.get("source_revision"),
            "reason": "the pinned HuggingFace repository is a pointer: 2 files, no payload. "
                      "Its revision was current, not stale. The payload the dataset card "
                      "points to lives on the publisher's own datalake.",
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"revision  {revision}")
    print(f"objects   {len(objects)}  total {total:,} bytes")
    for row in objects:
        print(f"  bin {row['quality_bin']:>2}  {row['size']:>14,}  {row['last_modified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
