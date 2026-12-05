#!/usr/bin/env python3
"""Freeze immutable inventories before the authorized M1.7 evidence transfers."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests


APPS_REPO = "codeparrot/apps"
APPS_REVISION = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
CODECONTESTS_BUCKET = "dm-code_contests"
TRIVIA_URL = "https://nlp.cs.washington.edu/triviaqa/data/triviaqa-unfiltered.tar.gz"
CODENET_URL = (
    "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/"
    "dax-project-codenet/1.0.0/Project_CodeNet.tar.gz"
)
NQ_URL = (
    "https://storage.googleapis.com/natural_questions/v1.0-simplified/"
    "simplified-nq-train.jsonl.gz"
)


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def head(url: str) -> dict[str, object]:
    response = requests.head(url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    return {
        "url": response.url,
        "status": response.status_code,
        "size": int(response.headers["Content-Length"]),
        "etag": response.headers.get("ETag", "").strip('"'),
        "last_modified": response.headers.get("Last-Modified"),
    }


def apps_inventory() -> dict[str, object]:
    url = f"https://huggingface.co/api/datasets/{APPS_REPO}/tree/{APPS_REVISION}"
    response = requests.get(url, params={"recursive": "true", "expand": "true"}, timeout=60)
    response.raise_for_status()
    by_path = {row["path"]: row for row in response.json()}
    objects = []
    for name in ("test.jsonl", "train.jsonl"):
        row = by_path[name]
        lfs = row.get("lfs") or {}
        objects.append({
            "name": name,
            "size": int(row["size"]),
            "sha256": lfs["oid"],
            "download_url": f"https://huggingface.co/datasets/{APPS_REPO}/resolve/{APPS_REVISION}/{name}",
        })
    return {
        "family": "APPS", "repository": APPS_REPO, "revision": APPS_REVISION,
        "objects": objects, "total_size": sum(row["size"] for row in objects),
    }


def codecontests_inventory() -> dict[str, object]:
    url = f"https://storage.googleapis.com/storage/v1/b/{CODECONTESTS_BUCKET}/o"
    response = requests.get(url, params={"maxResults": 1000}, timeout=60)
    response.raise_for_status()
    objects = []
    for row in response.json()["items"]:
        name = row["name"]
        generation = row["generation"]
        objects.append({
            "name": name,
            "generation": generation,
            "size": int(row["size"]),
            "md5_base64": row.get("md5Hash"),
            "md5_hex": base64.b64decode(row["md5Hash"]).hex() if row.get("md5Hash") else None,
            "crc32c_base64": row.get("crc32c"),
            "etag": row.get("etag"),
            "download_url": (
                f"https://storage.googleapis.com/download/storage/v1/b/{CODECONTESTS_BUCKET}/o/"
                f"{quote(name, safe='')}?alt=media&generation={generation}"
            ),
        })
    objects.sort(key=lambda row: row["name"])
    return {
        "family": "CodeContests", "bucket": CODECONTESTS_BUCKET,
        "upstream_revision": "fa7a4f8139aab08362503f3344778eb86901709a",
        "objects": objects, "object_count": len(objects),
        "total_size": sum(row["size"] for row in objects),
    }


def nq_probe() -> dict[str, object]:
    response = requests.get(NQ_URL, headers={"Range": "bytes=0-0"}, timeout=60)
    return {
        "family": "NaturalQuestions", "url": NQ_URL, "status": response.status_code,
        "selected_scope": "official_v1.0_simplified_training_definition",
        "transfer_authorized": False,
        "reason": "canonical object access failed; do not substitute or broaden scope",
        "error_sha256": hashlib.sha256(response.content).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = {
        "apps": apps_inventory(),
        "codecontests": codecontests_inventory(),
        "triviaqa": {
            "family": "TriviaQA", "release": "v1.0",
            "upstream_revision": "ca43b5820b107f3970cf4b7d67f7db7a98117b79",
            **head(TRIVIA_URL),
        },
        "codenet": {
            "source": "project_codenet", "release": "1.0.0",
            "upstream_revision": "69f2f118f3f8e92e1a748b6dc6e7719efbab35e1",
            "etag_semantics": "multipart_identity_only_not_content_digest",
            **head(CODENET_URL),
        },
        "naturalquestions": nq_probe(),
    }
    index = {
        "schema_version": "1.0", "freeze": "M17_HEAVY_EVIDENCE_PRETRANSFER",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "payload_transfer_started": False, "manifests": {},
    }
    for name, value in manifests.items():
        path = args.output_dir / f"{name}.acquisition.json"
        path.write_bytes(canonical_json(value))
        index["manifests"][name] = {
            "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
    (args.output_dir / "index.json").write_bytes(canonical_json(index))
    print(json.dumps(index, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
