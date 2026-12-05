"""Stage immutable Git snapshots for approved educational sources.

Only sources with local license evidence and a resolved commit are staged.
Archives remain raw and are not processed or admitted to training here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")

SOURCES = [
    {
        "source_id": "edu-open-logic-project",
        "repository": "OpenLogicProject/OpenLogic",
        "commit": "9620cc73f9c8e0ad003c514a5d3748f29611c4c0",
        "license_id": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_license_evidence": "https://openlogicproject.org/",
    },
    {
        "source_id": "edu-open-data-structures",
        "repository": "patmorin/ods",
        "commit": "9d22c44906dda2017b2ef0c762025bee644b58aa",
        "license_id": "CC-BY-3.0",
        "license_url": "https://opendatastructures.org/",
        "source_license_evidence": "https://opendatastructures.org/",
    },
    {
        "source_id": "edu-active-calculus",
        "repository": "active-calculus/active-calculus-single-mbx",
        "commit": "a11a102ddca3646da31d7d59121dac8529a4f2e2",
        "license_id": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "source_license_evidence": "https://activecalculus.org/",
    },
    {
        "source_id": "edu-google-engineering-practices",
        "repository": "google/eng-practices",
        "commit": "3bb3ec25b3b0199f4940b1aa75f0ac5c5753301c",
        "license_id": "CC-BY-3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "source_license_evidence": "https://google.github.io/eng-practices/",
    },
    {
        "source_id": "edu-erickson-algorithms",
        "repository": "jeffgerickson/algorithms",
        "commit": "9d4f235ac54e094594e7db6332e20489ba8e830b",
        "license_id": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_license_evidence": "https://jeffe.cs.illinois.edu/teaching/algorithms/",
    },
    {
        "source_id": "edu-aosa",
        "repository": "aosabook/aosabook",
        "commit": "12308deff812eb3a4fa4e210ae5496e154961311",
        "license_id": "CC-BY-3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "source_license_evidence": "https://aosabook.org/",
    },
]


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def stage(root: Path, source: dict[str, Any]) -> dict[str, Any]:
    url = f"https://codeload.github.com/{source['repository']}/tar.gz/{source['commit']}"
    dest = root / "raw" / "educational" / source["source_id"] / f"snapshot-{source['commit']}.tar.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        partial = dest.with_name(dest.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "PQode-M2-educational/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response, partial.open("wb") as handle:
            while chunk := response.read(8 * 1024 * 1024):
                handle.write(chunk)
        partial.replace(dest)
        status = "downloaded"
    else:
        status = "already_present"
    return {
        "source_id": source["source_id"],
        "repository": source["repository"],
        "canonical_url": f"https://github.com/{source['repository']}",
        "source_snapshot_url": url,
        "revision": source["commit"],
        "revision_pinned": True,
        "license_id": source["license_id"],
        "license_url": source["license_url"],
        "license_evidence": source["source_license_evidence"],
        "path": str(dest.resolve()),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "status": status,
        "raw_immutable": True,
        "train_admission": "not_admitted; third_party_material_and_source_license_gate_required",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    rows = []
    for source in SOURCES:
        try:
            rows.append(stage(root, source))
        except Exception as exc:
            rows.append({"source_id": source["source_id"], "repository": source["repository"], "revision": source["commit"], "status": "failed", "error": str(exc)})
    payload = {
        "schema_version": "m2-educational-git-stage-v1",
        "generated_at": now(),
        "sources": rows,
        "blocked_without_immutable_repo_revision": [],
        "policy": "raw snapshot only; process/train is a separate gated step",
    }
    out = root / "manifests" / "educational_git_stage_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
