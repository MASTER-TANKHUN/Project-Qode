#!/usr/bin/env python3
"""Create and execute a deterministic Docker smoke for Mutation V2."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_coqtok_v7_mutation_supply import mutation_sites
from train.coqtok_v7_mutation import atomic_write_text, sha256_file
from train.coqtok_v7_mutation_v2 import CANDIDATE_SCHEMA_V2, CANDIDATE_STATUS_V2


SOURCE = b"def add(a, b):\n    return a + b\n"
TEST = b"from pkg.mod import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def add_tar_file(bundle: tarfile.TarFile, name: str, raw: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(raw)
    member.mode = 0o644
    member.mtime = 0
    bundle.addfile(member, io.BytesIO(raw))


def checked(command: list[str]) -> None:
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(r"D:\PQode\M2Data\mutation_gold_v2\synthetic_smoke"),
    )
    parser.add_argument("--image", default="pqode/coqtok-v7-mutation-v2-synthetic:20260825")
    args = parser.parse_args()
    archives = args.root / "archives"
    supply = args.root / "03_coverage_and_supply"
    output = args.root / "artifacts"
    archives.mkdir(parents=True, exist_ok=True)
    supply.mkdir(parents=True, exist_ok=True)
    archive = archives / "synthetic_repo.frozen.tar"
    with tarfile.open(archive, "w") as bundle:
        add_tar_file(bundle, "pkg/__init__.py", b"")
        add_tar_file(bundle, "pkg/mod.py", SOURCE)
        add_tar_file(bundle, "tests/test_mod.py", TEST)
    archive_sha = sha256_file(archive)
    sites, error = mutation_sites(SOURCE)
    if error:
        raise RuntimeError(error)
    mutation = next(site for site in sites if site["kind"] == "binary_operator")
    identity = {
        "archive_sha256": archive_sha,
        "source_sha256": hashlib.sha256(SOURCE).hexdigest(),
        "module": "pkg.mod",
        "mutation": mutation,
    }
    job_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    coverage_payload = {
        "source_member": "pkg/mod.py",
        "source_sha256": hashlib.sha256(SOURCE).hexdigest(),
        "covered_lines": [2],
        "test_members": ["tests/test_mod.py"],
        "synthetic": True,
    }
    coverage_receipt_sha = hashlib.sha256(
        json.dumps(coverage_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    job = {
        "schema": CANDIDATE_SCHEMA_V2,
        "status": CANDIDATE_STATUS_V2,
        "job_id": job_id,
        "repo": "synthetic_repo",
        "archive": archive.name,
        "archive_sha256": archive_sha,
        "module": "pkg.mod",
        "source_member": "pkg/mod.py",
        "source_sha256": hashlib.sha256(SOURCE).hexdigest(),
        "selected_test_members": ["tests/test_mod.py"],
        "mutation": mutation,
        "coverage_evidence": {
            **coverage_payload,
            "coverage_receipt_sha256": coverage_receipt_sha,
        },
    }
    manifest = supply / "candidate_jobs_v2.jsonl"
    atomic_write_text(manifest, json.dumps(job, sort_keys=True) + "\n")

    common = [
        sys.executable,
        str(ROOT / "scripts" / "run_coqtok_v7_mutation_v2.py"),
        "--repo",
        "synthetic_repo",
        "--image",
        args.image,
        "--manifest",
        str(manifest),
        "--archives",
        str(archives),
        "--output-root",
        str(output),
        "--scratch-root",
        str(args.root / "scratch"),
        "--workers",
        "1",
        "--timeout",
        "30",
        "--memory-mb",
        "768",
        "--work-mb",
        "768",
    ]
    checked([*common, "--mode", "preflight"])
    checked([*common, "--mode", "screen"])
    screen_receipt = json.loads(
        (output / "04_screen" / "synthetic_repo" / "receipt.json").read_text(
            encoding="utf-8"
        )
    )
    if screen_receipt.get("screen_selected") != 1:
        raise RuntimeError(f"synthetic V2 smoke screen did not select the killed mutant: {screen_receipt}")
    checked([*common, "--mode", "certify"])
    receipt = json.loads(
        (output / "05_certification" / "synthetic_repo" / "receipt.json").read_text(
            encoding="utf-8"
        )
    )
    if receipt.get("execution_admitted") != 1 or receipt.get("training_admitted") != 0:
        raise RuntimeError(f"synthetic V2 smoke did not Gold-certify exactly one job: {receipt}")
    print(json.dumps({
        "status": "PASS",
        "job_id": job_id,
        "receipt": str((output / "05_certification" / "synthetic_repo" / "receipt.json").resolve()),
        "execution_admitted": 1,
        "screen_selected": 1,
        "training_admitted": 0,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
