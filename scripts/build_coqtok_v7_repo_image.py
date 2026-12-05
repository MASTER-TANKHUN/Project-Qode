#!/usr/bin/env python3
"""Build and receipt one pinned Full-v7 repository sandbox image."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import (  # noqa: E402
    MutationContractError,
    atomic_write_text,
    sha256_file,
)


DEFAULT_CONTEXT = ROOT / "docker" / "coqtok_v7_mutation_bulk"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def checked(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise MutationContractError(f"command failed ({result.returncode}): {detail}")
    return result


def inspect_image(reference: str) -> dict[str, Any]:
    rows = json.loads(checked(["docker", "image", "inspect", reference]).stdout)
    if len(rows) != 1 or not str(rows[0].get("Id", "")).startswith("sha256:"):
        raise MutationContractError("Docker did not return one immutable image ID")
    row = rows[0]
    return {
        "requested": reference,
        "id": row["Id"],
        "created": row.get("Created"),
        "size": int(row.get("Size") or 0),
        "labels": (row.get("Config") or {}).get("Labels") or {},
        "repo_digests": row.get("RepoDigests") or [],
        "rootfs_layers": (row.get("RootFS") or {}).get("Layers") or [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--dockerfile", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--smoke-imports", default="")
    args = parser.parse_args()
    dockerfile = args.context / args.dockerfile
    runner = args.context / "phase_runner.py"
    for path in (dockerfile, runner):
        if not path.is_file():
            raise MutationContractError(f"image input is missing: {path}")

    build = checked([
        "docker", "build", "--pull=false", "--file", args.dockerfile,
        "--tag", args.tag, ".",
    ], cwd=args.context)
    image = inspect_image(args.tag)
    if image["labels"].get("org.pqode.repo") != args.repo:
        raise MutationContractError("built image repo label does not match --repo")

    freeze = checked([
        "docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
        image["id"], "-m", "pip", "freeze", "--all",
    ]).stdout
    imports = [item for item in args.smoke_imports.split(",") if item]
    if any(not all(part.isidentifier() for part in item.split(".")) for item in imports):
        raise MutationContractError("--smoke-imports contains an invalid module")
    smoke = None
    if imports:
        statement = ";".join(f"import {item}" for item in imports)
        result = checked([
            "docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
            image["id"], "-c", statement,
        ])
        smoke = {
            "imports": imports,
            "stdout_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
            "stderr_sha256": hashlib.sha256(result.stderr.encode("utf-8")).hexdigest(),
        }

    receipt = {
        "schema": "CoQTokV7RepoEnvironmentBuildV1",
        "created_utc": now_utc(),
        "repo": args.repo,
        "status": "READY_FOR_REPO_SMOKE",
        "inputs": {
            "dockerfile": str(dockerfile.resolve()),
            "dockerfile_sha256": sha256_file(dockerfile),
            "phase_runner": str(runner.resolve()),
            "phase_runner_sha256": sha256_file(runner),
        },
        "docker_build_log": {
            "stdout_sha256": hashlib.sha256(build.stdout.encode("utf-8")).hexdigest(),
            "stderr_sha256": hashlib.sha256(build.stderr.encode("utf-8")).hexdigest(),
        },
        "image": image,
        "pip_freeze": freeze.splitlines(),
        "pip_freeze_sha256": hashlib.sha256(freeze.encode("utf-8")).hexdigest(),
        "smoke": smoke,
    }
    receipt_path = args.receipt or (
        ROOT / "results" / "m2_2arm_40m" / "environment_builds" / f"{args.repo}.json"
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
