#!/usr/bin/env python3
"""Build a Mutation V2 image as an immutable child of an audited repo image."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, safe_member_path, sha256_bytes, sha256_file


CONTEXT = ROOT / "docker" / "coqtok_v7_mutation_v2"
DEFAULT_DOCKERFILE = CONTEXT / "Dockerfile.wrapper"
DEFAULT_RECEIPTS = Path(r"D:\PQode\M2Data\mutation_gold_v2\01_environment_builds\receipts")
CONTEXT_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run(command: list[str], *, timeout: float = 1800) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )
    if result.returncode:
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        raise RuntimeError(
            f"command failed ({result.returncode}): {command!r}\n"
            f"stdout:\n{stdout[-8000:]}\nstderr:\n{stderr[-8000:]}"
        )
    return result


def inspect(reference: str) -> dict[str, Any]:
    rows = json.loads(run(["docker", "image", "inspect", reference], timeout=60).stdout)
    if len(rows) != 1:
        raise RuntimeError("docker image reference is ambiguous")
    item = rows[0]
    return {
        "reference": reference,
        "id": item["Id"],
        "created": item.get("Created"),
        "labels": dict(sorted((((item.get("Config") or {}).get("Labels")) or {}).items())),
        "repo_digests": sorted(item.get("RepoDigests") or []),
    }


def directory_evidence(path: Path) -> dict[str, Any]:
    """Hash every regular build-context file without following links."""
    digest = hashlib.sha256()
    files = 0
    total_bytes = 0
    for item in sorted(path.rglob("*"), key=lambda value: value.relative_to(path).as_posix()):
        if item.is_symlink():
            raise RuntimeError(f"named build context contains a symlink: {item}")
        if not item.is_file():
            continue
        relative = item.relative_to(path).as_posix()
        file_hash = sha256_file(item)
        size = item.stat().st_size
        digest.update(json.dumps(
            [relative, size, file_hash],
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8"))
        digest.update(b"\n")
        files += 1
        total_bytes += size
    if not files:
        raise RuntimeError(f"named build context is empty: {path}")
    return {
        "path": str(path.resolve()),
        "files": files,
        "bytes": total_bytes,
        "tree_sha256": digest.hexdigest(),
    }


def archive_evidence(path: Path) -> dict[str, Any]:
    """Compute the same content-tree identity directly from a frozen tar."""
    digest = hashlib.sha256()
    rows: list[tuple[str, int, str]] = []
    with tarfile.open(path, "r") as bundle:
        seen: set[str] = set()
        for member in bundle:
            relative = safe_member_path(member.name.rstrip("/"), field="tar member")
            if relative in seen:
                raise RuntimeError(f"duplicate frozen tar member: {relative}")
            seen.add(relative)
            if member.isdir():
                continue
            if not member.isfile():
                raise RuntimeError(f"frozen build context contains a non-file member: {relative}")
            stream = bundle.extractfile(member)
            if stream is None:
                raise RuntimeError(f"frozen tar member is unreadable: {relative}")
            with stream:
                raw = stream.read()
            rows.append((relative, len(raw), sha256_bytes(raw)))
    for relative, size, file_hash in sorted(rows):
        digest.update(json.dumps(
            [relative, size, file_hash],
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8"))
        digest.update(b"\n")
    if not rows:
        raise RuntimeError(f"frozen build-context archive is empty: {path}")
    return {
        "path": str(path.resolve()),
        "archive_sha256": sha256_file(path),
        "files": len(rows),
        "bytes": sum(row[1] for row in rows),
        "tree_sha256": digest.hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base-image", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dockerfile", type=Path, default=DEFAULT_DOCKERFILE)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument(
        "--build-context",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="additional BuildKit local context; repeatable and content-hashed",
    )
    parser.add_argument(
        "--build-context-archive",
        action="append",
        default=[],
        metavar="NAME=ARCHIVE",
        help="verify a named context is byte-identical to one frozen tar",
    )
    args = parser.parse_args()
    if not args.dockerfile.is_file():
        raise FileNotFoundError(args.dockerfile)
    runner = CONTEXT / "strict_phase_runner.py"
    runner_sha = sha256_file(runner)
    base = inspect(args.base_image)
    if (base.get("labels") or {}).get("org.pqode.repo") != args.repo:
        raise RuntimeError("base image repo label mismatch")
    named_contexts: dict[str, dict[str, Any]] = {}
    build_context_args: list[str] = []
    for raw_context in args.build_context:
        if "=" not in raw_context:
            parser.error("--build-context must be NAME=PATH")
        name, raw_path = raw_context.split("=", 1)
        context_path = Path(raw_path)
        if not CONTEXT_NAME.fullmatch(name) or name in named_contexts:
            parser.error(f"invalid or duplicate build-context name: {name!r}")
        if not context_path.is_dir():
            parser.error(f"build-context directory is missing: {context_path}")
        named_contexts[name] = directory_evidence(context_path)
        build_context_args.extend(("--build-context", f"{name}={context_path.resolve()}"))
    archive_bindings: dict[str, dict[str, Any]] = {}
    for raw_binding in args.build_context_archive:
        if "=" not in raw_binding:
            parser.error("--build-context-archive must be NAME=ARCHIVE")
        name, raw_archive = raw_binding.split("=", 1)
        archive_path = Path(raw_archive)
        if name not in named_contexts or name in archive_bindings:
            parser.error(f"archive binding has unknown or duplicate context: {name!r}")
        if not archive_path.is_file():
            parser.error(f"build-context archive is missing: {archive_path}")
        frozen = archive_evidence(archive_path)
        local = named_contexts[name]
        if any(frozen[field] != local[field] for field in ("files", "bytes", "tree_sha256")):
            raise RuntimeError(f"named context {name!r} is not byte-identical to {archive_path}")
        archive_bindings[name] = frozen
    command = [
        "docker",
        "build",
        *build_context_args,
        "--file",
        str(args.dockerfile),
        "--build-arg",
        f"BASE_IMAGE={args.base_image}",
        "--label",
        f"org.pqode.repo={args.repo}",
        "--label",
        "org.pqode.mutation.schema=v2",
        "--label",
        f"org.pqode.runner.sha256={runner_sha}",
        "--label",
        f"org.pqode.base.image.id={base['id']}",
        "--tag",
        args.tag,
        str(CONTEXT),
    ]
    built = run(command)
    image = inspect(args.tag)
    labels = image["labels"]
    if labels.get("org.pqode.runner.sha256") != runner_sha:
        raise RuntimeError("built image runner label mismatch")
    if labels.get("org.pqode.base.image.id") != base["id"]:
        raise RuntimeError("built image base label mismatch")
    freeze = run([
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python",
        image["id"],
        "-m",
        "pip",
        "freeze",
        "--all",
    ], timeout=180).stdout
    runner_check = run([
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python",
        image["id"],
        "-c",
        (
            "import hashlib,pathlib;"
            "print(hashlib.sha256(pathlib.Path('/opt/pqode_strict_phase_runner.py').read_bytes()).hexdigest())"
        ),
    ], timeout=60).stdout.strip()
    if runner_check != runner_sha:
        raise RuntimeError("strict runner bytes inside image do not match workspace")
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationEnvironmentBuildV2",
        "created_utc": now_utc(),
        "status": "IMAGE_BUILT_AWAITING_BASELINE_PREFLIGHT",
        "repo": args.repo,
        "base_image": base,
        "dockerfile": {
            "path": str(args.dockerfile.resolve()),
            "sha256": sha256_file(args.dockerfile),
        },
        "builder": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "named_build_contexts": named_contexts,
        "named_build_context_archives": archive_bindings,
        "strict_runner": {
            "path": str(runner.resolve()),
            "sha256": runner_sha,
            "inside_image_sha256": runner_check,
        },
        "build_log": {
            "stdout_sha256": hashlib.sha256(built.stdout.encode()).hexdigest(),
            "stderr_sha256": hashlib.sha256(built.stderr.encode()).hexdigest(),
        },
        "image": image,
        "pip_freeze": freeze.splitlines(),
        "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
    }
    receipt_path = args.receipt or (DEFAULT_RECEIPTS / f"{args.repo}.json")
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "repo": args.repo,
        "base_image_id": base["id"],
        "image_id": image["id"],
        "receipt": str(receipt_path.resolve()),
        "pip_packages": len(receipt["pip_freeze"]),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
