#!/usr/bin/env python3
"""Build the immutable Hydra Full-v7 sandbox image and its ANTLR overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import (  # noqa: E402
    MutationContractError,
    atomic_write_text,
    safe_extract_archive,
    sha256_file,
)


DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
DEFAULT_TEMPLATE = ROOT / "docker" / "coqtok_v7_mutation_bulk"
DEFAULT_RECEIPT = (
    ROOT / "results" / "m2_2arm_40m" / "environment_builds" /
    "facebookresearch_hydra.json"
)
GRAMMARS = (
    "hydra/grammar/OverrideLexer.g4",
    "hydra/grammar/OverrideParser.g4",
)
ANTLR_JAR = "build_helpers/bin/antlr-4.9.3-complete.jar"
REQUIRED_GENERATED = {
    "OverrideLexer.py",
    "OverrideParser.py",
    "OverrideParserVisitor.py",
}
NORMALIZED_MTIME = 946684800  # 2000-01-01T00:00:00Z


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


def resolve_archive(archives: Path) -> Path:
    matches = sorted(archives.glob("facebookresearch_hydra.*.tar"))
    if len(matches) != 1:
        raise MutationContractError(f"expected one frozen Hydra archive, found {len(matches)}")
    return matches[0].resolve()


def file_manifest(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise MutationContractError(f"generated overlay contains a symlink: {path}")
        if path.is_file():
            rows.append({
                "member": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return rows


def normalize_context_metadata(root: Path) -> None:
    """Remove host/temp-directory timestamps from the Docker build context."""
    paths = [root, *sorted(root.rglob("*"))]
    for path in paths:
        if path.is_symlink():
            raise MutationContractError(f"Docker context contains a symlink: {path}")
        os.utime(path, (NORMALIZED_MTIME, NORMALIZED_MTIME))


def inspect_image(tag: str) -> dict[str, Any]:
    result = checked(["docker", "image", "inspect", tag])
    rows = json.loads(result.stdout)
    if len(rows) != 1 or not str(rows[0].get("Id", "")).startswith("sha256:"):
        raise MutationContractError("Docker did not return one immutable image ID")
    row = rows[0]
    return {
        "tag": tag,
        "id": row["Id"],
        "size": int(row.get("Size") or 0),
        "labels": (row.get("Config") or {}).get("Labels") or {},
        "repo_digests": row.get("RepoDigests") or [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--tag", default="pqode/coqtok-v7-mutation-hydra-bulk:20260823")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    args = parser.parse_args()

    archive = resolve_archive(args.archives)
    template_files = ("Dockerfile.hydra", "phase_runner.py")
    for name in template_files:
        if not (args.template / name).is_file():
            raise MutationContractError(f"image template is missing: {name}")

    with tempfile.TemporaryDirectory(prefix="pqode_hydra_env_") as temporary:
        temp = Path(temporary)
        source = temp / "source"
        extraction = safe_extract_archive(archive, source)
        output = source / "hydra" / "grammar" / "gen"
        output.mkdir(parents=True, exist_ok=True)
        jar = source.joinpath(*ANTLR_JAR.split("/"))
        antlr_jar_sha256 = sha256_file(jar)
        generation: list[dict[str, Any]] = []
        for grammar_member in GRAMMARS:
            grammar = source.joinpath(*grammar_member.split("/"))
            command = [
                "java", "-jar", ANTLR_JAR, "-Dlanguage=Python3",
                "-o", "hydra/grammar/gen", "-Xexact-output-dir", "-visitor", grammar_member,
            ]
            result = checked(command, cwd=source)
            generation.append({
                "grammar": grammar_member,
                "grammar_sha256": sha256_file(grammar),
                "command": ["java", "-jar", ANTLR_JAR, "-Dlanguage=Python3", "-o",
                            "hydra/grammar/gen", "-Xexact-output-dir", "-visitor", grammar_member],
                "stdout_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
                "stderr_sha256": hashlib.sha256(result.stderr.encode("utf-8")).hexdigest(),
            })

        generated = file_manifest(output)
        generated_names = {row["member"] for row in generated}
        missing = sorted(REQUIRED_GENERATED - generated_names)
        if missing:
            raise MutationContractError(f"ANTLR overlay is incomplete: {missing}")

        context = temp / "context"
        context.mkdir()
        shutil.copy2(args.template / "Dockerfile.hydra", context / "Dockerfile.hydra")
        shutil.copy2(args.template / "phase_runner.py", context / "phase_runner.py")
        overlay = context / "repo_overlay" / "hydra" / "grammar" / "gen"
        shutil.copytree(output, overlay)
        normalize_context_metadata(context)
        build = checked([
            "docker", "build", "--pull=false", "--file", "Dockerfile.hydra",
            "--tag", args.tag, ".",
        ], cwd=context)
        image = inspect_image(args.tag)

    receipt = {
        "schema": "CoQTokV7RepoEnvironmentBuildV1",
        "created_utc": now_utc(),
        "repo": "facebookresearch_hydra",
        "archive": str(archive),
        "archive_sha256": sha256_file(archive),
        "safe_extraction": extraction,
        "generator": {
            "antlr_jar": ANTLR_JAR,
            "antlr_jar_sha256": antlr_jar_sha256,
            "invocations": generation,
        },
        "generated_overlay": generated,
        "templates": {
            name: sha256_file(args.template / name) for name in template_files
        },
        "docker_build_log": {
            "stdout_sha256": hashlib.sha256(build.stdout.encode("utf-8")).hexdigest(),
            "stderr_sha256": hashlib.sha256(build.stderr.encode("utf-8")).hexdigest(),
        },
        "image": image,
        "status": "READY_FOR_HARD_SANDBOX_EXECUTION",
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.receipt, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
