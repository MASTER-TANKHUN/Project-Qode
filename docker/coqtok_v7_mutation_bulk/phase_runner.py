#!/usr/bin/env python3
"""Trusted in-container runner for one four-phase mutation admission job."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any


PHASES = (
    ("original_before", "original.py"),
    ("mutant_first", "mutant.py"),
    ("mutant_repeat", "mutant.py"),
    ("original_after", "original.py"),
)


def safe_relative(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("sandbox member must be a non-empty POSIX path")
    if value.startswith("/") or "//" in value:
        raise ValueError(f"unsafe sandbox member: {value!r}")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"unsafe sandbox member: {value!r}")
    if PurePosixPath(value).as_posix() != value:
        raise ValueError(f"non-canonical sandbox member: {value!r}")
    return value


def bounded(raw: bytes, limit: int) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "truncated": len(raw) > limit,
        "head": raw[:limit].decode("utf-8", errors="replace"),
    }


def reset_tree(seed: Path, tree: Path) -> None:
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(seed, tree, symlinks=False)


def apply_repo_overlay(seed: Path) -> dict[str, Any] | None:
    """Apply immutable, image-baked generated files to the frozen source tree."""
    overlay = Path("/opt/repo_overlay")
    if not overlay.exists():
        return None
    if not overlay.is_dir():
        raise RuntimeError("repo overlay is not a directory")
    files = sorted(path for path in overlay.rglob("*") if path.is_file())
    for source in files:
        relative = source.relative_to(overlay)
        target = seed / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return {
        "root": str(overlay),
        "files": [
            {
                "member": source.relative_to(overlay).as_posix(),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            for source in files
        ],
    }


def run_phase(
    phase: str,
    replacement_name: str,
    *,
    seed: Path,
    tree: Path,
    job_dir: Path,
    source_member: str,
    tests: list[str],
    timeout_s: float,
    output_limit: int,
) -> dict[str, Any]:
    reset_tree(seed, tree)
    replacement = job_dir / replacement_name
    target = tree.joinpath(*PurePosixPath(source_member).parts)
    if not replacement.is_file() or not target.is_file():
        raise RuntimeError(f"phase input missing: {replacement} -> {target}")
    shutil.copyfile(replacement, target)
    plugins = [item for item in os.environ.get("PQODE_PYTEST_PLUGINS", "").split(",") if item]
    if len(plugins) > 8 or any(
        len(item) > 128 or not all(part.isidentifier() for part in item.split("."))
        for item in plugins
    ):
        raise RuntimeError("invalid image-baked pytest plugin list")
    plugin_args = [argument for item in plugins for argument in ("-p", item)]
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--disable-warnings",
        "--maxfail=1",
        "-W",
        "ignore:pkg_resources is deprecated as an API:DeprecationWarning",
        *plugin_args,
        *tests,
    ]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=tree,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
        exit_code = int(process.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        exit_code = 124
    return {
        "phase": phase,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "pytest_plugins": plugins,
        "stdout": bounded(stdout, output_limit),
        "stderr": bounded(stderr, output_limit),
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: phase_runner.py /job/job.json")
    job_dir = Path("/job")
    contract = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    source_member = safe_relative(contract.get("source_member"))
    tests_raw = contract.get("tests")
    if not isinstance(tests_raw, list) or not tests_raw or len(tests_raw) > 8:
        raise ValueError("tests must contain 1..8 paths")
    tests = [safe_relative(item) for item in tests_raw]
    timeout_s = float(contract.get("timeout_seconds"))
    output_limit = int(contract.get("output_limit_bytes"))
    if not 0 < timeout_s <= 600 or not 1024 <= output_limit <= 1 << 20:
        raise ValueError("sandbox bounds are invalid")

    repo = Path("/repo")
    seed = Path("/work/seed")
    tree = Path("/work/tree")
    if seed.exists() or tree.exists():
        raise RuntimeError("work tmpfs was not empty at container start")
    shutil.copytree(repo, seed, symlinks=False)
    overlay = apply_repo_overlay(seed)
    phases: dict[str, dict[str, Any]] = {}
    for phase, replacement_name in PHASES:
        phases[phase] = run_phase(
            phase,
            replacement_name,
            seed=seed,
            tree=tree,
            job_dir=job_dir,
            source_member=source_member,
            tests=tests,
            timeout_s=timeout_s,
            output_limit=output_limit,
        )
    sys.stdout.write(json.dumps({
        "schema": "CoQTokV7ContainerPhasesV1",
        "repo_overlay": overlay,
        "phases": phases,
    }))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
