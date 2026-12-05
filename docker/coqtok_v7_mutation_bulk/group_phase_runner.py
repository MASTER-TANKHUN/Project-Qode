#!/usr/bin/env python3
"""Trusted in-container runner for batched grouped mutation admission jobs.

Processes multiple groups in a single container invocation to amortise Docker
lifecycle overhead.  Each group shares one baseline (original_before +
original_after).  If the baseline fails, all candidates in the group are
rejected without running mutant phases.

Input:  /job/batch.json  (schema CoQTokV7ContainerBatchJobV1)
Output: single JSON object on stdout (schema CoQTokV7ContainerBatchPhasesV1)
"""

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
    replacement_path: Path,
    *,
    seed: Path,
    tree: Path,
    source_member: str,
    tests: list[str],
    timeout_s: float,
    output_limit: int,
) -> dict[str, Any]:
    reset_tree(seed, tree)
    target = tree.joinpath(*PurePosixPath(source_member).parts)
    if not replacement_path.is_file() or not target.is_file():
        raise RuntimeError(f"phase input missing: {replacement_path} -> {target}")
    shutil.copyfile(replacement_path, target)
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


def prepare_seed(repo: Path, seed: Path) -> dict[str, Any] | None:
    """Create a fresh seed tree from /repo and apply the repo overlay."""
    if seed.exists():
        shutil.rmtree(seed)
    shutil.copytree(repo, seed, symlinks=False)
    return apply_repo_overlay(seed)


def run_group(
    group: dict[str, Any],
    *,
    job_dir: Path,
    repo: Path,
    seed: Path,
    tree: Path,
    timeout_s: float,
    output_limit: int,
) -> dict[str, Any]:
    """Execute one group: baseline pair, then conditionally all mutants."""
    group_id = group["group_id"]
    source_member = safe_relative(group["source_member"])
    tests_raw = group["tests"]
    if not isinstance(tests_raw, list) or not tests_raw or len(tests_raw) > 8:
        raise ValueError("tests must contain 1..8 paths")
    tests = [safe_relative(item) for item in tests_raw]

    mutants = group.get("mutants", [])
    if len(mutants) > 50:
        raise ValueError("too many mutants in one group (max 50)")

    # Fresh seed per group for isolation
    overlay = prepare_seed(repo, seed)

    original_file = job_dir / group["original_file"]

    # Phase A: original_before
    original_before = run_phase(
        "original_before", original_file,
        seed=seed, tree=tree,
        source_member=source_member, tests=tests,
        timeout_s=timeout_s, output_limit=output_limit,
    )

    # Phase B: original_after
    original_after = run_phase(
        "original_after", original_file,
        seed=seed, tree=tree,
        source_member=source_member, tests=tests,
        timeout_s=timeout_s, output_limit=output_limit,
    )

    # Early-exit: if baseline fails, skip all mutants
    baseline_timed_out = (
        original_before.get("timed_out") or original_after.get("timed_out")
    )
    baseline_failed = (
        original_before["exit_code"] != 0 or original_after["exit_code"] != 0
    )

    if baseline_timed_out or baseline_failed:
        return {
            "group_id": group_id,
            "original_before": original_before,
            "original_after": original_after,
            "original_skipped_mutants": True,
            "mutant_phases": {},
            "repo_overlay": overlay,
        }

    # Baseline passed — run each mutant twice
    mutant_phases: dict[str, dict[str, Any]] = {}
    for mutant in mutants:
        mutant_job_id = mutant["job_id"]
        mutant_file = job_dir / mutant["filename"]
        index = mutant["index"]

        first = run_phase(
            f"mutant_{index}_first", mutant_file,
            seed=seed, tree=tree,
            source_member=source_member, tests=tests,
            timeout_s=timeout_s, output_limit=output_limit,
        )
        repeat = run_phase(
            f"mutant_{index}_repeat", mutant_file,
            seed=seed, tree=tree,
            source_member=source_member, tests=tests,
            timeout_s=timeout_s, output_limit=output_limit,
        )
        mutant_phases[mutant_job_id] = {"first": first, "repeat": repeat}

    return {
        "group_id": group_id,
        "original_before": original_before,
        "original_after": original_after,
        "original_skipped_mutants": False,
        "mutant_phases": mutant_phases,
        "repo_overlay": overlay,
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: group_phase_runner.py /job/batch.json")
    job_dir = Path("/job")
    batch = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if batch.get("schema") != "CoQTokV7ContainerBatchJobV1":
        raise ValueError("wrong batch job schema")

    timeout_s = float(batch["timeout_seconds"])
    output_limit = int(batch["output_limit_bytes"])
    if not 0 < timeout_s <= 600 or not 1024 <= output_limit <= 1 << 20:
        raise ValueError("sandbox bounds are invalid")

    groups = batch["groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("batch must contain at least one group")

    repo = Path("/repo")
    seed = Path("/work/seed")
    tree = Path("/work/tree")
    if seed.exists() or tree.exists():
        raise RuntimeError("work tmpfs was not empty at container start")

    results: list[dict[str, Any]] = []
    for group in groups:
        result = run_group(
            group,
            job_dir=job_dir,
            repo=repo,
            seed=seed,
            tree=tree,
            timeout_s=timeout_s,
            output_limit=output_limit,
        )
        results.append(result)
        # Clean up tree between groups to free tmpfs
        if tree.exists():
            shutil.rmtree(tree)

    sys.stdout.write(json.dumps({
        "schema": "CoQTokV7ContainerBatchPhasesV1",
        "groups": results,
    }))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
