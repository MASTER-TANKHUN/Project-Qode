from __future__ import annotations

import ast
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts.audit_coqtok_v7_mutation_supply import mutation_sites
from scripts.run_coqtok_v7_mutation_pilot import docker_command
from train.coqtok_v7_mutation import (
    CANDIDATE_SCHEMA,
    CANDIDATE_STATUS,
    MutationContractError,
    atomic_write_text,
    classify_execution,
    materialize_mutation,
    safe_extract_archive,
    safe_member_path,
)


SOURCE = b"""\
def f(a, b, flag=True):
    if a >= 3 and not flag:
        return a + b
    b += 1
    return -b
"""


def _job(site: dict, raw: bytes = SOURCE) -> dict:
    return {
        "schema": CANDIDATE_SCHEMA,
        "status": CANDIDATE_STATUS,
        "job_id": "1" * 64,
        "repo": "repo",
        "archive": "repo.abc.tar",
        "archive_sha256": "2" * 64,
        "module": "pkg.mod",
        "source_member": "pkg/mod.py",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "selected_test_members": ["tests/test_mod.py"],
        "mutation": site,
    }


@pytest.mark.parametrize(
    "kind",
    [
        "compare_operator",
        "binary_operator",
        "boolean_operator",
        "augmented_operator",
        "remove_unary_not",
        "unary_sign",
        "flip_boolean",
        "numeric_boundary",
        "negate_condition",
        "replace_return_value",
    ],
)
def test_every_audited_mutation_kind_materializes_one_valid_change(kind: str) -> None:
    sites, error = mutation_sites(SOURCE)
    assert error is None
    site = next(item for item in sites if item["kind"] == kind)
    result = materialize_mutation(SOURCE, _job(site))
    assert result.original_roundtrip != result.mutant
    assert result.unified_diff
    ast.parse(result.original_roundtrip)
    ast.parse(result.mutant)


@pytest.mark.parametrize("path", ["../x.py", "/x.py", "a/../../x.py", "a\\x.py", "a//x.py"])
def test_member_paths_fail_closed_on_escape_or_noncanonical_input(path: str) -> None:
    with pytest.raises(MutationContractError):
        safe_member_path(path, field="member")


def test_safe_archive_extraction_rejects_links(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as bundle:
        data = b"ok"
        ordinary = tarfile.TarInfo("pkg/x.py")
        ordinary.size = len(data)
        bundle.addfile(ordinary, io.BytesIO(data))
        link = tarfile.TarInfo("pkg/link.py")
        link.type = tarfile.SYMTYPE
        link.linkname = "x.py"
        bundle.addfile(link)
    with pytest.raises(MutationContractError, match="special member"):
        safe_extract_archive(archive, tmp_path / "out")


def _phase(exit_code: int, *, timed_out: bool = False) -> dict:
    return {"exit_code": exit_code, "timed_out": timed_out}


def test_admission_requires_two_original_passes_and_two_mutant_failures() -> None:
    phases = {
        "original_before": _phase(0),
        "mutant_first": _phase(1),
        "mutant_repeat": _phase(1),
        "original_after": _phase(0),
    }
    assert classify_execution(phases) == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"
    phases["mutant_repeat"] = _phase(0)
    assert classify_execution(phases) == "REJECT_MUTANT_NONDETERMINISTIC"
    phases["mutant_first"] = _phase(0)
    assert classify_execution(phases) == "REJECT_MUTANT_SURVIVED"
    phases["original_after"] = _phase(1)
    assert classify_execution(phases) == "REJECT_ORIGINAL_NOT_STABLY_PASSING"


def test_docker_command_contains_hard_sandbox_and_uses_argv_for_test_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    replacement = tmp_path / "source.py"
    repo.mkdir()
    replacement.write_text("pass\n", encoding="utf-8")
    command = docker_command(
        image_id="sha256:" + "a" * 64,
        container_name="pqode-v7-mut-test-original",
        repository=repo,
        replacement=replacement,
        source_member="pkg/mod.py",
        tests=["tests/test_mod.py"],
        cpus=0.5,
        memory_mb=512,
        pids_limit=32,
    )
    joined = json.dumps(command)
    assert '"--network", "none"' in joined
    assert '"--read-only"' in joined
    assert '"--cap-drop", "ALL"' in joined
    assert '"no-new-privileges:true"' in joined
    assert '"65534:65534"' in joined
    assert "pkg_resources is deprecated as an API" in joined
    assert command[-2:] == ["pkg/mod.py", "tests/test_mod.py"]


def test_atomic_evidence_writer_preserves_the_hashed_lf_bytes(tmp_path: Path) -> None:
    path = tmp_path / "evidence.jsonl"
    atomic_write_text(path, "one\ntwo\n")
    assert path.read_bytes() == b"one\ntwo\n"
