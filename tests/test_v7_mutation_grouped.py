"""Tests for grouped mutation runner with baseline deduplication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from train.coqtok_v7_mutation import (
    CANDIDATE_SCHEMA,
    CANDIDATE_STATUS,
    EXECUTION_SCHEMA,
    MutationContractError,
    build_group_key,
    canonical_json,
    classify_execution,
    classify_grouped_execution,
    sha256_bytes,
)
from scripts.run_coqtok_v7_mutation_grouped import (
    build_groups,
    docker_batch_command,
    _make_reject_row,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _job(
    job_id: str = "a" * 64,
    source_member: str = "pkg/mod.py",
    source_sha256: str = "b" * 64,
    archive_sha256: str = "c" * 64,
    test_members: list[str] | None = None,
    repo: str = "test_repo",
    module: str = "pkg.mod",
) -> dict[str, Any]:
    return {
        "schema": CANDIDATE_SCHEMA,
        "status": CANDIDATE_STATUS,
        "job_id": job_id,
        "repo": repo,
        "archive": "test.tar",
        "archive_sha256": archive_sha256,
        "module": module,
        "source_member": source_member,
        "source_sha256": source_sha256,
        "selected_test_members": test_members or ["tests/test_mod.py"],
        "mutation": {
            "kind": "flip_boolean",
            "line": 1,
            "column": 0,
            "end_line": 1,
            "end_column": 4,
            "original": "True",
            "replacement": "False",
        },
    }


def _phase(exit_code: int, *, timed_out: bool = False) -> dict[str, Any]:
    return {
        "phase": "test",
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_seconds": 0.5,
        "pytest_plugins": [],
        "stdout": {"sha256": "0" * 64, "bytes": 0, "truncated": False, "head": ""},
        "stderr": {"sha256": "0" * 64, "bytes": 0, "truncated": False, "head": ""},
    }


# ---------------------------------------------------------------------------
# build_group_key
# ---------------------------------------------------------------------------

class TestBuildGroupKey:
    def test_same_baseline_produces_same_key(self) -> None:
        job1 = _job(job_id="1" * 64)
        job2 = _job(job_id="2" * 64)
        assert build_group_key(job1) == build_group_key(job2)

    def test_different_source_member_produces_different_key(self) -> None:
        job1 = _job(source_member="pkg/a.py")
        job2 = _job(source_member="pkg/b.py")
        assert build_group_key(job1) != build_group_key(job2)

    def test_different_tests_produces_different_key(self) -> None:
        job1 = _job(test_members=["tests/test_a.py"])
        job2 = _job(test_members=["tests/test_b.py"])
        assert build_group_key(job1) != build_group_key(job2)

    def test_different_source_sha_produces_different_key(self) -> None:
        job1 = _job(source_sha256="d" * 64)
        job2 = _job(source_sha256="e" * 64)
        assert build_group_key(job1) != build_group_key(job2)

    def test_different_archive_sha_produces_different_key(self) -> None:
        job1 = _job(archive_sha256="f" * 64)
        job2 = _job(archive_sha256="0" * 64)
        assert build_group_key(job1) != build_group_key(job2)

    def test_key_is_a_four_tuple(self) -> None:
        key = build_group_key(_job())
        assert isinstance(key, tuple)
        assert len(key) == 4
        assert all(isinstance(k, str) for k in key)


# ---------------------------------------------------------------------------
# build_groups
# ---------------------------------------------------------------------------

class TestBuildGroups:
    def test_partitions_correctly(self) -> None:
        jobs = [
            _job(job_id="1" * 64, source_member="pkg/a.py"),
            _job(job_id="2" * 64, source_member="pkg/a.py"),
            _job(job_id="3" * 64, source_member="pkg/a.py"),
            _job(job_id="4" * 64, source_member="pkg/b.py"),
            _job(job_id="5" * 64, source_member="pkg/b.py"),
        ]
        groups = build_groups(jobs)
        assert len(groups) == 2
        sizes = sorted(len(v) for v in groups.values())
        assert sizes == [2, 3]
        # All jobs accounted for
        total = sum(len(v) for v in groups.values())
        assert total == 5

    def test_single_job_forms_its_own_group(self) -> None:
        jobs = [_job(job_id="1" * 64)]
        groups = build_groups(jobs)
        assert len(groups) == 1
        assert len(list(groups.values())[0]) == 1

    def test_all_unique_sources_all_separate_groups(self) -> None:
        jobs = [
            _job(job_id=f"{i}" * 64, source_member=f"pkg/mod{i}.py")
            for i in range(5)
        ]
        groups = build_groups(jobs)
        assert len(groups) == 5

    def test_preserves_job_order_within_group(self) -> None:
        jobs = [
            _job(job_id=f"{i}" * 64, source_member="pkg/a.py")
            for i in range(10)
        ]
        groups = build_groups(jobs)
        assert len(groups) == 1
        group_jobs = list(groups.values())[0]
        assert [j["job_id"] for j in group_jobs] == [j["job_id"] for j in jobs]


# ---------------------------------------------------------------------------
# classify_grouped_execution
# ---------------------------------------------------------------------------

class TestClassifyGroupedExecution:
    def test_admit_requires_two_original_passes_and_two_mutant_failures(self) -> None:
        result = classify_grouped_execution(
            _phase(0), _phase(0), _phase(1), _phase(1),
        )
        assert result == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"

    def test_original_before_fail_rejects(self) -> None:
        result = classify_grouped_execution(
            _phase(1), _phase(0), _phase(1), _phase(1),
        )
        assert result == "REJECT_ORIGINAL_NOT_STABLY_PASSING"

    def test_original_after_fail_rejects(self) -> None:
        result = classify_grouped_execution(
            _phase(0), _phase(1), _phase(1), _phase(1),
        )
        assert result == "REJECT_ORIGINAL_NOT_STABLY_PASSING"

    def test_both_original_fail_rejects(self) -> None:
        result = classify_grouped_execution(
            _phase(1), _phase(1), _phase(1), _phase(1),
        )
        assert result == "REJECT_ORIGINAL_NOT_STABLY_PASSING"

    def test_mutant_survived(self) -> None:
        result = classify_grouped_execution(
            _phase(0), _phase(0), _phase(0), _phase(0),
        )
        assert result == "REJECT_MUTANT_SURVIVED"

    def test_mutant_nondeterministic(self) -> None:
        result = classify_grouped_execution(
            _phase(0), _phase(0), _phase(1), _phase(0),
        )
        assert result == "REJECT_MUTANT_NONDETERMINISTIC"

        result2 = classify_grouped_execution(
            _phase(0), _phase(0), _phase(0), _phase(1),
        )
        assert result2 == "REJECT_MUTANT_NONDETERMINISTIC"

    def test_timeout_any_phase_rejects(self) -> None:
        for phases in [
            (_phase(0, timed_out=True), _phase(0), _phase(1), _phase(1)),
            (_phase(0), _phase(0, timed_out=True), _phase(1), _phase(1)),
            (_phase(0), _phase(0), _phase(1, timed_out=True), _phase(1)),
            (_phase(0), _phase(0), _phase(1), _phase(1, timed_out=True)),
        ]:
            result = classify_grouped_execution(*phases)
            assert result == "REJECT_TIMEOUT"

    def test_matches_classify_execution_for_all_decision_paths(self) -> None:
        """Verify grouped classifier produces identical decisions to original."""
        test_cases = [
            # (ob_exit, oa_exit, mf_exit, mr_exit, ob_to, oa_to, mf_to, mr_to)
            (0, 0, 1, 1, False, False, False, False),  # ADMIT
            (1, 0, 1, 1, False, False, False, False),  # REJECT_ORIG
            (0, 1, 1, 1, False, False, False, False),  # REJECT_ORIG
            (1, 1, 1, 1, False, False, False, False),  # REJECT_ORIG
            (0, 0, 0, 0, False, False, False, False),  # SURVIVED
            (0, 0, 0, 1, False, False, False, False),  # NONDETERMINISTIC
            (0, 0, 1, 0, False, False, False, False),  # NONDETERMINISTIC
            (0, 0, 1, 1, True, False, False, False),   # TIMEOUT
            (0, 0, 1, 1, False, True, False, False),    # TIMEOUT
            (0, 0, 1, 1, False, False, True, False),    # TIMEOUT
            (0, 0, 1, 1, False, False, False, True),    # TIMEOUT
        ]
        for ob_e, oa_e, mf_e, mr_e, ob_t, oa_t, mf_t, mr_t in test_cases:
            phases_dict = {
                "original_before": _phase(ob_e, timed_out=ob_t),
                "mutant_first": _phase(mf_e, timed_out=mf_t),
                "mutant_repeat": _phase(mr_e, timed_out=mr_t),
                "original_after": _phase(oa_e, timed_out=oa_t),
            }
            expected = classify_execution(phases_dict)
            actual = classify_grouped_execution(
                _phase(ob_e, timed_out=ob_t),
                _phase(oa_e, timed_out=oa_t),
                _phase(mf_e, timed_out=mf_t),
                _phase(mr_e, timed_out=mr_t),
            )
            assert actual == expected, (
                f"Mismatch for ob={ob_e}/{ob_t} oa={oa_e}/{oa_t} "
                f"mf={mf_e}/{mf_t} mr={mr_e}/{mr_t}: "
                f"grouped={actual} vs original={expected}"
            )


# ---------------------------------------------------------------------------
# docker_batch_command
# ---------------------------------------------------------------------------

class TestDockerBatchCommand:
    def test_preserves_hard_sandbox(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        job = tmp_path / "job"
        repo.mkdir()
        job.mkdir()
        command = docker_batch_command(
            image_id="sha256:" + "a" * 64,
            container_name="pqode-v7-grp-test",
            repository=repo,
            job_dir=job,
            cpus=1.0,
            memory_mb=1024,
            pids_limit=64,
        )
        pairs = list(zip(command, command[1:]))
        assert ("--network", "none") in pairs
        assert "--read-only" in command
        assert ("--cap-drop", "ALL") in pairs
        assert ("--security-opt", "no-new-privileges:true") in pairs
        assert ("--user", "65534:65534") in pairs
        assert ("--env", "OPENBLAS_NUM_THREADS=1") in pairs
        assert all("docker.sock" not in item for item in command)
        assert command[-1] == "/job/batch.json"

    def test_no_gpu_or_privileged_flags(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        job = tmp_path / "job"
        repo.mkdir()
        job.mkdir()
        command = docker_batch_command(
            image_id="sha256:" + "a" * 64,
            container_name="pqode-v7-grp-test",
            repository=repo,
            job_dir=job,
            cpus=1.0,
            memory_mb=1024,
            pids_limit=64,
        )
        joined = " ".join(command)
        assert "--gpus" not in joined
        assert "--privileged" not in joined
        assert "--device" not in joined


# ---------------------------------------------------------------------------
# Group-level behaviour
# ---------------------------------------------------------------------------

class TestGroupOriginalFailRejectsAll:
    def test_all_candidates_rejected_when_original_fails(self) -> None:
        """When original baseline fails, all candidates in the group get
        REJECT_ORIGINAL_NOT_STABLY_PASSING without running mutant phases."""
        original_before = _phase(1)  # FAIL
        original_after = _phase(0)

        job_ids = [f"{i}" * 64 for i in range(5)]
        decisions = []
        for job_id in job_ids:
            dummy = {"exit_code": -1, "timed_out": False}
            decision = classify_grouped_execution(
                original_before, original_after, dummy, dummy,
            )
            decisions.append(decision)

        assert all(d == "REJECT_ORIGINAL_NOT_STABLY_PASSING" for d in decisions)
        assert len(decisions) == 5


class TestGroupOriginalPassClassifiesIndependently:
    def test_mixed_mutant_results(self) -> None:
        """When original passes, each mutant is classified independently."""
        original_before = _phase(0)
        original_after = _phase(0)

        # Mutant A: fails both → ADMIT
        decision_a = classify_grouped_execution(
            original_before, original_after, _phase(1), _phase(1),
        )
        assert decision_a == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"

        # Mutant B: passes both → SURVIVED
        decision_b = classify_grouped_execution(
            original_before, original_after, _phase(0), _phase(0),
        )
        assert decision_b == "REJECT_MUTANT_SURVIVED"

        # Mutant C: mixed → NONDETERMINISTIC
        decision_c = classify_grouped_execution(
            original_before, original_after, _phase(1), _phase(0),
        )
        assert decision_c == "REJECT_MUTANT_NONDETERMINISTIC"


# ---------------------------------------------------------------------------
# Receipt hash integrity
# ---------------------------------------------------------------------------

class TestReceiptHashIntegrity:
    def test_receipt_hash_is_deterministic(self) -> None:
        job = _job()
        image_id = "sha256:" + "a" * 64
        row = _make_reject_row(
            job, "REJECT_ORIGINAL_NOT_STABLY_PASSING", image_id,
            materialization=None,
            wall_seconds=1.5,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        saved_hash = row.pop("execution_receipt_sha256")
        recomputed = sha256_bytes(canonical_json(row).encode("utf-8"))
        assert saved_hash == recomputed

    def test_different_decisions_produce_different_hashes(self) -> None:
        job = _job()
        image_id = "sha256:" + "a" * 64
        row1 = _make_reject_row(
            job, "REJECT_ORIGINAL_NOT_STABLY_PASSING", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        row2 = _make_reject_row(
            job, "ADMIT_ORIGINAL_PASS_MUTANT_FAIL", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        assert row1["execution_receipt_sha256"] != row2["execution_receipt_sha256"]

    def test_schema_is_execution_v1(self) -> None:
        job = _job()
        image_id = "sha256:" + "a" * 64
        row = _make_reject_row(
            job, "REJECT_ORIGINAL_NOT_STABLY_PASSING", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        assert row["schema"] == EXECUTION_SCHEMA
        assert row["schema"] == "CoQTokV7MutationExecutionV1"


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

class TestDeduplication:
    def test_build_groups_deduplicates_by_group_key_not_job_id(self) -> None:
        """Two jobs with the same group key land in the same group."""
        jobs = [
            _job(job_id="1" * 64),
            _job(job_id="2" * 64),
        ]
        groups = build_groups(jobs)
        assert len(groups) == 1
        group = list(groups.values())[0]
        job_ids = {j["job_id"] for j in group}
        assert job_ids == {"1" * 64, "2" * 64}


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_candidate_group(self) -> None:
        """A group with a single candidate should work normally."""
        original_before = _phase(0)
        original_after = _phase(0)
        decision = classify_grouped_execution(
            original_before, original_after, _phase(1), _phase(1),
        )
        assert decision == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"

    def test_all_mutants_survive_in_group(self) -> None:
        """When all mutants in a group survive, all get REJECT_MUTANT_SURVIVED."""
        original_before = _phase(0)
        original_after = _phase(0)
        for _ in range(10):
            decision = classify_grouped_execution(
                original_before, original_after, _phase(0), _phase(0),
            )
            assert decision == "REJECT_MUTANT_SURVIVED"

    def test_sandbox_backend_tag_is_grouped(self) -> None:
        """The sandbox backend tag must indicate grouped architecture."""
        job = _job()
        image_id = "sha256:" + "a" * 64
        row = _make_reject_row(
            job, "REJECT_ORIGINAL_NOT_STABLY_PASSING", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        assert row["sandbox"]["backend"] == "docker-hard-batch-container-grouped-reset-trees"

    def test_admitted_row_has_correct_flags(self) -> None:
        job = _job()
        image_id = "sha256:" + "a" * 64
        row = _make_reject_row(
            job, "ADMIT_ORIGINAL_PASS_MUTANT_FAIL", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        assert row["execution_admitted"] is True
        assert row["training_admitted"] is False

    def test_rejected_row_has_correct_flags(self) -> None:
        job = _job()
        image_id = "sha256:" + "a" * 64
        row = _make_reject_row(
            job, "REJECT_MUTANT_SURVIVED", image_id,
            cpus=1.0, memory_mb=1024, pids_limit=64, timeout_s=60.0,
        )
        assert row["execution_admitted"] is False
        assert row["training_admitted"] is False
