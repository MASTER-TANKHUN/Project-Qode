from __future__ import annotations

from scripts.build_coqtok_v7_mutation_v2_grounded_candidates import ground_candidate
from train.coqtok_v7_mutation_v2 import CANDIDATE_SCHEMA_V2, CANDIDATE_STATUS_V2


def candidate() -> dict:
    return {
        "schema": "CoQTokV7MutationCandidateV1",
        "status": "CANDIDATE_NOT_EXECUTION_ADMITTED",
        "job_id": "1" * 64,
        "repo": "repo",
        "archive": "repo.commit.tar",
        "archive_sha256": "2" * 64,
        "module": "pkg.mod",
        "source_member": "pkg/mod.py",
        "source_sha256": "3" * 64,
        "selected_test_members": ["tests/test_mod.py::test_one", "tests/test_mod.py::test_two"],
        "mutation": {
            "kind": "flip_boolean",
            "line": 7,
            "column": 4,
            "end_line": 7,
            "end_column": 8,
            "original": "True",
            "replacement": "False",
        },
    }


def probe(test: str, lines: list[int], suffix: str) -> dict:
    return {
        "probe_id": suffix * 64,
        "probe_receipt_sha256": "4" * 64,
        "coverage_sha256": "5" * 64,
        "executed_lines": lines,
        "test_member": test,
        "image_id": "sha256:" + "6" * 64,
        "coverage_run_receipt_sha256": "7" * 64,
    }


def test_ground_candidate_keeps_only_tests_covering_mutation_line():
    row = candidate()
    probes = {
        ("repo", "pkg/mod.py", "3" * 64, "tests/test_mod.py::test_one"): probe(
            "tests/test_mod.py::test_one", [1, 7, 8], "a"
        ),
        ("repo", "pkg/mod.py", "3" * 64, "tests/test_mod.py::test_two"): probe(
            "tests/test_mod.py::test_two", [1, 2], "b"
        ),
    }
    grounded = ground_candidate(row, probes)
    assert grounded is not None
    assert grounded["schema"] == CANDIDATE_SCHEMA_V2
    assert grounded["status"] == CANDIDATE_STATUS_V2
    assert grounded["selected_test_members"] == ["tests/test_mod.py::test_one"]
    assert 7 in grounded["coverage_evidence"]["covered_lines"]


def test_ground_candidate_discards_candidate_without_line_coverage():
    row = candidate()
    probes = {
        ("repo", "pkg/mod.py", "3" * 64, "tests/test_mod.py::test_one"): probe(
            "tests/test_mod.py::test_one", [1, 2], "a"
        )
    }
    assert ground_candidate(row, probes) is None
