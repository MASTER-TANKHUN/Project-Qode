from __future__ import annotations

from scripts.build_python_posttrain_corpus import deterministic_validation_ids


def test_validation_split_is_deterministic_and_has_exact_group_count() -> None:
    problem_ids = [f"P-{index:04d}" for index in range(100)]
    first = deterministic_validation_ids(problem_ids, 0.10, 17)
    second = deterministic_validation_ids(list(reversed(problem_ids)), 0.10, 17)
    assert first == second
    assert len(first) == 10


def test_validation_split_changes_with_seed() -> None:
    problem_ids = [f"P-{index:04d}" for index in range(100)]
    assert deterministic_validation_ids(problem_ids, 0.10, 17) != deterministic_validation_ids(
        problem_ids, 0.10, 18
    )
