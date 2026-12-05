from __future__ import annotations

from scripts.audit_coqtok_v7_mutation_supply import (
    deterministic_pick,
    collectable_test_selectors,
    exclude_semantic_noop_sites,
    has_collectable_test_node,
    is_test,
    module_of,
    mutation_sites,
    round_robin_test_selectors,
)


def test_archive_paths_map_to_modules_without_dropping_package_root():
    assert module_of("pandas/core/frame.py") == "pandas.core.frame"
    assert module_of("src/pydantic/main.py") == "pydantic.main"
    assert module_of("monai/__init__.py") == "monai"
    assert is_test("pandas/tests/test_frame.py")
    assert not is_test("pandas/core/frame.py")


def test_mutation_census_finds_concrete_reversible_operator_changes():
    raw = b"""
def f(x, y, enabled=True):
    if enabled and x <= y:
        return x + y
    if not enabled or x in y:
        return x * 2
    return False
"""
    sites, error = mutation_sites(raw)
    assert error is None
    kinds = {site["kind"] for site in sites}
    assert {
        "boolean_operator",
        "compare_operator",
        "binary_operator",
        "remove_unary_not",
        "flip_boolean",
        "negate_condition",
        "numeric_boundary",
        "replace_return_value",
    } <= kinds


def test_candidate_selection_is_stateless_and_seeded():
    sites = [
        {"kind": "k", "line": i, "column": 0, "original": "a", "replacement": "b"}
        for i in range(20)
    ]
    first = deterministic_pick(sites, repo="r", module="m", seed=7, count=5)
    again = deterministic_pick(list(reversed(sites)), repo="r", module="m", seed=7, count=5)
    changed = deterministic_pick(sites, repo="r", module="m", seed=8, count=5)
    assert first == again
    assert first != changed
    assert len(first) == 5


def test_v2_eligibility_filter_removes_return_none_noop_only():
    raw = b"def f(flag):\n    if flag:\n        return None\n    return 1\n"
    sites, error = mutation_sites(raw)
    assert error is None

    eligible, excluded = exclude_semantic_noop_sites(raw, sites)

    assert excluded == 1
    return_sites = [site for site in eligible if site["kind"] == "replace_return_value"]
    assert len(return_sites) == 1
    assert return_sites[0]["line"] == 4


def test_v2_collectable_test_filter_rejects_helpers_and_accepts_test_nodes():
    assert not has_collectable_test_node(b"def helper():\n    return 1\n")
    assert has_collectable_test_node(b"def test_value():\n    assert True\n")
    assert has_collectable_test_node(
        b"class TestThing:\n    async def test_async(self):\n        pass\n"
    )


def test_v2_static_node_selectors_cover_top_level_and_test_class_methods():
    raw = b"""
def test_top():
    pass

class TestThing:
    def test_one(self):
        pass
    async def test_two(self):
        pass

def helper():
    pass
"""
    assert collectable_test_selectors("tests/test_x.py", raw) == [
        "tests/test_x.py::test_top",
        "tests/test_x.py::TestThing::test_one",
        "tests/test_x.py::TestThing::test_two",
    ]


def test_v2_unittest_selector_stops_at_class_for_parameterized_runtime_names():
    raw = b"""
import unittest
from parameterized import parameterized

class TestGenerated(unittest.TestCase):
    @parameterized.expand([(1,), (2,)])
    def test_value(self, value):
        pass
"""
    assert collectable_test_selectors("tests/test_generated.py", raw) == [
        "tests/test_generated.py::TestGenerated"
    ]


def test_v2_node_selector_round_robin_diversifies_test_files():
    selectors = {
        "tests/test_a.py": ["tests/test_a.py::test_1", "tests/test_a.py::test_2"],
        "tests/test_b.py": ["tests/test_b.py::test_1", "tests/test_b.py::test_2"],
    }
    assert round_robin_test_selectors(
        ["tests/test_a.py", "tests/test_b.py"], selectors, limit=3
    ) == [
        "tests/test_a.py::test_1",
        "tests/test_b.py::test_1",
        "tests/test_a.py::test_2",
    ]


def test_candidate_path_contract_accepts_pytest_node_selector():
    from train.coqtok_v7_mutation import safe_member_path

    selector = "tests/test_x.py::TestThing::test_one"
    assert safe_member_path(selector, field="test") == selector
