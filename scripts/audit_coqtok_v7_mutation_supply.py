#!/usr/bin/env python3
"""Materialize a deterministic, non-executing Full-v7 mutation-candidate audit.

This is deliberately *not* a training-corpus builder.  It reads the ten frozen
repository archives in memory, maps Python modules to tests that import their
package path, parses concrete mutation sites, and emits candidate jobs.  A job
becomes execution-grounded data only after a sandbox proves failing-before and
passing-after; the report never upgrades import coverage into that stronger
claim.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tokenize
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.coqtok_v7_data import SECTION15_MIN_MUTATION_JOBS  # noqa: E402


DEFAULT_ARCHIVES = Path(
    r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives"
)
DEFAULT_CENSUS = Path(r"D:\PQode\M2Data\QTOK1\QTOK_MUTATION_TARGETS.json")
DEFAULT_REPORT = REPO / "results" / "m2_2arm_40m" / "mutation_supply_audit.json"
DEFAULT_MANIFEST = REPO / "results" / "m2_2arm_40m" / "mutation_candidate_jobs.jsonl"
TESTFILE = re.compile(r"(^|/)(test_[^/]+\.py|[^/]+_test\.py)$")
TESTDIR = re.compile(r"(^|/)(tests?|testing)/")
IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.M)


COMPARE_REPLACEMENTS = {
    "Eq": "NotEq",
    "NotEq": "Eq",
    "Lt": "LtE",
    "LtE": "Lt",
    "Gt": "GtE",
    "GtE": "Gt",
    "Is": "IsNot",
    "IsNot": "Is",
    "In": "NotIn",
    "NotIn": "In",
}
BINOP_REPLACEMENTS = {
    "Add": "Sub",
    "Sub": "Add",
    "Mult": "FloorDiv",
    "FloorDiv": "Mult",
    "Div": "Mult",
    "Mod": "Add",
    "BitAnd": "BitOr",
    "BitOr": "BitAnd",
}
BOOLOP_REPLACEMENTS = {"And": "Or", "Or": "And"}


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_test(path: str) -> bool:
    return bool(TESTFILE.search(path) or TESTDIR.search(path))


def collectable_test_selectors(path: str, raw: bytes) -> list[str]:
    """Return conservative pytest node selectors without importing repo code."""
    try:
        tree = ast.parse(decode_python(raw))
    except SyntaxError:
        return []
    selectors: list[str] = []

    def base_name(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = base_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return ""

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            selectors.append(f"{path}::{node.name}")
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            # unittest/parameterized expands or renames method node IDs during
            # collection.  Selecting the class remains stable while still
            # avoiding an entire often-huge test module.
            if any(base_name(base).endswith("TestCase") for base in node.bases):
                selectors.append(f"{path}::{node.name}")
            else:
                selectors.extend(
                    f"{path}::{node.name}::{child.name}"
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name.startswith("test")
                )
    return selectors


def has_collectable_test_node(raw: bytes) -> bool:
    """Conservative static pytest/unittest collection eligibility for V2."""
    return bool(collectable_test_selectors("test_module.py", raw))


def round_robin_test_selectors(
    test_paths: list[str],
    selectors_by_path: dict[str, list[str]],
    *,
    limit: int,
) -> list[str]:
    """Diversify selectors across files before taking deeper nodes per file."""
    selected: list[str] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for path in test_paths:
            selectors = selectors_by_path[path]
            if depth < len(selectors):
                selected.append(selectors[depth])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def module_of(path: str) -> str:
    parts = path.split("/")
    if parts and parts[0] in {"src", "lib", "python"}:
        parts = parts[1:]
    if not parts or not parts[-1].endswith(".py"):
        return ""
    parts[-1] = parts[-1][:-3]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def decode_python(raw: bytes) -> str:
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        return raw.decode(encoding)
    except (SyntaxError, UnicodeDecodeError, LookupError):
        return raw.decode("utf-8", errors="replace")


class MutationVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.sites: list[dict[str, Any]] = []

    def add(
        self,
        node: ast.AST,
        kind: str,
        original: str,
        replacement: str,
        **detail: Any,
    ) -> None:
        self.sites.append({
            "kind": kind,
            "line": int(getattr(node, "lineno", 0)),
            "column": int(getattr(node, "col_offset", 0)),
            "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 0))),
            "end_column": int(getattr(node, "end_col_offset", getattr(node, "col_offset", 0))),
            "original": original,
            "replacement": replacement,
            **detail,
        })

    def visit_Compare(self, node: ast.Compare) -> None:
        for operator_index, operator in enumerate(node.ops):
            name = type(operator).__name__
            replacement = COMPARE_REPLACEMENTS.get(name)
            if replacement:
                self.add(
                    node,
                    "compare_operator",
                    name,
                    replacement,
                    operator_index=operator_index,
                )
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        name = type(node.op).__name__
        replacement = BINOP_REPLACEMENTS.get(name)
        if replacement:
            self.add(node, "binary_operator", name, replacement)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        name = type(node.op).__name__
        replacement = BOOLOP_REPLACEMENTS.get(name)
        if replacement:
            self.add(node, "boolean_operator", name, replacement)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        name = type(node.op).__name__
        replacement = BINOP_REPLACEMENTS.get(name)
        if replacement:
            self.add(node, "augmented_operator", name, replacement)
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.Not):
            self.add(node, "remove_unary_not", "Not", "Identity")
        elif isinstance(node.op, ast.UAdd):
            self.add(node, "unary_sign", "UAdd", "USub")
        elif isinstance(node.op, ast.USub):
            self.add(node, "unary_sign", "USub", "UAdd")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if type(node.value) is bool:
            self.add(node, "flip_boolean", str(node.value), str(not node.value))
        elif type(node.value) in {int, float}:
            self.add(
                node,
                "numeric_boundary",
                repr(node.value),
                repr(node.value + 1),
            )

    def visit_If(self, node: ast.If) -> None:
        self.add(node.test, "negate_condition", "Expression", "Not(Expression)")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.add(node.test, "negate_condition", "Expression", "Not(Expression)")
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.add(node.test, "negate_condition", "Expression", "Not(Expression)")
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self.add(node.test, "negate_condition", "Expression", "Not(Expression)")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            self.add(node.value, "replace_return_value", "Expression", "None")
        self.generic_visit(node)


def mutation_sites(raw: bytes) -> tuple[list[dict[str, Any]], str | None]:
    try:
        tree = ast.parse(decode_python(raw))
    except SyntaxError as exc:
        return [], f"SyntaxError:{exc.lineno}:{exc.offset}"
    visitor = MutationVisitor()
    visitor.visit(tree)
    # Multiple comparisons in one chained node can share coordinates. Keep the
    # operator transition in the key so distinct changes remain distinct.
    unique = {
        json.dumps(item, sort_keys=True, separators=(",", ":")): item
        for item in visitor.sites
    }
    return list(unique.values()), None


def exclude_semantic_noop_sites(
    raw: bytes,
    sites: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove provable no-ops while leaving the frozen V1 default unchanged."""
    tree = ast.parse(decode_python(raw))
    none_spans = {
        (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value is None
    }
    eligible: list[dict[str, Any]] = []
    excluded = 0
    for site in sites:
        coordinates = (
            site["line"], site["column"], site["end_line"], site["end_column"]
        )
        if site["kind"] == "replace_return_value" and coordinates in none_spans:
            excluded += 1
            continue
        eligible.append(site)
    return eligible, excluded


def deterministic_pick(
    sites: list[dict[str, Any]], *, repo: str, module: str, seed: int, count: int
) -> list[dict[str, Any]]:
    ranked = []
    for site in sites:
        canonical = json.dumps(site, sort_keys=True, separators=(",", ":"))
        rank = hashlib.sha256(f"{seed}:{repo}:{module}:{canonical}".encode("utf-8")).digest()
        ranked.append((rank, site))
    ranked.sort(key=lambda item: item[0])
    return [site for _, site in ranked[:count]]


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--mutations-per-module", type=int, default=20,
        help=(
            "candidate cap, not admitted examples; 20 supplies headroom for "
            "equivalent/surviving mutants while §15's admitted floor remains 12,825"
        ),
    )
    parser.add_argument("--max-tests-per-module", type=int, default=8)
    parser.add_argument("--max-test-bytes", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument(
        "--exclude-semantic-noops",
        action="store_true",
        help="V2 gate: exclude statically proven mutations that do not change the AST",
    )
    parser.add_argument(
        "--require-collectable-tests",
        action="store_true",
        help="V2 gate: exclude helper/fixture files that contain no statically collectable test node",
    )
    parser.add_argument(
        "--select-test-nodes",
        action="store_true",
        help=(
            "V2 performance gate: emit pytest path::node selectors instead of whole "
            "test files, distributed round-robin across relevant files"
        ),
    )
    args = parser.parse_args()
    if args.mutations_per_module <= 0 or args.max_tests_per_module <= 0:
        parser.error("mutation and test caps must be positive")
    if args.select_test_nodes and not args.require_collectable_tests:
        parser.error("--select-test-nodes requires --require-collectable-tests")

    archives = sorted(args.archives.glob("*.tar"))
    if not archives:
        raise SystemExit(f"no pinned .tar archives in {args.archives}")
    frozen_census = json.loads(args.census.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = []
    repo_reports: list[dict[str, Any]] = []
    mutation_kinds: Counter[str] = Counter()
    covered_site_counts: list[int] = []
    semantic_noops_excluded = 0
    noncollectable_test_files_excluded = 0

    for archive in archives:
        repo_name = archive.name.split(".")[0]
        archive_sha = sha256_file(archive)
        sources: dict[str, tuple[str, bytes]] = {}
        tests: dict[str, set[str]] = {}
        selectors_by_test: dict[str, list[str]] = {}
        with tarfile.open(archive, "r") as bundle:
            for member in bundle:
                if not member.isfile() or not member.name.endswith(".py"):
                    continue
                extracted = bundle.extractfile(member)
                if extracted is None:
                    continue
                try:
                    raw = extracted.read()
                finally:
                    extracted.close()
                if is_test(member.name):
                    if len(raw) > args.max_test_bytes:
                        continue
                    if args.require_collectable_tests and not has_collectable_test_node(raw):
                        noncollectable_test_files_excluded += 1
                        continue
                    selectors = collectable_test_selectors(member.name, raw)
                    if args.select_test_nodes and not selectors:
                        noncollectable_test_files_excluded += 1
                        continue
                    imports: set[str] = set()
                    for first, second in IMPORT.findall(decode_python(raw)):
                        imported = first or second
                        parts = imported.split(".")
                        imports.update(".".join(parts[:depth]) for depth in range(1, len(parts) + 1))
                    tests[member.name] = imports
                    selectors_by_test[member.name] = selectors
                else:
                    module = module_of(member.name)
                    if module:
                        sources[module] = (member.name, raw)

        covered = parsed = five_site_modules = modules_meeting_cap = candidates = 0
        parse_errors = 0
        for module, (member_path, raw) in sorted(sources.items()):
            parts = module.split(".")
            relevant_prefixes = {".".join(parts[:depth]) for depth in range(2, len(parts) + 1)}
            importing_tests = sorted(
                path for path, imports in tests.items() if relevant_prefixes & imports
            )
            if not importing_tests:
                continue
            covered += 1
            sites, error = mutation_sites(raw)
            if error:
                parse_errors += 1
                continue
            if args.exclude_semantic_noops:
                sites, excluded = exclude_semantic_noop_sites(raw, sites)
                semantic_noops_excluded += excluded
            parsed += 1
            covered_site_counts.append(len(sites))
            if len(sites) >= 5:
                five_site_modules += 1
            if len(sites) >= args.mutations_per_module:
                modules_meeting_cap += 1
            selected = deterministic_pick(
                sites,
                repo=repo_name,
                module=module,
                seed=args.seed,
                count=args.mutations_per_module,
            )
            candidates += len(selected)
            selected_tests = (
                round_robin_test_selectors(
                    importing_tests,
                    selectors_by_test,
                    limit=args.max_tests_per_module,
                )
                if args.select_test_nodes
                else importing_tests[: args.max_tests_per_module]
            )
            if not selected_tests:
                continue
            source_sha = sha256_bytes(raw)
            for site in selected:
                identity_payload = {
                    "archive_sha256": archive_sha,
                    "source_sha256": source_sha,
                    "module": module,
                    "mutation": site,
                }
                job_id = hashlib.sha256(
                    json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                mutation_kinds[site["kind"]] += 1
                jobs.append({
                    "schema": "CoQTokV7MutationCandidateV1",
                    "status": "CANDIDATE_NOT_EXECUTION_ADMITTED",
                    "job_id": job_id,
                    "repo": repo_name,
                    "archive": archive.name,
                    "archive_sha256": archive_sha,
                    "module": module,
                    "source_member": member_path,
                    "source_sha256": source_sha,
                    "mutation": site,
                    "importing_tests_total": len(importing_tests),
                    "importing_test_nodes_total": sum(
                        len(selectors_by_test[path]) for path in importing_tests
                    ),
                    "selected_test_members": selected_tests,
                    "seed": args.seed,
                })
        repo_reports.append({
            "repo": repo_name,
            "archive": archive.name,
            "archive_sha256": archive_sha,
            "source_modules": len(sources),
            "test_files_read": len(tests),
            "import_covered_modules": covered,
            "ast_parsed_covered_modules": parsed,
            "covered_modules_with_at_least_five_sites": five_site_modules,
            "covered_modules_meeting_configured_cap": modules_meeting_cap,
            "candidate_jobs": candidates,
            "parse_errors": parse_errors,
        })

    census_totals = frozen_census.get("totals") or {}
    covered_total = sum(item["import_covered_modules"] for item in repo_reports)
    frozen_covered_total = int(census_totals.get("covered_modules", -1))
    if args.require_collectable_tests:
        # The frozen census intentionally used V1's path-only test policy.  V2
        # removes helper/fixture modules that pytest cannot collect, so its
        # covered-module count may only stay equal or decrease.  Treat an
        # increase as unexplained drift, but record the expected policy delta
        # instead of requiring equality with the incompatible V1 universe.
        if covered_total > frozen_covered_total:
            raise RuntimeError(
                f"V2 collectable coverage exceeds frozen V1 census: "
                f"{covered_total} > {frozen_covered_total}"
            )
    elif covered_total != frozen_covered_total:
        raise RuntimeError(
            f"coverage drift vs frozen census: {covered_total} != "
            f"{frozen_covered_total}"
        )
    manifest_text = "".join(
        json.dumps(job, ensure_ascii=False, sort_keys=True) + "\n" for job in jobs
    )
    atomic_text(args.manifest, manifest_text)
    manifest_sha = sha256_file(args.manifest)
    unique_modules = len({(job["repo"], job["module"]) for job in jobs})
    jobs_by_cap = {
        str(cap): sum(min(cap, count) for count in covered_site_counts)
        for cap in range(1, 51)
    }
    minimum_cap = next(
        (
            cap for cap in range(1, 51)
            if jobs_by_cap[str(cap)] >= SECTION15_MIN_MUTATION_JOBS
        ),
        None,
    )
    report = {
        "schema": "CoQTokV7MutationSupplyAuditV1",
        "created_utc": now_utc(),
        "execution_performed": False,
        "training_admission_performed": False,
        "archives_directory": str(args.archives.resolve()),
        "frozen_census": str(args.census.resolve()),
        "frozen_census_sha256": sha256_file(args.census),
        "archives": repo_reports,
        "totals": {
            "archives": len(archives),
            "source_modules": sum(item["source_modules"] for item in repo_reports),
            "test_files_read": sum(item["test_files_read"] for item in repo_reports),
            "import_covered_modules": covered_total,
            "frozen_v1_import_covered_modules": frozen_covered_total,
            "collectable_policy_covered_module_delta_vs_v1": (
                covered_total - frozen_covered_total
            ),
            "ast_parsed_covered_modules": sum(
                item["ast_parsed_covered_modules"] for item in repo_reports
            ),
            "covered_modules_with_at_least_five_sites": sum(
                item["covered_modules_with_at_least_five_sites"] for item in repo_reports
            ),
            "covered_modules_meeting_configured_cap": sum(
                item["covered_modules_meeting_configured_cap"] for item in repo_reports
            ),
            "configured_candidate_cap_per_module": args.mutations_per_module,
            "modules_with_at_least_one_candidate": unique_modules,
            "candidate_jobs": len(jobs),
            "section15_minimum_jobs": SECTION15_MIN_MUTATION_JOBS,
            "candidate_ratio_to_section15_minimum": len(jobs) / SECTION15_MIN_MUTATION_JOBS,
            "candidate_jobs_by_per_module_cap": jobs_by_cap,
            "minimum_per_module_cap_to_reach_section15_floor": minimum_cap,
            "mutation_kinds": dict(sorted(mutation_kinds.items())),
            "semantic_noop_policy": (
                "exclude_statically_proven_noops"
                if args.exclude_semantic_noops else
                "frozen_v1_compatibility"
            ),
            "semantic_noops_excluded_before_selection": semantic_noops_excluded,
            "test_file_policy": (
                "require_static_collectable_test_node"
                if args.require_collectable_tests else
                "frozen_v1_path_only"
            ),
            "noncollectable_test_files_excluded": noncollectable_test_files_excluded,
            "test_selection_granularity": (
                "pytest_static_node_selector_round_robin"
                if args.select_test_nodes else
                "whole_test_file"
            ),
        },
        "candidate_manifest": str(args.manifest.resolve()),
        "candidate_manifest_sha256": manifest_sha,
        "status": (
            "CANDIDATE_SUPPLY_REACHES_SECTION15_FLOOR_AWAITING_EXECUTION"
            if len(jobs) >= SECTION15_MIN_MUTATION_JOBS else
            "CANDIDATE_SUPPLY_BELOW_SECTION15_FLOOR"
        ),
        "admission_gate": (
            "Each candidate must be applied in an isolated pinned environment; "
            "the selected tests must fail on the mutant and pass on the original. "
            "Only those pairs may enter grounded training data."
        ),
        "candidate_cap_rationale": (
            "Use up to 20 sites/module, one of §15's measured supply points, so "
            "execution can discard equivalent/surviving mutants and still target "
            "12,825 admitted failing-before/passing-after jobs."
        ),
    }
    atomic_text(
        args.report,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps({
        "status": report["status"],
        **report["totals"],
        "manifest": str(args.manifest.resolve()),
        "report": str(args.report.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
