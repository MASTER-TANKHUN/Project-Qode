"""Execution primitives for CoQTok-v7's frozen-repository mutation axis.

Candidate discovery is intentionally separate from admission.  This module
materializes exactly one audited AST mutation, safely expands a frozen archive,
and classifies repeated original/mutant test outcomes.  It never executes
repository code itself; the command-line runner does that only inside Docker.
"""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import io
import json
import os
import re
import tarfile
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


CANDIDATE_SCHEMA = "CoQTokV7MutationCandidateV1"
CANDIDATE_STATUS = "CANDIDATE_NOT_EXECUTION_ADMITTED"
EXECUTION_SCHEMA = "CoQTokV7MutationExecutionV1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MutationContractError(RuntimeError):
    """A frozen candidate, archive, or materialized mutation broke its contract."""


@dataclass(frozen=True)
class MutationMaterialization:
    original_roundtrip: str
    mutant: str
    original_roundtrip_sha256: str
    mutant_sha256: str
    unified_diff: str


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def safe_member_path(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise MutationContractError(f"{field} must be a non-empty POSIX relative path")
    if value.startswith("/") or "//" in value:
        raise MutationContractError(f"{field} is not a canonical relative path: {value!r}")
    raw_parts = value.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise MutationContractError(f"{field} contains an unsafe path component: {value!r}")
    normalized = PurePosixPath(value).as_posix()
    if normalized != value:
        raise MutationContractError(f"{field} is not canonical: {value!r}")
    return normalized


def validate_candidate(job: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(job, dict):
        raise MutationContractError("candidate must be a JSON object")
    if job.get("schema") != CANDIDATE_SCHEMA:
        raise MutationContractError(f"wrong candidate schema: {job.get('schema')!r}")
    if job.get("status") != CANDIDATE_STATUS:
        raise MutationContractError(f"candidate is not in discovery-only state: {job.get('status')!r}")
    for field in ("job_id", "archive_sha256", "source_sha256"):
        value = job.get(field)
        if not isinstance(value, str) or not HEX64.fullmatch(value):
            raise MutationContractError(f"{field} is not a lowercase sha256")
    archive = safe_member_path(job.get("archive"), field="archive")
    if "/" in archive or not archive.endswith(".tar"):
        raise MutationContractError("archive must be one .tar filename")
    safe_member_path(job.get("source_member"), field="source_member")
    tests = job.get("selected_test_members")
    if not isinstance(tests, list) or not tests or len(tests) > 8:
        raise MutationContractError("selected_test_members must contain 1..8 paths")
    if len(set(tests)) != len(tests):
        raise MutationContractError("selected_test_members contains duplicates")
    for index, member in enumerate(tests):
        safe_member_path(member, field=f"selected_test_members[{index}]")
    mutation = job.get("mutation")
    if not isinstance(mutation, dict):
        raise MutationContractError("mutation must be an object")
    required = {"kind", "line", "column", "end_line", "end_column", "original", "replacement"}
    missing = sorted(required - mutation.keys())
    if missing:
        raise MutationContractError(f"mutation is missing fields: {missing}")
    for field in ("line", "column", "end_line", "end_column"):
        if not isinstance(mutation[field], int) or mutation[field] < 0:
            raise MutationContractError(f"mutation.{field} must be a non-negative integer")
    if mutation["line"] < 1 or mutation["end_line"] < mutation["line"]:
        raise MutationContractError("mutation source span is invalid")
    if not isinstance(job.get("repo"), str) or not job["repo"]:
        raise MutationContractError("repo must be non-empty")
    if not isinstance(job.get("module"), str) or not job["module"]:
        raise MutationContractError("module must be non-empty")
    return job


def load_candidate_jobs(
    path: Path,
    *,
    repo: str | None = None,
    module: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and limit <= 0:
        raise MutationContractError("limit must be positive")
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                job = validate_candidate(json.loads(line))
            except (json.JSONDecodeError, MutationContractError) as exc:
                raise MutationContractError(f"{path}:{line_number}: {exc}") from exc
            if job["job_id"] in seen:
                raise MutationContractError(f"duplicate job_id: {job['job_id']}")
            seen.add(job["job_id"])
            if repo is not None and job["repo"] != repo:
                continue
            if module is not None and job["module"] != module:
                continue
            jobs.append(job)
            if limit is not None and len(jobs) >= limit:
                break
    if not jobs:
        raise MutationContractError("candidate selection is empty")
    return jobs


def _decode_python(raw: bytes) -> str:
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        return raw.decode(encoding)
    except (SyntaxError, UnicodeDecodeError, LookupError) as exc:
        raise MutationContractError(f"source encoding is not safely decodable: {exc}") from exc


def _coordinates(node: ast.AST) -> tuple[int, int, int, int]:
    return (
        int(getattr(node, "lineno", -1)),
        int(getattr(node, "col_offset", -1)),
        int(getattr(node, "end_lineno", -1)),
        int(getattr(node, "end_col_offset", -1)),
    )


def _expected_node_type(kind: str) -> type[ast.AST] | tuple[type[ast.AST], ...]:
    mapping: dict[str, type[ast.AST] | tuple[type[ast.AST], ...]] = {
        "compare_operator": ast.Compare,
        "binary_operator": ast.BinOp,
        "boolean_operator": ast.BoolOp,
        "augmented_operator": ast.AugAssign,
        "remove_unary_not": ast.UnaryOp,
        "unary_sign": ast.UnaryOp,
        "flip_boolean": ast.Constant,
        "numeric_boundary": ast.Constant,
        "negate_condition": ast.expr,
        "replace_return_value": ast.expr,
    }
    try:
        return mapping[kind]
    except KeyError as exc:
        raise MutationContractError(f"unsupported mutation kind: {kind!r}") from exc


def _find_target(tree: ast.AST, mutation: dict[str, Any]) -> ast.AST:
    wanted = (
        mutation["line"], mutation["column"], mutation["end_line"], mutation["end_column"]
    )
    expected_type = _expected_node_type(mutation["kind"])
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, expected_type) and _coordinates(node) == wanted
    ]
    if len(matches) != 1:
        raise MutationContractError(
            f"mutation span resolves to {len(matches)} targets, expected exactly one: {wanted}"
        )
    return matches[0]


def _ast_operator(name: Any, *, family: type[ast.AST]) -> ast.AST:
    cls = getattr(ast, str(name), None)
    if not isinstance(cls, type) or not issubclass(cls, family):
        raise MutationContractError(f"invalid AST operator replacement: {name!r}")
    return cls()


class _IdentityReplacer(ast.NodeTransformer):
    def __init__(self, target: ast.AST, replacement: ast.AST) -> None:
        self.target = target
        self.replacement = replacement
        self.replacements = 0

    def visit(self, node: ast.AST) -> ast.AST:  # type: ignore[override]
        if node is self.target:
            self.replacements += 1
            return ast.copy_location(self.replacement, node)
        return super().visit(node)


def _require_operator(node: ast.AST, expected: Any, *, field: str = "op") -> None:
    operator = getattr(node, field)
    actual = type(operator).__name__
    if actual != expected:
        raise MutationContractError(f"operator drift: candidate says {expected}, source contains {actual}")


def _apply_mutation(tree: ast.AST, mutation: dict[str, Any]) -> ast.AST:
    target = _find_target(tree, mutation)
    kind = mutation["kind"]
    original = mutation["original"]
    replacement = mutation["replacement"]

    if kind == "compare_operator":
        assert isinstance(target, ast.Compare)
        index = mutation.get("operator_index")
        if not isinstance(index, int) or not 0 <= index < len(target.ops):
            raise MutationContractError("compare operator_index is invalid")
        actual = type(target.ops[index]).__name__
        if actual != original:
            raise MutationContractError(f"compare drift: candidate says {original}, source contains {actual}")
        target.ops[index] = _ast_operator(replacement, family=ast.cmpop)  # type: ignore[assignment]
    elif kind == "binary_operator":
        assert isinstance(target, ast.BinOp)
        _require_operator(target, original)
        target.op = _ast_operator(replacement, family=ast.operator)  # type: ignore[assignment]
    elif kind == "boolean_operator":
        assert isinstance(target, ast.BoolOp)
        _require_operator(target, original)
        target.op = _ast_operator(replacement, family=ast.boolop)  # type: ignore[assignment]
    elif kind == "augmented_operator":
        assert isinstance(target, ast.AugAssign)
        _require_operator(target, original)
        target.op = _ast_operator(replacement, family=ast.operator)  # type: ignore[assignment]
    elif kind == "flip_boolean":
        assert isinstance(target, ast.Constant)
        if type(target.value) is not bool or str(target.value) != original:
            raise MutationContractError("boolean constant drift")
        expected = {"True": True, "False": False}.get(str(replacement))
        if expected is None:
            raise MutationContractError("boolean replacement must be True or False")
        target.value = expected
    elif kind == "numeric_boundary":
        assert isinstance(target, ast.Constant)
        if type(target.value) not in {int, float} or repr(target.value) != original:
            raise MutationContractError("numeric constant drift")
        try:
            new_value = ast.literal_eval(str(replacement))
        except (SyntaxError, ValueError) as exc:
            raise MutationContractError("numeric replacement is not a literal") from exc
        if type(new_value) not in {int, float}:
            raise MutationContractError("numeric replacement changed literal type family")
        target.value = new_value
    elif kind == "unary_sign":
        assert isinstance(target, ast.UnaryOp)
        _require_operator(target, original)
        target.op = _ast_operator(replacement, family=ast.unaryop)  # type: ignore[assignment]
    elif kind == "remove_unary_not":
        assert isinstance(target, ast.UnaryOp)
        _require_operator(target, original)
        if replacement != "Identity":
            raise MutationContractError("remove_unary_not replacement must be Identity")
        replacer = _IdentityReplacer(target, target.operand)
        tree = replacer.visit(tree)
        if replacer.replacements != 1:
            raise MutationContractError("failed to replace exactly one unary-not node")
    elif kind == "negate_condition":
        if original != "Expression" or replacement != "Not(Expression)":
            raise MutationContractError("negate_condition metadata drift")
        wrapped = ast.UnaryOp(op=ast.Not(), operand=target)  # type: ignore[arg-type]
        replacer = _IdentityReplacer(target, wrapped)
        tree = replacer.visit(tree)
        if replacer.replacements != 1:
            raise MutationContractError("failed to negate exactly one condition")
    elif kind == "replace_return_value":
        if original != "Expression" or replacement != "None":
            raise MutationContractError("replace_return_value metadata drift")
        replacer = _IdentityReplacer(target, ast.Constant(value=None))
        tree = replacer.visit(tree)
        if replacer.replacements != 1:
            raise MutationContractError("failed to replace exactly one return value")
    else:  # guarded by _find_target, retained as a fail-closed assertion
        raise MutationContractError(f"unsupported mutation kind: {kind!r}")

    return ast.fix_missing_locations(tree)


def materialize_mutation(raw: bytes, job: dict[str, Any]) -> MutationMaterialization:
    validate_candidate(job)
    actual_sha = sha256_bytes(raw)
    if actual_sha != job["source_sha256"]:
        raise MutationContractError(
            f"source hash drift: candidate {job['source_sha256']} != archive {actual_sha}"
        )
    source = _decode_python(raw)
    try:
        original_tree = ast.parse(source, type_comments=True)
    except SyntaxError as exc:
        raise MutationContractError(f"candidate source no longer parses: {exc}") from exc
    mutant_tree = copy.deepcopy(original_tree)
    mutant_tree = _apply_mutation(mutant_tree, job["mutation"])
    original_text = ast.unparse(original_tree).rstrip() + "\n"
    mutant_text = ast.unparse(mutant_tree).rstrip() + "\n"
    if original_text == mutant_text:
        raise MutationContractError("mutation produced no source change")
    try:
        compile(original_text, job["source_member"], "exec")
        compile(mutant_text, job["source_member"], "exec")
    except SyntaxError as exc:
        raise MutationContractError(f"materialized source is not syntactically valid: {exc}") from exc
    diff = "".join(difflib.unified_diff(
        original_text.splitlines(keepends=True),
        mutant_text.splitlines(keepends=True),
        fromfile=f"a/{job['source_member']}",
        tofile=f"b/{job['source_member']}",
        n=3,
    ))
    return MutationMaterialization(
        original_roundtrip=original_text,
        mutant=mutant_text,
        original_roundtrip_sha256=sha256_bytes(original_text.encode("utf-8")),
        mutant_sha256=sha256_bytes(mutant_text.encode("utf-8")),
        unified_diff=diff,
    )


def safe_extract_archive(
    archive: Path,
    destination: Path,
    *,
    max_files: int = 100_000,
    max_total_bytes: int = 2 << 30,
) -> dict[str, int]:
    """Extract only ordinary files/directories, rejecting links and traversal."""
    destination.mkdir(parents=True, exist_ok=False)
    files = 0
    directories = 0
    total_bytes = 0
    names: set[str] = set()
    with tarfile.open(archive, "r") as bundle:
        members = bundle.getmembers()
        if len(members) > max_files:
            raise MutationContractError(f"archive has too many members: {len(members)}")
        for member in members:
            name = safe_member_path(member.name.rstrip("/"), field="tar member")
            if name in names:
                raise MutationContractError(f"duplicate tar member: {name}")
            names.add(name)
            target = destination.joinpath(*PurePosixPath(name).parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                directories += 1
                continue
            if not member.isfile():
                raise MutationContractError(f"archive contains a forbidden special member: {name}")
            total_bytes += int(member.size)
            if total_bytes > max_total_bytes:
                raise MutationContractError("archive expands beyond the configured byte limit")
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = bundle.extractfile(member)
            if extracted is None:
                raise MutationContractError(f"unable to read tar member: {name}")
            with extracted, target.open("xb") as output:
                while block := extracted.read(1 << 20):
                    output.write(block)
            files += 1
    return {"files": files, "directories": directories, "bytes": total_bytes}


def verify_selected_members(root: Path, job: dict[str, Any]) -> None:
    source = root.joinpath(*PurePosixPath(job["source_member"]).parts)
    if not source.is_file():
        raise MutationContractError(f"source member missing after extraction: {job['source_member']}")
    if sha256_file(source) != job["source_sha256"]:
        raise MutationContractError(f"source member hash mismatch: {job['source_member']}")
    for test in job["selected_test_members"]:
        path = root.joinpath(*PurePosixPath(test).parts)
        if not path.is_file():
            raise MutationContractError(f"selected test missing after extraction: {test}")


def classify_execution(phases: dict[str, dict[str, Any]]) -> str:
    required = ("original_before", "mutant_first", "mutant_repeat", "original_after")
    if any(name not in phases for name in required):
        raise MutationContractError("execution phases are incomplete")
    if any(bool(phases[name].get("timed_out")) for name in required):
        return "REJECT_TIMEOUT"
    before = int(phases["original_before"].get("exit_code", -999))
    after = int(phases["original_after"].get("exit_code", -999))
    first = int(phases["mutant_first"].get("exit_code", -999))
    repeat = int(phases["mutant_repeat"].get("exit_code", -999))
    if before != 0 or after != 0:
        return "REJECT_ORIGINAL_NOT_STABLY_PASSING"
    if (first == 0) != (repeat == 0):
        return "REJECT_MUTANT_NONDETERMINISTIC"
    if first == 0 and repeat == 0:
        return "REJECT_MUTANT_SURVIVED"
    return "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # Receipts hash canonical UTF-8/LF bytes before writing.  Explicitly disable
    # Windows newline translation so the bytes on disk are exactly that hashed
    # surface rather than an implicit CRLF rewrite.
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)


def jsonl_text(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def build_group_key(job: dict[str, Any]) -> tuple[str, str, str, str]:
    """Canonical grouping key for baseline deduplication.

    Jobs sharing the same (archive_sha256, source_member,
    selected_test_members, source_sha256) have identical original
    roundtrip code and test invocations, so their baseline pytest
    runs are interchangeable.
    """
    return (
        job["archive_sha256"],
        job["source_member"],
        json.dumps(job["selected_test_members"], sort_keys=True),
        job["source_sha256"],
    )


def classify_grouped_execution(
    original_before: dict[str, Any],
    original_after: dict[str, Any],
    mutant_first: dict[str, Any],
    mutant_repeat: dict[str, Any],
) -> str:
    """Classify a mutation using shared baseline + individual mutant phases.

    Applies the exact same admission criteria as ``classify_execution``
    but accepts the four phase dicts separately so the caller can share
    the baseline phases across a group of candidates.
    """
    if any(
        bool(phase.get("timed_out"))
        for phase in (original_before, original_after, mutant_first, mutant_repeat)
    ):
        return "REJECT_TIMEOUT"
    before = int(original_before.get("exit_code", -999))
    after = int(original_after.get("exit_code", -999))
    if before != 0 or after != 0:
        return "REJECT_ORIGINAL_NOT_STABLY_PASSING"
    first = int(mutant_first.get("exit_code", -999))
    repeat = int(mutant_repeat.get("exit_code", -999))
    if (first == 0) != (repeat == 0):
        return "REJECT_MUTANT_NONDETERMINISTIC"
    if first == 0 and repeat == 0:
        return "REJECT_MUTANT_SURVIVED"
    return "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"

