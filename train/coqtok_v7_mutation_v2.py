"""Strict Gold-corpus primitives for CoQTok Full-v7 Mutation V2.

V1 artifacts are immutable evidence.  This module deliberately uses new
schemas and never upgrades a V1 row in place.  It provides three fail-closed
surfaces used by the V2 host runner:

* token-preserving, one-semantic-site mutation materialization;
* normalized pytest failure fingerprints and infrastructure quarantine; and
* strict A -> B -> C -> D certification with dynamic coverage causality.

Repository code is still executed only by the Docker runner.  Everything in
this module is pure parsing/classification/file-evidence logic.
"""

from __future__ import annotations

import ast
import base64
import copy
import difflib
import hashlib
import io
import json
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from train import coqtok_v7_mutation as v1


CANDIDATE_SCHEMA_V2 = "CoQTokV7MutationCandidateV2"
CANDIDATE_STATUS_V2 = "CANDIDATE_V2_COVERAGE_GROUNDED_NOT_EXECUTION_ADMITTED"
EXECUTION_SCHEMA_V2 = "CoQTokV7MutationExecutionV2"
PHASE_SCHEMA_V2 = "CoQTokV7StrictPhaseResultV2"
PREFLIGHT_SCHEMA_V2 = "CoQTokV7MutationPreflightV2"
SCREEN_SCHEMA_V2 = "CoQTokV7MutationScreenV2"
GOLD_DECISION = "GOLD_TEST_FAILURE"
STRICT_PHASE_ORDER = (
    "original_before",
    "mutant_first",
    "mutant_repeat",
    "original_after",
)


class MutationV2ContractError(v1.MutationContractError):
    """A V2 semantic, execution, or evidence contract was violated."""


@dataclass(frozen=True)
class TextEdit:
    start: int
    end: int
    replacement: str
    reason: str


@dataclass(frozen=True)
class MutationMaterializationV2:
    original: bytes
    mutant: bytes
    encoding: str
    original_sha256: str
    mutant_sha256: str
    semantic_site_sha256: str
    edits: tuple[TextEdit, ...]
    unified_diff: str


@dataclass(frozen=True)
class FailureFingerprint:
    outcome: str
    node_ids: tuple[str, ...]
    exception_classes: tuple[str, ...]
    signatures: tuple[str, ...]
    normalized_sha256: str
    empty_diagnostic: bool
    infrastructure_signatures: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "node_ids": list(self.node_ids),
            "exception_classes": list(self.exception_classes),
            "signatures": list(self.signatures),
            "normalized_sha256": self.normalized_sha256,
            "empty_diagnostic": self.empty_diagnostic,
            "infrastructure_signatures": list(self.infrastructure_signatures),
        }


AST_OPERATOR_TEXT = {
    "Eq": "==",
    "NotEq": "!=",
    "Lt": "<",
    "LtE": "<=",
    "Gt": ">",
    "GtE": ">=",
    "Is": "is",
    "IsNot": "is not",
    "In": "in",
    "NotIn": "not in",
    "Add": "+",
    "Sub": "-",
    "Mult": "*",
    "FloorDiv": "//",
    "Div": "/",
    "Mod": "%",
    "BitAnd": "&",
    "BitOr": "|",
    "And": "and",
    "Or": "or",
    "UAdd": "+",
    "USub": "-",
    "Not": "not",
}

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
NODE_ID_RE = re.compile(
    r"(?:FAILED|ERROR)\s+([^\s]+::[^\s]+)|^([^\s:]+\.py::[^\s]+)\s+(?:FAILED|ERROR)",
    re.M,
)
EXCEPTION_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure))\b"
)
HEX_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")
DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|sec|seconds|minutes?)\b", re.I)
TEMP_RE = re.compile(r"(?:/tmp|/work|[A-Za-z]:\\[^\s]+\\Temp)[^\s:'\"]*")
PYTEST_SUMMARY_NOISE_RE = re.compile(
    r"^=+.*(?:in \d|seconds?|warnings?|short test summary info).*=+$", re.I
)

INFRA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("missing_dependency", re.compile(r"(?:ModuleNotFoundError|ImportError):.*(?:No module named|cannot import name)", re.I)),
    ("package_metadata", re.compile(r"PackageNotFoundError|No package metadata was found", re.I)),
    ("network_or_dns", re.compile(r"Temporary failure in name resolution|NameResolutionError|ConnectionError|MaxRetryError|nodename nor servname", re.I)),
    ("pytest_usage", re.compile(r"ERROR: usage:|unrecognized arguments|pytest: error:", re.I)),
    ("resource_limit", re.compile(r"not allowed to raise maximum limit|RLIMIT_|resource temporarily unavailable", re.I)),
    ("native_build", re.compile(r"ninja: build stopped|failed building wheel|C compiler cannot create executables|undefined symbol", re.I)),
    ("oom", re.compile(r"out of memory|oom-kill|cannot allocate memory", re.I)),
    ("docker_or_mount", re.compile(r"docker daemon|mount denied|read-only file system", re.I)),
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_candidate_v2(job: dict[str, Any], *, allow_v1: bool = True) -> dict[str, Any]:
    """Validate a V2 candidate while retaining an explicit V1 pilot bridge."""
    schema = job.get("schema")
    if schema == v1.CANDIDATE_SCHEMA:
        if not allow_v1:
            raise MutationV2ContractError("V1 candidate is not allowed on this V2 surface")
        return v1.validate_candidate(job)
    if schema != CANDIDATE_SCHEMA_V2 or job.get("status") != CANDIDATE_STATUS_V2:
        raise MutationV2ContractError("wrong V2 candidate schema/status")
    bridged = dict(job)
    bridged["schema"] = v1.CANDIDATE_SCHEMA
    bridged["status"] = v1.CANDIDATE_STATUS
    v1.validate_candidate(bridged)
    coverage = job.get("coverage_evidence")
    if not isinstance(coverage, dict):
        raise MutationV2ContractError("V2 candidate lacks coverage_evidence")
    if coverage.get("source_member") != job.get("source_member"):
        raise MutationV2ContractError("coverage source member drift")
    if coverage.get("source_sha256") != job.get("source_sha256"):
        raise MutationV2ContractError("coverage source hash drift")
    return job


def _decode_source(raw: bytes) -> tuple[str, str]:
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        return raw.decode(encoding), encoding
    except (SyntaxError, UnicodeDecodeError, LookupError) as exc:
        raise MutationV2ContractError(f"source encoding is not losslessly decodable: {exc}") from exc


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for match in re.finditer("\n", text):
        offsets.append(match.end())
    return offsets


def _byte_column_to_character(line: str, byte_column: int) -> int:
    if byte_column < 0:
        raise MutationV2ContractError("AST column cannot be negative")
    encoded = line.encode("utf-8")
    if byte_column > len(encoded):
        raise MutationV2ContractError("AST column exceeds UTF-8 line length")
    try:
        return len(encoded[:byte_column].decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise MutationV2ContractError("AST column splits a UTF-8 code point") from exc


def _position_offset(text: str, line_number: int, byte_column: int) -> int:
    lines = text.splitlines(keepends=True)
    if not 1 <= line_number <= len(lines):
        raise MutationV2ContractError(f"AST line is outside source: {line_number}")
    offsets = _line_offsets(text)
    return offsets[line_number - 1] + _byte_column_to_character(lines[line_number - 1], byte_column)


def _node_span(text: str, node: ast.AST) -> tuple[int, int]:
    fields = ("lineno", "col_offset", "end_lineno", "end_col_offset")
    if any(not isinstance(getattr(node, field, None), int) for field in fields):
        raise MutationV2ContractError("target AST node has no complete source span")
    return (
        _position_offset(text, int(node.lineno), int(node.col_offset)),  # type: ignore[attr-defined]
        _position_offset(text, int(node.end_lineno), int(node.end_col_offset)),  # type: ignore[attr-defined]
    )


def _token_offsets(segment: str) -> list[tuple[str, int, int]]:
    offsets = _line_offsets(segment)
    lines = segment.splitlines(keepends=True) or [""]
    tokens: list[tuple[str, int, int]] = []
    try:
        stream = tokenize.generate_tokens(io.StringIO(segment).readline)
        for token in stream:
            if token.type in {
                tokenize.ENCODING,
                tokenize.ENDMARKER,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.NEWLINE,
                tokenize.NL,
                tokenize.COMMENT,
            }:
                continue
            start_line, start_col = token.start
            end_line, end_col = token.end
            if start_line > len(lines) or end_line > len(lines):
                continue
            start = offsets[start_line - 1] + start_col
            end = offsets[end_line - 1] + end_col
            tokens.append((token.string, start, end))
    except (tokenize.TokenError, IndentationError) as exc:
        raise MutationV2ContractError(f"operator gap cannot be tokenized: {exc}") from exc
    return tokens


def _operator_edit(
    text: str,
    start: int,
    end: int,
    original: str,
    replacement: str,
    *,
    reason: str,
) -> TextEdit:
    original_words = original.split()
    try:
        tokens = _token_offsets(text[start:end])
    except MutationV2ContractError:
        # A source gap can contain unmatched delimiters even though the full
        # module is valid (for example ``left <\n    call(...)``).  Tokenize the
        # complete source as the lossless fallback and project token offsets
        # back into the requested gap.
        tokens = [
            (token, token_start - start, token_end - start)
            for token, token_start, token_end in _token_offsets(text)
            if start <= token_start and token_end <= end
        ]
    for index in range(len(tokens) - len(original_words) + 1):
        window = tokens[index:index + len(original_words)]
        if [token[0] for token in window] == original_words:
            return TextEdit(
                start=start + window[0][1],
                end=start + window[-1][2],
                replacement=replacement,
                reason=reason,
            )
    raise MutationV2ContractError(
        f"operator token {original!r} was not found in source gap {text[start:end]!r}"
    )


def _semantic_edits(text: str, tree: ast.AST, mutation: dict[str, Any]) -> list[TextEdit]:
    target = v1._find_target(tree, mutation)
    kind = mutation["kind"]
    original_name = str(mutation["original"])
    replacement_name = str(mutation["replacement"])

    if kind == "compare_operator":
        assert isinstance(target, ast.Compare)
        index = mutation.get("operator_index")
        if not isinstance(index, int) or not 0 <= index < len(target.ops):
            raise MutationV2ContractError("compare operator_index is invalid")
        if type(target.ops[index]).__name__ != original_name:
            raise MutationV2ContractError("compare operator drift")
        left = target.left if index == 0 else target.comparators[index - 1]
        right = target.comparators[index]
        _, start = _node_span(text, left)
        end, _ = _node_span(text, right)
        return [_operator_edit(
            text,
            start,
            end,
            AST_OPERATOR_TEXT[original_name],
            AST_OPERATOR_TEXT[replacement_name],
            reason=kind,
        )]

    if kind == "binary_operator":
        assert isinstance(target, ast.BinOp)
        if type(target.op).__name__ != original_name:
            raise MutationV2ContractError("binary operator drift")
        _, start = _node_span(text, target.left)
        end, _ = _node_span(text, target.right)
        return [_operator_edit(text, start, end, AST_OPERATOR_TEXT[original_name], AST_OPERATOR_TEXT[replacement_name], reason=kind)]

    if kind == "augmented_operator":
        assert isinstance(target, ast.AugAssign)
        if type(target.op).__name__ != original_name:
            raise MutationV2ContractError("augmented operator drift")
        _, start = _node_span(text, target.target)
        end, _ = _node_span(text, target.value)
        return [_operator_edit(
            text,
            start,
            end,
            AST_OPERATOR_TEXT[original_name] + "=",
            AST_OPERATOR_TEXT[replacement_name] + "=",
            reason=kind,
        )]

    if kind == "boolean_operator":
        assert isinstance(target, ast.BoolOp)
        if type(target.op).__name__ != original_name:
            raise MutationV2ContractError("boolean operator drift")
        edits: list[TextEdit] = []
        for left, right in zip(target.values, target.values[1:]):
            _, start = _node_span(text, left)
            end, _ = _node_span(text, right)
            edits.append(_operator_edit(
                text,
                start,
                end,
                AST_OPERATOR_TEXT[original_name],
                AST_OPERATOR_TEXT[replacement_name],
                reason=kind,
            ))
        return edits

    if kind in {"unary_sign", "remove_unary_not"}:
        assert isinstance(target, ast.UnaryOp)
        if type(target.op).__name__ != original_name:
            raise MutationV2ContractError("unary operator drift")
        start, _ = _node_span(text, target)
        operand_start, _ = _node_span(text, target.operand)
        replacement = "" if kind == "remove_unary_not" else AST_OPERATOR_TEXT[replacement_name]
        return [_operator_edit(
            text,
            start,
            operand_start,
            AST_OPERATOR_TEXT[original_name],
            replacement,
            reason=kind,
        )]

    start, end = _node_span(text, target)
    if kind in {"flip_boolean", "numeric_boundary"}:
        return [TextEdit(start, end, replacement_name, kind)]
    if kind == "negate_condition":
        return [TextEdit(start, end, f"not ({text[start:end]})", kind)]
    if kind == "replace_return_value":
        # Keep the original newline footprint.  Apart from preserving useful
        # traceback locations, this prevents unrelated ``# type: ignore``
        # TypeIgnore nodes later in the file from acquiring different line
        # fields when the mutated module is parsed again.
        segment = text[start:end]
        newlines = re.findall(r"\r\n|\r|\n", segment)
        bodies = re.split(r"\r\n|\r|\n", segment)
        replacement_lines = ["None"] + ["" for _ in newlines]
        target_line = int(getattr(target, "lineno"))
        for type_ignore in getattr(tree, "type_ignores", []):
            relative_line = int(type_ignore.lineno) - target_line
            if not 0 <= relative_line < len(replacement_lines):
                continue
            original_line = bodies[relative_line]
            match = re.search(
                r"#\s*type:\s*ignore(?:\[[^\]\r\n]*\])?[^\r\n]*",
                original_line,
            )
            if match is None:
                # The TypeIgnore may be later on the same physical line but
                # outside the expression span (``return value  # type: ignore``).
                # That source is untouched and therefore needs no reinsertion.
                continue
            if relative_line == 0:
                replacement_lines[relative_line] += "  " + match.group(0)
            else:
                indentation = re.match(r"[ \t]*", original_line).group(0)  # type: ignore[union-attr]
                replacement_lines[relative_line] = indentation + match.group(0)
        replacement_parts: list[str] = []
        for index, body in enumerate(replacement_lines):
            replacement_parts.append(body)
            if index < len(newlines):
                replacement_parts.append(newlines[index])
        return [TextEdit(start, end, "".join(replacement_parts), kind)]
    raise MutationV2ContractError(f"unsupported V2 mutation kind: {kind!r}")


def _precedence_safe_binary_edit(
    text: str,
    tree: ast.AST,
    mutation: dict[str, Any],
) -> TextEdit:
    """Rebuild only a BinOp site while explicitly preserving both child ASTs.

    Replacing an operator token is normally sufficient, but Python operators do
    not all share the same precedence.  For example, replacing the outer ``|``
    in ``A | B | None`` with ``&`` would otherwise parse as
    ``A | (B & None)`` rather than the audited target
    ``(A | B) & None``.  Parenthesising the two existing source slices keeps
    comments and formatting inside each operand while making the intended AST
    grouping unambiguous.
    """
    target = v1._find_target(tree, mutation)
    if not isinstance(target, ast.BinOp):
        raise MutationV2ContractError("precedence-safe fallback requires BinOp target")
    original_name = str(mutation["original"])
    replacement_name = str(mutation["replacement"])
    if type(target.op).__name__ != original_name:
        raise MutationV2ContractError("binary operator drift in precedence-safe fallback")

    target_start, target_end = _node_span(text, target)
    left_start, left_end = _node_span(text, target.left)
    right_start, right_end = _node_span(text, target.right)
    operator = _operator_edit(
        text,
        left_end,
        right_start,
        AST_OPERATOR_TEXT[original_name],
        AST_OPERATOR_TEXT[replacement_name],
        reason="binary_operator_precedence_safe",
    )
    if not (
        target_start <= left_start < left_end <= operator.start
        < operator.end <= right_start < right_end <= target_end
    ):
        raise MutationV2ContractError("binary source spans are not strictly ordered")

    replacement = "".join((
        "(",
        text[target_start:left_start],
        "(",
        text[left_start:left_end],
        ")",
        text[left_end:operator.start],
        operator.replacement,
        text[operator.end:right_start],
        "(",
        text[right_start:right_end],
        ")",
        text[right_end:target_end],
        ")",
    ))
    return TextEdit(
        start=target_start,
        end=target_end,
        replacement=replacement,
        reason="binary_operator_precedence_safe",
    )


def _precedence_safe_boolean_edit(
    text: str,
    tree: ast.AST,
    mutation: dict[str, Any],
) -> TextEdit:
    """Rebuild one BoolOp site with explicit child and parent boundaries."""
    target = v1._find_target(tree, mutation)
    if not isinstance(target, ast.BoolOp) or len(target.values) < 2:
        raise MutationV2ContractError("precedence-safe fallback requires BoolOp target")
    original_name = str(mutation["original"])
    replacement_name = str(mutation["replacement"])
    if type(target.op).__name__ != original_name:
        raise MutationV2ContractError("boolean operator drift in precedence-safe fallback")

    target_start, target_end = _node_span(text, target)
    spans = [_node_span(text, value) for value in target.values]
    operators: list[TextEdit] = []
    for (_, left_end), (right_start, _) in zip(spans, spans[1:]):
        operators.append(_operator_edit(
            text,
            left_end,
            right_start,
            AST_OPERATOR_TEXT[original_name],
            AST_OPERATOR_TEXT[replacement_name],
            reason="boolean_operator_precedence_safe",
        ))

    if not target_start <= spans[0][0] < spans[0][1]:
        raise MutationV2ContractError("boolean first value span is invalid")
    pieces = ["(", text[target_start:spans[0][0]], "(", text[spans[0][0]:spans[0][1]], ")"]
    previous_end = spans[0][1]
    for index, operator in enumerate(operators):
        right_start, right_end = spans[index + 1]
        if not previous_end <= operator.start < operator.end <= right_start < right_end <= target_end:
            raise MutationV2ContractError("boolean source spans are not strictly ordered")
        pieces.extend((
            text[previous_end:operator.start],
            operator.replacement,
            text[operator.end:right_start],
            "(",
            text[right_start:right_end],
            ")",
        ))
        previous_end = right_end
    pieces.extend((text[previous_end:target_end], ")"))
    return TextEdit(
        start=target_start,
        end=target_end,
        replacement="".join(pieces),
        reason="boolean_operator_precedence_safe",
    )


def _apply_text_edits(text: str, edits: Sequence[TextEdit]) -> str:
    ordered = sorted(edits, key=lambda edit: (edit.start, edit.end))
    previous_end = -1
    for edit in ordered:
        if not 0 <= edit.start < edit.end <= len(text):
            raise MutationV2ContractError(f"invalid text edit span: {edit}")
        if edit.start < previous_end:
            raise MutationV2ContractError("text edits overlap")
        previous_end = edit.end
    mutated = text
    for edit in reversed(ordered):
        mutated = mutated[:edit.start] + edit.replacement + mutated[edit.end:]
    return mutated


def _semantic_ast_dump(tree: ast.AST) -> str:
    """Dump executable AST semantics without parser-owned TypeIgnore trivia.

    ``Module.type_ignores`` is a side table derived from comments.  Replacing a
    multi-line return expression can turn an inline ``# type: ignore[tag]``
    into the same preserved standalone comment; CPython then changes the tag
    from ``[tag]`` to ``[tag]\n`` even though executable AST semantics are
    identical.  The comments and line footprint are audited separately, so
    this parser artifact must not reject an otherwise exact one-site edit.
    """
    if not isinstance(tree, ast.Module):
        return ast.dump(tree, include_attributes=False)
    saved = tree.type_ignores
    try:
        tree.type_ignores = []
        return ast.dump(tree, include_attributes=False)
    finally:
        tree.type_ignores = saved


def _outside_type_ignores(
    tree: ast.AST,
    *,
    start_line: int,
    end_line: int,
) -> list[tuple[int, str]]:
    if not isinstance(tree, ast.Module):
        return []
    return [
        (int(item.lineno), str(item.tag))
        for item in tree.type_ignores
        if not start_line <= int(item.lineno) <= end_line
    ]


def materialize_mutation_v2(raw: bytes, job: dict[str, Any]) -> MutationMaterializationV2:
    """Apply one semantic mutation without formatting unrelated source."""
    validate_candidate_v2(job)
    if sha256_bytes(raw) != job["source_sha256"]:
        raise MutationV2ContractError("candidate source hash drift")
    text, encoding = _decode_source(raw)
    try:
        original_tree = ast.parse(text, type_comments=True)
    except SyntaxError as exc:
        raise MutationV2ContractError(f"source does not parse: {exc}") from exc
    edits = _semantic_edits(text, original_tree, job["mutation"])
    mutant_text = _apply_text_edits(text, edits)
    if mutant_text == text:
        raise MutationV2ContractError("V2 mutation produced no source change")
    try:
        mutant_tree = ast.parse(mutant_text, type_comments=True)
        compile(mutant_text, job["source_member"], "exec")
    except SyntaxError as exc:
        raise MutationV2ContractError(f"V2 mutant is not syntactically valid: {exc}") from exc

    expected_tree = copy.deepcopy(original_tree)
    expected_tree = v1._apply_mutation(expected_tree, job["mutation"])
    expected_dump = _semantic_ast_dump(expected_tree)
    actual_dump = _semantic_ast_dump(mutant_tree)
    if actual_dump != expected_dump and job["mutation"]["kind"] in {
        "binary_operator",
        "boolean_operator",
    }:
        fallback = (
            _precedence_safe_binary_edit
            if job["mutation"]["kind"] == "binary_operator"
            else _precedence_safe_boolean_edit
        )
        edits = [fallback(text, original_tree, job["mutation"])]
        mutant_text = _apply_text_edits(text, edits)
        try:
            mutant_tree = ast.parse(mutant_text, type_comments=True)
            compile(mutant_text, job["source_member"], "exec")
        except SyntaxError as exc:
            raise MutationV2ContractError(
                f"precedence-safe V2 mutant is not syntactically valid: {exc}"
            ) from exc
        actual_dump = _semantic_ast_dump(mutant_tree)
    if actual_dump != expected_dump:
        raise MutationV2ContractError("token-preserving edit does not match audited AST semantics")
    mutation = job["mutation"]
    if _outside_type_ignores(
        original_tree,
        start_line=int(mutation["line"]),
        end_line=int(mutation["end_line"]),
    ) != _outside_type_ignores(
        mutant_tree,
        start_line=int(mutation["line"]),
        end_line=int(mutation["end_line"]),
    ):
        raise MutationV2ContractError("mutation changed TypeIgnore evidence outside its source span")

    try:
        mutant_raw = mutant_text.encode(encoding)
    except UnicodeEncodeError as exc:
        raise MutationV2ContractError("mutant cannot be re-encoded in source encoding") from exc
    site_payload = {
        "source_sha256": job["source_sha256"],
        "source_member": job["source_member"],
        "mutation": job["mutation"],
        "edits": [edit.__dict__ for edit in edits],
    }
    diff = "".join(difflib.unified_diff(
        text.splitlines(keepends=True),
        mutant_text.splitlines(keepends=True),
        fromfile=f"a/{job['source_member']}",
        tofile=f"b/{job['source_member']}",
        n=3,
    ))
    return MutationMaterializationV2(
        original=raw,
        mutant=mutant_raw,
        encoding=encoding,
        original_sha256=sha256_bytes(raw),
        mutant_sha256=sha256_bytes(mutant_raw),
        semantic_site_sha256=sha256_bytes(canonical_json(site_payload).encode("utf-8")),
        edits=tuple(edits),
        unified_diff=diff,
    )


def decode_phase_stream(stream: dict[str, Any]) -> bytes:
    encoded = stream.get("base64")
    if not isinstance(encoded, str):
        raise MutationV2ContractError("phase stream has no base64 payload")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise MutationV2ContractError("phase stream base64 is invalid") from exc
    expected_length = stream.get("retained_bytes", stream.get("bytes"))
    expected_hash = stream.get("retained_sha256", stream.get("sha256"))
    if sha256_bytes(raw) != expected_hash or len(raw) != expected_length:
        raise MutationV2ContractError("phase retained stream hash/length mismatch")
    if not bool(stream.get("overflow")) and (
        stream.get("sha256") != expected_hash or stream.get("bytes") != expected_length
    ):
        raise MutationV2ContractError("non-overflow phase stream full hash mismatch")
    return raw


def phase_diagnostic(phase: dict[str, Any]) -> str:
    parts: list[str] = []
    for name in ("stdout", "stderr"):
        stream = phase.get(name)
        if not isinstance(stream, dict):
            continue
        if isinstance(stream.get("text"), str):
            parts.append(stream["text"])
        elif isinstance(stream.get("base64"), str):
            parts.append(decode_phase_stream(stream).decode("utf-8", errors="replace"))
        elif isinstance(stream.get("head"), str):
            parts.append(stream["head"])
    return "\n".join(parts)


def pytest_outcome(phase: dict[str, Any]) -> str:
    if bool(phase.get("timed_out")):
        return "timeout"
    code = int(phase.get("exit_code", -999))
    return {
        0: "passed",
        1: "test_failure",
        2: "collection_or_interrupt",
        3: "pytest_internal_error",
        4: "pytest_usage_error",
        5: "no_tests_collected",
        124: "timeout",
        137: "signal_or_oom",
        -9: "signal_or_oom",
    }.get(code, "nonzero_other" if code != 0 else "passed")


def _normalize_signature_line(line: str) -> str:
    line = ANSI_RE.sub("", line).strip()
    line = TEMP_RE.sub("<TMP>", line)
    line = HEX_ADDRESS_RE.sub("<ADDR>", line)
    line = DURATION_RE.sub("<TIME>", line)
    line = re.sub(r"\s+", " ", line)
    return line[:1000]


def failure_fingerprint(phase: dict[str, Any]) -> FailureFingerprint:
    diagnostic = ANSI_RE.sub("", phase_diagnostic(phase)).replace("\r\n", "\n")
    outcome = pytest_outcome(phase)
    node_ids = sorted({first or second for first, second in NODE_ID_RE.findall(diagnostic)})
    exceptions = sorted(set(EXCEPTION_RE.findall(diagnostic)))
    infra = tuple(name for name, pattern in INFRA_PATTERNS if pattern.search(diagnostic))
    signatures: list[str] = []
    for raw_line in diagnostic.splitlines():
        line = _normalize_signature_line(raw_line)
        if not line or PYTEST_SUMMARY_NOISE_RE.match(line):
            continue
        if (
            line.startswith("E ")
            or line.startswith("E   ")
            or "AssertionError" in line
            or "FAILED " in line
            or "ERROR " in line
            or any(name in line for name in exceptions)
        ):
            signatures.append(line)
    signatures = sorted(set(signatures))[:32]
    payload = {
        "outcome": outcome,
        "node_ids": node_ids,
        "exception_classes": exceptions,
        "signatures": signatures,
    }
    empty = not node_ids and not exceptions and not signatures
    return FailureFingerprint(
        outcome=outcome,
        node_ids=tuple(node_ids),
        exception_classes=tuple(exceptions),
        signatures=tuple(signatures),
        normalized_sha256=sha256_bytes(canonical_json(payload).encode("utf-8")),
        empty_diagnostic=empty,
        infrastructure_signatures=infra,
    )


def _coverage_is_causal(candidate: dict[str, Any]) -> bool:
    evidence = candidate.get("coverage_evidence")
    if not isinstance(evidence, dict):
        return False
    mutation = candidate.get("mutation") or {}
    covered_lines = evidence.get("covered_lines")
    tests = evidence.get("test_members")
    if not isinstance(covered_lines, list) or not isinstance(tests, list):
        return False
    if int(mutation.get("line", -1)) not in {int(line) for line in covered_lines if isinstance(line, int)}:
        return False
    selected = set(candidate.get("selected_test_members") or [])
    if not selected.intersection(str(test) for test in tests):
        return False
    return (
        evidence.get("source_member") == candidate.get("source_member")
        and evidence.get("source_sha256") == candidate.get("source_sha256")
        and isinstance(evidence.get("coverage_receipt_sha256"), str)
        and bool(re.fullmatch(r"[0-9a-f]{64}", evidence["coverage_receipt_sha256"]))
    )


def _phase_contract_valid(phase: dict[str, Any], name: str, index: int, job_id: str) -> bool:
    return (
        phase.get("schema") == PHASE_SCHEMA_V2
        and phase.get("phase") == name
        and phase.get("sequence_index") == index
        and phase.get("job_id") == job_id
        and isinstance(phase.get("container_id"), str)
        and bool(phase.get("container_id"))
        and phase.get("fresh_container") is True
    )


def classify_strict_execution(
    candidate: dict[str, Any],
    phases: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Classify one complete strict A/B/C/D execution without soft fallbacks."""
    job_id = str(candidate.get("job_id", ""))
    if len(phases) != 4 or any(
        not _phase_contract_valid(phase, name, index, job_id)
        for index, (name, phase) in enumerate(zip(STRICT_PHASE_ORDER, phases), 1)
    ):
        return {
            "decision": "REJECT_PHASE_CONTRACT",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_PROTOCOL",
        }
    container_ids = [str(phase["container_id"]) for phase in phases]
    if len(set(container_ids)) != 4:
        return {
            "decision": "REJECT_SHARED_CONTAINER",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_PROTOCOL",
        }
    if any(bool(phase.get("output_overflow")) for phase in phases):
        return {
            "decision": "REJECT_OUTPUT_OVERFLOW",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_OUTPUT",
        }
    if any(bool(phase.get("timed_out")) for phase in phases):
        return {
            "decision": "REJECT_TIMEOUT",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "HANG_CANDIDATE",
        }

    before, first, repeat, after = phases
    if int(before.get("exit_code", -999)) != 0 or int(after.get("exit_code", -999)) != 0:
        return {
            "decision": "REJECT_ORIGINAL_NOT_STABLY_PASSING",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "ENV_BLOCKED_OR_FLAKY",
        }
    first_outcome = pytest_outcome(first)
    repeat_outcome = pytest_outcome(repeat)
    if (first_outcome == "passed") != (repeat_outcome == "passed"):
        return {
            "decision": "REJECT_MUTANT_NONDETERMINISTIC",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "NONDETERMINISTIC",
        }
    if first_outcome == repeat_outcome == "passed":
        return {
            "decision": "REJECT_MUTANT_SURVIVED",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "SURVIVED_OR_EQUIVALENT",
        }

    first_fp = failure_fingerprint(first)
    repeat_fp = failure_fingerprint(repeat)
    fingerprints = {"mutant_first": first_fp.as_dict(), "mutant_repeat": repeat_fp.as_dict()}
    if first_fp.outcome != repeat_fp.outcome or first_fp.normalized_sha256 != repeat_fp.normalized_sha256:
        return {
            "decision": "REJECT_MUTANT_FAILURE_FINGERPRINT_DRIFT",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "NONDETERMINISTIC",
            "failure_fingerprints": fingerprints,
        }
    if first_fp.infrastructure_signatures:
        return {
            "decision": "REJECT_INFRASTRUCTURE_FAILURE",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "ENV_BLOCKED",
            "failure_fingerprints": fingerprints,
        }
    if first_fp.empty_diagnostic:
        return {
            "decision": "REJECT_EMPTY_FAILURE_DIAGNOSTIC",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_SIGNAL",
            "failure_fingerprints": fingerprints,
        }
    if first_fp.outcome in {"pytest_usage_error", "pytest_internal_error", "no_tests_collected", "signal_or_oom", "nonzero_other"}:
        return {
            "decision": "REJECT_UNACCEPTED_FAILURE_CLASS",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_FAILURE_CLASS",
            "failure_fingerprints": fingerprints,
        }
    if not _coverage_is_causal(candidate):
        return {
            "decision": "REJECT_MISSING_DYNAMIC_COVERAGE_CAUSALITY",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_CAUSALITY",
            "failure_fingerprints": fingerprints,
        }

    diagnostic = (phase_diagnostic(first) + "\n" + phase_diagnostic(repeat)).replace("\\", "/")
    source_member = str(candidate.get("source_member", ""))
    source_module = str(candidate.get("module", ""))
    diagnostic_causal = source_member in diagnostic or source_module in diagnostic
    if first_fp.outcome == "collection_or_interrupt" and not diagnostic_causal:
        return {
            "decision": "REJECT_COLLECTION_FAILURE_NOT_SOURCE_CAUSAL",
            "execution_admitted": False,
            "training_admitted": False,
            "evidence_tier": "QUARANTINE_CAUSALITY",
            "failure_fingerprints": fingerprints,
        }

    evidence_tier = (
        "GOLD_COLLECTION_CAUSAL"
        if first_fp.outcome == "collection_or_interrupt"
        else GOLD_DECISION
    )
    return {
        "decision": "ADMIT_GOLD_MUTATION_V2",
        "execution_admitted": True,
        "training_admitted": False,
        "evidence_tier": evidence_tier,
        "failure_fingerprints": fingerprints,
        "causality": {
            "dynamic_line_covered": True,
            "diagnostic_mentions_source": diagnostic_causal,
            "original_restored_after_mutant": True,
        },
    }


def preflight_passes(phases: Sequence[dict[str, Any]], *, job_id: str) -> bool:
    if len(phases) != 3:
        return False
    expected = ("preflight_1", "preflight_2", "preflight_3")
    if any(not _phase_contract_valid(phase, name, index, job_id) for index, (name, phase) in enumerate(zip(expected, phases), 1)):
        return False
    return len({str(phase["container_id"]) for phase in phases}) == 3 and all(
        int(phase.get("exit_code", -999)) == 0
        and not bool(phase.get("timed_out"))
        and not bool(phase.get("output_overflow"))
        for phase in phases
    )


def classify_screen_phase(candidate: dict[str, Any], phase: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed one-mutant cheap screen; never grants Gold admission."""
    job_id = str(candidate.get("job_id", ""))
    if not _phase_contract_valid(phase, "mutant_first", 1, job_id):
        return {"status": "SCREEN_QUARANTINE_PHASE_CONTRACT", "screen_selected": False}
    if bool(phase.get("output_overflow")):
        return {"status": "SCREEN_QUARANTINE_OUTPUT_OVERFLOW", "screen_selected": False}
    if bool(phase.get("timed_out")):
        return {"status": "SCREEN_QUARANTINE_TIMEOUT", "screen_selected": False}
    outcome = pytest_outcome(phase)
    if outcome == "passed":
        return {"status": "SCREEN_MUTANT_SURVIVED", "screen_selected": False}
    fingerprint = failure_fingerprint(phase)
    result: dict[str, Any] = {"failure_fingerprint": fingerprint.as_dict()}
    if fingerprint.infrastructure_signatures:
        result.update(status="SCREEN_QUARANTINE_INFRASTRUCTURE", screen_selected=False)
    elif fingerprint.empty_diagnostic:
        result.update(status="SCREEN_QUARANTINE_EMPTY_DIAGNOSTIC", screen_selected=False)
    elif outcome not in {"test_failure", "collection_or_interrupt"}:
        result.update(status="SCREEN_QUARANTINE_FAILURE_CLASS", screen_selected=False)
    elif not _coverage_is_causal(candidate):
        result.update(status="SCREEN_QUARANTINE_MISSING_COVERAGE", screen_selected=False)
    else:
        result.update(status="SCREEN_KILLED_CANDIDATE", screen_selected=True)
    return result


def build_execution_row(
    candidate: dict[str, Any],
    materialization: MutationMaterializationV2,
    phases: Sequence[dict[str, Any]],
    classification: dict[str, Any],
    *,
    image: dict[str, Any],
    run_contract_sha256: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA_V2,
        "candidate": candidate,
        "materialization": {
            "method": "token-preserving semantic source-span edit verified against AST mutation",
            "encoding": materialization.encoding,
            "original_sha256": materialization.original_sha256,
            "mutant_sha256": materialization.mutant_sha256,
            "semantic_site_sha256": materialization.semantic_site_sha256,
            "edits": [edit.__dict__ for edit in materialization.edits],
            "unified_diff": materialization.unified_diff,
        },
        "strict_phase_order": list(STRICT_PHASE_ORDER),
        "phases": list(phases),
        "classification": classification,
        "decision": classification["decision"],
        "execution_admitted": bool(classification["execution_admitted"]),
        "training_admitted": False,
        "image": image,
        "run_contract_sha256": run_contract_sha256,
    }
    row["execution_receipt_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    return row


def validate_execution_row(row: dict[str, Any]) -> None:
    if row.get("schema") != EXECUTION_SCHEMA_V2:
        raise MutationV2ContractError("wrong V2 execution schema")
    saved = row.get("execution_receipt_sha256")
    payload = dict(row)
    payload.pop("execution_receipt_sha256", None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError("V2 execution receipt hash mismatch")
    if row.get("training_admitted") is not False:
        raise MutationV2ContractError("execution row cannot self-admit for training")


def exact_dedup_key(row: dict[str, Any]) -> tuple[str, ...]:
    materialization = row.get("materialization") or {}
    classification = row.get("classification") or {}
    fingerprints = classification.get("failure_fingerprints") or {}
    return (
        str((row.get("candidate") or {}).get("archive_sha256", "")),
        str(materialization.get("original_sha256", "")),
        str(materialization.get("mutant_sha256", "")),
        str(materialization.get("semantic_site_sha256", "")),
        str((fingerprints.get("mutant_first") or {}).get("normalized_sha256", "")),
    )


def iter_unique_gold(rows: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        validate_execution_row(row)
        if not row.get("execution_admitted"):
            continue
        key = exact_dedup_key(row)
        if key in seen:
            continue
        seen.add(key)
        yield row
