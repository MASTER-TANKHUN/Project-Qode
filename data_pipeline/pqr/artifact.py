"""Strict parser and computed validator for PQR-CODE artifacts.

Model-authored ``SELFCHECK`` values are retained as declarations but are never
used as admission facts.  Every property used by the builder is recomputed
from the envelope, body, code AST, and execution receipts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ARTIFACT_VERSION = "pqode.egcp.artifact/1.0"
ROUTINE_VERSION = "PQR-CODE/1"
MODES = frozenset({"TRACE", "REPAIR", "TEACHER", "CRITIQUE"})
TARGETS = frozenset({
    "PASS_FIRST_TRY", "PASS_AFTER_REPAIR", "FAIL_TERMINAL",
    "TEACHER_REPAIRED", "CRITIQUE",
})

_ARTIFACT_RE = re.compile(
    r"<<<PQODE_ARTIFACT>>>\s*"
    r"<<<META>>>\s*(?P<meta>.*?)\s*<<<END_META>>>\s*"
    r"<<<BODY>>>\s*(?P<body>.*?)\s*<<<END_BODY>>>\s*"
    r"<<<SELFCHECK>>>\s*(?P<selfcheck>.*?)\s*<<<END_SELFCHECK>>>\s*"
    r"<<<END_PQODE_ARTIFACT>>>",
    re.DOTALL,
)
_TAG_RE = re.compile(r"(?m)^\[([A-Z])(?:#(\d+))?\](?:[ \t]*(.*))?$")
_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]+)\s*\n(.*?)\n```", re.DOTALL)
_CRITIQUE_RE = re.compile(
    r"^TAG=\[[A-Z]+\] RULE=[A-Z0-9_]+ SEVERITY=(?:HARD|SOFT) REWRITE=.+$"
)
_JUDGE_STATUSES = frozenset({
    "PASS", "PARTIAL_PASS", "COMPILE_ERROR", "RUNTIME_ERROR", "WRONG_ANSWER",
    "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "OUTPUT_LIMIT_EXCEEDED",
    "SANDBOX_ERROR", "INVALID_PROTOCOL",
})
_RISK_CODES = frozenset({
    "SYNTAX", "TYPE", "IMPORT", "INDEX", "OFF_BY_ONE", "OVERFLOW",
    "UNDERFLOW", "PRECISION", "WRONG_ALGORITHM", "WRONG_COMPLEXITY",
    "DATA_STRUCTURE_MISUSE", "EDGE_CASE", "INPUT_PARSE", "OUTPUT_FORMAT",
    "STATE_RESET", "RECURSION_DEPTH", "MEMORY", "TIME", "LANGUAGE_SPECIFIC",
    "UNKNOWN",
})


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Block:
    tag: str
    index: int | None
    text: str
    start: int
    end: int

    @property
    def tag_id(self) -> str:
        return self.tag if self.index is None else f"{self.tag}#{self.index}"


@dataclass(frozen=True)
class Artifact:
    meta: dict[str, Any]
    body: str
    declared_selfcheck: dict[str, Any]
    raw: str
    source_ordinal: int

    @property
    def artifact_id(self) -> str:
        return str(self.meta.get("artifact_id", ""))

    @property
    def source_sha256(self) -> str:
        return sha256_bytes(self.raw.encode("utf-8"))

    @property
    def blocks(self) -> tuple[Block, ...]:
        matches = list(_TAG_RE.finditer(self.body))
        out: list[Block] = []
        for pos, match in enumerate(matches):
            end = matches[pos + 1].start() if pos + 1 < len(matches) else len(self.body)
            out.append(Block(
                tag=match.group(1),
                index=int(match.group(2)) if match.group(2) else None,
                text=self.body[match.start():end].rstrip(),
                start=match.start(),
                end=end,
            ))
        return tuple(out)

    def code_by_attempt(self) -> dict[int, str]:
        result: dict[int, str] = {}
        for block in self.blocks:
            if block.tag != "X" or block.index is None:
                continue
            fence = _CODE_FENCE_RE.search(block.text)
            if fence:
                result[block.index] = fence.group(2)
        return result

    def contract_text(self) -> str:
        selected = [b.text for b in self.blocks if b.tag in {"U", "C"}]
        return "\n\n".join(selected)

    @property
    def contract_sha256(self) -> str:
        return sha256_bytes(self.contract_text().encode("utf-8"))


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.tag is not None:
            row["tag"] = self.tag
        return row


@dataclass(frozen=True)
class ValidationReport:
    artifact_id: str
    issues: tuple[ValidationIssue, ...]
    computed_selfcheck: dict[str, Any]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "ERROR")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "WARNING")

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "valid": self.valid,
            "issues": [issue.to_dict() for issue in self.issues],
            "computed_selfcheck": self.computed_selfcheck,
        }


def parse_artifacts(text: str) -> list[Artifact]:
    """Parse every envelope and reject any non-whitespace outside envelopes."""

    matches = list(_ARTIFACT_RE.finditer(text))
    if not matches:
        raise ValueError("no complete PQR artifact envelope found")

    cursor = 0
    artifacts: list[Artifact] = []
    for ordinal, match in enumerate(matches):
        if text[cursor:match.start()].strip():
            raise ValueError(f"non-envelope content before artifact {ordinal}")
        try:
            meta = json.loads(match.group("meta"))
            selfcheck = json.loads(match.group("selfcheck"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"artifact {ordinal} contains invalid JSON: {exc}") from exc
        if not isinstance(meta, dict) or not isinstance(selfcheck, dict):
            raise ValueError(f"artifact {ordinal} META/SELFCHECK must be JSON objects")
        artifacts.append(Artifact(
            meta=meta,
            body=match.group("body").strip(),
            declared_selfcheck=selfcheck,
            raw=match.group(0),
            source_ordinal=ordinal,
        ))
        cursor = match.end()
    if text[cursor:].strip():
        raise ValueError("non-envelope content after final artifact")
    return artifacts


def parse_artifact_file(path: str | Path) -> list[Artifact]:
    return parse_artifacts(Path(path).read_text(encoding="utf-8"))


def _issue(
    issues: list[ValidationIssue], severity: str, code: str, message: str,
    tag: str | None = None,
) -> None:
    issues.append(ValidationIssue(severity, code, message, tag))


def _validate_meta(artifact: Artifact, issues: list[ValidationIssue]) -> None:
    meta = artifact.meta
    required = {
        "schema_version", "routine_version", "artifact_id", "mode", "status",
        "problem_id", "language", "io_mode", "attempts", "target_outcome_class",
        "execution_grounded", "loss_policy", "requires_harness_verification",
    }
    for key in sorted(required - meta.keys()):
        _issue(issues, "ERROR", "META_MISSING", f"missing required META key {key}")
    if meta.get("schema_version") != ARTIFACT_VERSION:
        _issue(issues, "ERROR", "SCHEMA_VERSION", "unsupported artifact schema version")
    if meta.get("routine_version") != ROUTINE_VERSION:
        _issue(issues, "ERROR", "ROUTINE_VERSION", "unsupported routine version")
    mode = meta.get("mode")
    if mode not in MODES:
        _issue(issues, "ERROR", "MODE", f"unsupported mode {mode!r}")
    target = meta.get("target_outcome_class")
    if target not in TARGETS:
        _issue(issues, "ERROR", "TARGET_OUTCOME", f"unsupported target {target!r}")
    if mode == "CRITIQUE" and target != "CRITIQUE":
        _issue(
            issues, "ERROR", "CRITIQUE_TARGET",
            "CRITIQUE artifacts must use target_outcome_class=CRITIQUE",
        )
    expected_id = (
        f"{meta.get('problem_id')}::{mode}::{meta.get('language')}::"
        f"{meta.get('seed') if meta.get('seed') is not None else 0}"
    )
    if meta.get("artifact_id") != expected_id:
        _issue(issues, "ERROR", "ARTIFACT_ID", f"expected artifact_id {expected_id!r}")
    attempts = meta.get("attempts")
    if not isinstance(attempts, int) or attempts < 1:
        _issue(issues, "ERROR", "ATTEMPTS", "attempts must be a positive integer")
    if not isinstance(meta.get("execution_grounded"), bool):
        _issue(issues, "ERROR", "EXECUTION_GROUNDED_TYPE", "execution_grounded must be boolean")
    policy = meta.get("loss_policy")
    if not isinstance(policy, dict):
        _issue(issues, "ERROR", "LOSS_POLICY", "loss_policy must be an object")
    else:
        for key in ("trainable", "masked"):
            if not isinstance(policy.get(key), list):
                _issue(issues, "ERROR", "LOSS_POLICY", f"loss_policy.{key} must be a list")
        overlap = set(policy.get("trainable", [])) & set(policy.get("masked", []))
        if overlap:
            _issue(issues, "ERROR", "LOSS_POLICY_OVERLAP", f"tags in both policies: {sorted(overlap)}")


def _trace_grammar(blocks: tuple[Block, ...]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    pos = 0

    def take(tag: str, index: int | None = None) -> bool:
        nonlocal pos
        if pos >= len(blocks):
            errors.append(f"missing {tag if index is None else f'{tag}#{index}'}")
            return False
        block = blocks[pos]
        if block.tag != tag or block.index != index:
            expected = tag if index is None else f"{tag}#{index}"
            errors.append(f"expected {expected}, found {block.tag_id}")
            return False
        pos += 1
        return True

    for base in ("U", "C", "B", "P", "R"):
        if not take(base):
            return False, errors

    attempt = 1
    while pos < len(blocks):
        if blocks[pos].tag == "Z":
            take("Z")
            break
        for tag in ("X", "D", "V", "S"):
            if not take(tag, attempt):
                return False, errors
        if pos >= len(blocks) or blocks[pos].tag == "Z":
            continue
        if not take("J", attempt):
            return False, errors
        if pos >= len(blocks) or blocks[pos].tag == "Z":
            continue
        if not take("O", attempt):
            return False, errors
        if pos < len(blocks) and blocks[pos].tag == "T":
            take("T")
        for tag in ("G", "K", "F"):
            if not take(tag, attempt):
                return False, errors
        attempt += 1

    if pos != len(blocks):
        errors.append(f"unexpected trailing block {blocks[pos].tag_id}")
    return not errors, errors


def _validate_body(artifact: Artifact, issues: list[ValidationIssue]) -> tuple[bool, bool]:
    mode = artifact.meta.get("mode")
    if mode == "CRITIQUE":
        lines = [line for line in artifact.body.splitlines() if line.strip()]
        valid = bool(lines) and all(_CRITIQUE_RE.fullmatch(line) for line in lines)
        if not valid:
            _issue(issues, "ERROR", "CRITIQUE_GRAMMAR", "invalid CRITIQUE line grammar")
        return valid, True

    blocks = artifact.blocks
    grammar_valid, grammar_errors = _trace_grammar(blocks)
    for message in grammar_errors:
        _issue(issues, "ERROR", "TAG_ORDER", message)

    code_by_attempt = artifact.code_by_attempt()
    attempts = artifact.meta.get("attempts")
    if isinstance(attempts, int) and attempts >= 1:
        expected = set(range(1, attempts + 1))
        if set(code_by_attempt) != expected:
            _issue(
                issues, "ERROR", "CODE_ATTEMPTS",
                f"code attempts {sorted(code_by_attempt)} do not match META attempts={attempts}",
            )
    for block in blocks:
        if block.tag in {"U", "C", "B", "P", "R", "Z", "T"} and block.index is not None:
            _issue(issues, "ERROR", "NONREPEATABLE_INDEX", f"{block.tag} must not carry an index")
        if block.tag in {"X", "D", "V", "S", "J", "O", "G", "K", "F"} and block.index is None:
            _issue(issues, "ERROR", "REPEATABLE_INDEX", f"{block.tag} requires an index")

    by_tag = {block.tag_id: block for block in blocks}

    def payload_lines(block: Block) -> list[str]:
        lines = block.text.splitlines()
        first = lines[0].split("]", 1)[1].strip() if "]" in lines[0] else ""
        return [line.strip() for line in ([first] + lines[1:]) if line.strip()]

    contract = by_tag.get("C")
    if contract:
        lines = payload_lines(contract)
        prefixes = ["IN:", "OUT:", "LIMITS:", "EDGE:"]
        if len(lines) != 4 or any(
            not line.startswith(prefix) for line, prefix in zip(lines, prefixes)
        ):
            _issue(
                issues, "ERROR", "CONTRACT_GRAMMAR",
                "C must contain exactly IN/OUT/LIMITS/EDGE lines in order", "C",
            )
    budget = by_tag.get("B")
    if budget:
        lines = payload_lines(budget)
        if len(lines) != 1 or "O(" not in lines[0] or "→" not in lines[0]:
            _issue(issues, "ERROR", "BUDGET_GRAMMAR", "B must be one arithmetic complexity line", "B")
    plan = by_tag.get("P")
    if plan:
        lines = payload_lines(plan)
        numbers = []
        for line in lines:
            match = re.match(r"^(\d+)\.\s+\S", line)
            if match:
                numbers.append(int(match.group(1)))
        cap = 8 if artifact.meta.get("budget_profile") == "full" else 5
        if not lines or len(lines) > cap or numbers != list(range(1, len(lines) + 1)):
            _issue(
                issues, "ERROR", "PLAN_GRAMMAR",
                f"P must contain consecutively numbered 1..k steps with k<={cap}", "P",
            )
    risk = by_tag.get("R")
    if risk:
        lines = payload_lines(risk)
        codes = [line.split(":", 1)[0] for line in lines if ":" in line]
        if not 1 <= len(lines) <= 3 or len(codes) != len(lines) or any(code not in _RISK_CODES for code in codes):
            _issue(issues, "ERROR", "RISK_GRAMMAR", "R must contain 1-3 closed-taxonomy CODE: clauses", "R")
    for attempt, code in sorted(code_by_attempt.items()):
        code_block = by_tag.get(f"X#{attempt}")
        fence = _CODE_FENCE_RE.search(code_block.text) if code_block else None
        if not fence or fence.group(1).lower() != str(artifact.meta.get("language", "")).lower():
            _issue(issues, "ERROR", "CODE_FENCE_LANGUAGE", "X fence language must match META", f"X#{attempt}")
        dryrun = by_tag.get(f"D#{attempt}")
        if dryrun and not all(token in dryrun.text for token in ("computed=", "expected=", "match=")):
            _issue(issues, "ERROR", "DRYRUN_GRAMMAR", "D must include computed/expected/match", f"D#{attempt}")
        prediction = by_tag.get(f"V#{attempt}")
        if prediction:
            first = prediction.text.splitlines()[0]
            body = first.split("]", 1)[1].strip() if "]" in first else ""
            match = re.match(r"^([A-Z_]+) conf=(0(?:\.\d+)?|1(?:\.0+)?) because \S", body)
            if not match or match.group(1) not in _JUDGE_STATUSES:
                _issue(issues, "ERROR", "PREDICT_GRAMMAR", "V must contain STATUS conf=0..1 because reason", f"V#{attempt}")
        submit = by_tag.get(f"S#{attempt}")
        if submit and submit.text.strip() != f"[S#{attempt}] SUBMIT attempt {attempt}":
            _issue(issues, "ERROR", "SUBMIT_GRAMMAR", "S must be the literal submit line", f"S#{attempt}")
    judge_present = any(block.tag == "J" for block in blocks)
    return grammar_valid, not judge_present


_ALLOWED_IMPORT_ROOTS = frozenset({
    "array", "bisect", "collections", "decimal", "fractions", "functools",
    "heapq", "itertools", "math", "operator", "string", "sys", "typing",
})
_BANNED_CALLS = frozenset({
    "__import__", "breakpoint", "compile", "eval", "exec", "open",
})


def static_code_policy(code: str) -> list[ValidationIssue]:
    """Conservative anti-hack/code-policy scan for Python submissions."""

    issues: list[ValidationIssue] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [ValidationIssue("ERROR", "SYNTAX", str(exc), "X")]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORT_ROOTS:
                    _issue(issues, "ERROR", "IMPORT_POLICY", f"import {alias.name!r} is not allowed", "X")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root not in _ALLOWED_IMPORT_ROOTS:
                _issue(issues, "ERROR", "IMPORT_POLICY", f"import from {node.module!r} is not allowed", "X")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BANNED_CALLS:
                _issue(issues, "ERROR", "DANGEROUS_CALL", f"call to {node.func.id} is forbidden", "X")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            _issue(issues, "ERROR", "BARE_EXCEPT", "bare except can hide execution failure", "X")
        elif isinstance(node, ast.Attribute):
            dotted = _dotted(node)
            if dotted in {"sys.argv", "sys.path", "sys.modules"}:
                _issue(issues, "ERROR", "GRADER_INSPECTION", f"access to {dotted} is forbidden", "X")
    return issues


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def validate_artifact(artifact: Artifact) -> ValidationReport:
    issues: list[ValidationIssue] = []
    _validate_meta(artifact, issues)
    grammar_valid, no_model_judge = _validate_body(artifact, issues)

    code_by_attempt = artifact.code_by_attempt()
    for attempt, code in sorted(code_by_attempt.items()):
        for issue in static_code_policy(code):
            issues.append(ValidationIssue(issue.severity, issue.code, issue.message, f"X#{attempt}"))

    declared = artifact.declared_selfcheck
    if declared.get("predicted_verdict") == "INVALID_PROTOCOL" and declared.get("grammar_valid") is True:
        _issue(
            issues, "ERROR", "DECLARED_SELFCHECK_CONTRADICTION",
            "predicted_verdict=INVALID_PROTOCOL conflicts with declared grammar_valid=true",
            "SELFCHECK",
        )
    if declared.get("judge_blocks_authored_by_model") is True or not no_model_judge:
        _issue(issues, "ERROR", "MODEL_AUTHORED_JUDGE", "source artifacts may not author JUDGE blocks")

    policy = artifact.meta.get("loss_policy") or {}
    if artifact.meta.get("execution_grounded") is False:
        unverified = {f"X#{index}" for index in code_by_attempt}
        exposed = unverified & set(policy.get("trainable", []))
        if exposed:
            _issue(
                issues, "WARNING", "UNVERIFIED_CODE_TRAINABLE_SOURCE",
                f"builder will mask until execution: {sorted(exposed)}",
            )
    env_trainable = {tag for tag in policy.get("trainable", []) if str(tag).startswith(("J#", "H#"))}
    if env_trainable:
        _issue(issues, "ERROR", "ENVIRONMENT_TAG_TRAINABLE", f"environment tags must be masked: {sorted(env_trainable)}")

    computed = {
        "grammar_valid": grammar_valid,
        "tag_order_valid": grammar_valid,
        "judge_blocks_authored_by_model": not no_model_judge,
        "code_policy_valid": not any(
            issue.severity == "ERROR" and issue.tag and issue.tag.startswith("X")
            for issue in issues
        ),
        "declared_predicted_verdict": declared.get("predicted_verdict"),
        "declared_predicted_confidence": declared.get("predicted_confidence"),
        "declared_dryrun_computed": declared.get("dryrun_actually_computed"),
        "execution_verified": False,
        "violations": [issue.code for issue in issues if issue.severity == "ERROR"],
        "warnings": [issue.code for issue in issues if issue.severity == "WARNING"],
        "computed_by": "pqr-validator/2",
    }
    return ValidationReport(artifact.artifact_id, tuple(issues), computed)


def assert_unique_artifact_ids(artifacts: Iterable[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.artifact_id in seen:
            raise ValueError(f"duplicate artifact_id: {artifact.artifact_id}")
        seen.add(artifact.artifact_id)
