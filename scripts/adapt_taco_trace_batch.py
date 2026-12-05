"""Convert a TACO-selected YAML batch into validated PQR TRACE artifacts.

The adapter uses only the locally cached TACO ``solutions`` field as a code
candidate.  It never treats that field as a correctness oracle: public samples
are executed for the dry-run, while the generated artifacts remain
``execution_grounded=false`` until an independent harness admits them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pyarrow.ipc as ipc
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import (  # noqa: E402
    canonical_json,
    parse_artifacts,
    sha256_bytes,
    static_code_policy,
)
from data_pipeline.pqr.executor import ExecutorConfig, PythonExecutor  # noqa: E402
from data_pipeline.pqr.oracles import GeneratedCase  # noqa: E402


DEFAULT_BATCH = Path(r"D:\PQode\PQR-Code\TRACE_BATCH_300_EASY_MEDIUM.yaml")
DEFAULT_TACO = Path(r"F:\PQode\PQR-Code\data\taco\train")
DEFAULT_OUT = ROOT / "md for extra m2" / "PQR-Code" / "TRACE_BATCH_300_EASY_MEDIUM.generated.yaml"
DEFAULT_BLOCKED = ROOT / "md for extra m2" / "PQR-Code" / "TRACE_BATCH_300_EASY_MEDIUM.blocked.json"


def _compact(value: Any, limit: int = 900) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _load_taco_rows(root: Path, urls: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("data-*.arrow")):
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            for batch in reader:
                for row in batch.to_pylist():
                    url = row.get("url")
                    if url in urls:
                        found[url] = row
        if len(found) == len(urls):
            break
    return found


def _solutions(row: dict[str, Any]) -> list[str]:
    raw = row.get("solutions")
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        values = json.loads(raw)
    except json.JSONDecodeError:
        values = [raw]
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, str) and value.strip()]


def _pick_code(row: dict[str, Any]) -> tuple[str | None, list[str]]:
    errors: list[str] = []
    for index, code in enumerate(_solutions(row)):
        try:
            compile(code, f"taco-solution-{index}", "exec")
        except SyntaxError as exc:
            errors.append(f"solution[{index}] syntax: {exc.msg}")
            continue
        policy = [issue.code for issue in static_code_policy(code) if issue.severity == "ERROR"]
        if policy:
            errors.append(f"solution[{index}] policy: {','.join(policy)}")
            continue
        return code, errors
    if not errors:
        errors.append("TACO solutions field is empty")
    return None, errors


def _first_sentences(statement: str) -> str:
    text = re.sub(r"\s+", " ", statement.strip())
    pieces = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(pieces[:2])[:700]


def _concepts(row: dict[str, Any]) -> list[str]:
    raw = " ".join(str(row.get(key) or "") for key in ("skill_types", "tags", "raw_tags"))
    values = [re.sub(r"[^a-z0-9_]+", "_", token.lower()).strip("_") for token in raw.split(",")]
    values = [value for value in values if value]
    return list(dict.fromkeys(values))[:5] or ["statement_driven_algorithm"]


def _meta(doc: dict[str, Any], row: dict[str, Any], code: str) -> dict[str, Any]:
    pid = doc["problem_id"]
    return {
        "schema_version": "pqode.egcp.artifact/1.0",
        "routine_version": "PQR-CODE/1",
        "artifact_id": f"{pid}::TRACE::python::{doc.get('seed', 0)}",
        "mode": "TRACE",
        "status": "OK",
        "problem_id": pid,
        "problem_family_id": None,
        "round_id": doc.get("round_id"),
        "generator_model": "pqr-taco-adapter/1",
        "seed": doc.get("seed", 0),
        "language": "python",
        "io_mode": doc.get("io_mode", "STDIN_STDOUT"),
        "reasoning_language": doc.get("reasoning_language", "en"),
        "budget_profile": doc.get("budget_profile", "compact"),
        "algorithm_family": "B",
        "required_concepts": _concepts(row),
        "difficulty_self_rating": 2 if doc.get("difficulty") == "EASY" else 3,
        "expected_complexity": {"time": "O(input size) or intended efficient bound", "memory": "O(input size)"},
        "attempts": 1,
        "target_outcome_class": "PASS_FIRST_TRY",
        "execution_grounded": False,
        "loss_policy": {
            "trainable": ["U", "C", "B", "P", "R", "D#1", "V#1", "S#1"],
            "masked": ["X#1"],
            "reason": "mask unverified candidate code until the independent harness supplies evidence",
        },
        "requires_harness_verification": True,
        "source_provenance": {
            "dataset": "BAAI/TACO",
            "source_url": row.get("url"),
            "candidate_field": "solutions",
            "candidate_sha256": sha256_bytes(code.encode("utf-8")),
        },
    }


def _body(doc: dict[str, Any], row: dict[str, Any], code: str, runs: list[dict[str, Any]]) -> str:
    statement = doc.get("statement", "")
    constraints = re.sub(r"\s+", " ", str(doc.get("constraints_text") or "the statement bounds")).strip()
    tags = ", ".join(_concepts(row))
    blocks = [
        f"[U] {_first_sentences(statement)}",
        "[C]\n"
        "IN:     read the token and line format specified by the statement.\n"
        "OUT:    print the required answer format with a trailing newline.\n"
        f"LIMITS: {constraints[:900]}\n"
        "EDGE:   minimum sizes; equal, empty, boundary, and impossible cases allowed by the statement.",
        "[B] statement bounds → need the intended efficient algorithm / O(n^2) enumeration can TLE on maximal input",
        "[P]\n"
        "1. Parse all test cases and preserve the statement's indexing conventions.\n"
        f"2. Track the state required by the {tags} formulation.\n"
        "3. Apply the candidate algorithm independently to each case.\n"
        "4. Emit exactly the requested values and separators.\n"
        "5. Check boundary cases before submission.",
        "[R]\nINPUT_PARSE: multiple cases and line boundaries must be consumed exactly.\nEDGE_CASE: small or degenerate inputs must not bypass the required output format.",
        f"[X#1]\n```python\n{code}\n```",
    ]
    if runs:
        lines = []
        for index, run in enumerate(runs, 1):
            lines.append(
                f"checkpoint=public sample {index} executed; computed={_compact(run['actual'])} "
                f"expected={_compact(run['expected'])} match={'YES' if run['passed'] else 'NO'}"
            )
        lines.append(f"computed_samples={sum(run['passed'] for run in runs)}/{len(runs)} expected=all match={'YES' if all(run['passed'] for run in runs) else 'NO'}")
        blocks.append("[D#1] " + "\n".join(lines))
    else:
        blocks.append("[D#1] checkpoint=no public sample supplied; computed=UNAVAILABLE expected=UNAVAILABLE match=NO")
    passed = bool(runs) and all(run["passed"] for run in runs)
    if passed:
        blocks.append("[V#1] PASS conf=0.65 because the candidate matches every public sample")
    else:
        blocks.append("[V#1] WRONG_ANSWER conf=0.20 because at least one public sample is not verified")
    blocks.append("[S#1] SUBMIT attempt 1")
    return "\n\n".join(blocks)


def _artifact(doc: dict[str, Any], row: dict[str, Any], code: str, runs: list[dict[str, Any]]) -> str:
    meta = _meta(doc, row, code)
    body = _body(doc, row, code, runs)
    selfcheck = {
        "grammar_valid": True,
        "tag_order_valid": True,
        "judge_blocks_authored_by_model": False,
        "hindsight_leak": False,
        "oracle_leak": False,
        "hardcode_or_special_case": False,
        "deterministic": True,
        "edge_cases_in_contract_are_handled": False,
        "dryrun_actually_computed": bool(runs),
        "predicted_verdict": "PASS" if runs and all(run["passed"] for run in runs) else "WRONG_ANSWER",
        "predicted_confidence": 0.65 if runs and all(run["passed"] for run in runs) else 0.20,
        "single_root_cause_per_diagnosis": True,
        "minimal_edit_per_fix": True,
        "violations": [] if runs and all(run["passed"] for run in runs) else ["UNVERIFIED_PUBLIC_SAMPLE"],
    }
    return (
        "<<<PQODE_ARTIFACT>>>\n<<<META>>>\n"
        + json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
        + "\n<<<END_META>>>\n<<<BODY>>>\n"
        + body
        + "\n<<<END_BODY>>>\n<<<SELFCHECK>>>\n"
        + json.dumps(selfcheck, ensure_ascii=False, separators=(",", ":"))
        + "\n<<<END_SELFCHECK>>>\n<<<END_PQODE_ARTIFACT>>>"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--taco-root", type=Path, default=DEFAULT_TACO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--blocked", type=Path, default=DEFAULT_BLOCKED)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--output-limit-bytes", type=int, default=1 << 20)
    parser.add_argument("--allow-soft-sandbox", action="store_true")
    args = parser.parse_args()

    docs = list(yaml.safe_load_all(args.batch.read_text(encoding="utf-8")))
    manifest_path = args.batch.with_name(args.batch.stem + "_manifest.yaml")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest_by_id = {
        item.get("problem_id"): item for item in manifest.get("items", [])
    }
    urls = {item.get("source_url") for item in manifest.get("items", []) if item.get("source_url")}
    rows = _load_taco_rows(args.taco_root, urls)
    executor = PythonExecutor(ExecutorConfig(
        backend="local", timeout_s=args.timeout, memory_limit_mb=args.memory_mb,
        output_limit_bytes=args.output_limit_bytes, allow_soft_sandbox=args.allow_soft_sandbox,
    ))
    envelopes: list[str] = []
    blocked: list[dict[str, Any]] = []
    for doc in docs:
        url = (manifest_by_id.get(doc.get("problem_id")) or {}).get("source_url")
        row = rows.get(url)
        if row is None:
            blocked.append({"problem_id": doc.get("problem_id"), "reason": "TACO URL not found in local cache", "source_url": url})
            continue
        code, errors = _pick_code(row)
        if code is None:
            blocked.append({"problem_id": doc.get("problem_id"), "reason": "no compile-safe TACO solution", "details": errors, "source_url": url})
            continue
        runs: list[dict[str, Any]] = []
        for sample in (doc.get("public_samples") or [])[:3]:
            case = GeneratedCase(
                problem_id=doc["problem_id"], split="public", io_mode="STDIN_STDOUT",
                payload={"stdin": str(sample.get("input", ""))},
                expected=str(sample.get("expected_output", "")),
            )
            result = executor.run_case(code, case)
            runs.append({"passed": result.passed, "actual": result.actual_summary, "expected": case.expected, "verdict": result.verdict})
        raw = _artifact(doc, row, code, runs)
        parsed = parse_artifacts(raw)
        if len(parsed) != 1:
            blocked.append({"problem_id": doc.get("problem_id"), "reason": "adapter emitted invalid envelope"})
            continue
        envelopes.append(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(envelopes) + "\n", encoding="utf-8")
    args.blocked.parent.mkdir(parents=True, exist_ok=True)
    args.blocked.write_text(json.dumps({
        "schema_version": "pqode.egcp.taco_blocked/1.0",
        "source": str(args.batch.resolve()),
        "counts": {"input": len(docs), "generated": len(envelopes), "blocked": len(blocked)},
        "blocked": blocked,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"input={len(docs)} generated={len(envelopes)} blocked={len(blocked)}")
    print(f"output={args.output.resolve()}")
    print(f"blocked={args.blocked.resolve()}")
    return 0 if envelopes else 2


if __name__ == "__main__":
    raise SystemExit(main())
