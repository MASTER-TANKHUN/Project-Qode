#!/usr/bin/env python3
"""Filter a closed Mutation V2 batch to candidates with a 3/3 baseline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_coqtok_v7_mutation_v2 import preflight_group_id  # noqa: E402
from train.coqtok_v7_mutation import (  # noqa: E402
    atomic_write_text,
    build_group_key,
    canonical_json,
    sha256_bytes,
    sha256_file,
)
from train.coqtok_v7_mutation_v2 import (  # noqa: E402
    MutationV2ContractError,
    validate_candidate_v2,
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise MutationV2ContractError(
                    f"invalid JSON at {path}:{line_number}: {exc}"
                ) from exc


def validate_self_hash(value: dict[str, Any], field: str) -> None:
    payload = dict(value)
    saved = payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"{field} mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates: list[dict[str, Any]] = []
    repos: set[str] = set()
    job_ids: set[str] = set()
    for candidate in read_jsonl(args.manifest):
        validate_candidate_v2(candidate, allow_v1=False)
        job_id = str(candidate["job_id"])
        if job_id in job_ids:
            raise MutationV2ContractError(f"duplicate candidate job id: {job_id}")
        job_ids.add(job_id)
        repos.add(str(candidate["repo"]))
        candidates.append(candidate)
    if not candidates:
        raise MutationV2ContractError("candidate manifest is empty")

    repo_receipts: dict[str, dict[str, Any]] = {}
    rows_by_repo: dict[str, dict[str, dict[str, Any]]] = {}
    for repo in sorted(repos):
        directory = args.preflight_root / repo
        receipt_path = directory / "receipt.json"
        if not receipt_path.is_file():
            raise MutationV2ContractError(f"missing closed preflight receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        validate_self_hash(receipt, "receipt_sha256")
        if (
            receipt.get("mode") != "preflight"
            or receipt.get("status") != "COMPLETE_NOT_TRAINING_ADMITTED"
            or int(receipt.get("execution_admitted", -1)) != 0
            or int(receipt.get("training_admitted", -1)) != 0
        ):
            raise MutationV2ContractError(f"preflight receipt is not closed: {receipt_path}")
        output = Path(str(receipt.get("output", "")))
        if not output.is_file() or sha256_file(output) != receipt.get("output_sha256"):
            raise MutationV2ContractError(f"preflight output hash mismatch: {output}")
        rows: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(output):
            validate_self_hash(row, "receipt_sha256")
            group_id = str(row.get("group_id", ""))
            if not group_id or group_id in rows:
                raise MutationV2ContractError(f"duplicate/empty preflight group: {repo}:{group_id}")
            if row.get("repo") != repo:
                raise MutationV2ContractError(f"preflight repo mismatch: {repo}:{group_id}")
            rows[group_id] = row
        expected = int(receipt.get("expected_rows", -1))
        if len(rows) != expected or len(rows) != int(receipt.get("completed_rows", -2)):
            raise MutationV2ContractError(f"preflight row closure mismatch: {repo}")
        rows_by_repo[repo] = rows
        repo_receipts[repo] = {
            "path": str(receipt_path.resolve()),
            "sha256": sha256_file(receipt_path),
            "output": str(output.resolve()),
            "output_sha256": receipt["output_sha256"],
            "groups": len(rows),
            "decisions": receipt.get("decisions") or {},
        }

    eligible: list[dict[str, Any]] = []
    counts: Counter[tuple[str, str]] = Counter()
    for candidate in candidates:
        repo = str(candidate["repo"])
        group_id = preflight_group_id(candidate)
        row = rows_by_repo[repo].get(group_id)
        if row is None:
            raise MutationV2ContractError(
                f"candidate lacks a preflight group row: {candidate['job_id']}"
            )
        if row.get("group_key") != list(build_group_key(candidate)):
            raise MutationV2ContractError(
                f"candidate/preflight group identity mismatch: {candidate['job_id']}"
            )
        passed = row.get("status") == "BASELINE_HERMETIC_3_OF_3"
        counts[(repo, "eligible" if passed else "blocked")] += 1
        if passed:
            eligible.append(candidate)
    if not eligible:
        raise MutationV2ContractError("preflight closed with zero eligible candidates")

    eligible.sort(key=lambda row: str(row["job_id"]))
    output_text = "".join(
        json.dumps(candidate, ensure_ascii=False, sort_keys=True) + "\n"
        for candidate in eligible
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file():
        if args.output.read_text(encoding="utf-8") != output_text:
            raise MutationV2ContractError(
                f"immutable eligible manifest differs from recomputed output: {args.output}"
            )
    else:
        atomic_write_text(args.output, output_text)
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationPreflightEligibleManifestV2",
        "created_utc": now_utc(),
        "status": "PREFLIGHT_ELIGIBLE_NOT_EXECUTION_OR_TRAINING_ADMITTED",
        "inputs": {
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "preflight_root": str(args.preflight_root.resolve()),
            "repo_receipts": repo_receipts,
            "builder_sha256": sha256_file(Path(__file__).resolve()),
        },
        "counts": {
            "candidate_jobs": len(candidates),
            "eligible_jobs": len(eligible),
            "blocked_jobs": len(candidates) - len(eligible),
            "by_repo_status": {
                f"{repo}:{status}": value
                for (repo, status), value in sorted(counts.items())
            },
        },
        "execution_admitted": 0,
        "training_admitted": 0,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
    }
    receipt_path = args.output.with_suffix(".receipt.json")
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        saved = prior.pop("receipt_sha256", None)
        if saved != sha256_bytes(canonical_json(prior).encode("utf-8")):
            raise MutationV2ContractError(
                f"existing eligible receipt hash mismatch: {receipt_path}"
            )
        candidate = dict(receipt)
        candidate.pop("created_utc", None)
        prior_without_time = dict(prior)
        prior_without_time.pop("created_utc", None)
        if prior_without_time != candidate:
            raise MutationV2ContractError(
                f"immutable eligible receipt differs from recomputed output: {receipt_path}"
            )
        prior["receipt_sha256"] = saved
        print(json.dumps(prior, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    atomic_write_text(
        receipt_path,
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
