#!/usr/bin/env python3
"""Select an evidence-backed Mutation V2 batch for the 4,096-pair target.

The project already has 2,094 unique V1 execution-admitted mutation sites.
This selector never counts them again.  It ranks unseen V2 sites using the
observed V1 killed-vs-survived rate for each repository/mutation kind, while
amortizing the three-run baseline preflight across identical source/test
groups.  The output remains candidate supply and grants no admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


DEFAULT_INPUT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply"
    r"\candidate_jobs_covered_sites_all_v2_partial9.jsonl"
)
DEFAULT_OUTPUT = Path(
    r"D:\PQode\M2Data\mutation_gold_v2\target4096\batches\batch_001"
    r"\candidate_jobs_v2.jsonl"
)
DEFAULT_OLD_ROOT = ROOT / "results" / "m2_2arm_40m"
DEFAULT_REPOS = (
    "pydantic_pydantic",
    "conan-io_conan",
    "getmoto_moto",
    "dask_dask",
)

# Randomly sampled real coverage-phase medians on this host.  These are used
# only for ranking; execution receipts remain the source of measured runtime.
PHASE_SECONDS = {
    "pydantic_pydantic": 11.60,
    "conan-io_conan": 14.71,
    "getmoto_moto": 20.67,
    "dask_dask": 47.10,
}

V1_EXECUTION_DIRS = (
    Path("mutation_bulk_v7/pydantic_pydantic"),
    Path("mutation_bulk_v7/facebookresearch_hydra"),
    Path("mutation_bulk_v7_threads1/conan-io_conan"),
    Path("mutation_bulk_v7_threads1/dask_dask"),
    Path("mutation_bulk_v7_grouped/getmoto_moto"),
    Path("mutation_bulk_v7_grouped/bokeh_bokeh"),
    Path("mutation_bulk_v7_grouped/iterative_dvc"),
    Path("mutation_bulk_v7_grouped/modin-project_modin"),
    Path("mutation_bulk_v7_grouped/Project-MONAI_MONAI"),
    Path("mutation_bulk_v7_grouped/pandas-dev_pandas"),
)

ADMIT_V1 = "ADMIT_ORIGINAL_PASS_MUTANT_FAIL"
SURVIVED_V1 = "REJECT_MUTANT_SURVIVED"
RETRYABLE_V1 = "REJECT_ORIGINAL_NOT_STABLY_PASSING"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def semantic_key(candidate: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(candidate["repo"]),
        str(candidate["archive_sha256"]),
        str(candidate["source_member"]),
        str(candidate["source_sha256"]),
        canonical_json(candidate["mutation"]),
    )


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


def load_v1_evidence(
    old_root: Path,
) -> tuple[
    dict[tuple[str, str, str, str, str], str],
    Counter[tuple[str, str, str]],
    list[dict[str, Any]],
]:
    decisions_by_site: dict[tuple[str, str, str, str, str], str] = {}
    kind_decisions: Counter[tuple[str, str, str]] = Counter()
    receipts: list[dict[str, Any]] = []
    for relative in V1_EXECUTION_DIRS:
        directory = old_root / relative
        receipt_path = directory / "receipt.json"
        if not receipt_path.is_file():
            raise MutationV2ContractError(f"missing V1 receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("schema") != "CoQTokV7MutationBulkReceiptV1"
            or receipt.get("status") != "EXECUTION_COMPLETE_NOT_TRAINING_ADMITTED"
        ):
            raise MutationV2ContractError(f"V1 receipt is not closed: {receipt_path}")
        output = Path(str(receipt.get("output", "")))
        if not output.is_file() or sha256_file(output) != receipt.get("output_sha256"):
            raise MutationV2ContractError(f"V1 output hash mismatch: {output}")
        observed: Counter[str] = Counter()
        rows = 0
        for row in read_jsonl(output):
            candidate = row.get("candidate") or {}
            decision = str(row.get("decision", ""))
            key = semantic_key(candidate)
            if key in decisions_by_site:
                raise MutationV2ContractError(f"duplicate V1 semantic site: {key}")
            decisions_by_site[key] = decision
            kind_decisions[(str(candidate["repo"]), str(candidate["mutation"]["kind"]), decision)] += 1
            observed[decision] += 1
            rows += 1
        if rows != int(receipt.get("jobs", -1)) or dict(observed) != dict(receipt.get("decisions") or {}):
            raise MutationV2ContractError(f"V1 row/decision closure mismatch: {receipt_path}")
        receipts.append({
            "path": str(receipt_path.resolve()),
            "sha256": sha256_file(receipt_path),
            "output": str(output.resolve()),
            "output_sha256": receipt["output_sha256"],
            "jobs": rows,
            "execution_admitted": int(receipt.get("execution_admitted", 0)),
        })
    return decisions_by_site, kind_decisions, receipts


def smoothed_kill_rate(
    counts: Counter[tuple[str, str, str]],
    repo: str,
    kind: str,
) -> float:
    admitted = counts[(repo, kind, ADMIT_V1)]
    survived = counts[(repo, kind, SURVIVED_V1)]
    # Beta(2,4) weak prior: mean 1/3.  Real observations quickly dominate it.
    return (admitted + 2.0) / (admitted + survived + 6.0)


def deterministic_digest(seed: int, job_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{job_id}".encode("utf-8")).digest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--old-root", type=Path, default=DEFAULT_OLD_ROOT)
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--minimum-per-repo", type=int, default=100)
    parser.add_argument("--repos", nargs="+", default=list(DEFAULT_REPOS))
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--expected-old-admitted", type=int, default=2_094)
    parser.add_argument("--seed", type=int, default=20260827)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.minimum_per_repo < 0:
        parser.error("batch-size must be positive and minimum-per-repo non-negative")
    repos = tuple(dict.fromkeys(args.repos))
    if args.minimum_per_repo * len(repos) > args.batch_size:
        parser.error("minimum-per-repo exceeds batch-size")

    old_decisions, kind_decisions, old_receipts = load_v1_evidence(args.old_root)
    old_admitted = sum(decision == ADMIT_V1 for decision in old_decisions.values())
    if old_admitted != args.expected_old_admitted:
        raise MutationV2ContractError(
            f"expected {args.expected_old_admitted} old admitted sites, found {old_admitted}"
        )

    excluded_job_ids: set[str] = set()
    exclude_receipts: list[dict[str, Any]] = []
    for path in args.exclude_manifest:
        for row in read_jsonl(path):
            excluded_job_ids.add(str(row["job_id"]))
        exclude_receipts.append({
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        })

    candidates: list[dict[str, Any]] = []
    seen_job_ids: set[str] = set()
    exclusion_reasons: Counter[str] = Counter()
    old_status: dict[str, str] = {}
    for candidate in read_jsonl(args.input):
        validate_candidate_v2(candidate, allow_v1=False)
        job_id = str(candidate["job_id"])
        if job_id in seen_job_ids:
            raise MutationV2ContractError(f"duplicate V2 job id: {job_id}")
        seen_job_ids.add(job_id)
        repo = str(candidate["repo"])
        if repo not in repos:
            exclusion_reasons["repo_not_selected"] += 1
            continue
        if job_id in excluded_job_ids:
            exclusion_reasons["previous_batch"] += 1
            continue
        prior = old_decisions.get(semantic_key(candidate), "UNSEEN")
        old_status[job_id] = prior
        if prior not in {"UNSEEN", RETRYABLE_V1}:
            exclusion_reasons[f"prior_{prior}"] += 1
            continue
        candidates.append(candidate)
    if len(candidates) < args.batch_size:
        raise MutationV2ContractError(
            f"only {len(candidates)} eligible V2 candidates for batch size {args.batch_size}"
        )

    group_sizes: Counter[tuple[str, str, str, str]] = Counter(
        build_group_key(candidate) for candidate in candidates
    )
    scored: list[tuple[float, bytes, dict[str, Any], float]] = []
    for candidate in candidates:
        repo = str(candidate["repo"])
        kind = str(candidate["mutation"]["kind"])
        probability = smoothed_kill_rate(kind_decisions, repo, kind)
        if old_status[candidate["job_id"]] == RETRYABLE_V1:
            probability *= 0.80
        density = group_sizes[build_group_key(candidate)]
        seconds = PHASE_SECONDS.get(repo, 25.0)
        # One screen, four strict phases for expected kills, plus a 3-run
        # preflight amortized across every candidate in the group.
        expected_seconds = seconds * (1.0 + 4.0 * probability + 3.0 / density)
        utility = probability / expected_seconds
        scored.append((
            utility,
            deterministic_digest(args.seed, str(candidate["job_id"])),
            candidate,
            probability,
        ))
    scored.sort(key=lambda item: (-item[0], item[1]))

    selected_ids: set[str] = set()
    selected_scored: list[tuple[float, bytes, dict[str, Any], float]] = []
    for repo in repos:
        repo_rows = [item for item in scored if item[2]["repo"] == repo]
        if len(repo_rows) < args.minimum_per_repo:
            raise MutationV2ContractError(
                f"{repo} has only {len(repo_rows)} eligible candidates"
            )
        for item in repo_rows[: args.minimum_per_repo]:
            job_id = str(item[2]["job_id"])
            if job_id not in selected_ids:
                selected_ids.add(job_id)
                selected_scored.append(item)
    for item in scored:
        if len(selected_scored) >= args.batch_size:
            break
        job_id = str(item[2]["job_id"])
        if job_id not in selected_ids:
            selected_ids.add(job_id)
            selected_scored.append(item)
    if len(selected_scored) != args.batch_size:
        raise MutationV2ContractError("selector did not close requested batch size")

    selected = sorted((item[2] for item in selected_scored), key=lambda row: str(row["job_id"]))
    probability_by_id = {str(item[2]["job_id"]): item[3] for item in selected_scored}
    output_text = "".join(
        json.dumps(candidate, ensure_ascii=False, sort_keys=True) + "\n"
        for candidate in selected
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file():
        if args.output.read_text(encoding="utf-8") != output_text:
            raise MutationV2ContractError(
                f"immutable batch output differs from recomputed selection: {args.output}"
            )
    else:
        atomic_write_text(args.output, output_text)

    selected_by_repo = Counter(str(row["repo"]) for row in selected)
    selected_by_kind = Counter(str(row["mutation"]["kind"]) for row in selected)
    selected_by_prior = Counter(old_status[str(row["job_id"])] for row in selected)
    selected_groups = {build_group_key(row) for row in selected}
    predicted = sum(probability_by_id[str(row["job_id"])] for row in selected)
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationTarget4096BatchSelectionV1",
        "created_utc": now_utc(),
        "status": "CANDIDATE_BATCH_NOT_EXECUTION_OR_TRAINING_ADMITTED",
        "target": {
            "existing_v1_execution_admitted": old_admitted,
            "final_unique_pairs": 4_096,
            "additional_pairs_required": 4_096 - old_admitted,
        },
        "inputs": {
            "v2_manifest": str(args.input.resolve()),
            "v2_manifest_sha256": sha256_file(args.input),
            "v1_receipts": old_receipts,
            "excluded_manifests": exclude_receipts,
            "selector_sha256": sha256_file(Path(__file__).resolve()),
        },
        "selection": {
            "seed": args.seed,
            "repos": list(repos),
            "batch_size": args.batch_size,
            "minimum_per_repo": args.minimum_per_repo,
            "ranking": "smoothed historical kill probability per estimated phase-second with group-preflight amortization",
            "prior_original_unstable_probability_multiplier": 0.80,
        },
        "counts": {
            "input_v2_jobs": len(seen_job_ids),
            "eligible_jobs": len(candidates),
            "selected_jobs": len(selected),
            "selected_preflight_groups": len(selected_groups),
            "selected_by_repo": dict(sorted(selected_by_repo.items())),
            "selected_by_kind": dict(sorted(selected_by_kind.items())),
            "selected_by_prior_v1_status": dict(sorted(selected_by_prior.items())),
            "excluded": dict(sorted(exclusion_reasons.items())),
            "predicted_execution_admitted": round(predicted, 3),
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
            raise MutationV2ContractError(f"existing batch receipt hash mismatch: {receipt_path}")
        candidate = dict(receipt)
        candidate.pop("created_utc", None)
        prior_without_time = dict(prior)
        prior_without_time.pop("created_utc", None)
        if prior_without_time != candidate:
            raise MutationV2ContractError(
                f"immutable batch receipt differs from recomputed selection: {receipt_path}"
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
