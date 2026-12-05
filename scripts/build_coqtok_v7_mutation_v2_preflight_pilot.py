#!/usr/bin/env python3
"""Select deterministic source/test groups for Mutation V2 environment pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.coqtok_v7_mutation import atomic_write_text, build_group_key, canonical_json, sha256_bytes, sha256_file


DEFAULT_INPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply\candidate_jobs_static_cap50_v2.jsonl")
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\03_coverage_and_supply\preflight_pilot_groups_v2.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--groups-per-repo", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()
    if args.groups_per_repo <= 0:
        parser.error("groups-per-repo must be positive")
    groups: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]] = defaultdict(dict)
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            job = json.loads(line)
            groups[str(job["repo"])].setdefault(build_group_key(job), job)
    selected: list[dict[str, Any]] = []
    per_repo: dict[str, int] = {}
    for repo, repo_groups in sorted(groups.items()):
        ranked = sorted(
            repo_groups.items(),
            key=lambda item: hashlib.sha256(
                f"{args.seed}:{repo}:{canonical_json(item[0])}".encode()
            ).digest(),
        )
        chosen = [job for _, job in ranked[: args.groups_per_repo]]
        if len(chosen) < args.groups_per_repo:
            raise RuntimeError(f"{repo} has only {len(chosen)} candidate groups")
        selected.extend(chosen)
        per_repo[repo] = len(chosen)
    output_text = "".join(json.dumps(job, ensure_ascii=False, sort_keys=True) + "\n" for job in selected)
    atomic_write_text(args.output, output_text)
    receipt = {
        "schema": "CoQTokV7MutationV2PreflightPilotSelection",
        "input": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "seed": args.seed,
        "groups_per_repo": args.groups_per_repo,
        "selected_groups": len(selected),
        "per_repo": per_repo,
        "mutation_kinds": dict(sorted(Counter(job["mutation"]["kind"] for job in selected).items())),
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(output_text.encode("utf-8")),
    }
    atomic_write_text(args.output.with_suffix(".receipt.json"), json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
