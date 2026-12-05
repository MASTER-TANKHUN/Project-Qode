"""Build a hash-only MATH supplement without rewriting the existing sidecar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from build_m17_protected_fingerprints import (
    FALSE_POSITIVE_PROBABILITY,
    ROOT,
    BloomBuilder,
    hashes_for_record,
    iter_records,
    sha256_file,
)


REPOSITORY = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"


def build(output: Path, manifest_path: Path, *, max_total_bytes: int) -> dict[str, Any]:
    info = HfApi().dataset_info(REPOSITORY, revision=REVISION, files_metadata=True)
    artifacts = sorted(
        (sibling for sibling in info.siblings if sibling.rfilename.endswith(".parquet")),
        key=lambda sibling: sibling.rfilename,
    )
    declared_bytes = sum(int(sibling.size or 0) for sibling in artifacts)
    if declared_bytes > max_total_bytes:
        raise RuntimeError(
            f"MATH definition exceeds byte cap: {declared_bytes} > {max_total_bytes}"
        )

    local_artifacts: list[tuple[str, Path]] = []
    artifact_rows: list[dict[str, Any]] = []
    for sibling in artifacts:
        local = Path(
            hf_hub_download(
                REPOSITORY,
                sibling.rfilename,
                repo_type="dataset",
                revision=REVISION,
            )
        )
        local_artifacts.append((sibling.rfilename, local))
        artifact_rows.append(
            {
                "name": sibling.rfilename,
                "bytes": int(sibling.size or 0),
                "sha256": sha256_file(local),
                "lfs_sha256": getattr(getattr(sibling, "lfs", None), "sha256", None),
            }
        )

    counts = {"records": 0, "exact_hashes": 0, "normalized_hashes": 0, "problem_identities": 0}
    for _name, local in local_artifacts:
        for row in iter_records(local, "parquet"):
            exact, normalized = hashes_for_record(row)
            counts["records"] += 1
            counts["exact_hashes"] += len(exact)
            counts["normalized_hashes"] += len(normalized)
            counts["problem_identities"] += 1

    exact_bloom = BloomBuilder(counts["exact_hashes"], FALSE_POSITIVE_PROBABILITY)
    normalized_bloom = BloomBuilder(counts["normalized_hashes"], FALSE_POSITIVE_PROBABILITY)
    for _name, local in local_artifacts:
        for row in iter_records(local, "parquet"):
            exact, normalized = hashes_for_record(row)
            for value in exact:
                exact_bloom.add(value)
            for value in normalized:
                normalized_bloom.add(value)

    sidecar = {
        "schema_version": "1.0",
        "format": "protected-eval-bloom-v1",
        "payload_text_committed": False,
        "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
        "families": {
            "MATH": {
                "action": "block",
                "exact": exact_bloom.to_dict(),
                "normalized": normalized_bloom.to_dict(),
            }
        },
    }
    output.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "1.0",
        "freeze_name": "M17_MATH_PROTECTED_FINGERPRINT_SUPPLEMENT",
        "repository": REPOSITORY,
        "revision": REVISION,
        "payload_text_committed": False,
        "generation_policy": "immutable_public_small_artifacts_hash_only",
        "generator": "scripts/build_m17_math_fingerprint_supplement.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "sidecar_format": "protected-eval-bloom-v1",
        "sidecar_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "sidecar_sha256": sha256_file(output),
        "artifact_bytes": declared_bytes,
        "family_count": 1,
        "families": {"MATH": counts},
        "artifacts": artifact_rows,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="configs/m17_protected_eval_fingerprints.math.bloom.json",
    )
    parser.add_argument(
        "--manifest",
        default="configs/m17_protected_eval_fingerprint_manifest.math.json",
    )
    parser.add_argument("--max-total-bytes", type=int, default=10_000_000)
    args = parser.parse_args()
    manifest = build(
        ROOT / args.output,
        ROOT / args.manifest,
        max_total_bytes=args.max_total_bytes,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
