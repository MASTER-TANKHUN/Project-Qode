"""Build a hash-only GPQA/HLE supplement from frozen local definitions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

from build_m17_protected_fingerprints import (
    FALSE_POSITIVE_PROBABILITY,
    ROOT,
    BloomBuilder,
    hashes_for_record,
    sha256_file,
)


GPQA_REVISION = "633f5ee89ab8ad4522a9f850766b73f62147ffdd"
HLE_REVISION = "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
GPQA_SHA256 = "0926ee24949d02ed6748eb75a2611546c34479e30ddc42efd01d6f1681aaa48a"
HLE_SHA256 = "6d0ee0602e8aea6b159509577e884f48ecac7b8e3f6822a35f51335a446c726a"
GPQA_FIELDS = (
    "Pre-Revision Question",
    "Pre-Revision Correct Answer",
    "Pre-Revision Incorrect Answer 1",
    "Pre-Revision Incorrect Answer 2",
    "Pre-Revision Incorrect Answer 3",
    "Pre-Revision Explanation",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
    "Explanation",
    "Extra Revised Question",
    "Extra Revised Explanation",
    "Extra Revised Correct Answer",
    "Extra Revised Incorrect Answer 1",
    "Extra Revised Incorrect Answer 2",
    "Extra Revised Incorrect Answer 3",
)
HLE_FIELDS = (
    "question",
    "image",
    "answer",
    "rationale",
    "canary",
)


def _gpqa_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            identity = str(row["Record ID"])
            yield identity, {field: row.get(field) for field in GPQA_FIELDS}


def _hle_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    table = pq.read_table(path, columns=["id", *HLE_FIELDS])
    for row in table.to_pylist():
        identity = str(row.pop("id"))
        yield identity, row


def _family_records(family: str, gpqa_path: Path, hle_path: Path):
    if family == "GPQA":
        return _gpqa_records(gpqa_path)
    if family == "HLE":
        return _hle_records(hle_path)
    raise ValueError(f"unsupported family: {family}")


def _contains(bloom: BloomBuilder, value: str) -> bool:
    return all(
        bloom.bits[position // 8] & (1 << (position % 8))
        for position in BloomBuilder._positions(value, bloom.bit_count, bloom.hash_count)
    )


def build(
    gpqa_path: Path,
    hle_path: Path,
    output: Path,
    manifest_path: Path,
    *,
    negative_queries: int,
) -> dict[str, Any]:
    if sha256_file(gpqa_path) != GPQA_SHA256:
        raise RuntimeError("GPQA frozen artifact SHA256 mismatch")
    if sha256_file(hle_path) != HLE_SHA256:
        raise RuntimeError("HLE frozen artifact SHA256 mismatch")

    paths = {"GPQA": gpqa_path, "HLE": hle_path}
    counts: dict[str, dict[str, int]] = {}
    blooms: dict[str, tuple[BloomBuilder, BloomBuilder]] = {}
    identities: dict[str, list[str]] = {}
    for family in ("GPQA", "HLE"):
        exact_count = normalized_count = records = 0
        family_ids: list[str] = []
        for identity, row in _family_records(family, gpqa_path, hle_path):
            exact, normalized = hashes_for_record(row)
            records += 1
            exact_count += len(exact)
            normalized_count += len(normalized)
            family_ids.append(identity)
        counts[family] = {
            "records": records,
            "exact_hashes": exact_count,
            "normalized_hashes": normalized_count,
            "problem_identities": len(set(family_ids)),
        }
        identities[family] = sorted(set(family_ids))
        blooms[family] = (
            BloomBuilder(exact_count, FALSE_POSITIVE_PROBABILITY),
            BloomBuilder(normalized_count, FALSE_POSITIVE_PROBABILITY),
        )

    positive_checks = 0
    false_negatives = 0
    for family in ("GPQA", "HLE"):
        exact_bloom, normalized_bloom = blooms[family]
        for _identity, row in _family_records(family, gpqa_path, hle_path):
            exact, normalized = hashes_for_record(row)
            for value in exact:
                exact_bloom.add(value)
            for value in normalized:
                normalized_bloom.add(value)
        for _identity, row in _family_records(family, gpqa_path, hle_path):
            exact, normalized = hashes_for_record(row)
            for bloom, values in ((exact_bloom, exact), (normalized_bloom, normalized)):
                for value in values:
                    positive_checks += 1
                    false_negatives += int(not _contains(bloom, value))

    false_positives = 0
    for index in range(negative_queries):
        value = hashlib.sha256(f"m17-gpqa-hle-negative-{index}".encode()).hexdigest()
        false_positives += sum(
            int(_contains(bloom, value))
            for pair in blooms.values()
            for bloom in pair
        )

    sidecar = {
        "schema_version": "1.0",
        "format": "protected-eval-bloom-v1",
        "payload_text_committed": False,
        "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
        "families": {
            family: {
                "action": "block",
                "exact": blooms[family][0].to_dict(),
                "normalized": blooms[family][1].to_dict(),
            }
            for family in ("GPQA", "HLE")
        },
    }
    output.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "1.0",
        "freeze_name": "M17_GPQA_HLE_PROTECTED_FINGERPRINT_SUPPLEMENT",
        "payload_text_committed": False,
        "generation_policy": "frozen_gated_small_artifacts_hash_only",
        "generator": "scripts/build_m17_gpqa_hle_fingerprint_supplement.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "sidecar_format": "protected-eval-bloom-v1",
        "sidecar_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "sidecar_sha256": sha256_file(output),
        "artifact_bytes": sum(path.stat().st_size for path in paths.values()),
        "family_count": 2,
        "families": counts,
        "identity_sha256": {
            family: hashlib.sha256(
                json.dumps(identities[family], separators=(",", ":")).encode()
            ).hexdigest()
            for family in ("GPQA", "HLE")
        },
        "artifacts": [
            {
                "family": "GPQA",
                "repository": "Idavidrein/gpqa",
                "revision": GPQA_REVISION,
                "name": "gpqa_extended.csv",
                "bytes": gpqa_path.stat().st_size,
                "sha256": GPQA_SHA256,
            },
            {
                "family": "HLE",
                "repository": "cais/hle",
                "revision": HLE_REVISION,
                "name": "data/test-00000-of-00001.parquet",
                "bytes": hle_path.stat().st_size,
                "sha256": HLE_SHA256,
            },
        ],
        "verification": {
            "known_positive_queries": positive_checks,
            "known_positive_false_negatives": false_negatives,
            "independent_negative_queries": negative_queries * 4,
            "observed_false_positives": false_positives,
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpqa", required=True)
    parser.add_argument("--hle", required=True)
    parser.add_argument(
        "--output",
        default="configs/m17_protected_eval_fingerprints.gpqa_hle.bloom.json",
    )
    parser.add_argument(
        "--manifest",
        default="configs/m17_protected_eval_fingerprint_manifest.gpqa_hle.json",
    )
    parser.add_argument("--negative-queries", type=int, default=250000)
    args = parser.parse_args()
    manifest = build(
        Path(args.gpqa),
        Path(args.hle),
        ROOT / args.output,
        ROOT / args.manifest,
        negative_queries=args.negative_queries,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
