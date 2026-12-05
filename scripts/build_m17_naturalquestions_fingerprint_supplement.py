#!/usr/bin/env python3
"""Build the NaturalQuestions protected-eval supplement from an official revision.

The selected simplified GCS object currently denies ``storage.objects.get``.
This builder therefore reads only the fields required by Google's immutable
``simplify_nq_example`` transformation from the official
``google-research-datasets/natural_questions`` Parquet revision.  Remote source
payload is read once.  Each source shard publishes a deterministic hash-only
feature artifact atomically; interruption resumes at the first missing or
invalid shard.  Workers never mutate the final Bloom or authoritative manifest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_m17_protected_fingerprints import (  # noqa: E402
    BloomBuilder,
    FALSE_POSITIVE_PROBABILITY,
    ROOT,
    hashes_for_record,
    sha256_file,
)


REPOSITORY = "google-research-datasets/natural_questions"
REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
UPSTREAM_REVISION = "fb26a3073b1fe636c97302890a27b491d6530130"
SIMPLIFIER_BLOB = "3cdfbf7237fe1e5871e13d77c82d2ca413742a4b"
SIMPLIFIER_URL = (
    "https://github.com/google-research-datasets/natural-questions/blob/"
    f"{UPSTREAM_REVISION}/simplify_nq_data.py"
)
TEXT_UTILS_URL = (
    "https://github.com/google-research-datasets/natural-questions/blob/"
    f"{UPSTREAM_REVISION}/text_utils.py"
)
SELECTED_COLUMNS = (
    "id",
    "document.tokens.token",
    "document.url",
    "question.text",
    "long_answer_candidates",
    "annotations",
)


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_gzip_lines(path: Path, lines: Iterable[bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as raw:
        # Empty filename plus mtime=0 prevents the destination path and wall
        # clock from leaking into the gzip header, so schedules remain byte-identical.
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            for line in lines:
                compressed.write(line)
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temporary, path)


def source_inventory() -> dict[str, Any]:
    info = HfApi().dataset_info(REPOSITORY, revision=REVISION, files_metadata=True)
    shards = []
    for sibling in info.siblings:
        if not sibling.rfilename.startswith("default/train-"):
            continue
        lfs = sibling.lfs
        if lfs is None or not lfs.sha256 or sibling.size is None:
            raise RuntimeError(f"missing immutable LFS metadata: {sibling.rfilename}")
        shards.append({
            "ordinal": len(shards),
            "path": sibling.rfilename,
            "bytes": int(sibling.size),
            "sha256": str(lfs.sha256),
        })
    shards.sort(key=lambda row: row["path"])
    for ordinal, row in enumerate(shards):
        row["ordinal"] = ordinal
    if len(shards) != 287:
        raise RuntimeError(f"expected 287 official train shards, observed {len(shards)}")
    return {
        "schema_version": "1.0",
        "repository": REPOSITORY,
        "revision": REVISION,
        "upstream_repository_revision": UPSTREAM_REVISION,
        "simplifier_git_blob": SIMPLIFIER_BLOB,
        "simplifier_url": SIMPLIFIER_URL,
        "text_utils_url": TEXT_UTILS_URL,
        "representation_contract": "official_original_fields_transformed_by_text_utils.simplify_nq_example",
        "selected_columns": list(SELECTED_COLUMNS),
        "shards": shards,
        "shard_count": len(shards),
        "total_compressed_bytes": sum(row["bytes"] for row in shards),
    }


def _parallel_struct(mapping: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not mapping:
        return []
    length = len(next(iter(mapping.values())))
    if any(len(values) != length for values in mapping.values()):
        raise ValueError("inconsistent parallel struct-list lengths")
    return [
        {key: values[index] for key, values in mapping.items()}
        for index in range(length)
    ]


def _span(tokens: list[str], start: int, end: int) -> str | None:
    if start < 0 or end < 0 or end < start or end > len(tokens):
        return None
    # This is the exact token cleanup in official text_utils.py: literal blanks
    # inside an NQ token become underscores, then tokens are joined by one blank.
    return " ".join(token.replace(" ", "_") for token in tokens[start:end])


def scoped_protected_record(row: dict[str, Any]) -> dict[str, Any]:
    tokens = [str(token) for token in row["token"]]
    annotations = row["annotations"]
    long_answers = annotations.get("long_answer") or []
    short_answer_groups = annotations.get("short_answers") or []
    yes_no_values = annotations.get("yes_no_answer") or []
    passages: set[str] = set()
    answers: set[str] = set()
    annotation_count = len(long_answers)
    if len(short_answer_groups) != annotation_count or len(yes_no_values) != annotation_count:
        raise ValueError(f"{row['id']}: inconsistent annotation columns")
    for index in range(annotation_count):
        long_answer = long_answers[index]
        passage = _span(
            tokens,
            int(long_answer["start_token"]),
            int(long_answer["end_token"]),
        )
        if passage:
            passages.add(passage)
        for short_answer in _parallel_struct(short_answer_groups[index]):
            answer = _span(
                tokens,
                int(short_answer["start_token"]),
                int(short_answer["end_token"]),
            )
            if answer:
                answers.add(answer)
        yes_no = int(yes_no_values[index])
        if yes_no == 0:
            answers.add("NO")
        elif yes_no == 1:
            answers.add("YES")
        elif yes_no != -1:
            raise ValueError(f"{row['id']}: unknown yes/no class {yes_no}")
    return {
        "question": str(row["text"]),
        "answers": sorted(answers),
        "annotated_passages": sorted(passages),
        "source_page_revision": str(row["url"]),
    }


def _feature_paths(checkpoint_dir: Path, ordinal: int) -> tuple[Path, Path]:
    stem = f"shard-{ordinal:05d}"
    return checkpoint_dir / f"{stem}.hashes.gz", checkpoint_dir / f"{stem}.json"


def _valid_committed_feature(checkpoint_dir: Path, shard: dict[str, Any]) -> dict[str, Any] | None:
    hashes_path, manifest_path = _feature_paths(checkpoint_dir, shard["ordinal"])
    if not hashes_path.is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    expected = {
        "source_path": shard["path"],
        "source_sha256": shard["sha256"],
        "source_revision": REVISION,
        "generator_sha256": sha256_file(Path(__file__)),
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        return None
    if manifest.get("hash_artifact_sha256") != sha256_file(hashes_path):
        return None
    return manifest


def extract_shard(checkpoint_dir: Path, shard: dict[str, Any]) -> dict[str, Any]:
    committed = _valid_committed_feature(checkpoint_dir, shard)
    if committed is not None:
        return {**committed, "reused": True}
    started = time.perf_counter()
    fs = HfFileSystem()
    remote = f"datasets/{REPOSITORY}@{REVISION}/{shard['path']}"
    with fs.open(remote, "rb") as handle:
        table = pq.read_table(handle, columns=list(SELECTED_COLUMNS))
    rows = table.to_pylist()
    record_count = 0
    exact_count = 0
    normalized_count = 0

    def lines():
        nonlocal record_count, exact_count, normalized_count
        for row in rows:
            exact, normalized = hashes_for_record(scoped_protected_record(row))
            record_count += 1
            exact_count += len(exact)
            normalized_count += len(normalized)
            for value in exact:
                yield f"E {value}\n".encode("ascii")
            for value in normalized:
                yield f"N {value}\n".encode("ascii")

    hashes_path, manifest_path = _feature_paths(checkpoint_dir, shard["ordinal"])
    _atomic_gzip_lines(hashes_path, lines())
    manifest = {
        "schema_version": "1.0",
        "ordinal": shard["ordinal"],
        "source_path": shard["path"],
        "source_bytes": shard["bytes"],
        "source_sha256": shard["sha256"],
        "source_revision": REVISION,
        "generator_sha256": sha256_file(Path(__file__)),
        "record_count": record_count,
        "exact_hash_count": exact_count,
        "normalized_hash_count": normalized_count,
        "hash_artifact": hashes_path.name,
        "hash_artifact_bytes": hashes_path.stat().st_size,
        "hash_artifact_sha256": sha256_file(hashes_path),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
    }
    _atomic_write(manifest_path, canonical_json(manifest))
    return {**manifest, "reused": False}


def iter_hashes(checkpoint_dir: Path, shards: list[dict[str, Any]]):
    for shard in shards:
        hashes_path, _ = _feature_paths(checkpoint_dir, shard["ordinal"])
        with gzip.open(hashes_path, "rt", encoding="ascii", newline="\n") as handle:
            for line in handle:
                kind, value = line.rstrip("\n").split(" ", 1)
                yield kind, value


def contains(bloom: BloomBuilder, value: str) -> bool:
    return all(
        bloom.bits[position // 8] & (1 << (position % 8))
        for position in BloomBuilder._positions(value, bloom.bit_count, bloom.hash_count)
    )


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    inventory = source_inventory()
    shards = inventory["shards"][: args.limit_shards or None]
    if args.limit_shards:
        inventory = {**inventory, "shards": shards, "shard_count": len(shards),
                     "total_compressed_bytes": sum(row["bytes"] for row in shards),
                     "partial_validation_only": True}
    _atomic_write(args.inventory, canonical_json(inventory))
    results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_shard, args.checkpoint_dir, shard): shard for shard in shards}
        for future in as_completed(futures):
            result = future.result()
            results[int(result["ordinal"])] = result
            completed = len(results)
            records = sum(int(row["record_count"]) for row in results.values())
            print(json.dumps({
                "phase": "feature_extraction",
                "completed_shards": completed,
                "total_shards": len(shards),
                "records": records,
                "last_ordinal": result["ordinal"],
                "reused": result["reused"],
            }, sort_keys=True), flush=True)
    ordered = [results[index] for index in sorted(results)]
    exact_count = sum(int(row["exact_hash_count"]) for row in ordered)
    normalized_count = sum(int(row["normalized_hash_count"]) for row in ordered)
    exact_bloom = BloomBuilder(exact_count, FALSE_POSITIVE_PROBABILITY)
    normalized_bloom = BloomBuilder(normalized_count, FALSE_POSITIVE_PROBABILITY)
    for kind, value in iter_hashes(args.checkpoint_dir, shards):
        (exact_bloom if kind == "E" else normalized_bloom).add(value)
    positive_queries = 0
    false_negatives = 0
    for kind, value in iter_hashes(args.checkpoint_dir, shards):
        positive_queries += 1
        bloom = exact_bloom if kind == "E" else normalized_bloom
        false_negatives += int(not contains(bloom, value))
    false_positives = 0
    for index in range(args.negative_queries):
        value = hashlib.sha256(f"m17-naturalquestions-negative-{index}".encode()).hexdigest()
        false_positives += int(contains(exact_bloom, value))
        false_positives += int(contains(normalized_bloom, value))
    sidecar = {
        "schema_version": "1.0",
        "format": "protected-eval-bloom-v1",
        "payload_text_committed": False,
        "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
        "families": {"NaturalQuestions": {
            "action": "block",
            "exact": exact_bloom.to_dict(),
            "normalized": normalized_bloom.to_dict(),
        }},
    }
    _atomic_write(args.output, canonical_json(sidecar))
    inventory_sha = sha256_file(args.inventory)
    manifest = {
        "schema_version": "1.0",
        "freeze_name": "M17_NATURALQUESTIONS_PROTECTED_FINGERPRINT_SUPPLEMENT",
        "family": "NaturalQuestions",
        "repository": REPOSITORY,
        "revision": REVISION,
        "upstream_repository_revision": UPSTREAM_REVISION,
        "selected_simplified_object": "gs://natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz",
        "selected_object_access": "HTTP_403",
        "canonical_reconstruction": "official immutable original fields plus official text_utils.simplify_nq_example token/span semantics",
        "fingerprint_scope": ["query", "answer", "annotated_passage", "source_page_revision"],
        "payload_text_committed": False,
        "generator": "scripts/build_m17_naturalquestions_fingerprint_supplement.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "source_inventory_path": str(args.inventory.relative_to(ROOT)).replace("\\", "/"),
        "source_inventory_sha256": inventory_sha,
        "source_shards": len(shards),
        "source_compressed_bytes": sum(int(row["bytes"]) for row in shards),
        "counts": {
            "records": sum(int(row["record_count"]) for row in ordered),
            "exact_hashes": exact_count,
            "normalized_hashes": normalized_count,
        },
        "feature_artifacts": {
            "count": len(ordered),
            "total_bytes": sum(int(row["hash_artifact_bytes"]) for row in ordered),
            "aggregate_sha256": hashlib.sha256(
                json.dumps(
                    [row["hash_artifact_sha256"] for row in ordered],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
        },
        "sidecar_path": str(args.output.relative_to(ROOT)).replace("\\", "/"),
        "sidecar_sha256": sha256_file(args.output),
        "verification": {
            "known_positive_queries": positive_queries,
            "known_positive_false_negatives": false_negatives,
            "independent_negative_queries": args.negative_queries * 2,
            "observed_false_positives": false_positives,
        },
        "runtime": {
            "wall_seconds": round(time.perf_counter() - started, 6),
            "workers": args.workers,
            "checkpoint_resume_supported": True,
        },
        "partial_validation_only": bool(args.limit_shards),
    }
    _atomic_write(args.manifest, canonical_json(manifest))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--negative-queries", type=int, default=500_000)
    parser.add_argument("--limit-shards", type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be in [1, 8]")
    for name in ("inventory", "output", "manifest"):
        value = getattr(args, name)
        if not value.is_absolute():
            setattr(args, name, ROOT / value)
    if not args.checkpoint_dir.is_absolute():
        args.checkpoint_dir = ROOT / args.checkpoint_dir
    manifest = build(args)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["verification"]["known_positive_false_negatives"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
