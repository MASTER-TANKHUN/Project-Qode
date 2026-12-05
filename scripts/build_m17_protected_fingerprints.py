"""Build public protected-eval fingerprints without retaining benchmark text.

Only small, immutable benchmark artifacts listed below are eligible. Downloads
are opt-in, byte-capped, placed in the operator-selected cache, and may be
deleted after the hash-only JSONL and manifest have been written.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.normalization import normalize_code, normalize_math, normalize_text


ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "PQode-M17-protected-fingerprint-freeze/1.0"
FALSE_POSITIVE_PROBABILITY = 1e-9


# Values per vectorised batch. Each batch materialises
# ``BLOOM_BATCH * hash_count * 8`` digest bytes plus one uint64 position array
# of the same length, so 65536 values at hash_count=30 costs ~16 MiB per buffer.
BLOOM_BATCH = 65536


class BloomBuilder:
    """Deterministic SHAKE-256 Bloom builder for compact hash-only sidecars.

    The scalar ``add``/``_positions`` pair is the reference definition of the
    filter. ``add_many``/``missing_count`` are vectorised kernels that produce a
    bit-for-bit identical filter; ``tests/test_bloom_vectorisation.py`` pins the
    two implementations against each other.
    """

    def __init__(self, capacity: int, false_positive_probability: float) -> None:
        capacity = max(1, int(capacity))
        probability = float(false_positive_probability)
        self.bit_count = max(
            64,
            int(math.ceil(-(capacity * math.log(probability)) / (math.log(2) ** 2))),
        )
        self.hash_count = max(1, int(round((self.bit_count / capacity) * math.log(2))))
        self.bits = bytearray((self.bit_count + 7) // 8)
        self.items = 0

    @staticmethod
    def _positions(value: str, bit_count: int, hash_count: int) -> Iterator[int]:
        digest = hashlib.shake_256(value.encode("ascii")).digest(8 * hash_count)
        for index in range(hash_count):
            start = index * 8
            yield int.from_bytes(digest[start : start + 8], "big") % bit_count

    def add(self, value: str) -> None:
        for position in self._positions(value, self.bit_count, self.hash_count):
            self.bits[position // 8] |= 1 << (position % 8)
        self.items += 1

    def _batch_positions(self, values: Sequence[bytes]) -> np.ndarray:
        """Return every bit position for ``values`` as a flat uint64 array.

        ``values`` are the ASCII digest strings already encoded to bytes, which
        is exactly what the scalar path feeds to SHAKE-256 via
        ``value.encode("ascii")``.
        """

        width = 8 * self.hash_count
        shake = hashlib.shake_256
        digests = b"".join(shake(value).digest(width) for value in values)
        positions = np.frombuffer(digests, dtype=">u8").astype(np.uint64)
        positions %= np.uint64(self.bit_count)
        return positions

    def add_many(self, values: Sequence[bytes]) -> None:
        """Set every bit for ``values``; equivalent to ``add`` per value."""

        if not values:
            return
        # ``self.bits`` stays the authoritative bytearray so the scalar readers
        # in the other supplement builders keep working on the same storage.
        bits = np.frombuffer(self.bits, dtype=np.uint8)
        for start in range(0, len(values), BLOOM_BATCH):
            positions = self._batch_positions(values[start : start + BLOOM_BATCH])
            byte_index = (positions >> np.uint64(3)).astype(np.int64)
            bit_index = (positions & np.uint64(7)).astype(np.uint8)
            # One pass per bit offset keeps the mask constant inside each pass,
            # so duplicate byte indices are safe under fancy-index assignment.
            for bit in range(8):
                selected = byte_index[bit_index == bit]
                if selected.size:
                    bits[selected] |= np.uint8(1 << bit)
        self.items += len(values)

    def missing_count(self, values: Sequence[bytes]) -> int:
        """Return how many of ``values`` have at least one unset bit."""

        if not values:
            return 0
        bits = np.frombuffer(self.bits, dtype=np.uint8)
        missing = 0
        for start in range(0, len(values), BLOOM_BATCH):
            positions = self._batch_positions(values[start : start + BLOOM_BATCH])
            byte_index = (positions >> np.uint64(3)).astype(np.int64)
            bit_index = (positions & np.uint64(7)).astype(np.uint8)
            hit = (bits[byte_index] >> bit_index) & np.uint8(1)
            missing += int((hit.reshape(-1, self.hash_count).min(axis=1) == 0).sum())
        return missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": "shake256-bloom-v1",
            "bit_count": self.bit_count,
            "hash_count": self.hash_count,
            "items": self.items,
            "bits_base64": base64.b64encode(self.bits).decode("ascii"),
        }


def _hf(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}?download=true"


def _gh(repo: str, revision: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"


MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_PRO_REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
HELLASWAG_REV = "a29ff8e9a04bba4bd6588223785ce105328adc57"
LAMBADA_REV = "900124bf3b8235c6daf21033af9948b3f07346c4"
GSM8K_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
BBH_REV = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
DROP_REV = "95cda593fae71b60b5b19f82de3fcf3298c1239c"
HUMANEVAL_REV = "6d43fb980f9fee3c892a914eda09951f772ad10d"
MBPP_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
BIGCODEBENCH_REV = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
DS1000_REV = "b39aab71da6d23ef8d3cac59a7c5f834516ab334"


BBH_TASKS = (
    "boolean_expressions", "causal_judgement", "date_understanding",
    "disambiguation_qa", "dyck_languages", "formal_fallacies",
    "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects",
    "movie_recommendation", "multistep_arithmetic_two", "navigate",
    "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting",
)


SPECS: tuple[dict[str, Any], ...] = (
    {
        "benchmark": "MMLU", "revision": MMLU_REV,
        "artifacts": [
            (f"all-{split}.parquet", _hf("cais/mmlu", MMLU_REV, f"all/{split}-00000-of-00001.parquet"), "parquet")
            for split in ("dev", "test", "validation")
        ],
    },
    {
        "benchmark": "MMLU-Pro", "revision": MMLU_PRO_REV,
        "artifacts": [
            (f"{split}.parquet", _hf("TIGER-Lab/MMLU-Pro", MMLU_PRO_REV, f"data/{split}-00000-of-00001.parquet"), "parquet")
            for split in ("test", "validation")
        ],
    },
    {
        "benchmark": "ARC", "revision": ARC_REV,
        "artifacts": [
            (f"{config}-{split}.parquet", _hf("allenai/ai2_arc", ARC_REV, f"{config}/{split}-00000-of-00001.parquet"), "parquet")
            for config in ("ARC-Challenge", "ARC-Easy")
            for split in ("train", "validation", "test")
        ],
    },
    {
        "benchmark": "HellaSwag", "revision": HELLASWAG_REV,
        "artifacts": [
            (f"hellaswag_{split}.jsonl", _gh("rowanz/hellaswag", HELLASWAG_REV, f"data/hellaswag_{split}.jsonl"), "jsonl")
            for split in ("train", "val", "test")
        ],
    },
    {
        "benchmark": "PIQA", "revision": "physicaliqa-public-v1",
        "artifacts": [
            ("physicaliqa-train-dev.zip", "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip", "zip_jsonl"),
            ("tests.jsonl", "https://yonatanbisk.com/piqa/data/tests.jsonl", "jsonl"),
        ],
    },
    {
        "benchmark": "LAMBADA", "revision": LAMBADA_REV,
        "artifacts": [("lambada_test_en.jsonl", _hf("EleutherAI/lambada_openai", LAMBADA_REV, "data/lambada_test_en.jsonl"), "jsonl")],
    },
    {
        "benchmark": "GSM8K", "revision": GSM8K_REV,
        "artifacts": [
            (f"{split}.jsonl", _gh("openai/grade-school-math", GSM8K_REV, f"grade_school_math/data/{split}.jsonl"), "jsonl")
            for split in ("train", "test")
        ],
    },
    {
        "benchmark": "BBH", "revision": BBH_REV,
        "artifacts": [
            (f"{task}.json", _gh("suzgunmirac/BIG-Bench-Hard", BBH_REV, f"bbh/{task}.json"), "bbh_json")
            for task in BBH_TASKS
        ],
    },
    {
        "benchmark": "DROP", "revision": DROP_REV,
        "artifacts": [
            (f"{split}.parquet", _hf("ucinlp/drop", DROP_REV, f"data/{split}-00000-of-00001.parquet"), "parquet")
            for split in ("train", "validation")
        ],
    },
    {
        "benchmark": "HumanEval", "revision": HUMANEVAL_REV,
        "artifacts": [("HumanEval.jsonl.gz", _gh("openai/human-eval", HUMANEVAL_REV, "data/HumanEval.jsonl.gz"), "jsonl_gz")],
    },
    {
        "benchmark": "MBPP", "revision": MBPP_REV,
        "artifacts": [
            (f"{config}-{split}.parquet", _hf("google-research-datasets/mbpp", MBPP_REV, f"{config}/{split}-00000-of-00001.parquet"), "parquet")
            for config in ("full", "sanitized")
            for split in ("prompt", "train", "validation", "test")
        ],
    },
    {
        "benchmark": "BigCodeBench", "revision": BIGCODEBENCH_REV,
        "artifacts": [("v0.1.4.parquet", _hf("bigcode/bigcodebench", BIGCODEBENCH_REV, "data/v0.1.4-00000-of-00001.parquet"), "parquet")],
    },
    {
        "benchmark": "DS-1000", "revision": DS1000_REV,
        "artifacts": [("ds1000.jsonl.gz", _gh("xlang-ai/DS-1000", DS1000_REV, "data/ds1000.jsonl.gz"), "jsonl_gz")],
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, *, max_file_bytes: int) -> int:
    if path.is_file():
        return path.stat().st_size
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            declared = int(response.headers.get("Content-Length") or 0)
            if declared > max_file_bytes:
                raise RuntimeError(f"artifact exceeds per-file cap: {declared} > {max_file_bytes}: {url}")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_file_bytes:
                    raise RuntimeError(f"artifact exceeded per-file cap while streaming: {url}")
                out.write(chunk)
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()
    return size


def iter_jsonl(handle: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in handle:
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                yield value


def iter_records(path: Path, kind: str) -> Iterator[dict[str, Any]]:
    if kind == "parquet":
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if isinstance(row, dict):
                    yield row
    elif kind == "jsonl":
        with path.open("r", encoding="utf-8") as handle:
            yield from iter_jsonl(handle)
    elif kind == "jsonl_gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            yield from iter_jsonl(handle)
    elif kind == "bbh_json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("examples", []):
            if isinstance(row, dict):
                yield row
    elif kind == "zip_jsonl":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if not name.endswith(".jsonl"):
                    continue
                with archive.open(name) as raw:
                    lines = (line.decode("utf-8") for line in raw)
                    yield from iter_jsonl(lines)
    else:  # pragma: no cover - frozen spec validation
        raise ValueError(f"unknown artifact parser: {kind}")


def iter_text_values(value: Any, *, key: str = "") -> Iterator[str]:
    if isinstance(value, str):
        if len(value.strip()) >= 8 and not key.lower().endswith(("id", "label")):
            yield value
    elif isinstance(value, dict):
        for child_key in sorted(value):
            yield from iter_text_values(value[child_key], key=str(child_key))
    elif isinstance(value, (list, tuple)):
        strings = [item for item in value if isinstance(item, str) and len(item.strip()) >= 8]
        yield from strings
        if len(strings) > 1:
            yield "\n".join(strings)
        for item in value:
            if not isinstance(item, str):
                yield from iter_text_values(item, key=key)


def task_identity(benchmark: str, artifact: str, index: int, row: dict[str, Any]) -> str:
    for key in ("task_id", "problem_id", "question_id", "id", "name"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return f"{benchmark}:{value}"
    return f"{benchmark}:{artifact}:{index}"


def hashes_for_record(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    texts = set(iter_text_values(row))
    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(canonical) >= 8:
        texts.add(canonical)
    exact: set[str] = set()
    normalized: set[str] = set()
    for text in texts:
        exact.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
        for result in (normalize_text(text), normalize_math(text), normalize_code(text)):
            normalized.add(result.normalized_hash)
            normalized.add(hashlib.sha256(result.detection.encode("utf-8")).hexdigest())
    return sorted(exact), sorted(normalized)


def build(cache_dir: Path, output: Path, manifest_path: Path, *, max_total_bytes: int, max_file_bytes: int) -> dict[str, Any]:
    artifact_rows: list[dict[str, Any]] = []
    family_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    local_artifacts: list[tuple[str, str, str, Path]] = []
    total_download_bytes = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        benchmark = spec["benchmark"]
        revision = spec["revision"]
        for artifact_name, url, kind in spec["artifacts"]:
            local = cache_dir / benchmark.replace("/", "_") / artifact_name
            before = local.stat().st_size if local.is_file() else 0
            size = download(url, local, max_file_bytes=max_file_bytes)
            if not before:
                total_download_bytes += size
            if total_download_bytes > max_total_bytes:
                raise RuntimeError(
                    f"download cap exceeded: {total_download_bytes} > {max_total_bytes}"
                )
            artifact_rows.append({
                "benchmark": benchmark,
                "revision": revision,
                "name": artifact_name,
                "url": url,
                "bytes": size,
                "sha256": sha256_file(local),
                "parser": kind,
            })
            local_artifacts.append((benchmark, artifact_name, kind, local))

    # Two local passes avoid retaining millions of digest strings in memory.
    for benchmark, artifact_name, kind, local in local_artifacts:
        for index, row in enumerate(iter_records(local, kind)):
            task_identity(benchmark, artifact_name, index, row)
            exact, normalized = hashes_for_record(row)
            family_counts[benchmark]["records"] += 1
            family_counts[benchmark]["exact_hashes"] += len(exact)
            family_counts[benchmark]["normalized_hashes"] += len(normalized)
            family_counts[benchmark]["problem_identities"] += 1

    blooms: dict[str, dict[str, BloomBuilder]] = {}
    for benchmark, counts in family_counts.items():
        blooms[benchmark] = {
            "exact": BloomBuilder(counts["exact_hashes"], FALSE_POSITIVE_PROBABILITY),
            "normalized": BloomBuilder(counts["normalized_hashes"], FALSE_POSITIVE_PROBABILITY),
        }
    for benchmark, _artifact_name, kind, local in local_artifacts:
        for row in iter_records(local, kind):
            exact, normalized = hashes_for_record(row)
            for value in exact:
                blooms[benchmark]["exact"].add(value)
            for value in normalized:
                blooms[benchmark]["normalized"].add(value)

    sidecar = {
        "schema_version": "1.0",
        "format": "protected-eval-bloom-v1",
        "payload_text_committed": False,
        "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
        "families": {
            benchmark: {
                "action": "block",
                "exact": filters["exact"].to_dict(),
                "normalized": filters["normalized"].to_dict(),
            }
            for benchmark, filters in sorted(blooms.items())
        },
    }
    output.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    manifest = {
        "schema_version": "1.0",
        "freeze_name": "M17_PUBLIC_PROTECTED_FINGERPRINT_MANIFEST",
        "payload_text_committed": False,
        "generation_policy": "immutable_public_small_artifacts_hash_only",
        "sidecar_format": "protected-eval-bloom-v1",
        "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
        "generator": "scripts/build_m17_protected_fingerprints.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "sidecar_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "sidecar_sha256": sha256_file(output),
        "downloaded_this_run_bytes": total_download_bytes,
        "artifact_bytes": sum(row["bytes"] for row in artifact_rows),
        "family_count": len(family_counts),
        "families": {name: dict(counts) for name, counts in sorted(family_counts.items())},
        "artifacts": artifact_rows,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=r"D:\PQode\M17Pilot\raw_cache\protected_eval_fingerprint_build")
    parser.add_argument("--output", default="configs/m17_protected_eval_fingerprints.public.bloom.json")
    parser.add_argument("--manifest", default="configs/m17_protected_eval_fingerprint_manifest.json")
    parser.add_argument("--max-total-bytes", type=int, default=150_000_000)
    parser.add_argument("--max-file-bytes", type=int, default=80_000_000)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--cleanup-cache", action="store_true")
    args = parser.parse_args()
    if not args.allow_network:
        raise SystemExit("network access is disabled by default; pass --allow-network for frozen small benchmark artifacts")
    cache_dir = Path(args.cache_dir)
    output = Path(args.output)
    manifest_path = Path(args.manifest)
    if not output.is_absolute():
        output = ROOT / output
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = build(
        cache_dir, output, manifest_path,
        max_total_bytes=args.max_total_bytes,
        max_file_bytes=args.max_file_bytes,
    )
    print(json.dumps({
        "status": "PASS",
        "family_count": manifest["family_count"],
        "artifact_bytes": manifest["artifact_bytes"],
        "downloaded_this_run_bytes": manifest["downloaded_this_run_bytes"],
        "sidecar_sha256": manifest["sidecar_sha256"],
        "payload_text_committed": False,
    }, indent=2))
    if args.cleanup_cache:
        resolved = cache_dir.resolve()
        bulk_root = Path(r"D:\PQode\M17Pilot\raw_cache").resolve()
        if bulk_root not in resolved.parents:
            raise RuntimeError(f"refusing cache cleanup outside frozen bulk root: {resolved}")
        shutil.rmtree(resolved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
