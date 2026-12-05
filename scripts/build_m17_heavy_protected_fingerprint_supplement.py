#!/usr/bin/env python3
"""Build a heavy supplement; code-heavy families delegate to the checkpointed builder.

TriviaQA retains its frozen single-archive implementation. APPS and
CodeContests must not re-enter the obsolete non-checkpointed three-pass path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Iterator

import ijson
from google.protobuf.json_format import MessageToDict

from build_m17_protected_fingerprints import (
    BloomBuilder, FALSE_POSITIVE_PROBABILITY, ROOT, hashes_for_record, sha256_file,
)
from read_codecontests_riegeli import records as riegeli_records


REVISIONS = {
    "APPS": "21e74ddf8de1a21436da12e3e653065c5213e9d1",
    "TriviaQA": "ca43b5820b107f3970cf4b7d67f7db7a98117b79",
    "CodeContests": "fa7a4f8139aab08362503f3344778eb86901709a",
}


def apps_records(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    for path in (root / "train.jsonl", root / "test.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                yield f"{path.stem}:{row['id']}", {
                    key: row.get(key) for key in
                    ("id", "question", "solutions", "input_output", "starter_code", "url")
                }


def trivia_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".json"): continue
            handle = archive.extractfile(member)
            if handle is None: raise RuntimeError(f"cannot read {member.name}")
            split = Path(member.name).stem
            for row in ijson.items(handle, "Data.item"):
                answer = row.get("Answer") or {}
                protected = {
                    "QuestionId": row.get("QuestionId"), "Question": row.get("Question"),
                    "Answer": {key: answer.get(key) for key in (
                        "Value", "Aliases", "NormalizedValue", "NormalizedAliases",
                        "MatchedWikiEntityName", "NormalizedMatchedWikiEntityName", "Type",
                    ) if answer.get(key) is not None},
                }
                yield f"{split}:{row.get('QuestionId')}", protected


def codecontest_records(root: Path, proto_dir: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    sys.path.insert(0, str(proto_dir))
    import contest_problem_pb2  # type: ignore
    try:
        for path in sorted(root.glob("code_contests_*.riegeli*")):
            for index, payload in enumerate(riegeli_records(path)):
                message = contest_problem_pb2.ContestProblem.FromString(payload)
                row = MessageToDict(message, preserving_proto_field_name=True)
                identity = f"{path.name}:{index}:{row.get('source')}:{row.get('name')}"
                yield identity, row
    finally:
        sys.path.pop(0)


def family_records(family: str, input_path: Path, proto_dir: Path | None):
    if family == "APPS": return apps_records(input_path)
    if family == "TriviaQA": return trivia_records(input_path)
    if family == "CodeContests":
        if proto_dir is None: raise ValueError("--proto-dir is required for CodeContests")
        return codecontest_records(input_path, proto_dir)
    raise ValueError(family)


def artifacts(family: str, input_path: Path) -> list[dict[str, Any]]:
    paths = ([input_path] if input_path.is_file() else
             sorted(path for path in input_path.iterdir() if path.is_file() and not path.name.endswith(".part")))
    return [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in paths]


def contains(bloom: BloomBuilder, value: str) -> bool:
    return all(bloom.bits[p // 8] & (1 << (p % 8)) for p in BloomBuilder._positions(value, bloom.bit_count, bloom.hash_count))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(REVISIONS), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--proto-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--negative-queries", type=int, default=250000)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--profile-output", type=Path)
    args = parser.parse_args()
    if not args.output.is_absolute(): args.output = ROOT / args.output
    if not args.manifest.is_absolute(): args.manifest = ROOT / args.manifest
    if args.family in {"APPS", "CodeContests"}:
        from build_m17_code_heavy_protected_fingerprint_supplement import build

        checkpoint_dir = (
            args.checkpoint_dir
            or args.manifest.parent / f".{args.family.lower()}-checkpoint"
        )
        if not checkpoint_dir.is_absolute():
            checkpoint_dir = ROOT / checkpoint_dir
        if args.profile_output and not args.profile_output.is_absolute():
            args.profile_output = ROOT / args.profile_output
        manifest = build(
            args.family,
            args.input,
            args.proto_dir,
            args.output,
            args.manifest,
            negative_queries=args.negative_queries,
            checkpoint_dir=checkpoint_dir,
            profile_output=args.profile_output,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    count = {"records": 0, "exact_hashes": 0, "normalized_hashes": 0}
    identities = []
    for identity, row in family_records(args.family, args.input, args.proto_dir):
        exact, normalized = hashes_for_record(row)
        count["records"] += 1; count["exact_hashes"] += len(exact); count["normalized_hashes"] += len(normalized)
        identities.append(identity)
    exact_bloom = BloomBuilder(count["exact_hashes"], FALSE_POSITIVE_PROBABILITY)
    normalized_bloom = BloomBuilder(count["normalized_hashes"], FALSE_POSITIVE_PROBABILITY)
    for _identity, row in family_records(args.family, args.input, args.proto_dir):
        exact, normalized = hashes_for_record(row)
        for value in exact: exact_bloom.add(value)
        for value in normalized: normalized_bloom.add(value)
    checks = misses = 0
    for _identity, row in family_records(args.family, args.input, args.proto_dir):
        exact, normalized = hashes_for_record(row)
        for bloom, values in ((exact_bloom, exact), (normalized_bloom, normalized)):
            for value in values:
                checks += 1; misses += int(not contains(bloom, value))
    false_positives = 0
    for index in range(args.negative_queries):
        value = hashlib.sha256(f"m17-heavy-{args.family}-{index}".encode()).hexdigest()
        false_positives += int(contains(exact_bloom, value)) + int(contains(normalized_bloom, value))
    sidecar = {"schema_version": "1.0", "format": "protected-eval-bloom-v1", "payload_text_committed": False,
               "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
               "families": {args.family: {"action": "block", "exact": exact_bloom.to_dict(), "normalized": normalized_bloom.to_dict()}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    artifact_rows = artifacts(args.family, args.input)
    manifest = {
        "schema_version": "1.0", "freeze_name": f"M17_{args.family.upper()}_PROTECTED_FINGERPRINT_SUPPLEMENT",
        "family": args.family, "revision": REVISIONS[args.family], "payload_text_committed": False,
        "generation_policy": "frozen_authorized_heavy_definition_hash_only",
        "generator": "scripts/build_m17_heavy_protected_fingerprint_supplement.py",
        "generator_sha256": sha256_file(Path(__file__)), "sidecar_path": str(args.output.relative_to(ROOT)).replace("\\", "/"),
        "sidecar_sha256": sha256_file(args.output), "counts": count,
        "identity_count": len(set(identities)),
        "identity_sha256": hashlib.sha256(json.dumps(sorted(set(identities)), separators=(",", ":")).encode()).hexdigest(),
        "artifacts": artifact_rows, "artifact_bytes": sum(row["bytes"] for row in artifact_rows),
        "verification": {"known_positive_queries": checks, "known_positive_false_negatives": misses,
                         "independent_negative_queries": args.negative_queries * 2, "observed_false_positives": false_positives},
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
