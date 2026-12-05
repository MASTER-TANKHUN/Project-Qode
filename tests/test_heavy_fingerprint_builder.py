"""Determinism and shard-resume tests for heavy protected-eval builders."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_m17_code_heavy_protected_fingerprint_supplement import build  # noqa: E402
from build_m17_naturalquestions_fingerprint_supplement import (  # noqa: E402
    _atomic_gzip_lines,
    scoped_protected_record,
)


class HeavyFingerprintBuilderTests(unittest.TestCase):
    @staticmethod
    def _apps_source(root: Path) -> None:
        root.mkdir(parents=True)
        for split in ("train", "test"):
            rows = [
                {
                    "id": f"{split}-{index}",
                    "question": f"Question {index} with enough source text",
                    "solutions": json.dumps([f"print({index})", f"return {index}"]),
                    "input_output": json.dumps({"inputs": [index], "outputs": [index]}),
                    "starter_code": "def solve():\n    pass\n",
                    "url": f"https://example.invalid/{split}/{index}",
                }
                for index in range(3)
            ]
            (root / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

    def test_interrupted_feature_extraction_resumes_byte_identically(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            self._apps_source(source)
            fresh_sidecar = root / "fresh.json"
            fresh_manifest = root / "fresh-manifest.json"
            fresh = build(
                "APPS", source, None, fresh_sidecar, fresh_manifest,
                negative_queries=50, checkpoint_dir=root / "fresh-checkpoint",
            )

            checkpoint = root / "resume-checkpoint"
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                build(
                    "APPS", source, None, root / "partial.json", root / "partial-manifest.json",
                    negative_queries=50, checkpoint_dir=checkpoint,
                    fail_after_feature_units=1,
                )
            resumed_sidecar = root / "resumed.json"
            resumed = build(
                "APPS", source, None, resumed_sidecar, root / "resumed-manifest.json",
                negative_queries=50, checkpoint_dir=checkpoint,
            )
            self.assertEqual(resumed_sidecar.read_bytes(), fresh_sidecar.read_bytes())
            self.assertEqual(resumed["counts"], fresh["counts"])
            self.assertEqual(resumed["identity_sha256"], fresh["identity_sha256"])
            self.assertEqual(resumed["verification"], fresh["verification"])
            progress = json.loads((checkpoint / "progress.json").read_text(encoding="utf-8"))
            conn = sqlite3.connect(checkpoint / "checkpoint.sqlite")
            try:
                authoritative = dict(conn.execute("SELECT key,value FROM metadata"))
            finally:
                conn.close()
            self.assertEqual(progress["authoritative_source"], "checkpoint.sqlite")
            self.assertEqual(progress["phase"], authoritative["phase"])
            self.assertEqual(
                progress["last_committed_ordinal"],
                int(authoritative["last_committed_ordinal"]),
            )
            self.assertEqual(progress["resume_scope"], "complete")

    def test_stale_checkpoint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            self._apps_source(source)
            checkpoint = root / "checkpoint"
            build(
                "APPS", source, None, root / "first.json", root / "first-manifest.json",
                negative_queries=5, checkpoint_dir=checkpoint,
            )
            with (source / "train.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": "new", "question": "changed input payload"}) + "\n")
            with self.assertRaisesRegex(RuntimeError, "RunIdentity mismatch"):
                build(
                    "APPS", source, None, root / "second.json", root / "second-manifest.json",
                    negative_queries=5, checkpoint_dir=checkpoint,
                )

    def test_naturalquestions_scoped_reconstruction_uses_official_span_semantics(self) -> None:
        row = {
            "id": "123",
            "token": ["<P>", "alpha beta", "gamma", "</P>"],
            "url": "https://en.wikipedia.org/w/index.php?title=X&oldid=7",
            "text": "what is gamma",
            "long_answer_candidates": {},
            "annotations": {
                "id": ["annotation-1", "annotation-2"],
                "long_answer": [
                    {"start_token": 0, "end_token": 4},
                    {"start_token": -1, "end_token": -1},
                ],
                "short_answers": [
                    {
                        "start_token": [1], "end_token": [3],
                        "start_byte": [0], "end_byte": [0], "text": ["ignored"],
                    },
                    {
                        "start_token": [], "end_token": [],
                        "start_byte": [], "end_byte": [], "text": [],
                    },
                ],
                "yes_no_answer": [-1, 1],
            },
        }
        protected = scoped_protected_record(row)
        self.assertEqual(protected["question"], "what is gamma")
        self.assertEqual(protected["answers"], ["YES", "alpha_beta gamma"])
        self.assertEqual(
            protected["annotated_passages"], ["<P> alpha_beta gamma </P>"]
        )
        self.assertEqual(protected["source_page_revision"], row["url"])
        self.assertNotIn("id", protected)

    def test_naturalquestions_hash_artifact_compression_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [b"E " + b"a" * 64 + b"\n", b"N " + b"b" * 64 + b"\n"]
            left, right = root / "left.gz", root / "right.gz"
            _atomic_gzip_lines(left, rows)
            _atomic_gzip_lines(right, rows)
            self.assertEqual(left.read_bytes(), right.read_bytes())


if __name__ == "__main__":
    unittest.main()
