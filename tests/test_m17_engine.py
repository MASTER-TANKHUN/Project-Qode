from __future__ import annotations

import hashlib
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from data_pipeline.m17_dedup import GlobalDedupConfig, GlobalDedupStore
from data_pipeline.m17_engine import compute_features, make_hasher
from data_pipeline.m17_filters import M17FilterConfig
from data_pipeline.m17_pipeline import M17PipelineConfig, run_m17_pipeline
from data_pipeline.schema_v2 import M17Record


def record(index: int, payload: str, *, identity: str | None = None) -> M17Record:
    return M17Record(
        document_id=f"doc-{index:04d}",
        record_type="natural_text",
        source_dataset="engine-fixture",
        source_family="fixture",
        source_revision="fixture-r1",
        content=payload,
        language="en",
        split="train",
        identity_metadata={"upstream_document_id": identity} if identity else {},
    )


def corpus() -> list[M17Record]:
    base = " ".join(f"token-{i}" for i in range(90))
    near = " ".join([*(f"token-{i}" for i in range(89)), "changed"])
    return [
        record(0, base),
        record(1, base),
        record(2, "<p>normalized duplicate body</p>"),
        record(3, "normalized duplicate body"),
        record(4, near),
        record(5, "first identity payload with enough useful words", identity="shared"),
        record(6, "second identity payload with enough useful words", identity="shared"),
        *[
            record(i, f"unique document {i} " + " ".join(f"word-{i}-{j}" for j in range(60)))
            for i in range(7, 20)
        ],
    ]


def digest(result) -> str:
    rows = [
        json.loads(row.to_json())
        for row in result.iter_records(include_rejected=True)
    ]
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def config(root: str | Path, *, workers: int, resume: bool = False, threshold: float = 0.7):
    return M17PipelineConfig(
        work_dir=root,
        workers=workers,
        max_in_flight=max(4, workers * 2),
        batch_size=3,
        resume=resume,
        filter_config=M17FilterConfig(enable_license_gate=False),
        dedup_config=GlobalDedupConfig(
            num_perm=32,
            bands=4,
            shingle_size=3,
            min_tokens_for_near_dup=20,
            jaccard_threshold=threshold,
        ),
    )


class ExplodingIterable:
    def __init__(self, rows: list[M17Record], fail_after: int):
        self.rows = rows
        self.fail_after = fail_after

    def __iter__(self):
        for index, row in enumerate(self.rows):
            if index == self.fail_after:
                raise RuntimeError("synthetic interruption")
            yield row


class InterruptingIterable(ExplodingIterable):
    def __iter__(self):
        for index, row in enumerate(self.rows):
            if index == self.fail_after:
                raise KeyboardInterrupt()
            yield row


class M17EngineTests(unittest.TestCase):
    def test_feature_bundle_is_reused_by_store(self) -> None:
        cfg = GlobalDedupConfig(num_perm=16, bands=4, min_tokens_for_near_dup=3)
        candidate = record(0, "one two three four five six")
        hasher = make_hasher(cfg)
        features = compute_features(candidate, cfg, hasher)
        self.assertTrue(features.near_dup.eligible)
        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "dedup.sqlite", cfg) as store:
                original = store._hasher.signature

                def forbidden(_grams):
                    raise AssertionError("store recomputed a MinHash signature")

                store._hasher.signature = forbidden
                store.add(candidate, features)
                store._hasher.signature = original

    def test_sequential_parallel_and_worker_counts_have_identical_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            digests = []
            for workers in (1, 2, 4):
                run_config = config(temp, workers=workers)
                result = run_m17_pipeline(
                    corpus(), run_config, run_id=f"w{workers}"
                )
                try:
                    digests.append(digest(result))
                    self.assertLessEqual(
                        result.execution["feature_map"]["max_buffered"],
                        run_config.max_in_flight,
                    )
                    self.assertFalse(
                        result.store.conn.execute(
                            "SELECT 1 FROM records WHERE canonical_id IS NOT NULL "
                            "AND canonical_id NOT IN (SELECT id FROM records) LIMIT 1"
                        ).fetchone()
                    )
                finally:
                    result.close()
            self.assertEqual(len(set(digests)), 1)

    def test_interrupt_resume_matches_fresh_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            rows = corpus()
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                run_m17_pipeline(
                    ExplodingIterable(rows, 8),
                    config(temp, workers=1),
                    run_id="resume",
                )
            resumed = run_m17_pipeline(
                corpus(), config(temp, workers=2, resume=True), run_id="resume"
            )
            fresh = run_m17_pipeline(
                corpus(), config(temp, workers=1), run_id="fresh"
            )
            try:
                self.assertEqual(digest(resumed), digest(fresh))
                self.assertEqual(
                    resumed.dedup_stats.to_dict(), fresh.dedup_stats.to_dict()
                )
                checkpoint = resumed.store.load_checkpoint()
                self.assertEqual(checkpoint[1]["phase"], "complete")
                sidecar = json.loads(
                    (Path(temp) / "resume" / "progress.json").read_text("utf-8")
                )
                self.assertIn("authoritative_source", sidecar)
            finally:
                resumed.close()
                fresh.close()

    def test_checkpoint_staleness_rejects_semantic_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(corpus(), config(temp, workers=1), run_id="stale")
            result.close()
            with self.assertRaisesRegex(RuntimeError, "RunIdentity mismatch"):
                run_m17_pipeline(
                    corpus(),
                    config(temp, workers=2, resume=True, threshold=0.8),
                    run_id="stale",
                )

    def test_ctrl_c_rolls_back_open_batch_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(KeyboardInterrupt):
                run_m17_pipeline(
                    InterruptingIterable(corpus(), 5),
                    config(temp, workers=1),
                    run_id="ctrl-c",
                )
            resumed = run_m17_pipeline(
                corpus(), config(temp, workers=2, resume=True), run_id="ctrl-c"
            )
            fresh = run_m17_pipeline(
                corpus(), config(temp, workers=1), run_id="ctrl-c-fresh"
            )
            try:
                self.assertEqual(digest(resumed), digest(fresh))
            finally:
                resumed.close()
                fresh.close()

    def test_worker_serialization_failure_propagates_without_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            broken = record(0, "enough content for a worker serialization failure")
            broken.extra["unpicklable"] = lambda: None
            before = {child.pid for child in multiprocessing.active_children()}
            with self.assertRaises(Exception):
                run_m17_pipeline(
                    [broken], config(temp, workers=2), run_id="worker-failure"
                )
            after = {child.pid for child in multiprocessing.active_children()}
            self.assertEqual(after - before, set())


if __name__ == "__main__":
    unittest.main()
