"""Required regressions for the bounded parallel heavy protected-eval builder.

Covers the activation checklist in docs/M1.7_FUTURE_PARALLEL_HEAVY_BUILDER.md:

1.  worker-count independence at 1/2/3/5 processes
2.  forced out-of-order shard completion
3.  worker crash before temporary artifact close
4.  crash after fsync but before publication
5.  crash after publication but before SQLite commit
6.  crash immediately after SQLite commit
7.  resume with a different operational worker count
8.  RunIdentity mismatch and corrupt-artifact rejection
9.  bounded max_in_flight and bounded completed-result buffer
10. final Bloom byte identity against the current frozen artifact

Every schedule must produce a byte-identical sidecar and identical semantic
manifest fields.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_m17_code_heavy_protected_fingerprint_supplement as builder  # noqa: E402
from build_m17_code_heavy_protected_fingerprint_supplement import (  # noqa: E402
    _contiguous_ordinal, build,
)

# The frozen CodeContests sidecar and the payload it was generated from. Test 10
# is a real-data gate and is skipped when the bulk payload is not mounted.
FROZEN_SIDECAR_SHA256 = (
    "303cf8fee72c717f61b054dcbcc6eb4758cb3ba1746cfcadbfaff4c1f15440fa"
)
CODECONTESTS_PAYLOAD = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition"
    r"\payload\codecontests"
)
CODECONTESTS_PROTO = Path(
    r"D:\PQode\M17Pilot\raw_cache\external_closure_evidence\heavy_acquisition"
    r"\codecontests_source"
)


def _apps_source(root: Path, *, train_rows: int = 40, test_rows: int = 12) -> None:
    """Two source units of deliberately different size, so the two ordinals do
    not naturally finish in submission order."""

    root.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", train_rows), ("test", test_rows)):
        rows = [
            {
                "id": f"{split}-{index}",
                "question": f"Question {index} with enough source text to hash",
                "solutions": json.dumps([
                    f"def solve_{index}():\n    # comment {index}\n"
                    f"    value = {index} * 0x1F\n    return 'result {index}'\n",
                    f"print({index})  # trailing\n",
                ]),
                "input_output": json.dumps({"inputs": [index], "outputs": [index]}),
                "starter_code": "def solve():\n    pass\n",
                "url": f"https://example.invalid/{split}/{index}",
            }
            for index in range(count)
        ]
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


def _rows(checkpoint: Path) -> list[tuple]:
    conn = sqlite3.connect(checkpoint / "checkpoint.sqlite")
    try:
        return conn.execute(
            "SELECT ordinal,status,commit_sequence,feature_sha256 FROM feature_units "
            "ORDER BY ordinal"
        ).fetchall()
    finally:
        conn.close()


def _profile(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class ParallelHeavyBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.source = self.root / "source"
        _apps_source(self.source)
        self.reference_sidecar = self.root / "reference.json"
        self.reference = build(
            "APPS", self.source, None, self.reference_sidecar,
            self.root / "reference-manifest.json", negative_queries=64,
            checkpoint_dir=self.root / "reference-checkpoint", workers=1,
        )
        self.reference_bytes = self.reference_sidecar.read_bytes()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _build(self, name: str, **kwargs) -> tuple[dict, bytes, Path]:
        sidecar = self.root / f"{name}.json"
        checkpoint = kwargs.pop("checkpoint_dir", self.root / f"{name}-checkpoint")
        manifest = build(
            "APPS", self.source, None, sidecar, self.root / f"{name}-manifest.json",
            negative_queries=64, checkpoint_dir=checkpoint, **kwargs,
        )
        return manifest, sidecar.read_bytes(), checkpoint

    def _assert_matches_reference(self, manifest: dict, payload: bytes) -> None:
        self.assertEqual(payload, self.reference_bytes)
        for field in (
            "counts", "identity_count", "identity_sha256", "verification",
            "sidecar_sha256", "artifacts", "artifact_bytes", "revision",
            "field_policy", "generation_policy",
        ):
            self.assertEqual(manifest[field], self.reference[field], field)

    # -- 1 -----------------------------------------------------------------
    def test_worker_count_independence(self) -> None:
        for workers in (1, 2, 3, 5):
            with self.subTest(workers=workers):
                manifest, payload, _ = self._build(f"w{workers}", workers=workers)
                self._assert_matches_reference(manifest, payload)

    # -- 2 -----------------------------------------------------------------
    def test_forced_out_of_order_completion_is_semantically_inert(self) -> None:
        # Ordinal 0 is held back so ordinal 1 commits first.
        manifest, payload, checkpoint = self._build(
            "reorder", workers=2, faults={"delay": {"0": 1.5}},
        )
        self._assert_matches_reference(manifest, payload)
        sequences = {ordinal: sequence for ordinal, _s, sequence, _sha in _rows(checkpoint)}
        self.assertLess(
            sequences[1], sequences[0],
            "fixture failed to force out-of-order completion",
        )

    def test_contiguous_cursor_never_implies_a_missing_lower_ordinal(self) -> None:
        self.assertEqual(_contiguous_ordinal(set()), -1)
        self.assertEqual(_contiguous_ordinal({1, 2, 3}), -1)
        self.assertEqual(_contiguous_ordinal({0, 2, 3}), 0)
        self.assertEqual(_contiguous_ordinal({0, 1, 2, 3}), 3)

    # -- 3 -----------------------------------------------------------------
    def test_worker_crash_before_temporary_close_recomputes_the_shard(self) -> None:
        profile = self.root / "crash-close-profile.json"
        manifest, payload, checkpoint = self._build(
            "crash-close", workers=2,
            faults={"worker_crash_before_close": [1]},
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        self.assertGreaterEqual(
            _profile(profile)["observability"]["recomputed_after_worker_death"], 1
        )
        self.assertEqual(list((checkpoint / "features").glob("*.tmp")), [])

    def test_worker_crash_before_announcing_its_unit_still_completes(self) -> None:
        """The hardest window: the task leaves the queue but is never attributed
        to a pid, so the coordinator cannot tell which unit was consumed."""

        profile = self.root / "crash-silent-profile.json"
        manifest, payload, checkpoint = self._build(
            "crash-silent", workers=2,
            faults={"worker_crash_before_started": [1]},
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        observability = _profile(profile)["observability"]
        self.assertGreaterEqual(observability["recomputed_after_worker_death"], 1)
        self.assertLessEqual(
            observability["recomputed_after_worker_death"],
            observability["recovery_budget"],
        )
        self.assertEqual(list((checkpoint / "features").glob("*.tmp")), [])

    # -- 4 -----------------------------------------------------------------
    def test_crash_after_fsync_before_publication_recomputes_the_shard(self) -> None:
        profile = self.root / "crash-fsync-profile.json"
        manifest, payload, checkpoint = self._build(
            "crash-fsync", workers=2,
            faults={"worker_crash_after_fsync": [0]},
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        self.assertGreaterEqual(
            _profile(profile)["observability"]["recomputed_after_worker_death"], 1
        )
        self.assertEqual(list((checkpoint / "features").glob("*.tmp")), [])

    # -- 5 -----------------------------------------------------------------
    def test_published_artifact_without_a_committed_row_is_never_authoritative(self) -> None:
        checkpoint = self.root / "publish-crash-checkpoint"
        with self.assertRaisesRegex(RuntimeError, "after artifact publication"):
            self._build(
                "publish-crash", workers=1, checkpoint_dir=checkpoint,
                faults={"fail_after_publication": [0]},
            )
        published = sorted((checkpoint / "features").glob("*.bin"))
        self.assertTrue(published, "the artifact should be on disk but orphaned")
        self.assertEqual(
            [row for row in _rows(checkpoint) if row[0] == 0], [],
            "an orphaned artifact must have no committed row",
        )
        profile = self.root / "publish-resume-profile.json"
        manifest, payload, _ = self._build(
            "publish-resume", workers=2, checkpoint_dir=checkpoint,
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        observability = _profile(profile)["observability"]
        self.assertEqual(observability["resumed_units"], 0)
        self.assertEqual(observability["computed_units"], 2)

    # -- 6 -----------------------------------------------------------------
    def test_committed_artifact_is_verified_and_reused_on_resume(self) -> None:
        checkpoint = self.root / "commit-crash-checkpoint"
        with self.assertRaisesRegex(RuntimeError, "after SQLite commit"):
            self._build(
                "commit-crash", workers=1, checkpoint_dir=checkpoint,
                faults={"fail_after_commit": [0]},
            )
        self.assertEqual([row[0] for row in _rows(checkpoint)], [0])
        profile = self.root / "commit-resume-profile.json"
        manifest, payload, _ = self._build(
            "commit-resume", workers=3, checkpoint_dir=checkpoint,
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        observability = _profile(profile)["observability"]
        self.assertEqual(observability["resumed_units"], 1)
        self.assertEqual(observability["computed_units"], 1)

    # -- 7 -----------------------------------------------------------------
    def test_resume_with_a_different_worker_count_reuses_committed_artifacts(self) -> None:
        checkpoint = self.root / "mixed-checkpoint"
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            self._build(
                "mixed-partial", workers=5, checkpoint_dir=checkpoint,
                fail_after_feature_units=1,
            )
        before = {row[0]: row[3] for row in _rows(checkpoint)}
        self.assertEqual(len(before), 1)
        profile = self.root / "mixed-profile.json"
        manifest, payload, _ = self._build(
            "mixed-resume", workers=2, checkpoint_dir=checkpoint,
            profile_output=profile,
        )
        self._assert_matches_reference(manifest, payload)
        after = {row[0]: row[3] for row in _rows(checkpoint)}
        for ordinal, sha in before.items():
            self.assertEqual(
                after[ordinal], sha,
                "changing worker count must not alter a committed artifact",
            )
        self.assertEqual(_profile(profile)["observability"]["resumed_units"], 1)

    # -- 8 -----------------------------------------------------------------
    def test_stale_run_identity_fails_closed(self) -> None:
        checkpoint = self.root / "stale-checkpoint"
        self._build("stale-first", workers=2, checkpoint_dir=checkpoint)
        with (self.source / "train.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id": "new", "question": "changed payload"}) + "\n")
        with self.assertRaisesRegex(RuntimeError, "RunIdentity mismatch"):
            self._build("stale-second", workers=2, checkpoint_dir=checkpoint)

    def test_worker_count_is_excluded_from_run_identity(self) -> None:
        checkpoint = self.root / "identity-checkpoint"
        self._build("identity-first", workers=1, checkpoint_dir=checkpoint)
        identities = []
        for workers in (2, 3, 5):
            self._build(
                f"identity-{workers}", workers=workers, checkpoint_dir=checkpoint,
                max_in_flight=workers * 4,
            )
            conn = sqlite3.connect(checkpoint / "checkpoint.sqlite")
            try:
                identities.append(
                    conn.execute(
                        "SELECT value FROM metadata WHERE key='run_identity'"
                    ).fetchone()[0]
                )
            finally:
                conn.close()
        self.assertEqual(len(set(identities)), 1)

    def test_corrupt_committed_artifact_is_rejected(self) -> None:
        checkpoint = self.root / "corrupt-checkpoint"
        self._build("corrupt-first", workers=2, checkpoint_dir=checkpoint)
        artifact = sorted((checkpoint / "features").glob("*.bin"))[0]
        blob = bytearray(artifact.read_bytes())
        blob[-1] ^= 0xFF
        artifact.write_bytes(bytes(blob))
        with self.assertRaisesRegex(RuntimeError, "corrupt heavy-builder feature checkpoint"):
            self._build("corrupt-second", workers=2, checkpoint_dir=checkpoint)

    def test_deleted_committed_artifact_is_rejected(self) -> None:
        checkpoint = self.root / "deleted-checkpoint"
        self._build("deleted-first", workers=2, checkpoint_dir=checkpoint)
        sorted((checkpoint / "features").glob("*.bin"))[0].unlink()
        with self.assertRaisesRegex(RuntimeError, "corrupt heavy-builder feature checkpoint"):
            self._build("deleted-second", workers=2, checkpoint_dir=checkpoint)

    # -- 9 -----------------------------------------------------------------
    def test_admission_and_completed_buffer_stay_bounded(self) -> None:
        for workers, max_in_flight in ((2, 1), (3, 2), (5, 1)):
            with self.subTest(workers=workers, max_in_flight=max_in_flight):
                profile = self.root / f"bounded-{workers}-{max_in_flight}-profile.json"
                manifest, payload, _ = self._build(
                    f"bounded-{workers}-{max_in_flight}", workers=workers,
                    max_in_flight=max_in_flight, profile_output=profile,
                )
                self._assert_matches_reference(manifest, payload)
                observability = _profile(profile)["observability"]
                self.assertLessEqual(observability["peak_in_flight"], max_in_flight)
                self.assertLessEqual(
                    observability["peak_completed_buffer"], max_in_flight
                )

    def test_temporary_sweep_is_confined_to_the_feature_directory(self) -> None:
        checkpoint = self.root / "sweep-checkpoint"
        self._build("sweep-first", workers=1, checkpoint_dir=checkpoint)
        features = checkpoint / "features"
        stray = features / "0099-deadbeef.9999.1.tmp"
        stray.write_bytes(b"orphan")
        sibling = checkpoint / "keep-me.tmp"
        sibling.write_bytes(b"outside the feature directory")
        outside = self.root / "outside.tmp"
        outside.write_bytes(b"outside the checkpoint")
        removed = builder._sweep_temporary_artifacts(features)
        self.assertEqual(removed, 1)
        self.assertFalse(stray.exists())
        self.assertTrue(sibling.exists())
        self.assertTrue(outside.exists())

    # -- 10 ----------------------------------------------------------------
    @unittest.skipUnless(
        CODECONTESTS_PAYLOAD.is_dir() and CODECONTESTS_PROTO.is_dir(),
        "CodeContests bulk payload is not mounted",
    )
    def test_frozen_codecontests_sidecar_is_reproduced_byte_for_byte(self) -> None:
        """Real-data gate. Slow: a full 130-unit rebuild.

        Run explicitly:
            python -m pytest tests/test_heavy_parallel_builder.py -k frozen
        """

        if not os.environ.get("PQODE_RUN_REAL_HEAVY_BUILD"):
            self.skipTest("set PQODE_RUN_REAL_HEAVY_BUILD=1 to run the 130-unit rebuild")
        sidecar = self.root / "codecontests.bloom.json"
        build(
            "CodeContests", CODECONTESTS_PAYLOAD, CODECONTESTS_PROTO, sidecar,
            self.root / "codecontests-manifest.json",
            checkpoint_dir=self.root / "codecontests-checkpoint", workers=3,
        )
        digest = hashlib.sha256()
        with sidecar.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), FROZEN_SIDECAR_SHA256)


if __name__ == "__main__":
    unittest.main()
