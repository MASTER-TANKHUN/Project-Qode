"""Normalization profiling must be observability-only.

The instrumentation exists to decide, from a real corpus rather than from the
CodeContests-shaped heavy-builder workload, whether the CODE profile is worth
optimizing further. It is therefore only useful if turning it on cannot change
anything the pipeline commits.
"""

from __future__ import annotations

import unittest

from data_pipeline.m17_dedup import GlobalDedupConfig
from data_pipeline.m17_engine import (
    NormalizationTelemetry,
    bounded_feature_map,
    compute_features,
    make_hasher,
    set_normalization_profiling,
    take_normalization_sample,
)
from data_pipeline.m17_pipeline import M17PipelineConfig
from data_pipeline.schema_v2 import M17Record


def _record(ordinal: int, payload: str, record_type: str = "natural_text", **kwargs) -> M17Record:
    return M17Record(
        document_id=f"doc-{ordinal:04d}",
        record_type=record_type,
        source_dataset="telemetry-fixture",
        source_family="fixture",
        source_revision="fixture-r1",
        content=payload,
        language="en",
        split="train",
        **kwargs,
    )


def _corpus() -> list[tuple[int, M17Record]]:
    rows = [
        _record(0, "A plain english paragraph long enough to survive filters.\n" * 4),
        _record(
            1,
            "def solve(n):\n    # comment\n    return n * 0x2A + 3.5\n" * 6,
            record_type="source_code", domain="code",
        ),
        _record(
            2,
            "def café(n):\n    s = 'ééé'\n    return n + 1\n" * 6,
            record_type="source_code", domain="code",
        ),
        _record(
            3,
            "\\( x^2 + y^2 = z^2 \\) with surrounding math prose text.\n" * 4,
            record_type="math", subdomain="math",
        ),
    ]
    return list(enumerate(rows))


class NormalizationTelemetryTests(unittest.TestCase):
    def tearDown(self) -> None:
        set_normalization_profiling(False)

    def test_profiling_is_off_by_default(self) -> None:
        record = _corpus()[1][1]
        compute_features(record, GlobalDedupConfig(), make_hasher(GlobalDedupConfig()))
        self.assertIsNone(take_normalization_sample())

    def test_features_are_identical_with_and_without_profiling(self) -> None:
        config = GlobalDedupConfig()
        for workers in (1, 2):
            with self.subTest(workers=workers):
                plain = [
                    (ordinal, bundle)
                    for ordinal, _record, bundle, _flight in bounded_feature_map(
                        _corpus(), config, workers=workers, max_in_flight=4,
                    )
                ]
                telemetry = NormalizationTelemetry()
                profiled = [
                    (ordinal, bundle)
                    for ordinal, _record, bundle, _flight in bounded_feature_map(
                        _corpus(), config, workers=workers, max_in_flight=4,
                        normalization=telemetry, profile_normalization=True,
                    )
                ]
                self.assertEqual(plain, profiled)
                self.assertTrue(telemetry.enabled)
                self.assertEqual(telemetry.records, len(_corpus()))

    def test_telemetry_reports_every_profile_with_code_ascii_split(self) -> None:
        telemetry = NormalizationTelemetry()
        for _row in bounded_feature_map(
            _corpus(), GlobalDedupConfig(), workers=1, max_in_flight=4,
            normalization=telemetry, profile_normalization=True,
        ):
            pass
        payload = telemetry.to_dict()
        self.assertEqual(sorted(payload["profiles"]), ["CODE", "MATH", "TEXT"])
        code = payload["profiles"]["CODE"]
        self.assertEqual(code["records"], 2)
        self.assertEqual(code["normalize_calls"], 2)
        # One pure-ASCII source file and one carrying non-ASCII identifiers, so
        # the hypothetical ASCII fast path would cover exactly half of them.
        self.assertEqual(code["ascii_inputs"], 1)
        self.assertEqual(code["non_ascii_inputs"], 1)
        for name, bucket in payload["profiles"].items():
            self.assertGreater(bucket["input_bytes"], 0, name)
            self.assertGreaterEqual(bucket["seconds"], 0.0, name)
        self.assertNotIn("normalize_calls", payload["profiles"]["TEXT"])

    def test_disabled_telemetry_records_nothing(self) -> None:
        telemetry = NormalizationTelemetry()
        for _row in bounded_feature_map(
            _corpus(), GlobalDedupConfig(), workers=1, max_in_flight=4,
            normalization=telemetry,
        ):
            pass
        self.assertFalse(telemetry.enabled)
        self.assertEqual(telemetry.records, 0)
        self.assertEqual(telemetry.to_dict()["profiles"], {})

    def test_profiling_flag_is_excluded_from_run_identity(self) -> None:
        """The flag must not invalidate a checkpoint or change corpus identity."""

        from data_pipeline.contamination import ProtectedEvalRegistry
        from data_pipeline.m17_pipeline import _run_identity

        registry = ProtectedEvalRegistry()
        off = M17PipelineConfig(profile_normalization=False)
        on = M17PipelineConfig(profile_normalization=True)
        self.assertEqual(
            _run_identity(off, [], registry).fingerprint,
            _run_identity(on, [], registry).fingerprint,
        )
        # It is still visible as operational configuration.
        self.assertTrue(on.to_dict()["profile_normalization"])
        self.assertFalse(off.to_dict()["profile_normalization"])

    def test_serial_path_restores_the_global_flag(self) -> None:
        iterator = bounded_feature_map(
            _corpus(), GlobalDedupConfig(), workers=1, max_in_flight=4,
            normalization=NormalizationTelemetry(), profile_normalization=True,
        )
        next(iterator)
        iterator.close()
        compute_features(
            _corpus()[0][1], GlobalDedupConfig(), make_hasher(GlobalDedupConfig())
        )
        self.assertIsNone(take_normalization_sample())


if __name__ == "__main__":
    unittest.main()
