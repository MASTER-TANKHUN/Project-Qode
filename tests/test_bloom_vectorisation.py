"""The vectorised Bloom kernels must be bit-identical to the scalar definition.

``BloomBuilder.add``/``_positions`` remain the normative definition of the
filter. ``add_many``/``missing_count`` exist only because the scalar 30-position
Python loop was ~47% of heavy-builder runtime, so their equivalence is pinned
here across every filter geometry the builders actually construct.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_m17_protected_fingerprints import (  # noqa: E402
    BLOOM_BATCH, FALSE_POSITIVE_PROBABILITY, BloomBuilder,
)


def _digests(count: int, salt: str = "") -> list[str]:
    return [
        hashlib.sha256(f"{salt}{index}".encode()).hexdigest() for index in range(count)
    ]


def _contains(bloom: BloomBuilder, value: str) -> bool:
    return all(
        bloom.bits[position // 8] & (1 << (position % 8))
        for position in BloomBuilder._positions(value, bloom.bit_count, bloom.hash_count)
    )


class BloomVectorisationTests(unittest.TestCase):
    CAPACITIES = (1, 2, 7, 64, 1000, 250_000, 14_771_982)

    def test_add_many_is_bit_identical_to_repeated_add(self) -> None:
        values = _digests(1500)
        encoded = [value.encode("ascii") for value in values]
        for capacity in self.CAPACITIES:
            with self.subTest(capacity=capacity):
                scalar = BloomBuilder(capacity, FALSE_POSITIVE_PROBABILITY)
                vector = BloomBuilder(capacity, FALSE_POSITIVE_PROBABILITY)
                for value in values:
                    scalar.add(value)
                vector.add_many(encoded)
                self.assertEqual(bytes(scalar.bits), bytes(vector.bits))
                self.assertEqual(scalar.items, vector.items)
                self.assertEqual(scalar.to_dict(), vector.to_dict())

    def test_add_many_matches_across_batch_boundaries(self) -> None:
        values = [value.encode("ascii") for value in _digests(BLOOM_BATCH + 37)]
        whole = BloomBuilder(50_000, FALSE_POSITIVE_PROBABILITY)
        split = BloomBuilder(50_000, FALSE_POSITIVE_PROBABILITY)
        whole.add_many(values)
        split.add_many(values[:11])
        split.add_many(values[11:BLOOM_BATCH])
        split.add_many(values[BLOOM_BATCH:])
        self.assertEqual(bytes(whole.bits), bytes(split.bits))
        self.assertEqual(whole.items, split.items)

    def test_missing_count_matches_scalar_membership(self) -> None:
        present = _digests(800)
        absent = _digests(800, salt="absent-")
        for capacity in self.CAPACITIES:
            with self.subTest(capacity=capacity):
                bloom = BloomBuilder(capacity, FALSE_POSITIVE_PROBABILITY)
                bloom.add_many([value.encode("ascii") for value in present])
                for probe in (present, absent, present + absent):
                    expected = sum(1 for value in probe if not _contains(bloom, value))
                    observed = bloom.missing_count(
                        [value.encode("ascii") for value in probe]
                    )
                    self.assertEqual(observed, expected)

    def test_known_positives_never_report_a_false_negative(self) -> None:
        values = [value.encode("ascii") for value in _digests(5000)]
        bloom = BloomBuilder(len(values), FALSE_POSITIVE_PROBABILITY)
        bloom.add_many(values)
        self.assertEqual(bloom.missing_count(values), 0)

    def test_empty_input_is_a_no_op(self) -> None:
        bloom = BloomBuilder(100, FALSE_POSITIVE_PROBABILITY)
        before = bytes(bloom.bits)
        bloom.add_many([])
        self.assertEqual(bytes(bloom.bits), before)
        self.assertEqual(bloom.items, 0)
        self.assertEqual(bloom.missing_count([]), 0)

    def test_mixed_digest_widths_are_supported(self) -> None:
        # Normalized hashes mix blake2b-128 and sha256-256 hex digests.
        values = [
            hashlib.blake2b(str(index).encode(), digest_size=16).hexdigest()
            if index % 2 else hashlib.sha256(str(index).encode()).hexdigest()
            for index in range(900)
        ]
        scalar = BloomBuilder(900, FALSE_POSITIVE_PROBABILITY)
        vector = BloomBuilder(900, FALSE_POSITIVE_PROBABILITY)
        for value in values:
            scalar.add(value)
        vector.add_many([value.encode("ascii") for value in values])
        self.assertEqual(bytes(scalar.bits), bytes(vector.bits))


if __name__ == "__main__":
    unittest.main()
