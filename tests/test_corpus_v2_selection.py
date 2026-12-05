"""Selection, holdout and packing rules of scripts/corpus_queue/build_corpus_v2_shards.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.corpus_queue.build_corpus_v2_shards import (  # noqa: E402
    SELECTION_SALT,
    VALIDATION_SALT,
    Packer,
    priority_order,
    take_prefix,
    title_key,
    unit_interval,
)


class PackerTests(unittest.TestCase):
    def test_rows_match_the_list_buffer_it_replaced(self) -> None:
        # The old builder extended a Python list with BOS+doc+EOS and cut rows
        # off the front. The array packer must produce byte-identical rows and
        # carry the same tail, or two builds of one profile would differ.
        rng = np.random.default_rng(7)
        docs = [rng.integers(32, 16_384, size=int(n)).tolist() for n in rng.integers(1, 6_000, size=300)]
        length, bos, eos = 2048, 1, 2
        buffer: list[int] = []
        expected = []
        for ids in docs:
            buffer.extend([bos, *ids, eos])
            while len(buffer) >= length:
                expected.append(buffer[:length])
                del buffer[:length]
        packer = Packer(length, bos, eos, np.uint16)
        rows = [row for ids in docs for row in packer.add(ids)]
        self.assertEqual(len(rows), len(expected))
        for got, want in zip(rows, expected):
            np.testing.assert_array_equal(got, np.asarray(want, dtype=np.uint16))
        self.assertEqual(packer.pending_len, len(buffer))


class SelectionTests(unittest.TestCase):
    def test_top_tier_first_then_uniform_draw(self) -> None:
        tiers = np.array([3, 5, 4, 5, 3, 4], dtype=np.uint8)
        draw = np.array([0.1, 0.9, 0.5, 0.2, 0.05, 0.3])
        candidates = np.array([True, True, True, True, True, False])
        order = priority_order(candidates, tiers, draw)
        self.assertEqual(order.tolist(), [3, 1, 2, 4, 0])

    def test_prefix_stops_at_the_budget(self) -> None:
        order = np.array([3, 1, 2, 4, 0])
        tokens = np.full(6, 10.0)
        self.assertEqual(take_prefix(order, tokens, 25).tolist(), [3, 1, 2])
        self.assertEqual(take_prefix(order, tokens, 30).tolist(), [3, 1, 2])
        self.assertEqual(take_prefix(order, tokens, 0).tolist(), [])
        self.assertEqual(take_prefix(order, tokens, 1e9).tolist(), [3, 1, 2, 4, 0])

    def test_validation_and_selection_draws_are_independent(self) -> None:
        hashes = np.random.default_rng(0).integers(0, 2**63, size=200_000, dtype=np.int64).astype(np.uint64)
        held = unit_interval(hashes, VALIDATION_SALT)
        rank = unit_interval(hashes, SELECTION_SALT)
        np.testing.assert_array_equal(held, unit_interval(hashes, VALIDATION_SALT))
        self.assertLess(abs(float(held.mean()) - 0.5), 0.01)
        self.assertLess(abs(float(np.corrcoef(held, rank)[0, 1])), 0.01)


class DecontaminationTests(unittest.TestCase):
    def test_wikitext_titles_match_wikipedia_titles(self) -> None:
        pairs = [
            ("M @-@ 82 ( Michigan highway )", "M-82 (Michigan highway)"),
            ("Meridian , Mississippi", "Meridian, Mississippi"),
            ("2011 � 12 Michigan Wolverines men 's basketball team",
             "2011–12 Michigan Wolverines men's basketball team"),
        ]
        for wikitext, wikipedia in pairs:
            self.assertEqual(title_key(wikitext), title_key(wikipedia))
        self.assertNotEqual(title_key("Du Fu"), title_key("Du Mu"))


class P138mProfileTests(unittest.TestCase):
    def test_profile_weights_and_budget(self) -> None:
        mix = yaml.safe_load((ROOT / "configs/m2_train/corpus_mix_v2.yaml").read_text(encoding="utf-8"))
        profile = mix["profiles"]["p138m"]
        self.assertAlmostEqual(sum(profile["weights"].values()), 1.0, places=9)
        self.assertEqual(profile["target_total_tokens"], 50 * 138_446_080)
        component_ids = {c["id"] for c in mix["components"]}
        self.assertLessEqual(set(profile["weights"]), component_ids)
        self.assertNotIn("reasoning_openr1", profile["weights"])


if __name__ == "__main__":
    unittest.main()
