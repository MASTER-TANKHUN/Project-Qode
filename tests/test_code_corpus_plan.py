"""Structural tests for the corrected Stack-v2-independent corpus plan."""

from __future__ import annotations

import subprocess
import sys
import unittest
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class CorrectedCorpusPlanTests(unittest.TestCase):
    def test_physical_accounting_and_logical_zero_bytes(self) -> None:
        plan = yaml.safe_load((ROOT / "configs/code_corpus_acquisition.yaml").read_text())
        sources = yaml.safe_load((ROOT / "configs/code_corpus_sources.yaml").read_text())
        self.assertEqual(plan["targets"]["unique_admitted_bytes"], 2_700_000_000)
        self.assertEqual(sum(row["target_admitted_bytes"] for row in sources["sources"]), 2_700_000_000)
        self.assertEqual(sum(row["target_admitted_bytes"] for row in sources["derived_channels"]), 0)
        self.assertEqual(plan["targets"]["logical_channels_physical_bytes"], 0)

    def test_stack_is_optional_and_tokenizer_deferred(self) -> None:
        plan = yaml.safe_load((ROOT / "configs/code_corpus_acquisition.yaml").read_text())
        self.assertEqual(plan["stack_v2_dependency"], "none")
        self.assertEqual(plan["targets"]["token_count"], "MEASURE_WITH_FROZEN_TOKENIZER")

    def test_dry_run_is_network_free_and_metadata_fails_closed(self) -> None:
        dry = subprocess.run([sys.executable, "scripts/validate_code_corpus_plan.py", "--stage", "dry-run"], cwd=ROOT, capture_output=True, text=True)
        meta = subprocess.run([sys.executable, "scripts/validate_code_corpus_plan.py", "--stage", "metadata-verification"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0)
        self.assertEqual(meta.returncode, 1)
        self.assertIn("unresolved source metadata", meta.stdout)

    def test_retired_stack_allocation_is_not_an_active_lock_blocker(self) -> None:
        path = ROOT / "results/m17_code_corpus_preflight_blocker_audit.json"
        audit = json.loads(path.read_text(encoding="utf-8"))
        lock = json.loads(
            (ROOT / "locks/code_corpus_source_lock.json").read_text(encoding="utf-8")
        )
        self.assertEqual(audit["status"], "RETIRED_STALE_ALLOCATION")
        self.assertEqual(audit["allocation_id"], "code_stack_v2_source")
        self.assertEqual(
            audit["replacement_allocation_id"],
            "code_project_codenet_source_manifest",
        )
        self.assertEqual(audit["target_raw_bytes"], 2_700_000_000)
        self.assertEqual(audit["network_payload_bytes_fetched_by_this_audit"], 0)
        self.assertEqual(audit["locked_source_count"], 0)
        self.assertEqual(
            audit["unresolved_source_ids"],
            [row["id"] for row in lock["sources"] if row["status"] == "unresolved"],
        )
        self.assertEqual(
            hashlib.sha256(
                (ROOT / "CODE_CORPUS_ACQUISITION_FINAL_CORRECTED.md").read_bytes()
            ).hexdigest(),
            audit["plan_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
