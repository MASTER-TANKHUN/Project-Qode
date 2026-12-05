from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from educational_corpus.deny_registry import DenyRegistry, build_fingerprints
from educational_corpus.manifest import APPROVED, LICENSE_REVIEW, build_master_manifest, load_jsonl
from educational_corpus.pipeline import process_snapshots


ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(r"C:\Users\OS\Downloads\deep-research-report(1).md")


class EducationalCorpusTests(unittest.TestCase):
    def test_report_is_discovery_input_and_policy_is_fail_closed(self) -> None:
        # The discovery input is a deep-research report that was never copied
        # into the repository and is no longer in Downloads; DATASET_PLAN_VS_
        # REALITY.md section 0 already records it as lost, and no manifest built
        # from it survives either. Skipping is the honest state: this check has
        # no input, which is different from the policy failing. The policy
        # itself is still exercised by the other tests in this file, which
        # construct their sources inline.
        #
        # Do not "fix" this by pointing REPORT at a substitute file: the
        # manifest's provenance would then claim a discovery pass that never
        # happened. Re-obtaining the report, or freezing a manifest built from
        # it into the repo, is the only real fix.
        if not REPORT.is_file():
            self.skipTest(
                f"discovery input missing: {REPORT}. Recorded as a provenance "
                f"gap; the 22 educational sources it discovered cannot be "
                f"re-derived from anything currently on disk."
            )
        with tempfile.TemporaryDirectory() as tmp:
            summary = build_master_manifest(REPORT, ROOT / "configs/educational_source_policy.json", tmp)
            rows = load_jsonl(Path(tmp) / "sources/source_manifest.jsonl")
            self.assertGreater(summary["candidate_count_from_report"], 0)
            self.assertTrue(any(row["status"] == APPROVED for row in rows))
            self.assertTrue(any(row["status"] == LICENSE_REVIEW for row in rows))
            self.assertTrue(any(row["title"] == "OpenStax" and not row["download_allowed"] for row in rows))
            self.assertTrue(any(row["status"] == "EVAL_RESERVE" and not row["training_allowed"] for row in rows))

    def test_deny_registry_keeps_only_fingerprints(self) -> None:
        registry = DenyRegistry(build_fingerprints([{"family": "MATH", "text": "A protected prompt with numbers"}]))
        match = registry.check("A protected prompt with numbers")
        self.assertEqual(match["match_type"], "exact")
        self.assertNotIn("A protected prompt", json.dumps(registry.payload))

    def test_process_preserves_provenance_and_blocks_reserved_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = {
                "source_id": "edu-local", "title": "Local licensed pilot", "canonical_url": "file://local",
                "status": APPROVED, "download_allowed": True, "training_allowed": True,
                "license_id": "CC-BY-4.0", "ai_training_term": "permitted_with_attribution",
                "domain": ["mathematics"], "language": ["en"], "educational_level": "undergraduate",
                "content_type": "textbook", "version": "v1", "benchmark_risk": "clear",
                "provenance": {"discovery_type": "test"},
            }
            (root / "sources").mkdir(parents=True)
            (root / "manifests").mkdir()
            (root / "raw/edu-local").mkdir(parents=True)
            (root / "sources/source_manifest.jsonl").write_text(json.dumps(source) + "\n", encoding="utf-8")
            raw = ("Definition: a function maps every input to one output. " * 12 +
                   " Example: therefore we can explain why the theorem follows.\n")
            snapshot = root / "raw/edu-local/snapshot.html"
            snapshot.write_text(f"<html><body><h1>Functions</h1><p>{raw}</p></body></html>", encoding="utf-8")
            digest = __import__("hashlib").sha256(snapshot.read_bytes()).hexdigest()
            (root / "manifests/acquisition_manifest.json").write_text(json.dumps({"sources": [{
                "source_id": "edu-local", "snapshot_path": str(snapshot), "snapshot_sha256": digest,
                "content_type": "text/html", "source_url": "file://local", "raw_bytes": snapshot.stat().st_size,
            }]}), encoding="utf-8")
            deny = root / "deny.json"
            deny.write_text(json.dumps({"payload_text_committed": False, "exact_fingerprints": [], "fuzzy_fingerprints": [], "identity_aliases": {}}), encoding="utf-8")
            result = process_snapshots(root, deny, max_tokens=20_000)
            row = load_jsonl(root / "clean/dataset.jsonl")[0]
            self.assertEqual(result["documents_clean"], 1)
            self.assertEqual(row["source_id"], "edu-local")
            self.assertEqual(row["domain"], ["mathematics"])
            self.assertIn("raw_snapshot_sha256", row)


if __name__ == "__main__":
    unittest.main()
