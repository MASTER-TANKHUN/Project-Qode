"""Pre-pilot safety, accounting, lineage, and synthetic dry-run tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.m17_pilot import (
    AuditSampler,
    DiskBackedBudgetSelector,
    EXACT_PILOT_RAW_BYTES,
    EXPECTED_CATEGORY_BYTES,
    ProvenanceLedger,
    load_pilot_config,
    load_pilot_storage,
    preflight_pilot,
    run_local_dry_run,
    sha256_file,
)
from data_pipeline.contamination import ProtectedEvalRegistry
from data_pipeline.schema_v2 import M17Record
from data_pipeline.m17_synthetic import (
    CONTAMINATION_SCAN_ORDER,
    generate_fixture,
    implementation_sha256,
    template_hashes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "m17_pilot_16gb.yaml"
STORAGE_CONFIG = ROOT / "configs" / "local" / "m17_pilot_windows.yaml"


def fixture_record(document_id: str, content: str, *, repository_id: str | None = None) -> M17Record:
    return M17Record(
        document_id=document_id,
        record_type="source_code" if repository_id else "natural_text",
        source_dataset="budget-fixture",
        source_family="budget-family",
        source_revision="sha256:budget-r1",
        domain="code" if repository_id else "language",
        subdomain="source" if repository_id else "english_web",
        content=content,
        language="en",
        repository_id=repository_id,
        provenance_chain=["budget-fixture"],
    )


class M17PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.temp.name)
        cls.work = root / "work"
        cls.reports = root / "reports"
        cls.config = load_pilot_config(CONFIG)
        cls.summary = run_local_dry_run(
            cls.config,
            work_dir=cls.work,
            report_dir=cls.reports,
            keep_workdir=True,
        )
        cls.report = json.loads((cls.reports / "pilot_report.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_exact_frozen_budget_and_categories(self) -> None:
        self.assertEqual(self.config.target_raw_bytes, EXACT_PILOT_RAW_BYTES)
        totals: dict[str, int] = {}
        for source in self.config.sources:
            category = str(source.raw["category"])
            totals[category] = totals.get(category, 0) + source.target_raw_bytes
        self.assertEqual(totals, EXPECTED_CATEGORY_BYTES)
        self.assertEqual(len(self.config.sources), 34)
        self.assertFalse(self.config.raw["automatic_cross_source_borrowing"])
        self.assertFalse(self.config.raw["truncate_records_to_budget"])

    def test_preflight_is_no_download_and_fail_closed(self) -> None:
        preflight = preflight_pilot(
            self.config,
            max_raw_bytes=EXACT_PILOT_RAW_BYTES,
            work_dir=self.work,
            allow_download=False,
        )
        self.assertFalse(preflight["download_requested"])
        self.assertFalse(preflight["download_default"])
        # Readiness is machine-local: this test may run on a host without the
        # frozen pilot's required free space.  Source/policy readiness is the
        # semantic assertion; resource readiness remains fail-closed.
        self.assertEqual(
            preflight["ready_for_real_acquisition"],
            not preflight["resource_blockers"],
        )
        self.assertFalse(preflight["source_blockers"])
        self.assertFalse(preflight["policy_blockers"])
        if preflight["resource_blockers"]:
            with self.assertRaisesRegex(RuntimeError, "unresolved pre-pilot"):
                preflight_pilot(
                    self.config,
                    max_raw_bytes=EXACT_PILOT_RAW_BYTES,
                    work_dir=self.work,
                    allow_download=True,
                )

    def test_machine_storage_roles_use_f_hot_d_bulk_and_not_c(self) -> None:
        storage = load_pilot_storage(STORAGE_CONFIG)
        self.assertEqual(storage.hot_work_dir.drive.upper(), "F:")
        self.assertEqual(storage.report_dir.drive.upper(), "F:")
        self.assertEqual(storage.cache_dir.drive.upper(), "D:")
        self.assertEqual(storage.download_dir.drive.upper(), "D:")
        selected = {
            path.drive.upper() for path in (
                storage.hot_work_dir, storage.report_dir,
                storage.cache_dir, storage.download_dir,
            )
        }
        self.assertNotIn("C:", selected)
        self.assertTrue(all(
            Path(storage.environment[name]).drive.upper() == "D:"
            for name in ("HF_HOME", "HF_DATASETS_CACHE", "HUGGINGFACE_HUB_CACHE")
        ))
        self.assertTrue(all(
            Path(storage.environment[name]).drive.upper() == "F:"
            for name in ("TEMP", "TMP")
        ))

    def test_machine_storage_real_no_download_preflight_passes(self) -> None:
        storage = load_pilot_storage(STORAGE_CONFIG)
        preflight = preflight_pilot(
            self.config,
            max_raw_bytes=EXACT_PILOT_RAW_BYTES,
            work_dir=storage.hot_work_dir,
            allow_download=False,
            storage=storage,
        )
        self.assertTrue(preflight["disk_guard_pass"])
        self.assertEqual(preflight["storage"]["hot_work"]["drive"], "F:")
        self.assertEqual(preflight["storage"]["bulk_cache"]["drive"], "D:")

    @staticmethod
    def _usage_with_low_drive(low_drive: str):
        def fake(path):
            drive = Path(path).drive.upper()
            free = 1 if drive == low_drive else 500_000_000_000
            return SimpleNamespace(total=1_000_000_000_000, used=0, free=free)
        return fake

    def test_storage_preflight_fails_closed_for_low_hot_space(self) -> None:
        storage = load_pilot_storage(STORAGE_CONFIG)
        with mock.patch(
            "data_pipeline.m17_pilot.shutil.disk_usage",
            side_effect=self._usage_with_low_drive("F:"),
        ):
            preflight = preflight_pilot(
                self.config,
                max_raw_bytes=EXACT_PILOT_RAW_BYTES,
                work_dir=storage.hot_work_dir,
                allow_download=False,
                storage=storage,
            )
        self.assertFalse(preflight["disk_guard_pass"])
        self.assertTrue(any("hot_work" in row for row in preflight["resource_blockers"]))

    def test_storage_preflight_fails_closed_for_low_bulk_space(self) -> None:
        storage = load_pilot_storage(STORAGE_CONFIG)
        with mock.patch(
            "data_pipeline.m17_pilot.shutil.disk_usage",
            side_effect=self._usage_with_low_drive("D:"),
        ):
            preflight = preflight_pilot(
                self.config,
                max_raw_bytes=EXACT_PILOT_RAW_BYTES,
                work_dir=storage.hot_work_dir,
                allow_download=False,
                storage=storage,
            )
        self.assertFalse(preflight["disk_guard_pass"])
        self.assertTrue(any("bulk_cache" in row for row in preflight["resource_blockers"]))

    def test_storage_preflight_rejects_c_for_large_paths(self) -> None:
        storage = load_pilot_storage(STORAGE_CONFIG)
        unsafe = type(storage)(
            path=storage.path,
            hot_work_dir=ROOT / "data" / "processed" / "unsafe-hot",
            report_dir=ROOT / "results" / "unsafe-reports",
            cache_dir=ROOT / "data" / "raw" / "unsafe-cache",
            download_dir=ROOT / "data" / "raw" / "unsafe-downloads",
            source_archive_dir=ROOT / "data" / "raw" / "unsafe-archives",
            expected_hot_drive=storage.expected_hot_drive,
            expected_bulk_drive=storage.expected_bulk_drive,
            environment=storage.environment,
        )
        preflight = preflight_pilot(
            self.config,
            max_raw_bytes=EXACT_PILOT_RAW_BYTES,
            work_dir=unsafe.hot_work_dir,
            allow_download=False,
            storage=unsafe,
        )
        self.assertFalse(preflight["disk_guard_pass"])
        self.assertTrue(any("forbidden drive" in row for row in preflight["resource_blockers"]))

    def test_budget_selector_never_truncates_and_is_order_independent(self) -> None:
        rows = [
            fixture_record("a", "a" * 20),
            fixture_record("b", "b" * 30),
            fixture_record("oversize", "x" * 51),
        ]
        selected_orders: list[list[str]] = []
        for index, order in enumerate((rows, list(reversed(rows)))):
            selector = DiskBackedBudgetSelector(
                Path(self.temp.name) / f"selector-{index}.sqlite", seed=7
            )
            candidate_bytes, candidate_records = selector.stage(
                "source", order, sampling_unit="record"
            )
            result = selector.select(
                "source", target_raw_bytes=50,
                candidate_raw_bytes=candidate_bytes,
                candidate_records=candidate_records,
            )
            selected_orders.append(sorted(row.document_id for row in selector.iter_selected("source")))
            self.assertEqual(result.sampled_raw_bytes, 50)
            selector.close()
        self.assertEqual(selected_orders, [["a", "b"], ["a", "b"]])

    def test_repository_selection_retains_complete_group(self) -> None:
        selector = DiskBackedBudgetSelector(
            Path(self.temp.name) / "repo-selector.sqlite", seed=11
        )
        rows = [
            fixture_record("r1-a", "a" * 20, repository_id="repo-1"),
            fixture_record("r1-b", "b" * 20, repository_id="repo-1"),
            fixture_record("r2", "c" * 30, repository_id="repo-2"),
        ]
        candidate_bytes, candidate_records = selector.stage(
            "repo-source", rows, sampling_unit="repository_group"
        )
        result = selector.select(
            "repo-source", target_raw_bytes=40,
            candidate_raw_bytes=candidate_bytes,
            candidate_records=candidate_records,
        )
        selected = list(selector.iter_selected("repo-source"))
        selected_repositories = {row.repository_id for row in selected}
        self.assertEqual(len(selected_repositories), 1)
        if selected_repositories == {"repo-1"}:
            self.assertEqual(result.sampled_raw_bytes, 40)
            self.assertEqual(len(selected), 2)
        else:
            self.assertEqual(selected_repositories, {"repo-2"})
            self.assertEqual(result.sampled_raw_bytes, 30)
            self.assertEqual(len(selected), 1)
        selector.close()

    def test_provenance_ledger_supports_removal_and_invalidation(self) -> None:
        path = Path(self.temp.name) / "lineage.sqlite"
        ledger = ProvenanceLedger(path)
        ledger.start_run("run", "e" * 40, "t" * 64, "r" * 64, "2026-08-09T00:00:00Z")
        request_id = ledger.add_removal_request(
            "2026-08-09T00:00:00Z", "source_url", "https://example.test/item",
            "source withdrawal", invalidated_revision="old-revision",
            reprocessing_reason="remove and rebuild affected tranche",
        )
        self.assertGreater(request_id, 0)
        row = ledger.conn.execute(
            "SELECT selector_type,invalidated_revision,reprocessing_reason "
            "FROM removal_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        self.assertEqual(row, (
            "source_url", "old-revision", "remove and rebuild affected tranche"
        ))
        ledger.close()

    def test_dry_run_ledger_has_frozen_lineage_and_invalidation_indexes(self) -> None:
        ledger = ProvenanceLedger(self.work / "provenance.sqlite")
        columns = {
            row[1] for row in ledger.conn.execute("PRAGMA table_info(records)")
        }
        self.assertTrue({
            "source_family", "immutable_revision", "acquisition_url",
            "artifact_checksum", "acquired_at_utc", "policy_status",
            "rights_snapshot_sha", "protected_registry_sha",
            "engineering_freeze_sha", "tokenizer_sha",
        }.issubset(columns))
        matches = ledger.records_for_invalidation("source", "fixture_primary")
        self.assertTrue(matches)
        self.assertTrue(ledger.records_for_invalidation("revision", "sha256:fixture-primary-r1"))
        self.assertTrue(ledger.records_for_invalidation("record", "thai"))
        ledger.close()

    def test_complete_synthetic_dry_run(self) -> None:
        self.assertEqual(self.summary["status"], "PASS")
        self.assertEqual(len(self.summary["fixtures"]), 16)
        self.assertTrue(all(self.summary["fixtures"].values()))
        self.assertEqual(self.summary["pipeline_mode"], "measurement")
        self.assertEqual(self.summary["network_bytes"], 0)
        self.assertFalse(self.summary["real_pilot_run"])

    def test_audit_sampler_tie_and_same_workdir_rerun_are_safe(self) -> None:
        sampler = AuditSampler(accepted_limit=2, rejected_limit=2, code_limit=2)
        record = fixture_record("same-id", "same content")
        sampler.observe(record)
        sampler.observe(record)
        output = Path(self.temp.name) / "audit-tie.jsonl"
        self.assertEqual(sampler.write(output), 2)

        repeated = run_local_dry_run(
            self.config,
            work_dir=self.work,
            report_dir=self.reports,
            keep_workdir=True,
        )
        self.assertEqual(repeated["status"], "PASS")
        self.assertTrue(all(repeated["fixtures"].values()))

    def test_report_has_mandatory_measurement_families(self) -> None:
        required = {
            "volume_yield", "rejections", "dedup", "thai", "english_text",
            "code", "repository", "test_repair", "contamination", "resources",
            "lsh", "mixture", "audit",
        }
        self.assertTrue(required.issubset(self.report))
        lsh = self.report["lsh"]
        self.assertTrue({
            "eligible_population", "candidate_pairs", "candidates_per_record",
            "bucket_count", "peak_bucket", "verified_match_rate",
            "candidate_truncated", "false_negative_audit_sample",
        }.issubset(lsh))

    def test_audit_manifests_are_metadata_only(self) -> None:
        rows = [
            json.loads(line)
            for line in (self.reports / "audit_samples.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn("content", row)
            self.assertNotIn("text", row)
            self.assertNotIn("code", row)

    def test_current_code_source_manifest_is_disjoint_from_repair_slice(self) -> None:
        sources = {source.id: source.raw for source in self.config.sources}
        current = sources["code_project_codenet_source_manifest"]
        # This is the authoritative allocation-row spelling.  The similarly
        # named ``disjoint_from`` field belongs only to historical provenance
        # metadata and must not silently become a freeze-gate dependency.
        self.assertEqual(
            current["disjoint_from_source"],
            "repair_project_codenet",
        )
        self.assertNotIn("disjoint_from", current)
        self.assertEqual(sources["repo_tests"]["exclusive_file_role"], "test")
        self.assertEqual(sources["repo_docs"]["exclusive_file_role"], "documentation")
        self.assertEqual(sources["repo_config_build_ci"]["exclusive_file_role"], "config_build")

    def test_source_resolution_counts_and_ready_rows_are_immutable(self) -> None:
        ready = [source for source in self.config.sources if source.acquisition_ready]
        blocked = [source for source in self.config.sources if not source.acquisition_ready]
        self.assertEqual((len(ready), len(blocked)), (34, 0))
        self.assertEqual([source.id for source in blocked], [])
        unresolved_markers = {"", "UNKNOWN", "TBD", "CURRENT", "VARIOUS"}
        for source in ready:
            revision = str(source.raw.get("immutable_revision") or "").upper()
            self.assertNotIn(revision, unresolved_markers)
            self.assertFalse(revision.startswith("PIN_"))
            self.assertTrue(source.raw.get("acquisition_locator"))
            self.assertTrue(source.raw.get("measurement_allowed"))

        sources = {source.id: source.raw for source in self.config.sources}
        self.assertEqual(
            sources["change_commitpack_replacement"]["exclude_event_identities_from"],
            "change_commitpack",
        )
        self.assertEqual(
            sources["repair_synthetic_code_mutation_repair"]["generation_namespace"],
            "repair_r2e_replacement_v1",
        )
        self.assertEqual(
            sources["repair_swe_gym"]["cross_source_yield_disposition"],
            "measure_in_staged_real_pilot_and_report_shortfall_without_automatic_borrowing",
        )

    def test_regenerated_freeze_has_no_retired_stack_blocker(self) -> None:
        freeze = json.loads(
            (ROOT / "results/m17_pre_pilot_freeze.json").read_text(encoding="utf-8")
        )
        self.assertEqual(freeze["status"], "PRE-PILOT READY = YES")
        self.assertEqual(freeze["gates"]["P5"]["status"], "PASS")
        self.assertEqual(freeze["source_resolution"]["ready_count"], 34)
        self.assertEqual(freeze["source_resolution"]["blocked_count"], 0)
        self.assertEqual(freeze["protected_eval"]["fail_closed_identity_or_content_family_count"], 27)
        self.assertEqual(freeze["protected_eval"]["benchmark_family_count"], 27)
        self.assertNotIn("code_stack_v2_source", freeze["unresolved_blockers"])
        self.assertNotIn(
            "none_stack_v2_is_optional_under_corrected_plan",
            freeze["remaining_blocker_classification"]["user_action_required"],
        )

    def test_protected_release_registry_is_identity_frozen_and_temporal_scoped(self) -> None:
        yaml = __import__("yaml")
        release = yaml.safe_load(
            (ROOT / "configs/m17_protected_eval_releases.yaml").read_text(encoding="utf-8")
        )
        freeze = yaml.safe_load(
            (ROOT / "configs/m17_pilot_protected_eval_freeze.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(release["family_count"], 27)
        self.assertEqual(len(release["families"]), 27)
        self.assertEqual(len({row["name"] for row in release["families"]}), 27)
        self.assertEqual(freeze["fingerprint_counts"]["source_identity"], 48)
        self.assertEqual(freeze["base_fingerprint_counts"]["exact_hash"], 1_267_502)
        self.assertEqual(freeze["base_fingerprint_counts"]["normalized_hash"], 5_962_968)
        self.assertEqual(freeze["base_fingerprint_counts"]["repository_problem_identity"], 227_828)
        self.assertEqual(freeze["fingerprint_counts"]["exact_hash"], 20_242_912)
        self.assertEqual(freeze["fingerprint_counts"]["normalized_hash"], 52_261_538)
        self.assertEqual(freeze["fingerprint_counts"]["repository_problem_identity"], 243_374)
        self.assertEqual(freeze["content_fingerprint_family_count"], 20)
        self.assertEqual(freeze["fail_closed_identity_or_content_family_count"], 27)
        self.assertEqual(freeze["identity_safe_without_content_fingerprint_family_count"], 7)
        self.assertEqual(freeze["unresolved_family_count"], 0)
        self.assertEqual(freeze["unresolved_family_classification"]["engineering_or_metadata_defect"], [])
        self.assertEqual(freeze["fingerprint_counts"]["temporal_scope"], 1)
        self.assertTrue(freeze["ready_for_acquisition"])
        nq_audit = json.loads(
            (ROOT / freeze["naturalquestions_access_audit_path"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            sha256_file(ROOT / freeze["naturalquestions_access_audit_path"]),
            freeze["naturalquestions_access_audit_sha256"],
        )
        self.assertEqual(nq_audit["gate_disposition"], "PASS")
        self.assertFalse(nq_audit["substitute_or_mirror_used"])

        registry = ProtectedEvalRegistry.from_yaml(
            ROOT / "configs/protected_eval_registry.yaml"
        )
        self.assertEqual(len(registry.exact_blooms), 20)
        self.assertEqual(len(registry.normalized_blooms), 20)
        manifest = json.loads(
            (ROOT / "configs/m17_protected_eval_fingerprint_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        sidecar = ROOT / manifest["sidecar_path"]
        self.assertEqual(manifest["family_count"], 13)
        self.assertEqual(manifest["sidecar_format"], "protected-eval-bloom-v1")
        self.assertEqual(sha256_file(sidecar), manifest["sidecar_sha256"])
        self.assertFalse(manifest["payload_text_committed"])
        math_manifest = json.loads(
            (ROOT / "configs/m17_protected_eval_fingerprint_manifest.math.json").read_text(
                encoding="utf-8"
            )
        )
        math_sidecar = ROOT / math_manifest["sidecar_path"]
        self.assertEqual(math_manifest["family_count"], 1)
        self.assertEqual(math_manifest["families"]["MATH"]["records"], 12_500)
        self.assertEqual(sha256_file(math_sidecar), math_manifest["sidecar_sha256"])
        self.assertFalse(math_manifest["payload_text_committed"])
        nq_manifest = json.loads(
            (ROOT / "configs/m17_protected_eval_fingerprint_manifest.naturalquestions.json").read_text(
                encoding="utf-8"
            )
        )
        nq_sidecar = ROOT / nq_manifest["sidecar_path"]
        self.assertEqual(nq_manifest["counts"]["records"], 307_373)
        self.assertEqual(nq_manifest["verification"]["known_positive_false_negatives"], 0)
        self.assertEqual(sha256_file(nq_sidecar), nq_manifest["sidecar_sha256"])
        self.assertFalse(nq_manifest["payload_text_committed"])
        unrelated = fixture_record("late-unrelated", "unrelated late source")
        unrelated.source_timestamp = "2026-08-10T00:00:00Z"
        relevant = fixture_record("late-lcb", "live coding benchmark source")
        relevant.source_dataset = "livecodebench"
        relevant.source_timestamp = "2026-08-10T00:00:00Z"
        self.assertFalse(any(
            match.match_type == "temporal" for match in registry.check(unrelated)
        ))
        self.assertTrue(any(
            match.match_type == "temporal" for match in registry.check(relevant)
        ))

    def test_synthetic_generation_freeze_is_deterministic_and_verified(self) -> None:
        freeze = __import__("yaml").safe_load(
            (ROOT / "configs/m17_pilot_synthetic_freeze.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(freeze["generator_implementation_sha256"], implementation_sha256())
        self.assertEqual(tuple(freeze["contamination_scan_order"]), CONTAMINATION_SCAN_ORDER)
        rows = {
            "wikidata_derived": {"seed_id": "Q1", "entity_id": "Q1", "label_th": "จักรวาล", "label_en": "universe", "description_th": "ผลรวมของอวกาศและเวลา"},
            "grounded_bilingual": {"seed_id": "edu-1", "source_id": "wiki:1", "title_th": "แรงโน้มถ่วง", "text_th": "แรงดึงดูดระหว่างมวล", "text_en": "Attraction between masses."},
            "verified_math": {"seed_id": "math-1", "a": 7, "b": 8, "c": 3},
            "code_mutation_repair": {"seed_id": "code-1", "function": "add", "left": "a", "right": "b"},
        }
        for kind, seed_record in rows.items():
            with self.subTest(kind=kind):
                first = generate_fixture(kind, seed_record, seed_revision="fixture-r1")
                second = generate_fixture(kind, seed_record, seed_revision="fixture-r1")
                self.assertEqual(first, second)
                self.assertTrue(first["verification"]["passed"])
                self.assertEqual(
                    freeze["tranches"][kind]["prompt_template_sha256"],
                    template_hashes()[kind],
                )


if __name__ == "__main__":
    unittest.main()
