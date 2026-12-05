"""Focused M1.7 engineering-adaptation fixtures; no external downloads."""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.contamination import CHECK_ORDER, ProtectedEvalRegistry, RegistryGate
from data_pipeline.fim import FimConfig, fim_mode_for_document, make_fim_for_record, should_apply_fim
from data_pipeline.license_policy import LicenseEvidence, LicenseResolver, apply_license_policy
from data_pipeline.m17_adapters import IterableM17Source, LegacySourceAdapter, record_from_mapping
from data_pipeline.m17_dedup import GlobalDedupConfig, GlobalDedupStore, identity_pairs
from data_pipeline.m17_filters import M17FilterConfig, apply_m17_filters, measure_script_metrics
from data_pipeline.m17_pipeline import M17PipelineConfig, run_m17_pipeline
from data_pipeline.normalization import NormalizationProfile, normalize_code, normalize_math, normalize_text, normalize_record, profile_for_record
from data_pipeline.routing import RouteCounter, classify_primary_route
from data_pipeline.schema import DataRecord, stable_hash
from data_pipeline.schema_v2 import M17Record
from data_pipeline.source_manifest import ManifestValidationError, SourceManifestEntry, load_source_manifest, validate_manifest_data


def thai_text() -> str:
    return "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e21\u0e35\u0e04\u0e27\u0e32\u0e21\u0e2b\u0e21\u0e32\u0e22"


def make_record(doc_id: str, payload: str, **kwargs) -> M17Record:
    return M17Record(
        document_id=doc_id,
        record_type=kwargs.get("record_type", "natural_text"),
        source_dataset=kwargs.get("source_dataset", "fixture"),
        source_family=kwargs.get("source_family", "fixture-family"),
        source_revision="fixture-r1",
        domain=kwargs.get("domain", "language"),
        subdomain=kwargs.get("subdomain", "thai_web"),
        split=kwargs.get("split", "train"),
        rejected=kwargs.get("rejected", False),
        synthetic=kwargs.get("synthetic", False),
        content=kwargs.get("content", payload),
        text=kwargs.get("text"),
        code=kwargs.get("code"),
        language=kwargs.get("language", "th"),
        content_format=kwargs.get("content_format"),
        content_license=kwargs.get("content_license"),
        repository_id=kwargs.get("repository_id"),
        file_path=kwargs.get("file_path"),
        repository_metadata=kwargs.get("repository_metadata"),
        identity_metadata=kwargs.get("identity_metadata", {}),
        extra=kwargs.get("extra", {}),
    )


class M17AdaptationTests(unittest.TestCase):
    def test_pipeline_exact_duplicate_not_resurrected_by_post_dedup_update(self) -> None:
        adapter = IterableM17Source(
            [
                {"document_id": "exact-a", "content": "byte-identical clean content for the pipeline"},
                {"document_id": "exact-b", "content": "byte-identical clean content for the pipeline"},
            ],
            source_dataset="fixture-source",
            source_family="fixture-family",
            source_revision="fixture-r1",
        )
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(
                adapter,
                M17PipelineConfig(work_dir=temp, filter_config=M17FilterConfig(enable_license_gate=False)),
                run_id="exact-resurrection",
            )
            try:
                accepted = list(result.iter_records())
                all_records = list(result.iter_records(include_rejected=True))
                self.assertEqual(result.dedup_stats.exact_duplicates, 1)
                self.assertEqual(result.dedup_stats.unique, 1)
                self.assertEqual(len(accepted), 1)
                self.assertEqual(len(all_records), 2)
                self.assertEqual(sum(record.rejected for record in all_records), 1)
                self.assertEqual(result.routes.primary_route_records, 1)
                duplicate = next(record for record in all_records if record.rejected)
                self.assertEqual(duplicate.dedup_relation, "exact_duplicate")
                self.assertTrue(duplicate.dedup_cluster)
                for record in all_records:
                    record.validate_json_schema()
            finally:
                result.close()

    def test_blocked_high_priority_duplicate_cannot_evict_clean_canonical(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "canonical-eligibility.sqlite") as store:
                clean = make_record("clean-p1", "same admitted content", source_family="clean")
                blocked = make_record(
                    "blocked-p0", "same admitted content", source_family="blocked",
                    split="blocked", rejected=True,
                )
                blocked.rejection_reason = "source_policy_block"
                store.add(clean, source_priority="P1")
                store.add(blocked, source_priority="P0")
                store.finalize()
                self.assertEqual([record.document_id for record in store.iter_records()], ["clean-p1"])
                all_records = list(store.iter_records(include_rejected=True))
                self.assertEqual(sum(not record.rejected for record in all_records), 1)
                self.assertEqual(next(record for record in all_records if not record.rejected).document_id, "clean-p1")

    def test_identity_index_repoints_after_canonical_promotion_and_restart(self) -> None:
        db_path: Path
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "identity-promotion.sqlite"
            with GlobalDedupStore(db_path) as store:
                store.add(make_record("doi-p1", "first distinct paper", identity_metadata={"doi": "10.1234/promote"}), source_priority="P1")
                store.add(make_record("doi-p0", "second distinct paper", identity_metadata={"doi": "10.1234/promote"}), source_priority="P0")
                store.add(make_record("doi-p2", "third distinct paper", identity_metadata={"doi": "10.1234/promote"}), source_priority="P2")
                store.finalize()
                self.assertEqual([record.document_id for record in store.iter_records()], ["doi-p0"])
                row = store.conn.execute(
                    "SELECT r.document_json FROM identity_index i JOIN records r ON r.id=i.record_id WHERE i.identity_kind='doi' AND i.identity_value=?",
                    ("10.1234/promote",),
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(M17Record.from_json(row[0]).document_id, "doi-p0")
                rejected = [record for record in store.iter_records(include_rejected=True) if record.rejected]
                self.assertEqual(len(rejected), 2)
                self.assertTrue(all(record.dedup_relation == "identity_duplicate" for record in rejected))
            with GlobalDedupStore(db_path) as store:
                store.add(make_record("doi-p3", "fourth distinct paper", identity_metadata={"doi": "10.1234/promote"}), source_priority="P2")
                store.finalize()
                self.assertEqual([record.document_id for record in store.iter_records()], ["doi-p0"])
                self.assertEqual(sum(1 for record in store.iter_records(include_rejected=True) if record.rejected), 3)

    def test_schema_v2_thai_record_and_filter(self) -> None:
        record = make_record("thai", thai_text())
        record.validate_json_schema()
        self.assertIsNone(apply_m17_filters(record, M17FilterConfig(enable_license_gate=False)))
        self.assertGreater(record.thai_script_ratio or 0.0, 0.9)

    def test_thai_english_codeswitch_survives_and_english_regression(self) -> None:
        mixed = make_record("mixed", thai_text() + " API documentation and Python code-switch", language="mul")
        self.assertIsNone(apply_m17_filters(mixed, M17FilterConfig(enable_license_gate=False)))
        self.assertGreater(mixed.code_switch_score or 0.0, 0.1)
        english = make_record("english", "This is ordinary English prose with enough information for a quality filter.", language="en", subdomain="english_web")
        self.assertIsNone(apply_m17_filters(english, M17FilterConfig(enable_license_gate=False)))

    def test_wrong_script_noise_and_mojibake(self) -> None:
        wrong = make_record("wrong", "English العربية русский 中文 Ελληνικά العربية", language="en")
        self.assertEqual(apply_m17_filters(wrong, M17FilterConfig(enable_license_gate=False)), "other_script_contamination")
        mojibake = make_record("moji", "This is Ã¢â‚¬â„¢ obvious mojibake content that should be rejected.", language="en")
        self.assertEqual(apply_m17_filters(mojibake, M17FilterConfig(enable_license_gate=False)), "mojibake")

    def test_domain_normalization_profiles_keep_training_semantics(self) -> None:
        text = normalize_text("A\r\n\r\nB\r\n")
        self.assertEqual(text.profile, NormalizationProfile.TEXT)
        self.assertEqual(text.training, "A\n\nB")
        math = normalize_math(r"x + y = z\n\n\frac{a}{b}")
        self.assertIn(r"\frac{a}{b}", math.training)
        code = normalize_code("\ufeffdef f():\r\n    return 'x'\r\n")
        self.assertIn("return 'x'", code.training)
        self.assertNotIn("'x'", code.detection)
        thai = make_record("normalize-thai", thai_text() + "\n\nย่อหน้าที่สอง", language="th")
        thai_result = normalize_record(thai)
        self.assertIn("ภาษาไทย", thai_result.training)
        self.assertIn("\n\n", thai_result.training)
        math_record = make_record("normalize-math", r"E = mc^2 + \frac{a}{b}", record_type="math", domain="knowledge")
        math_result = normalize_record(math_record)
        self.assertIn(r"\frac{a}{b}", math_result.training)
        self.assertEqual(math_record.payload, r"E = mc^2 + \frac{a}{b}")
        non_python = make_record("normalize-rust", "fn main() {\r\n    println!(\"ok\");\r\n}\r\n", record_type="source_code", domain="code", file_path="main.rs")
        rust_result = normalize_record(non_python)
        self.assertEqual(rust_result.training, "fn main() {\n    println!(\"ok\");\n}\n")
        reloaded = M17Record.from_json(non_python.to_json())
        self.assertEqual(normalize_record(reloaded).detection, rust_result.detection)

    def test_code_string_normalization_is_linear_for_large_escaped_triple_string(self) -> None:
        payload = 'exec("""' + (r"\n\t" * 100_000) + '""")'
        started = time.perf_counter()
        result = normalize_code(payload)
        self.assertEqual(result.detection, "exec( <STRING> )")
        self.assertLess(time.perf_counter() - started, 2.0)

    def test_code_string_normalization_preserves_legacy_valid_string_semantics(self) -> None:
        legacy = re.compile(
            r"(?s)(?:'''(?:\\.|[^'])*'''|\"\"\"(?:\\.|[^\"])*\"\"\"|"
            r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")"
        )
        fixtures = (
            "x = 'plain'",
            r'x = "escaped \\" quote"',
            "exec(\"\"\"line one\nline two\"\"\")",
            "exec('''line one\nline two''')",
        )
        for payload in fixtures:
            expected = legacy.sub(" <STRING> ", payload)
            expected = re.sub(r"\s+", " ", expected).strip()
            self.assertEqual(normalize_code(payload).detection, expected)

    def test_legacy_record_roundtrip(self) -> None:
        legacy = DataRecord(source="legacy", repository_id="repo", file_path="f.py", content="def f():\n    return 1\n", license="MIT", language="python", source_type="code")
        modern = M17Record.from_legacy(legacy, source_family="legacy-family", source_revision="legacy-r1")
        restored = modern.to_legacy()
        self.assertEqual(restored.content, legacy.content)
        self.assertEqual(restored.source_type, "code")
        self.assertEqual(restored.license, "MIT")

    def test_legacy_unassigned_split_does_not_become_rejected(self) -> None:
        legacy = DataRecord(source="legacy", repository_id="UNKNOWN", file_path="UNKNOWN", content="ordinary text")
        modern = M17Record.from_legacy(legacy)
        self.assertEqual(modern.split, "unassigned")
        self.assertFalse(modern.rejected)
        restored = modern.to_legacy()
        self.assertIsNone(restored.split)
        self.assertFalse(restored.rejected)

        rejected = DataRecord(
            source="legacy", repository_id="UNKNOWN", file_path="UNKNOWN", content="blocked", rejected=True,
            rejection_reason="fixture_rejection",
        )
        rejected_modern = M17Record.from_legacy(rejected)
        self.assertTrue(rejected_modern.rejected)
        self.assertEqual(rejected_modern.rejection_reason, "fixture_rejection")
        self.assertTrue(rejected_modern.to_legacy().rejected)

        for split in ("train", "validation"):
            legacy_split = DataRecord(
                source="legacy", repository_id="UNKNOWN", file_path="UNKNOWN", content=f"{split} content", split=split,
            )
            round_tripped = M17Record.from_legacy(legacy_split).to_legacy()
            self.assertEqual(round_tripped.split, split)
            self.assertFalse(round_tripped.rejected)

    def test_payload_edges_and_adapter_fallback(self) -> None:
        with self.assertRaises(ValueError):
            M17Record(
                document_id="empty", record_type="natural_text", source_dataset="fixture",
                source_family="fixture", source_revision="r1", content="", text="", code="",
            )
        record = M17Record(
            document_id="text-fallback", record_type="natural_text", source_dataset="fixture",
            source_family="fixture", source_revision="r1", content="", text="real text",
        )
        self.assertEqual(record.payload, "real text")
        code_record = M17Record(
            document_id="code-fallback", record_type="source_code", source_dataset="fixture",
            source_family="fixture", source_revision="r1", domain="code", content="", code="def f():\n    return 1\n",
        )
        self.assertTrue(code_record.payload.startswith("def f"))
        serialized = M17Record.from_json(record.to_json())
        self.assertEqual(serialized.payload, "real text")
        adapted = record_from_mapping(
            {"document_id": "adapter-fallback", "content": "", "text": "real text"},
            source_dataset="fixture",
        )
        self.assertEqual(adapted.payload, "real text")

    def test_academic_profile_is_text_unless_math_is_explicit(self) -> None:
        biology = make_record("biology", "A biology paper with ordinary prose.", record_type="academic", domain="knowledge", subdomain="biology")
        computer_science = make_record("cs", "A computer science paper with ordinary prose.", record_type="academic", domain="knowledge", subdomain="computer_science")
        mathematics = make_record("mathematics", r"x^2 + y^2 = z^2", record_type="academic", domain="knowledge", subdomain="mathematics")
        latex = make_record("latex", r"\\frac{a}{b}", record_type="academic", domain="knowledge", subdomain="physics", content_format="latex")
        code = make_record("academic-code", "def f():\n    return 1\n", record_type="source_code", domain="code", file_path="f.py")
        self.assertEqual(profile_for_record(biology), NormalizationProfile.TEXT)
        self.assertEqual(profile_for_record(computer_science), NormalizationProfile.TEXT)
        self.assertEqual(profile_for_record(mathematics), NormalizationProfile.MATH)
        self.assertEqual(profile_for_record(latex), NormalizationProfile.MATH)
        self.assertEqual(profile_for_record(code), NormalizationProfile.CODE)

    def test_strict_code_license_allow_unknown_and_vendor(self) -> None:
        strict = {
            "repo_license_spdx": "MIT", "nearest_path_license_spdx": "MIT",
            "file_header_license_spdx": "MIT", "source_access_allowed": True,
        }
        allow = make_record("allow", "def f():\n    return 1\n", record_type="source_code", domain="code", language="python", content_license="MIT", file_path="src/f.py", repository_metadata=strict)
        self.assertTrue(apply_license_policy(allow).trainable)
        unknown = make_record("unknown", "def f():\n    return 1\n", record_type="source_code", domain="code", language="python", file_path="src/f.py")
        self.assertEqual(apply_license_policy(unknown).policy, "BLOCK")
        vendor = make_record("vendor", "def f():\n    return 1\n", record_type="source_code", domain="code", language="python", content_license="MIT", file_path="vendor/f.py", repository_metadata={**strict, "is_vendor": True})
        self.assertEqual(apply_license_policy(vendor).policy, "BLOCK")

    def test_license_policy_matrix_is_conjunctive(self) -> None:
        resolver = LicenseResolver()
        for license_name in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"):
            decision = resolver.resolve(LicenseEvidence(
                repo_spdx=license_name, nearest_path_spdx=license_name,
                file_header_spdx=license_name, source_access_allowed=True,
            ), code=True)
            self.assertEqual(decision.policy, "ALLOW", license_name)
        for license_name in ("0BSD", "Zlib", "BSL-1.0", "CC0-1.0"):
            self.assertEqual(resolver.resolve(LicenseEvidence(
                repo_spdx="MIT", nearest_path_spdx="MIT", file_header_spdx=license_name,
                source_access_allowed=True,
            ), code=True).policy, "QUARANTINE")
        for license_name in ("GPL*", "GPL-3.0-only", "AGPL-3.0", "LGPL-2.1", "MPL-2.0", "EPL-2.0", "CDDL-1.0"):
            self.assertEqual(resolver.resolve(LicenseEvidence(
                repo_spdx="MIT", nearest_path_spdx="MIT", file_header_spdx=license_name,
                source_access_allowed=True,
            ), code=True).policy, "QUARANTINE", license_name)
        for license_name in ("NOASSERTION", "custom/source-available", "mixed unresolved"):
            self.assertEqual(resolver.resolve(LicenseEvidence(
                repo_spdx="MIT", nearest_path_spdx="MIT", file_header_spdx=license_name,
                source_access_allowed=True,
            ), code=True).policy, "BLOCK", license_name)
        self.assertEqual(resolver.resolve(LicenseEvidence(repo_spdx="MIT"), code=True).policy, "BLOCK")
        conflict = resolver.resolve(
            LicenseEvidence(repo_spdx="GPL-3.0", nearest_path_spdx="Apache-2.0", file_header_spdx="MIT", source_access_allowed=True), code=True
        )
        self.assertEqual(conflict.policy, "QUARANTINE")
        path_conflict = resolver.resolve(
            LicenseEvidence(repo_spdx="MIT", nearest_path_spdx="GPL-3.0", file_header_spdx="ISC", source_access_allowed=True), code=True
        )
        self.assertEqual(path_conflict.policy, "QUARANTINE")
        access_denied = resolver.resolve(LicenseEvidence(
            repo_spdx="MIT", nearest_path_spdx="MIT", file_header_spdx="MIT",
            source_access_allowed=False,
        ), code=True)
        self.assertEqual(access_denied.policy, "BLOCK")
        absent_header = resolver.resolve(LicenseEvidence(
            repo_spdx="MIT", nearest_path_spdx="Apache-2.0",
            file_header_absence_high_confidence=True, source_access_allowed=True,
        ), code=True)
        self.assertEqual(absent_header.policy, "ALLOW")
        self.assertEqual(resolver.resolve(LicenseEvidence(), code=True).policy, "BLOCK")
        self.assertEqual(resolver.resolve(LicenseEvidence(file_header_spdx="MIT", third_party=True), code=True).policy, "BLOCK")
        self.assertEqual(resolver.resolve(LicenseEvidence(file_header_spdx="MIT", generated=True), code=True).policy, "BLOCK")
        self.assertEqual(resolver.resolve(LicenseEvidence(file_header_spdx="MIT", copied=True), code=True).policy, "BLOCK")
        self.assertEqual(resolver.resolve(LicenseEvidence(file_header_spdx="MIT", minified=True), code=True).policy, "BLOCK")
        record = make_record("license-provenance", "def f():\n    return 1\n", record_type="source_code", domain="code", file_path="src/f.py", repository_metadata={
            "repo_license_spdx": "MIT", "nearest_path_license_spdx": "MIT",
            "file_header_license_spdx": "MIT", "source_access_allowed": True,
        })
        self.assertTrue(apply_license_policy(record).trainable)
        self.assertIsInstance(record.license_provenance, dict)

    def test_manifest_status_enforcement(self) -> None:
        manifest = load_source_manifest(Path(__file__).parents[1] / "configs" / "corpus_sources.yaml")
        self.assertTrue(manifest.get("project_codenet").status_allows_training())
        with self.assertRaises(ManifestValidationError):
            manifest.get("openstax_current").assert_trainable()
        self.assertFalse(manifest.get("fineweb2_thai_reservoir").status_allows_training())

    def test_manifest_status_revision_and_url_readiness(self) -> None:
        approved = SourceManifestEntry({
            "name": "approved", "status": "APPROVED", "version_revision": "sha256:abc",
            "url": "https://example.test/source", "download_mode": "stream", "role": "fixture", "family": "fixture",
        })
        self.assertTrue(approved.acquisition_ready())
        approved.assert_acquisition_ready(purpose="training")

        unresolved = SourceManifestEntry({**approved.raw, "name": "unresolved", "version_revision": "PIN_TO_BE_RESOLVED"})
        with self.assertRaises(ManifestValidationError):
            unresolved.assert_acquisition_ready()
        for marker in ("UNKNOWN", "TBD", "CURRENT", "VARIOUS"):
            unresolved_marker = SourceManifestEntry({**approved.raw, "name": marker.lower(), "version_revision": marker})
            with self.assertRaises(ManifestValidationError):
                unresolved_marker.assert_acquisition_ready()
        review = SourceManifestEntry({**approved.raw, "name": "review", "status": "LICENSE_REVIEW"})
        self.assertTrue(review.acquisition_ready())
        self.assertFalse(review.acquisition_ready(purpose="training"))
        with self.assertRaises(ManifestValidationError):
            review.assert_acquisition_ready(purpose="training")
        review.assert_acquisition_ready(purpose="training", explicit_promotion=True)
        pilot = SourceManifestEntry({**approved.raw, "name": "pilot", "status": "PILOT_ONLY"})
        self.assertTrue(pilot.acquisition_ready(purpose="measurement"))
        self.assertFalse(pilot.acquisition_ready(purpose="training"))
        explicit_but_unresolved = SourceManifestEntry({**pilot.raw, "name": "pilot-pin", "version_revision": "PIN_LATER"})
        with self.assertRaises(ManifestValidationError):
            explicit_but_unresolved.assert_acquisition_ready(purpose="training", explicit_promotion=True)
        blocked = SourceManifestEntry({**approved.raw, "name": "blocked", "status": "BLOCKED", "url": None, "download_mode": "none"})
        self.assertFalse(blocked.readiness().measurement_ready)
        with self.assertRaises(ManifestValidationError):
            blocked.assert_acquisition_ready()

        def manifest_row(url: str | None, status: str = "APPROVED") -> dict:
            return {
                "name": "fixture", "family": "fixture", "version_revision": "sha256:abc", "url": url,
                "role": "fixture", "priority": "P1", "license_policy": "REVIEW", "download_mode": "stream",
                "language_domain": ["en"], "sampling_target": {"routes": []}, "cross_dedup_family": "fixture",
                "benchmark_exclusions": {}, "required_filters": ["fixture_filter"], "metadata_required": [], "status": status,
            }
        with self.assertRaises(ManifestValidationError):
            validate_manifest_data({"schema_version": "1", "sources": [manifest_row(None)]})
        blocked_row = manifest_row(None, "BLOCKED")
        blocked_row["download_mode"] = "none"
        validate_manifest_data({"schema_version": "1", "sources": [blocked_row]})
        with self.assertRaises(ManifestValidationError):
            validate_manifest_data({"schema_version": "1", "sources": [manifest_row("https://a"), manifest_row("https://b")]})
        bad_status = manifest_row("https://a")
        bad_status["status"] = "MAYBE"
        with self.assertRaises(ManifestValidationError):
            validate_manifest_data({"schema_version": "1", "sources": [bad_status]})
        bad_sampling = manifest_row("https://a")
        bad_sampling["sampling_target"] = []
        with self.assertRaises(ManifestValidationError):
            validate_manifest_data({"schema_version": "1", "sources": [bad_sampling]})

    def test_one_record_one_primary_route(self) -> None:
        readme = make_record("readme", "# API documentation\nUsage and examples", record_type="documentation", domain="code", subdomain="english_technical", file_path="README.md")
        self.assertEqual(classify_primary_route(readme).name, "code.docs")
        wiki = make_record("wiki", "Science article with facts", record_type="knowledge_text", domain="knowledge", subdomain="science_explanatory", source_dataset="wikipedia")
        self.assertEqual(classify_primary_route(wiki).domain, "knowledge")
        math = make_record("math", r"x^2 + y^2 = z^2", record_type="math", domain="knowledge", subdomain="academic_papers")
        self.assertEqual(classify_primary_route(math).name, "knowledge.natural_mathematics")

    def test_route_accounting_conserves_one_primary_route_per_record(self) -> None:
        records = [
            make_record("thai-route", thai_text(), language="th"),
            make_record("english-route", "English general prose with stable content.", language="en", subdomain="english_web"),
            make_record("wiki-route", "Science facts", record_type="knowledge_text", domain="knowledge", source_dataset="wikipedia", subdomain="science_explanatory"),
            make_record("biology-route", "Biology paper prose", record_type="academic", domain="knowledge", subdomain="biology"),
            make_record("math-route", r"x^2 + y^2 = z^2", record_type="math", domain="knowledge"),
            make_record("readme-route", "# API\nUsage", record_type="documentation", domain="code", file_path="README.md"),
            make_record("test-route", "def test_ok():\n    assert True\n", record_type="test", domain="code", file_path="tests/test_ok.py"),
            make_record("diff-route", "@@ -1 +1 @@\n-old\n+new", record_type="commit_diff", domain="code", file_path="f.py"),
            make_record("repair-route", "def fix():\n    return True\n", record_type="repair", domain="code", file_path="f.py"),
            make_record("synthetic-text-route", "Verified fact", record_type="synthetic_text", domain="specialized_synthetic", synthetic=True, subdomain="grounded_educational"),
            make_record("synthetic-code-route", "def generated():\n    return 1\n", record_type="synthetic_code", domain="specialized_synthetic", synthetic=True, subdomain="code.synthetic_verified"),
        ]
        counter = RouteCounter()
        for record in records:
            counter.observe_raw(record)
            counter.observe_accepted_pre_dedup(record)
            counter.observe_post_global(record, token_count=3)
        self.assertEqual(counter.primary_route_records, len(records))
        self.assertEqual(sum(counter.post_global_dedup.values()), len(records))
        self.assertEqual(sum(counter.route_assigned_unique_tokens.values()), len(records) * 3)
        self.assertEqual(
            {record.quality_scores["primary_route"] for record in records},
            {classify_primary_route(record).name for record in records},
        )

    def test_cross_source_exact_normalized_and_identity_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "exact.sqlite") as store:
                a = make_record("a", "same content across parent", source_family="parent")
                b = make_record("b", "same content across parent", source_family="derived")
                store.add(a, source_priority="P1")
                store.add(b, source_priority="P0")
                store.finalize()
                self.assertEqual(store.stats.exact_duplicates, 1)
                self.assertEqual([record.document_id for record in store.iter_records()], ["b"])
            with GlobalDedupStore(Path(temp) / "normalized.sqlite") as store:
                a = make_record("a", "line one\r\nline two  ", source_family="a")
                b = make_record("b", "line one\nline two", source_family="b")
                store.add(a)
                store.add(b)
                store.finalize()
                self.assertEqual(store.stats.normalized_duplicates, 1)
            with GlobalDedupStore(Path(temp) / "identity.sqlite") as store:
                a = make_record("a", "paper body one", source_family="paper-a", extra={"doi": "10.1234/fixture"})
                b = make_record("b", "paper body two", source_family="paper-b", extra={"doi": "10.1234/fixture"})
                store.add(a)
                store.add(b)
                store.finalize()
                self.assertEqual(store.stats.identity_duplicates, 1)

            persistent = Path(temp) / "identity-restart.sqlite"
            identity_record = make_record(
                "paper-a", "paper body persisted", source_family="paper-a",
                identity_metadata={"doi": "10.1234/persisted"},
            )
            with GlobalDedupStore(persistent) as store:
                store.add(identity_record)
            restored = M17Record.from_json(identity_record.to_json())
            self.assertIn(("doi", "10.1234/persisted"), identity_pairs(restored))
            with GlobalDedupStore(persistent) as store:
                store.add(make_record("paper-b", "different body persisted", source_family="paper-b", identity_metadata={"doi": "10.1234/persisted"}))
                store.finalize()
                self.assertEqual(store.stats.identity_duplicates, 1)
                self.assertEqual(len(list(store.iter_records())), 1)

    def test_deterministic_near_duplicate_representative(self) -> None:
        body = "\n".join(f"def function_{i}(value): return value + {i}" for i in range(80))
        near = body.replace("return value + 20", "return value + 21")
        with tempfile.TemporaryDirectory() as temp:
            cfg = GlobalDedupConfig(num_perm=32, bands=4, shingle_size=3, min_tokens_for_near_dup=20, jaccard_threshold=0.70)
            with GlobalDedupStore(Path(temp) / "near.sqlite", cfg) as store:
                store.add(make_record("low", body, source_family="low"), source_priority="P1")
                store.add(make_record("high", near, source_family="high"), source_priority="P0")
                store.finalize()
                self.assertGreaterEqual(store.stats.near_duplicates, 1)
                self.assertEqual([record.document_id for record in store.iter_records()], ["high"])

    def test_contamination_exact_match_and_hook_order(self) -> None:
        text = "protected fixture text"
        registry = ProtectedEvalRegistry()
        registry.add_fixture(benchmark="FIXTURE", exact_hashes=[hashlib.sha256(text.encode()).hexdigest()], action="block")
        record = make_record("eval", text)
        gate = RegistryGate(registry)
        for stage in CHECK_ORDER:
            gate.check(record, stage)
        gate.assert_complete()
        self.assertEqual(record.split, "blocked")
        self.assertTrue(record.rejected)
        self.assertTrue(record.benchmark_overlap_flags)
        temporal = make_record("temporal", "dated fixture")
        temporal.source_timestamp = "2026-01-01T00:00:00Z"
        registry.add_fixture(
            benchmark="ROLLING", temporal_cutoff="2025-01-01T00:00:00Z",
            temporal_scopes=["source_dataset:fixture"],
        )
        self.assertTrue(any(match.match_type == "temporal" for match in registry.check(temporal, stage="final")))
        bad_gate = RegistryGate(registry)
        bad_gate.check(record, "final")
        with self.assertRaises(ValueError):
            bad_gate.check(record, "pre_transform")

    def test_registry_normalized_identity_and_temporal_hooks(self) -> None:
        normalized_record = make_record("normalized", "A\r\nprotected normalized text", language="en")
        normalized = normalize_record(normalized_record)
        normalized_registry = ProtectedEvalRegistry()
        normalized_registry.add_fixture(benchmark="NORMALIZED", normalized_hashes=[normalized.normalized_hash])
        self.assertTrue(any(match.match_type == "normalized" for match in normalized_registry.check(normalized_record, stage="pre_transform")))

        identity_registry = ProtectedEvalRegistry()
        identity_registry.add_fixture(benchmark="IDENTITY", identities=["doi:10.1234/protected"])
        identity_record = make_record("identity", "different body", identity_metadata={"doi": "10.1234/protected"})
        self.assertTrue(identity_registry.check(identity_record, stage="final"))

        temporal_registry = ProtectedEvalRegistry()
        temporal_registry.add_fixture(
            benchmark="TEMPORAL", temporal_cutoff="2026-01-01T00:00:00Z",
            temporal_scopes=["source_dataset:fixture"],
        )
        temporal_record = make_record("temporal-hook", "dated text", language="en")
        temporal_record.source_timestamp = "2026-02-01T00:00:00Z"
        self.assertTrue(any(match.match_type == "temporal" for match in temporal_registry.check(temporal_record, stage="final")))

    def test_fim_m17_policy_is_deterministic_and_file_local(self) -> None:
        cfg = FimConfig.m17(min_document_chars=20, min_middle_chars=2, max_middle_fraction=0.5)
        self.assertEqual(cfg.candidate_probability, 0.45)
        expected = [
            (stable_hash(f"fim:{cfg.seed}", f"doc-{i}") % 1_000_000) < cfg.candidate_probability * 1_000_000
            for i in range(1000)
        ]
        decisions = [should_apply_fim(f"doc-{i}", cfg) for i in range(1000)]
        self.assertEqual(decisions, expected)
        self.assertGreater(sum(decisions), 350)
        self.assertLess(sum(decisions), 550)
        selection_digest = hashlib.sha256(bytes(int(value) for value in decisions)).hexdigest()
        self.assertEqual(selection_digest, "eefc6b142111a7b1354340a991c9d429c128c287722f71f2472b028b4f69b686")
        lower = FimConfig.m17(candidate_probability=0.10)
        self.assertNotEqual(decisions, [should_apply_fim(f"doc-{i}", lower) for i in range(1000)])
        legacy = FimConfig()
        self.assertEqual(legacy.policy_version, "m1.0_legacy")
        self.assertEqual(legacy.rate, 0.40)
        self.assertEqual(legacy.candidate_probability, 0.40)
        positional_legacy = FimConfig(0.40, 0.25)
        self.assertEqual(positional_legacy.rate, 0.40)
        self.assertEqual(positional_legacy.spm_fraction, 0.25)
        modes = [fim_mode_for_document(f"doc-{i}", cfg) for i in range(1000)]
        self.assertLess(abs(modes.count("psm") - modes.count("spm")), 100)
        record = make_record("code", "\n".join(f"line_{i} = {i}" for i in range(20)), record_type="source_code", domain="code", language="python", file_path="src/a.py", content_license="MIT", repository_metadata={"file_header_license_spdx": "MIT"})
        example = make_fim_for_record(record, cfg)
        self.assertIsNotNone(example)
        self.assertEqual(example.reconstruct(), record.payload)
        prose = make_record("prose", "\n".join(f"paragraph {i}" for i in range(20)), record_type="natural_text", domain="language", file_path="a.txt")
        self.assertIsNone(make_fim_for_record(prose, cfg))
        issue = make_record("issue", "\n".join(f"discussion {i}" for i in range(20)), record_type="issue_pr_review", domain="code", file_path="issue.txt")
        self.assertIsNone(make_fim_for_record(issue, cfg))

    def test_pipeline_rejection_persists_and_registry_order_is_complete(self) -> None:
        text = "pipeline protected fixture"
        registry = ProtectedEvalRegistry()
        registry.add_fixture(benchmark="PIPE", exact_hashes=[hashlib.sha256(text.encode()).hexdigest()], action="block")
        source = IterableM17Source(
            [{"document_id": "protected", "content": text}], source_dataset="fixture-source",
            source_family="fixture-family", source_revision="fixture-r1",
        )
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(source, M17PipelineConfig(work_dir=temp, protected_registry=registry, filter_config=M17FilterConfig(enable_license_gate=False)), run_id="protected")
            try:
                self.assertEqual(result.registry_events, list(CHECK_ORDER))
                rejected = list(result.iter_records(include_rejected=True))
                self.assertEqual(len(rejected), 1)
                self.assertTrue(rejected[0].rejected)
                self.assertEqual(rejected[0].split, "blocked")
                self.assertIsNone(rejected[0].normalized_hash)
                self.assertEqual(list(result.iter_records()), [])
                self.assertEqual(result.registry_matches, 1)
                self.assertEqual(result.registry_raw_stage_matches, len(CHECK_ORDER))
                self.assertEqual(len(rejected[0].benchmark_overlap_flags), 1)
                self.assertEqual(result.store.validate_integrity()["errors"], 0)
            finally:
                result.close()

    def test_pipeline_registry_rechecks_after_normalization(self) -> None:
        probe = make_record("normalized-probe", "line one\r\nline two with protected normalized form", language="en")
        normalized = normalize_record(probe)
        registry = ProtectedEvalRegistry()
        registry.add_fixture(benchmark="POST_NORMALIZE", normalized_hashes=[normalized.normalized_hash])
        source = IterableM17Source(
            [{"document_id": "normalized-pipeline", "content": probe.payload, "language": "en"}],
            source_dataset="fixture-source", source_family="fixture-family", source_revision="fixture-r1",
        )
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(
                source,
                M17PipelineConfig(
                    work_dir=temp, protected_registry=registry,
                    filter_config=M17FilterConfig(enable_license_gate=False),
                ),
                run_id="normalized-registry",
            )
            try:
                audit = list(result.iter_records(include_rejected=True))
                self.assertEqual(len(audit), 1)
                self.assertTrue(audit[0].rejected)
                self.assertEqual(audit[0].split, "blocked")
                self.assertEqual(audit[0].benchmark_overlap_flags[0]["match_type"], "normalized")
                self.assertEqual(result.registry_matches, 1)
                self.assertEqual(result.registry_raw_stage_matches, len(CHECK_ORDER) - 1)
            finally:
                result.close()

    def test_pipeline_blocked_manifest_cannot_train(self) -> None:
        manifest = load_source_manifest(Path(__file__).parents[1] / "configs" / "corpus_sources.yaml")
        source = IterableM17Source(
            [{"document_id": "blocked-source", "content": "blocked source content"}],
            source_dataset="openstax_current", source_family="fixture", source_revision="fixture-r1",
        )
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(source, M17PipelineConfig(work_dir=temp, source_manifest=manifest, filter_config=M17FilterConfig(enable_license_gate=False)), run_id="blocked")
            try:
                rejected = list(result.iter_records(include_rejected=True))
                self.assertEqual(len(rejected), 1)
                self.assertTrue(rejected[0].rejected)
                self.assertEqual(list(result.iter_records()), [])
            finally:
                result.close()

    def test_adapters_and_bounded_pipeline_fixture(self) -> None:
        adapter = IterableM17Source(
            [{"document_id": "a", "content": thai_text(), "language": "th"}, {"document_id": "b", "content": "English document with stable content", "language": "en", "subdomain": "english_web"}],
            source_dataset="fixture-source",
            source_family="fixture-family",
            source_revision="fixture-r1",
        )
        with tempfile.TemporaryDirectory() as temp:
            result = run_m17_pipeline(adapter, M17PipelineConfig(work_dir=temp, filter_config=M17FilterConfig(enable_license_gate=False)), run_id="run")
            try:
                records = list(result.iter_records())
                self.assertEqual(len(records), 2)
                self.assertEqual(result.routes.to_dict()["primary_route_records"], 2)
                self.assertEqual(result.registry_events.count("pre_transform"), 2)
            finally:
                result.close()


if __name__ == "__main__":
    unittest.main()
