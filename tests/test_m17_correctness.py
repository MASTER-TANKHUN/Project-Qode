"""Focused post-hardening M1.7 correctness closure regressions."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.contamination import CHECK_ORDER, ProtectedEvalRegistry, RegistryGate
from data_pipeline.fim import FimConfig, make_fim_for_record, should_apply_fim
from data_pipeline.license_policy import LicenseEvidence, LicenseResolver, apply_license_policy
from data_pipeline.m17_adapters import IterableM17Source, M17SourceAdapter
from data_pipeline.m17_dedup import GlobalDedupConfig, GlobalDedupStore
from data_pipeline.m17_filters import M17FilterConfig
from data_pipeline.m17_pipeline import M17PipelineConfig, run_m17_pipeline
from data_pipeline.normalization import NormalizationProfile, normalize_record, profile_for_record
from data_pipeline.routing import RouteCounter, assign_primary_route, classify_effective_class, classify_primary_route
from data_pipeline.schema_v2 import DEDUP_RELATIONS, M17Record
from data_pipeline.source_manifest import validate_manifest_data


ROOT = Path(__file__).resolve().parents[1]


def record(doc_id: str, content: str, **kwargs) -> M17Record:
    return M17Record(
        document_id=doc_id,
        record_type=kwargs.pop("record_type", "natural_text"),
        source_dataset=kwargs.pop("source_dataset", "fixture-source"),
        source_family=kwargs.pop("source_family", "fixture-family"),
        source_revision=kwargs.pop("source_revision", "sha256:fixture-r1"),
        domain=kwargs.pop("domain", "language"),
        subdomain=kwargs.pop("subdomain", "english_web"),
        split=kwargs.pop("split", "train"),
        content=content,
        language=kwargs.pop("language", "en"),
        **kwargs,
    )


def strict_code_metadata(license_name: str = "MIT") -> dict[str, object]:
    return {
        "repo_license_spdx": license_name,
        "nearest_path_license_spdx": license_name,
        "file_header_license_spdx": license_name,
        "source_access_allowed": True,
    }


def manifest(status: str, *, revision: str = "sha256:fixture-r1"):
    return validate_manifest_data(
        {
            "schema_version": "1.0",
            "sources": [
                {
                    "name": "fixture-source",
                    "family": "fixture-family",
                    "version_revision": revision,
                    "url": "https://example.test/fixture",
                    "role": "fixture",
                    "priority": "P1",
                    "license_policy": "FIXTURE",
                    "download_mode": "stream",
                    "language_domain": ["en"],
                    "sampling_target": {"routes": ["language.english_web"]},
                    "cross_dedup_family": "fixture-family",
                    "benchmark_exclusions": {"required": True},
                    "required_filters": ["quality"],
                    "metadata_required": [],
                    "status": status,
                }
            ],
        }
    )


class M17CorrectnessClosureTests(unittest.TestCase):
    def test_source_gate_is_fail_closed_for_inconsistent_input_state(self) -> None:
        cases = (
            ("BLOCKED", "sha256:fixture-r1", {"rejection_reason": "upstream_note"}),
            ("APPROVED", "PIN_X", {"rejection_reason": "upstream_note"}),
            ("APPROVED", "sha256:fixture-r1", {"split": "blocked", "rejected": False}),
        )
        for index, (status, revision, overrides) in enumerate(cases):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as temp:
                source = IterableM17Source(
                    [{
                        "document_id": f"fail-closed-{index}",
                        "content": "ordinary clean content that otherwise passes filters",
                        **overrides,
                    }],
                    source_dataset="fixture-source", source_family="fixture-family",
                    source_revision=revision,
                )
                result = run_m17_pipeline(
                    source,
                    M17PipelineConfig(
                        work_dir=temp, source_manifest=manifest(status, revision=revision),
                        filter_config=M17FilterConfig(enable_license_gate=False),
                    ),
                    run_id=f"fail-closed-{index}",
                )
                try:
                    self.assertEqual(list(result.iter_records()), [])
                    audit = list(result.iter_records(include_rejected=True))
                    self.assertEqual(len(audit), 1)
                    self.assertTrue(audit[0].rejected)
                    self.assertEqual(audit[0].split, "blocked")
                finally:
                    result.close()

    def test_unlabeled_thai_routes_only_after_script_enrichment(self) -> None:
        thai = "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e21\u0e35\u0e04\u0e27\u0e32\u0e21\u0e2b\u0e21\u0e32\u0e22"
        rows = [
            {"document_id": "unlabeled-thai", "content": thai * 3},
            {"document_id": "unlabeled-codeswitch", "content": thai + " API documentation and Python " + thai},
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            result = run_m17_pipeline(
                IterableM17Source(
                    rows, source_dataset="fixture-source", source_family="fixture-family",
                    source_revision="sha256:fixture-r1",
                ),
                M17PipelineConfig(
                    work_dir=temp, filter_config=M17FilterConfig(enable_license_gate=False),
                ),
                run_id="unlabeled-thai",
            )
            try:
                routes = {
                    row.document_id: row.quality_scores["primary_route"]
                    for row in result.iter_records()
                }
                self.assertEqual(routes["unlabeled-thai"], "language.thai_web")
                self.assertEqual(
                    routes["unlabeled-codeswitch"], "language.bilingual_codeswitch"
                )
            finally:
                result.close()

    def test_dataset_exception_requires_trusted_resolver_configuration(self) -> None:
        for license_name in ("Proprietary", "GPL-3.0-only", "NOASSERTION"):
            candidate = record(
                f"untrusted-{license_name}", "int main(void) { return 0; }",
                record_type="algorithm", domain="code", dataset_license=license_name,
                repository_metadata={
                    "approved_dataset_license_exception": True,
                    "source_access_allowed": True,
                },
            )
            self.assertEqual(apply_license_policy(candidate).policy, "BLOCK")

        trusted = record(
            "trusted-codenet", "int main(void) { return 0; }",
            record_type="algorithm", domain="code", source_dataset="project_codenet",
            dataset_license="CDLA-Permissive-2.0",
            repository_metadata={"source_access_allowed": True},
        )
        resolver = LicenseResolver(
            trusted_dataset_exceptions={
                "project_codenet": {
                    "license": "CDLA-Permissive-2.0",
                    "source_access_allowed": True,
                }
            }
        )
        self.assertEqual(apply_license_policy(trusted, resolver).policy, "ALLOW")

    def test_dataset_exception_access_approval_is_trusted_configuration(self) -> None:
        candidate = record(
            "trusted-license-untrusted-access", "int main(void) { return 0; }",
            record_type="algorithm", domain="code", source_dataset="project_codenet",
            dataset_license="CDLA-Permissive-2.0",
            repository_metadata={"source_access_allowed": True},
        )
        license_only = LicenseResolver(
            trusted_dataset_exceptions={"project_codenet": "CDLA-Permissive-2.0"}
        )
        self.assertEqual(apply_license_policy(candidate, license_only).policy, "BLOCK")

        trusted_access = LicenseResolver(
            trusted_dataset_exceptions={
                "project_codenet": {
                    "license": "CDLA-Permissive-2.0",
                    "source_access_allowed": True,
                }
            }
        )
        candidate.repository_metadata = {"source_access_allowed": False}
        self.assertEqual(apply_license_policy(candidate, trusted_access).policy, "ALLOW")

    def test_identity_bridge_unions_exact_and_identity_clusters(self) -> None:
        def paper(doc_id: str, body: str, doi: str) -> M17Record:
            return record(
                doc_id, body, record_type="academic", domain="knowledge",
                identity_metadata={"doi": doi},
            )

        orders = (
            (("A", "shared body", "doi:A"), ("B", "shared body", "doi:B"), ("C", "different body", "doi:B")),
            (("A", "shared body", "doi:A"), ("C", "different body", "doi:B"), ("B", "shared body", "doi:B")),
        )
        with tempfile.TemporaryDirectory() as temp:
            for index, rows in enumerate(orders):
                with GlobalDedupStore(Path(temp) / f"identity-bridge-{index}.sqlite") as store:
                    for doc_id, body, doi in rows:
                        store.add(paper(doc_id, body, doi))
                    store.finalize()
                    accepted = list(store.iter_records())
                    self.assertEqual(len(accepted), 1)
                    indexed_ids = {
                        row[0]
                        for row in store.conn.execute(
                            "SELECT record_id FROM identity_index WHERE identity_kind='doi'"
                        )
                    }
                    self.assertEqual(len(indexed_ids), 1)
                    self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_policy_blocked_identity_observation_cannot_merge_clean_clusters(self) -> None:
        def paper(doc_id: str, body: str, doi: str, **kwargs) -> M17Record:
            return record(
                doc_id, body, record_type="academic", domain="knowledge",
                identity_metadata={"doi": doi}, **kwargs,
            )

        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "blocked-identity-bridge.sqlite") as store:
                store.add(paper("A", "shared body", "doi:A"))
                store.add(paper("C", "different body", "doi:B"))
                store.add(paper(
                    "BLOCK", "shared body", "doi:B", rejected=True, split="blocked",
                    rejection_reason="license:blocked",
                ))
                store.finalize()
                self.assertEqual(
                    [row.document_id for row in store.iter_records()], ["A", "C"]
                )
                self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_temporal_cutoff_requires_relevant_scope(self) -> None:
        registry = ProtectedEvalRegistry()
        registry.add_fixture(
            benchmark="LiveCodeBench", temporal_cutoff="2026-01-01T00:00:00Z",
            temporal_scopes=["source_dataset:livecodebench"],
        )
        unrelated = record(
            "biology", "unrelated biology publication", record_type="academic",
            domain="knowledge", source_dataset="biology-journal",
            publication_timestamp="2026-08-01T00:00:00Z",
        )
        relevant = record(
            "lcb", "rolling code problem", record_type="algorithm", domain="code",
            source_dataset="livecodebench", source_timestamp="2026-08-01T00:00:00Z",
        )
        self.assertFalse(any(match.match_type == "temporal" for match in registry.check(unrelated)))
        self.assertTrue(any(match.match_type == "temporal" for match in registry.check(relevant)))

    def test_pipeline_closes_sqlite_store_when_source_raises(self) -> None:
        class BrokenSource(M17SourceAdapter):
            source_dataset = "broken"
            source_family = "fixture"
            source_revision = "r1"

            def records(self):
                raise RuntimeError("fixture source failure")
                yield  # pragma: no cover

        original_close = GlobalDedupStore.close
        closed: list[Path] = []

        def tracked_close(instance: GlobalDedupStore) -> None:
            closed.append(instance.db_path)
            original_close(instance)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            with patch.object(GlobalDedupStore, "close", new=tracked_close):
                with self.assertRaisesRegex(RuntimeError, "fixture source failure"):
                    run_m17_pipeline(BrokenSource(), M17PipelineConfig(work_dir=temp))
        self.assertEqual(len(closed), 1)

    def test_rejected_observation_never_poisoned_canonical_in_any_order(self) -> None:
        scenarios = (
            (record("clean-after-blocked", "same exact content for order one"), record(
                "blocked-first", "same exact content for order one", split="blocked", rejected=True,
                rejection_reason="source_blocked",
            ), True),
            (record("clean-after-quarantine", "same exact content for order two"), record(
                "quarantine-first", "same exact content for order two", split="quarantine", rejected=True,
                rejection_reason="license_review",
            ), True),
        )
        with tempfile.TemporaryDirectory() as temp:
            for index, (clean, rejected, rejected_first) in enumerate(scenarios):
                with GlobalDedupStore(Path(temp) / f"order-{index}.sqlite") as store:
                    if rejected_first:
                        store.add(rejected, source_priority="P0")
                        store.add(clean, source_priority="P1")
                    store.finalize()
                    self.assertEqual([row.document_id for row in store.iter_records()], [clean.document_id])
                    audit = list(store.iter_records(include_rejected=True))
                    observed = next(row for row in audit if row.document_id == rejected.document_id)
                    self.assertEqual(observed.dedup_relation, "exact_duplicate")
                    self.assertEqual(store.stats.exact_duplicates, 1)
                    self.assertTrue(store.stats.source_pair_overlaps)
                    self.assertEqual(store.validate_integrity()["errors"], 0)

            with GlobalDedupStore(Path(temp) / "accepted-priority.sqlite") as store:
                store.add(record("accepted-p1", "accepted priority duplicate"), source_priority="P1")
                store.add(record("accepted-p0", "accepted priority duplicate"), source_priority="P0")
                store.finalize()
                self.assertEqual([row.document_id for row in store.iter_records()], ["accepted-p0"])
                self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_near_duplicate_promotion_repoints_lsh_across_restart(self) -> None:
        body = "\n".join(f"def function_{i}(value): return value + {i}" for i in range(90))
        variants = [
            body,
            body.replace("value + 20", "value + 2000"),
            body.replace("value + 21", "value + 2100"),
            body.replace("value + 22", "value + 2200"),
        ]
        cfg = GlobalDedupConfig(
            num_perm=32, bands=4, shingle_size=3,
            min_tokens_for_near_dup=20, jaccard_threshold=0.70,
        )
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "near-restart.sqlite"
            with GlobalDedupStore(db, cfg) as store:
                store.add(record("near-p1", variants[0], record_type="source_code", domain="code", file_path="a.py"), source_priority="P1")
                store.add(record("near-p0", variants[1], record_type="source_code", domain="code", file_path="b.py"), source_priority="P0")
                store.add(record("near-p2", variants[2], record_type="source_code", domain="code", file_path="c.py"), source_priority="P2")
                store.finalize()
                self.assertEqual([row.document_id for row in store.iter_records()], ["near-p0"])
                self.assertEqual(store.validate_integrity()["errors"], 0)
            with GlobalDedupStore(db, cfg) as store:
                store.add(record("near-p3", variants[3], record_type="source_code", domain="code", file_path="d.py"), source_priority="P2")
                store.finalize()
                self.assertEqual([row.document_id for row in store.iter_records()], ["near-p0"])
                self.assertEqual(len(list(store.iter_records(include_rejected=True))), 4)
                self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_metadata_update_uses_exact_row_id_and_preserves_dedup_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "row-id.sqlite") as store:
                weird = 'doc%_"ไทย'
                first = record(weird, "one unique payload for an adversarial identifier")
                second = record(weird, "second unique payload with the same document identifier")
                first_id = store.add(first)
                second_id = store.add(second)
                update = record(weird, first.payload)
                update.quality_scores["row_marker"] = "first-only"
                store.update_record(first_id, update)
                self.assertEqual(store.get_record(first_id).quality_scores["row_marker"], "first-only")
                self.assertNotIn("row_marker", store.get_record(second_id).quality_scores)

                duplicate = record("stale-duplicate", first.payload)
                duplicate_id = store.add(duplicate)
                self.assertTrue(store.get_record(duplicate_id).rejected)
                store.update_record(duplicate_id, duplicate)
                self.assertTrue(store.get_record(duplicate_id).rejected)
                store.finalize()
                before = list(store.iter_records())
                store.finalize()
                self.assertEqual([row.document_id for row in store.iter_records()], [row.document_id for row in before])
                self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_late_policy_rejection_promotes_an_eligible_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with GlobalDedupStore(Path(temp) / "late-policy.sqlite") as store:
                canonical_id = store.add(record("late-p0", "late policy duplicate content"), source_priority="P0")
                store.add(record("late-p1", "late policy duplicate content"), source_priority="P1")
                blocked = store.get_record(canonical_id)
                blocked.rejected = True
                blocked.split = "blocked"
                blocked.rejection_reason = "benchmark:late:ast"
                store.update_record(canonical_id, blocked)
                store.finalize()
                self.assertEqual([row.document_id for row in store.iter_records()], ["late-p1"])
                audit = list(store.iter_records(include_rejected=True))
                self.assertEqual(sum(row.rejected for row in audit), 1)
                self.assertEqual(store.validate_integrity()["errors"], 0)

    def test_measurement_and_training_modes_are_separate(self) -> None:
        for status in ("LICENSE_REVIEW", "PILOT_ONLY"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                source = IterableM17Source(
                    [{"document_id": f"{status}-measurement", "content": "measurement content that passes record filters"}],
                    source_dataset="fixture-source", source_family="fixture-family",
                    source_revision="sha256:fixture-r1",
                )
                measured = run_m17_pipeline(
                    source,
                    M17PipelineConfig(
                        work_dir=temp, source_manifest=manifest(status), mode="measurement",
                        filter_config=M17FilterConfig(enable_license_gate=False),
                    ),
                    run_id="measurement",
                )
                try:
                    rows = list(measured.iter_records())
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0].split, "measurement")
                    self.assertEqual(list(measured.iter_training_records()), [])
                    self.assertEqual(measured.routes.primary_route_records, 1)
                finally:
                    measured.close()

                training_source = IterableM17Source(
                    [{"document_id": f"{status}-training", "content": "training content must stay unavailable"}],
                    source_dataset="fixture-source", source_family="fixture-family",
                    source_revision="sha256:fixture-r1",
                )
                trained = run_m17_pipeline(
                    training_source,
                    M17PipelineConfig(
                        work_dir=temp, source_manifest=manifest(status), mode="training",
                        filter_config=M17FilterConfig(enable_license_gate=False),
                    ),
                    run_id="training",
                )
                try:
                    self.assertEqual(list(trained.iter_records()), [])
                    audit = list(trained.iter_records(include_rejected=True))
                    self.assertTrue(audit[0].rejected)
                    self.assertEqual(audit[0].split, "blocked")
                finally:
                    trained.close()

    def test_manifest_provenance_is_bound_to_every_emitted_record(self) -> None:
        mismatches = (
            ({"source_revision": "UNKNOWN"}, "record_source_revision_mismatch"),
            ({"source_dataset": "other-source"}, "record_source_dataset_mismatch"),
            ({"source_family": "other-family"}, "record_source_family_mismatch"),
        )
        with tempfile.TemporaryDirectory() as temp:
            for index, (override, marker) in enumerate(mismatches):
                row = {"document_id": f"mismatch-{index}", "content": "provenance fixture content", **override}
                source = IterableM17Source(
                    [row], source_dataset="fixture-source", source_family="fixture-family",
                    source_revision="sha256:fixture-r1",
                )
                result = run_m17_pipeline(
                    source,
                    M17PipelineConfig(
                        work_dir=temp, source_manifest=manifest("APPROVED"),
                        filter_config=M17FilterConfig(enable_license_gate=False),
                    ),
                    run_id=f"mismatch-{index}",
                )
                try:
                    audit = list(result.iter_records(include_rejected=True))
                    self.assertTrue(audit[0].rejected)
                    self.assertIn(marker, audit[0].rejection_reason or "")
                finally:
                    result.close()

            exact = IterableM17Source(
                [{"document_id": "provenance-exact", "content": "exact pinned provenance fixture"}],
                source_dataset="fixture-source", source_family="fixture-family",
                source_revision="sha256:fixture-r1",
            )
            result = run_m17_pipeline(
                exact,
                M17PipelineConfig(
                    work_dir=temp, source_manifest=manifest("APPROVED"),
                    filter_config=M17FilterConfig(enable_license_gate=False),
                ),
                run_id="exact",
            )
            try:
                self.assertEqual([row.document_id for row in result.iter_records()], ["provenance-exact"])
            finally:
                result.close()

    def test_all_dedup_relations_match_schema_and_fixture_rows_validate(self) -> None:
        schema = json.loads((ROOT / "configs" / "corpus_record.schema.json").read_text(encoding="utf-8"))
        schema_relations = set(schema["properties"]["dedup_relation"]["enum"])
        schema_relations.discard(None)
        self.assertEqual(schema_relations, set(DEDUP_RELATIONS))
        for relation in sorted(DEDUP_RELATIONS):
            candidate = record(f"schema-{relation}", f"schema relation payload {relation}")
            candidate.dedup_relation = relation
            candidate.validate_json_schema()

    def test_full_registry_yaml_loader_and_unique_finding_accounting(self) -> None:
        content = "alpha beta gamma delta epsilon zeta"
        candidate = record(
            "registry-all", content, identity_metadata={"doi": "10.1234/all"},
            source_timestamp="2025-12-31T20:00:00-05:00",
        )
        normalized = normalize_record(candidate)
        exact_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        yaml_text = f"""
schema_version: '1.0'
families:
  - name: ALL
fingerprint_sets:
  - benchmark: ALL
    task_id: task-1
    action: block
    exact_hashes: ['{exact_hash}']
    normalized_hashes: ['{normalized.normalized_hash}']
    ngram_signatures:
      3gram: ['alpha beta gamma']
    minhash_signature: [1, 2, 3, 4]
    identities:
      doi: ['10.1234/all']
    ast_signatures: ['ast-all']
    temporal_cutoff: '2026-01-01T00:00:00+00:00'
"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            registry = ProtectedEvalRegistry.from_yaml(path)
        candidate.extra["minhash_signature"] = [1, 2, 3, 4]
        candidate.extra["ast_signature"] = "ast-all"
        gate = RegistryGate(registry)
        raw_count = 0
        for stage in CHECK_ORDER:
            raw_count += len(gate.check(candidate, stage))
        gate.assert_complete()
        unique = gate.unique_matches()
        match_types = {match.match_type for match in unique}
        self.assertEqual(match_types, {"exact", "normalized", "ngram", "minhash", "doi", "ast", "temporal"})
        self.assertEqual(raw_count, len(unique) * len(CHECK_ORDER))
        self.assertEqual(len(candidate.benchmark_overlap_flags), len(unique))
        candidate.validate_json_schema()

    def test_fim_m17_override_selection_and_literal_digest(self) -> None:
        default = FimConfig.m17(min_document_chars=20, min_middle_chars=2)
        by_rate = FimConfig.m17(rate=0.10)
        by_candidate = FimConfig.m17(candidate_probability=0.10)
        self.assertEqual((default.rate, default.candidate_probability), (0.45, 0.45))
        self.assertEqual((by_rate.rate, by_rate.candidate_probability), (0.10, 0.10))
        self.assertEqual((by_candidate.rate, by_candidate.candidate_probability), (0.10, 0.10))
        with self.assertRaises(ValueError):
            FimConfig.m17(rate=0.10, candidate_probability=0.20)
        decisions = [should_apply_fim(f"doc-{index}", default) for index in range(1000)]
        digest = hashlib.sha256(bytes(int(value) for value in decisions)).hexdigest()
        self.assertEqual(digest, "eefc6b142111a7b1354340a991c9d429c128c287722f71f2472b028b4f69b686")
        self.assertEqual(sum(decisions), 461)

        payload = "\n".join(f"line_{index} = {index}" for index in range(30))
        selected_source = record(
            "source-selected", payload, record_type="source_code", domain="code", file_path="src/a.py",
        )
        selected_test = record(
            "test-selected", payload, record_type="test", domain="code", file_path="tests/test_a.py",
        )
        unselected = record(
            "selected-code", payload, record_type="source_code", domain="code", file_path="src/b.py",
        )
        for selected in (selected_source, selected_test):
            example = make_fim_for_record(selected, default)
            self.assertIsNotNone(example)
            self.assertEqual(example.reconstruct(), payload)
        self.assertIsNone(make_fim_for_record(unselected, default))
        legacy = FimConfig(min_document_chars=20, min_middle_chars=2)
        self.assertEqual((legacy.rate, legacy.spm_fraction), (0.40, 0.25))

    def test_normalization_profile_is_serialization_invariant(self) -> None:
        fixtures = (
            (record("biology", "biology prose", record_type="academic", domain="knowledge", subdomain="biology"), NormalizationProfile.TEXT),
            (record("cs", "computer science prose", record_type="academic", domain="knowledge", subdomain="computer_science"), NormalizationProfile.TEXT),
            (record("math", r"x^2+y^2", record_type="academic", domain="knowledge", subdomain="mathematics"), NormalizationProfile.MATH),
            (record("latex", r"\\frac{a}{b}", record_type="academic", domain="knowledge", subdomain="physics", content_format="latex"), NormalizationProfile.MATH),
            (record("code", "def f():\n    return 1\n", record_type="source_code", domain="code", file_path="f.py"), NormalizationProfile.CODE),
        )
        for candidate, expected in fixtures:
            before = profile_for_record(candidate)
            after = profile_for_record(M17Record.from_json(candidate.to_json()))
            self.assertEqual(before, expected)
            self.assertEqual(after, expected)
            self.assertEqual(before, after)

    def test_rights_dispatch_does_not_inherit_repository_root_license(self) -> None:
        issue = record(
            "issue", "third party issue discussion content", record_type="issue_pr_review", domain="code",
            repository_metadata=strict_code_metadata(),
        )
        synthetic = record(
            "synthetic", "def generated():\n    return 1\n", record_type="synthetic_code",
            domain="specialized_synthetic", synthetic=True, repository_metadata=strict_code_metadata(),
        )
        execution = record(
            "execution", "program output and diagnostics", record_type="execution_trace", domain="code",
            repository_metadata=strict_code_metadata(),
        )
        for candidate, policy in (
            (issue, "issue_pr_user_prose"),
            (synthetic, "synthetic_derived_code"),
            (execution, "execution_derived"),
        ):
            decision = apply_license_policy(candidate)
            self.assertEqual(decision.policy, "QUARANTINE")
            self.assertEqual(candidate.rights_policy, policy)

        verified = record(
            "verified-synthetic", "def verified():\n    return 1\n", record_type="synthetic_code",
            domain="specialized_synthetic", synthetic=True,
            seed_document_ids=["seed-1"], generator_model="generator", generator_revision="sha256:g",
            generator_prompt_hash="sha256:p",
            verification={"passed": True, "seed_rights_resolved": True, "generator_terms_allow": True},
        )
        self.assertEqual(apply_license_policy(verified).policy, "ALLOW")

        dataset_exception = record(
            "dataset-code", "int main(void) { return 0; }", record_type="algorithm", domain="code",
            source_dataset="project_codenet", dataset_license="CDLA-Permissive-2.0",
            repository_metadata={
                "source_access_allowed": True,
            },
        )
        resolver = LicenseResolver(
            trusted_dataset_exceptions={
                "project_codenet": {
                    "license": "CDLA-Permissive-2.0",
                    "source_access_allowed": True,
                }
            }
        )
        self.assertEqual(apply_license_policy(dataset_exception, resolver).policy, "ALLOW")

    def test_synthetic_code_primary_and_effective_accounting_are_separate(self) -> None:
        fixtures = (
            record("thai", "ข้อความภาษาไทยที่มีความหมาย", language="th", subdomain="thai_web"),
            record("english", "ordinary English natural language content"),
            record("wiki", "science article", record_type="knowledge_text", domain="knowledge", source_dataset="wikipedia", subdomain="science"),
            record("academic", "academic prose", record_type="academic", domain="knowledge", subdomain="biology"),
            record("math", r"x^2+y^2=z^2", record_type="math", domain="knowledge", subdomain="mathematics"),
            record("source", "def f(): return 1", record_type="source_code", domain="code", file_path="f.py"),
            record("docs", "# API docs", record_type="documentation", domain="code", file_path="README.md"),
            record("tests", "def test_f(): pass", record_type="test", domain="code", file_path="test_f.py"),
            record("commit", "@@ -1 +1 @@", record_type="commit_diff", domain="code"),
            record("repair", "def fixed(): pass", record_type="repair", domain="code"),
            record("synthetic-text", "grounded educational answer", record_type="synthetic_text", domain="specialized_synthetic", synthetic=True),
            record("synthetic-code", "def generated(): pass", record_type="synthetic_code", domain="specialized_synthetic", synthetic=True),
            record("synthetic-repair", "def repaired(): pass", record_type="repair", domain="code", synthetic=True),
            record("synthetic-exec", "execution trace", record_type="execution_trace", domain="code", synthetic=True),
        )
        counter = RouteCounter()
        for candidate in fixtures:
            counter.observe_post_global(candidate, token_count=7)
        self.assertEqual(sum(counter.post_global_dedup.values()), len(fixtures))
        self.assertEqual(sum(counter.route_assigned_unique_tokens.values()), len(fixtures) * 7)
        self.assertEqual(sum(counter.effective_post_global.values()), len(fixtures))
        self.assertEqual(sum(counter.effective_unique_tokens.values()), len(fixtures) * 7)
        self.assertEqual(classify_primary_route(fixtures[-3]).domain, "code")
        self.assertEqual(classify_primary_route(fixtures[-2]).domain, "code")
        self.assertEqual(classify_primary_route(fixtures[-1]).domain, "code")
        self.assertEqual(classify_effective_class(fixtures[-3]), "all_synthetic")
        self.assertEqual(classify_primary_route(fixtures[-4]).domain, "specialized_synthetic")

        routed = record("roundtrip-route", "ordinary route content")
        assign_primary_route(routed)
        reloaded = M17Record.from_json(routed.to_json())
        reloaded.record_type = "knowledge_text"
        reloaded.domain = "knowledge"
        with self.assertRaises(ValueError):
            assign_primary_route(reloaded)


if __name__ == "__main__":
    unittest.main()
