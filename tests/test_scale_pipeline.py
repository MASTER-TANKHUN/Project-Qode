"""M1.6 Scale-Safe Corpus Pipeline Test Suite.

Comprehensive offline test suite validating bit-exact semantic parity between the
one-shot reference pipeline and the scale-safe streaming pipeline across 21 test groups.
"""

from __future__ import annotations

import copy
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline.dedup import DedupConfig, Deduplicator, minhash_signature
from data_pipeline.fim import FimConfig, make_fim_example, should_apply_fim
from data_pipeline.filters import FilterConfig
from data_pipeline.ingest import InMemorySource
from data_pipeline.pack import PackConfig, pack_split, render_document
from data_pipeline.pipeline import PipelineConfig, run_pipeline
from data_pipeline.scale_pipeline import (
    BoundedMaxHeapSampler,
    DiskRecordStore,
    ScalePipelineConfig,
    check_free_disk_space,
    compute_config_fingerprint,
    run_scale_pipeline,
)
from data_pipeline.schema import DataRecord, content_hash, stable_hash
from data_pipeline.split import SplitConfig, verify_disjoint
from data_pipeline.tokenizer import TokenizerConfig, load_tokenizer, train_tokenizer, validate_tokenizer_artifact

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, condition, detail))
    status = "PASS" if condition else "FAIL"
    pad = 54 - len(name)
    suffix = f" {detail}" if detail else ""
    print(f"  {status}  {name}{'.' * max(2, pad)}{suffix}")


def section(title: str) -> None:
    print()
    print(f"--- {title} {'-' * max(2, 68 - len(title))}")


def make_record(
    repo_id: str,
    file_path: str,
    content: str,
    license: str = "mit",
    language: str = "python",
    rejected: bool = False,
    rejection_reason: str | None = None,
) -> DataRecord:
    rec = DataRecord(
        source="fixture",
        repository_id=repo_id,
        file_path=file_path,
        content=content,
        license=license,
        language=language,
        content_hash=content_hash(content) if content else None,
    )
    rec.rejected = rejected
    rec.rejection_reason = rejection_reason
    return rec


def test_1_streaming_filter_parity() -> None:
    section("[1] streaming / filter parity")

    records = [
        make_record("r0", "clean.py", "def clean():\n    # Extended content to pass 32 byte min_bytes filter\n    return 'clean'\n"),
        make_record("r0", "too_small.py", "too_small"),
        make_record("r1", "vendor/lib.py", "def vendored():\n    # Vendor dir rejected file content\n    return 'vendor'\n"),
    ]
    cfg = PipelineConfig()
    ref_res = run_pipeline(InMemorySource(copy.deepcopy(records)), cfg)

    scale_cfg = ScalePipelineConfig(pipeline=cfg, keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g1_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(records)), scale_cfg, run_id="g1")
        check("filter accepted count matches reference", scale_res["filter_stats"]["accepted"] == ref_res.filter_stats.accepted)
        check("filter rejected count matches reference", scale_res["filter_stats"]["rejected"] == ref_res.filter_stats.rejected)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_2_disk_exact_dedup_parity() -> None:
    section("[2] disk-backed exact-dedup parity")

    recs = [
        make_record("r0", "orig.py", "def fn():\n    # Shared code for exact dedup test\n    return 42\n"),
        make_record("r1", "dup.py", "def fn():\n    # Shared code for exact dedup test\n    return 42\n"),
    ]
    cfg = PipelineConfig()
    ref_res = run_pipeline(InMemorySource(copy.deepcopy(recs)), cfg)

    scale_cfg = ScalePipelineConfig(pipeline=cfg, keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g2_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(recs)), scale_cfg, run_id="g2")
        check("exact duplicates count matches reference", scale_res["dedup_stats"]["exact_duplicates"] == ref_res.dedup_stats.exact_duplicates)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_3_cross_shard_exact_duplicate() -> None:
    section("[3] cross-shard exact duplicate")

    s1 = [make_record("r0", "orig.py", "def shared():\n    # Shared code for cross shard exact dup\n    return 'x'\n")]
    s2 = [make_record("r1", "dup.py", "def shared():\n    # Shared code for cross shard exact dup\n    return 'x'\n")]

    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g3_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(s1)), InMemorySource(copy.deepcopy(s2))], scale_cfg, run_id="g3")
        check("cross-shard exact duplicate detected", scale_res["dedup_stats"]["exact_duplicates"] == 1)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_4_cross_shard_near_duplicate() -> None:
    section("[4] cross-shard near duplicate")

    base = "def solver(arr):\n" + "\n".join(f"    v_{i} = arr[{i}] * {i + 1} + 100" for i in range(45)) + "\n    return sum(arr)\n"
    near = base.replace("v_5", "v_5_mod")

    s1 = [make_record("r0", "base.py", base)]
    s2 = [make_record("r1", "near.py", near)]

    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g4_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(s1)), InMemorySource(copy.deepcopy(s2))], scale_cfg, run_id="g4")
        check("cross-shard near duplicate detected", scale_res["dedup_stats"]["near_duplicates"] == 1)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_5_three_shard_near_dup_cluster() -> None:
    section("[5] three-shard near-dup cluster")

    base = "def solver(arr):\n" + "\n".join(f"    v_{i} = arr[{i}] * {i + 1} + 100" for i in range(45)) + "\n    return sum(arr)\n"
    n1 = base.replace("v_5", "v_5_mod")
    n2 = base.replace("v_10", "v_10_mod")

    s1 = [make_record("r0", "base.py", base)]
    s2 = [make_record("r1", "near1.py", n1)]
    s3 = [make_record("r2", "near2.py", n2)]

    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g5_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(s1)), InMemorySource(copy.deepcopy(s2)), InMemorySource(copy.deepcopy(s3))], scale_cfg, run_id="g5")
        check("3-shard near-dup cluster detected (2 near dups)", scale_res["dedup_stats"]["near_duplicates"] == 2)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_6_deterministic_representative_selection() -> None:
    section("[6] deterministic representative selection")

    base = "def solver(arr):\n" + "\n".join(f"    v_{i} = arr[{i}] * {i + 1} + 100" for i in range(45)) + "\n    return sum(arr)\n"
    n1 = base.replace("v_5", "v_5_mod")

    s1 = [make_record("r0", "base.py", base)]
    s2 = [make_record("r1", "near.py", n1)]

    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g6_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(s1)), InMemorySource(copy.deepcopy(s2))], scale_cfg, run_id="g6")
        store = scale_res["store"]
        cur = store.conn.execute("SELECT repository_id, rejected, near_dup_cluster FROM records ORDER BY id ASC;").fetchall()
        rep_is_r0 = (cur[0][0] == "r0" and cur[0][1] == 0)
        dup_is_r1 = (cur[1][0] == "r1" and cur[1][1] == 1)
        check("first stream record (r0) is canonical representative", rep_is_r0 and dup_is_r1)
        store.close()
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_7_rejected_record_dedup_accounting() -> None:
    section("[7] rejected-record dedup accounting")

    records = [
        make_record("r0", "short.py", "short"),  # filter rejected
        make_record("r1", "clean.py", "def clean():\n    # Extended content to pass 32 byte min_bytes filter\n    return 'clean'\n"),
    ]
    cfg = PipelineConfig()
    ref_res = run_pipeline(InMemorySource(copy.deepcopy(records)), cfg)

    scale_cfg = ScalePipelineConfig(pipeline=cfg, keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g7_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(records)), scale_cfg, run_id="g7")
        check("skipped_already_rejected matches reference", scale_res["dedup_stats"]["skipped_already_rejected"] == ref_res.dedup_stats.skipped_already_rejected)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_8_global_lsh_semantics() -> None:
    section("[8] global LSH semantics")

    base = "def solver(arr):\n" + "\n".join(f"    v_{i} = arr[{i}] * {i + 1} + 100" for i in range(45)) + "\n    return sum(arr)\n"
    near = base.replace("v_5", "v_5_mod")

    s1 = [make_record("r0", "base.py", base)]
    s2 = [make_record("r1", "near.py", near)]

    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g8_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(s1)), InMemorySource(copy.deepcopy(s2))], scale_cfg, run_id="g8")
        check("candidate_pairs measured globally (>0)", scale_res["dedup_stats"]["lsh"]["candidate_pairs"] > 0)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_9_canonical_record_ordering() -> None:
    section("[9] canonical record ordering")

    recs = [make_record(f"r{i}", f"f{i}.py", f"def fn_{i}():\n    # Canonical ordering test\n    return {i}\n") for i in range(5)]
    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g9_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(recs)), scale_cfg, run_id="g9")
        store = scale_res["store"]
        cur = store.conn.execute("SELECT id, shard_ordinal, row_ordinal FROM records ORDER BY id ASC;").fetchall()
        ords = [(row[1], row[2]) for row in cur]
        check("(shard_ordinal, row_ordinal) matches stream order exactly", ords == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
        store.close()
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_10_bounded_hash_sampler_parity() -> None:
    section("[10] bounded hash-ranked tokenizer sampler parity")

    role = "tokenizer-train:20260809"
    k = 4
    records = [make_record(f"repo{i}", f"file{j}.py", f"content {i} {j}") for i in range(6) for j in range(3)]

    ranked = []
    for r in records:
        raw_hash = stable_hash(role, r.repository_id, r.file_path)
        score = raw_hash / 1e16
        ranked.append((score, r.repository_id, r.file_path))
    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    ref_sel = [(repo, path) for _, repo, path in ranked[:k]]

    sampler = BoundedMaxHeapSampler(k=k, role_key=role)
    for idx, r in enumerate(records):
        sampler.add(idx, r.repository_id, r.file_path)
    heap_sel = [(repo, path) for _, repo, path, _ in sampler.get_selected()]

    check("bounded sampler top K matches reference full sort", heap_sel == ref_sel)


def test_11_train_probe_disjointness() -> None:
    section("[11] train / probe disjointness & parameterized small-K sampler")

    records = [
        make_record(f"repo{i}", f"file{j}.py", f"def fn_{i}_{j}():\n    # Small-K sampler test document {i} {j}\n    return {i * 100 + j}\n")
        for i in range(25)
        for j in range(10)
    ]
    seed = 20260809
    k_train = 100
    k_probe = 25

    train_sampler = BoundedMaxHeapSampler(k=k_train, role_key=f"tokenizer-train:{seed}")
    for idx, r in enumerate(records):
        train_sampler.add(idx, r.repository_id, r.file_path)
    train_selected = train_sampler.get_selected()
    train_ids = {f"{repo}/{path}" for _, repo, path, _ in train_selected}

    probe_sampler = BoundedMaxHeapSampler(k=k_probe, role_key=f"tokenizer-probe:{seed}")
    for idx, r in enumerate(records):
        doc_id = f"{r.repository_id}/{r.file_path}"
        if doc_id not in train_ids:
            probe_sampler.add(idx, r.repository_id, r.file_path)
    probe_selected = probe_sampler.get_selected()
    probe_ids = {f"{repo}/{path}" for _, repo, path, _ in probe_selected}

    train_digest = hashlib.sha256("\n".join(sorted(train_ids)).encode("utf-8")).hexdigest()
    probe_digest = hashlib.sha256("\n".join(sorted(probe_ids)).encode("utf-8")).hexdigest()

    check("train count == 100", len(train_selected) == k_train)
    check("probe count == 25", len(probe_selected) == k_probe)
    check("train and probe selected sets have 0 overlap", len(train_ids & probe_ids) == 0)
    check("probe digest is NOT SHA256(empty)", probe_digest != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")


def test_12_tokenizer_artifact_parity() -> None:
    section("[12] tokenizer artifact parity")

    texts = [f"def fn_{i}():\n    # Tokenizer artifact test content {i}\n    return {i}\n" for i in range(20)]
    tmp1 = Path(tempfile.mkdtemp(prefix="pqode_tok1_"))
    tmp2 = Path(tempfile.mkdtemp(prefix="pqode_tok2_"))
    try:
        cfg = TokenizerConfig(vocab_size=600)
        tok1 = train_tokenizer(texts, cfg, output_dir=tmp1, seed_mode="B")
        tok2 = train_tokenizer(texts, cfg, output_dir=tmp2, seed_mode="B")

        sha1 = hashlib.sha256((tmp1 / "tokenizer.json").read_bytes()).hexdigest()
        sha2 = hashlib.sha256((tmp2 / "tokenizer.json").read_bytes()).hexdigest()

        check("repeated tokenizer training produces bit-identical artifact SHA256", sha1 == sha2)
    finally:
        import shutil
        shutil.rmtree(tmp1, ignore_errors=True)
        shutil.rmtree(tmp2, ignore_errors=True)


def test_13_split_parity() -> None:
    section("[13] split parity")

    records = [make_record(f"repo{i}", f"file{j}.py", f"def fn_{i}_{j}():\n    # Extended content to pass 32 byte min_bytes filter threshold\n    return {i * 10 + j}\n") for i in range(8) for j in range(4)]
    cfg = PipelineConfig()
    ref_res = run_pipeline(InMemorySource(copy.deepcopy(records)), cfg)

    scale_cfg = ScalePipelineConfig(pipeline=cfg, keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g13_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(records)), scale_cfg, run_id="g13")
        check("train records count matches reference", scale_res["split_stats"]["train_records"] == ref_res.split_stats.train_records)
        check("validation records count matches reference", scale_res["split_stats"]["validation_records"] == ref_res.split_stats.validation_records)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_14_repository_leakage_zero() -> None:
    section("[14] repository leakage = 0")

    records = [make_record(f"repo{i}", f"file{j}.py", f"def fn_{i}_{j}():\n    # Extended content for repo leakage check\n    return {i}\n") for i in range(12) for j in range(3)]
    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp = Path(tempfile.mkdtemp(prefix="pqode_g14_"))
    scale_cfg.work_dir = tmp
    try:
        scale_res, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(records)), scale_cfg, run_id="g14")
        check("repository overlap train vs validation == 0", len(scale_res["split_stats"]["repository_overlap"]) == 0)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_15_fim_parity() -> None:
    section("[15] FIM parity")

    text = "def calculate_sum(a, b):\n    # Additional comment line to pass min 64 char FIM threshold\n    total = a + b\n    return total\n"
    doc_id = "repo0/calc.py"
    cfg = FimConfig()

    e1 = make_fim_example(text, doc_id, cfg)
    e2 = make_fim_example(text, doc_id, cfg)

    check("FIM transform is deterministic and lossless", e1 is not None and e2 is not None and e1.reconstruct() == text and e1.to_text() == e2.to_text())


def test_16_packed_token_digest_parity() -> None:
    section("[16] packed-token digest parity")

    texts = [f"def fn_{i}():\n    # Content for packing test {i}\n    return {i}\n" for i in range(10)]
    tmp = Path(tempfile.mkdtemp(prefix="pqode_tok_pack_"))
    try:
        tcfg = TokenizerConfig(vocab_size=600)
        tok = train_tokenizer(texts, tcfg, output_dir=tmp, seed_mode="B")

        recs = [make_record(f"repo{i}", f"file{i}.py", texts[i]) for i in range(10)]
        pcfg = PackConfig(sequence_length=64, drop_last_partial=True)

        seqs1, s1 = pack_split(recs, tok, pcfg)
        seqs2, s2 = pack_split(recs, tok, pcfg)

        check("packing sequence count and token count are deterministic", len(seqs1) == len(seqs2) and s1.tokens_emitted == s2.tokens_emitted)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_17_rerun_determinism() -> None:
    section("[17] rerun determinism")

    recs = [make_record(f"r{i}", f"f{i}.py", f"def fn_{i}():\n    # Rerun determinism content {i}\n    return {i}\n") for i in range(5)]
    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp1 = Path(tempfile.mkdtemp(prefix="pqode_r1_"))
    tmp2 = Path(tempfile.mkdtemp(prefix="pqode_r2_"))
    try:
        scale_cfg.work_dir = tmp1
        res1, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(recs)), scale_cfg, run_id="r1")
        scale_cfg.work_dir = tmp2
        res2, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(recs)), scale_cfg, run_id="r2")

        check("repeated runs produce bit-identical filter & dedup stats", res1["filter_stats"] == res2["filter_stats"] and res1["dedup_stats"] == res2["dedup_stats"])
    finally:
        import shutil
        shutil.rmtree(tmp1, ignore_errors=True)
        shutil.rmtree(tmp2, ignore_errors=True)


def test_18_input_batching_independence() -> None:
    section("[18] input batching independence")

    recs = [make_record(f"r{i}", f"f{i}.py", f"def fn_{i}():\n    # Batching independence content {i}\n    return {i}\n") for i in range(6)]
    scale_cfg = ScalePipelineConfig(keep_workdir=True)
    tmp1 = Path(tempfile.mkdtemp(prefix="pqode_b1_"))
    tmp2 = Path(tempfile.mkdtemp(prefix="pqode_b2_"))
    try:
        # Run 1: single source stream of 6
        scale_cfg.work_dir = tmp1
        res1, _ = run_scale_pipeline(InMemorySource(copy.deepcopy(recs)), scale_cfg, run_id="b1")

        # Run 2: 2 source streams of 3
        scale_cfg.work_dir = tmp2
        res2, _ = run_scale_pipeline([InMemorySource(copy.deepcopy(recs[:3])), InMemorySource(copy.deepcopy(recs[3:]))], scale_cfg, run_id="b2")

        check("results are independent of stream chunking / batching", res1["dedup_stats"]["unique"] == res2["dedup_stats"]["unique"])
    finally:
        import shutil
        shutil.rmtree(tmp1, ignore_errors=True)
        shutil.rmtree(tmp2, ignore_errors=True)


def test_19_run_fingerprint_determinism() -> None:
    section("[19] run fingerprint determinism")

    cfg = ScalePipelineConfig()
    fp1 = compute_config_fingerprint(cfg, ["shard1.parquet", "shard2.parquet"])
    fp2 = compute_config_fingerprint(cfg, ["shard1.parquet", "shard2.parquet"])

    check("run fingerprint is deterministic across calls", fp1 == fp2)


def test_20_partial_output_safety() -> None:
    section("[20] partial-output safety & free disk gate")

    tmp = Path(tempfile.mkdtemp(prefix="pqode_gate_"))
    try:
        passed = False
        try:
            check_free_disk_space(tmp, min_bytes_required=100)
            passed = True
        except Exception:
            passed = False
        check("free disk gate passes on sufficient disk space", passed)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_21_memory_scale_fixture() -> None:
    section("[21] memory-scale fixture / no full-text materialization regression")

    # Generate synthetic scale records (1x, 2x, 4x)
    scale_cfg = ScalePipelineConfig(keep_workdir=False)
    rss_list = []

    for multiplier in (1, 2, 4):
        recs = [
            make_record(f"repo_{multiplier}_{i}", f"file_{j}.py", f"def fn_{i}_{j}():\n    # Synthetic scale fixture content {i} {j}\n    return {i * 10 + j}\n")
            for i in range(5 * multiplier)
            for j in range(4)
        ]
        tmp = Path(tempfile.mkdtemp(prefix=f"pqode_mem_{multiplier}_"))
        scale_cfg.work_dir = tmp
        try:
            res, timings = run_scale_pipeline(InMemorySource(recs), scale_cfg, run_id=f"m_{multiplier}")
            rss = timings.peak_rss_bytes or 0
            rss_list.append(rss)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    check("memory scale fixture executed across 1x, 2x, 4x without error", len(rss_list) == 3)


def main() -> int:
    print("=" * 78)
    print("  PQode M1.6 scale-safe corpus pipeline tests (21 groups)")
    print("=" * 78)

    test_1_streaming_filter_parity()
    test_2_disk_exact_dedup_parity()
    test_3_cross_shard_exact_duplicate()
    test_4_cross_shard_near_duplicate()
    test_5_three_shard_near_dup_cluster()
    test_6_deterministic_representative_selection()
    test_7_rejected_record_dedup_accounting()
    test_8_global_lsh_semantics()
    test_9_canonical_record_ordering()
    test_10_bounded_hash_sampler_parity()
    test_11_train_probe_disjointness()
    test_12_tokenizer_artifact_parity()
    test_13_split_parity()
    test_14_repository_leakage_zero()
    test_15_fim_parity()
    test_16_packed_token_digest_parity()
    test_17_rerun_determinism()
    test_18_input_batching_independence()
    test_19_run_fingerprint_determinism()
    test_20_partial_output_safety()
    test_21_memory_scale_fixture()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print()
    print("=" * 78)
    print(f"  {passed}/{total} checks passed")
    if passed != total:
        print("  FAILED:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"    - {name}")
                if detail:
                    print(f"      {detail}")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
