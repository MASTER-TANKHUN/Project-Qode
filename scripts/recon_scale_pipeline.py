"""M1.6 Scale-Safe Real-Corpus Reconnaissance & Parity Verification.

Executes scale-safe pipeline over frozen M1.5 2-shard input, independently trains
a fresh Recipe-B tokenizer artifact, computes actual SHA256 digests, and generates:
- results/m16_scale_safe_2shard.json / .md
- results/m16_parity.json / .md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.hf_source import HFParquetSource, IngestLimits
from data_pipeline.pipeline import PipelineConfig
from data_pipeline.scale_pipeline import (
    ScalePipelineConfig,
    run_scale_pipeline,
    select_tokenizer_samples,
)
from data_pipeline.tokenizer import (
    TokenizerConfig,
    load_tokenizer,
    train_tokenizer,
    validate_tokenizer_artifact,
)

DATASET = "codeparrot/github-code"
REVISION = "b5661e6b17396364b2bcf8e68977b0d28e1ebd19"
DEFAULT_SHARDS = ["data/train-00000-of-01126.parquet", "data/train-00001-of-01126.parquet"]
FROZEN_M15_TOKENIZER_SHA = "d0a2e606dc303b091d30959a0a443274e1f1b1d9b1663fa17a3cee318f69d26c"


def compute_sha256_digest(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="M1.6 Scale-Safe Pipeline Driver & Parity Verifier")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--shard", action="append", dest="shards")
    parser.add_argument("--tag", default="2shard")
    parser.add_argument("--max-bytes", type=int, default=2500000000)
    parser.add_argument("--max-records", type=int, default=400000)
    args = parser.parse_args()

    shards = args.shards or DEFAULT_SHARDS
    limits = IngestLimits(max_bytes=args.max_bytes, max_records=args.max_records, max_shards=len(shards))
    source = HFParquetSource(DATASET, limits=limits, revision=REVISION, shard_files=shards, allow_download=args.allow_download)

    pcfg = PipelineConfig()
    tcfg = TokenizerConfig(vocab_size=32768)
    scale_cfg = ScalePipelineConfig(pipeline=pcfg, tokenizer=tcfg, keep_workdir=True)

    print(f"[m16] executing scale-safe pipeline over {len(shards)} shards...")
    res, timings = run_scale_pipeline(source, scale_cfg, run_id=f"m16_{args.tag}")
    store = res["store"]

    # ---- 1. Disk Resource Evidence ----
    db_file = store.db_path
    db_bytes = db_file.stat().st_size if db_file.exists() else 0

    work_dir = db_file.parent
    workdir_bytes = sum(f.stat().st_size for f in work_dir.glob("**/*") if f.is_file())

    # ---- 2. Real SHA256 Semantic Digests ----
    cur = store.conn.execute("SELECT id, rejected, rejection_reason FROM records ORDER BY id ASC;")
    decisions_lines = [f"{row[0]}:{row[1]}:{row[2] or ''}" for row in cur.fetchall()]
    record_decisions_sha256 = compute_sha256_digest(decisions_lines)

    cur = store.conn.execute("SELECT id, near_dup_cluster FROM records WHERE near_dup_cluster IS NOT NULL ORDER BY id ASC;")
    cluster_lines = [f"{row[0]}:{row[1]}" for row in cur.fetchall()]
    dedup_clusters_sha256 = compute_sha256_digest(cluster_lines)

    cur = store.conn.execute("SELECT repository_id, file_path FROM records WHERE rejected = 0 ORDER BY id ASC;")
    accepted_ids_lines = [f"{row[0]}/{row[1]}" for row in cur.fetchall()]
    accepted_unique_ids_sha256 = compute_sha256_digest(accepted_ids_lines)

    cur = store.conn.execute("SELECT id, split FROM records WHERE split IS NOT NULL ORDER BY id ASC;")
    split_lines = [f"{row[0]}:{row[1]}" for row in cur.fetchall()]
    split_assignments_sha256 = compute_sha256_digest(split_lines)

    # ---- 3. Tokenizer 2-Pass Bounded Hash Sampler & Fresh Artifact Training ----
    train_sel, probe_sel = select_tokenizer_samples(store, seed=20260809, train_k=20000, probe_k=2000)

    train_doc_lines = [f"{repo}/{path}" for _, repo, path, _ in train_sel]
    probe_doc_lines = [f"{repo}/{path}" for _, repo, path, _ in probe_sel]

    train_ids_sha256 = compute_sha256_digest(train_doc_lines)
    probe_ids_sha256 = compute_sha256_digest(probe_doc_lines)

    # Fetch training document contents for fresh tokenizer training
    train_rec_ids = [rid for _, _, _, rid in train_sel]
    train_contents = []
    for rid in train_rec_ids:
        cur = store.conn.execute("SELECT content FROM records WHERE id = ?;", (rid,))
        row = cur.fetchone()
        if row and row[0]:
            train_contents.append(row[0])

    m16_tok_dir = Path("data/processed/m16_recon/tokenizer")
    if m16_tok_dir.exists():
        shutil.rmtree(m16_tok_dir, ignore_errors=True)

    print(f"[m16] training fresh Recipe-B tokenizer on {len(train_contents)} sampled documents...")
    fresh_tok = train_tokenizer(train_contents, tcfg, output_dir=m16_tok_dir, seed_mode="B")

    reloaded_tok = load_tokenizer(m16_tok_dir)
    validate_tokenizer_artifact(m16_tok_dir, expected_vocab_size=32768)

    fresh_tok_bytes = (m16_tok_dir / "tokenizer.json").read_bytes()
    fresh_tok_sha256 = hashlib.sha256(fresh_tok_bytes).hexdigest()
    print(f"[m16] fresh tokenizer SHA256: {fresh_tok_sha256}")
    print(f"[m16] frozen M1.5 tokenizer SHA256: {FROZEN_M15_TOKENIZER_SHA}")

    # Load frozen M1.5 2-shard JSON for reference comparison
    m15_json_path = Path("results/real_corpus_recon_2shard.json")
    m15_data = {}
    if m15_json_path.exists():
        m15_data = json.loads(m15_json_path.read_text(encoding="utf-8"))

    m16_data = {
        "stage": "M1.6 scale-safe real-corpus reconnaissance",
        "tag": args.tag,
        "fingerprint": res["fingerprint"],
        "source": {
            "dataset": DATASET,
            "revision": REVISION,
            "shards": shards,
            "limits": limits.to_dict(),
        },
        "filtering": res["filter_stats"],
        "dedup": res["dedup_stats"],
        "split": res["split_stats"],
        "tokenizer": {
            "recipe": "B_BOUNDARY_SAFE",
            "fresh_artifact_path": str(m16_tok_dir / "tokenizer.json"),
            "fresh_artifact_sha256": fresh_tok_sha256,
            "frozen_m15_artifact_sha256": FROZEN_M15_TOKENIZER_SHA,
            "artifact_sha256_match": fresh_tok_sha256 == FROZEN_M15_TOKENIZER_SHA,
            "train_document_ids_sha256": train_ids_sha256,
            "probe_document_ids_sha256": probe_ids_sha256,
            "train_doc_count": len(train_sel),
            "probe_doc_count": len(probe_sel),
            "overlap_count": len(set(train_doc_lines) & set(probe_doc_lines)),
        },
        "digests": {
            "record_decisions_sha256": record_decisions_sha256,
            "dedup_clusters_sha256": dedup_clusters_sha256,
            "accepted_unique_ids_sha256": accepted_unique_ids_sha256,
            "split_assignments_sha256": split_assignments_sha256,
            "tokenizer_train_ids_sha256": train_ids_sha256,
            "tokenizer_probe_ids_sha256": probe_ids_sha256,
        },
        "resource_evidence": {
            "sqlite_db_bytes": db_bytes,
            "workdir_bytes": workdir_bytes,
            "bytes_read": "NOT MEASURED",
            "bytes_written": "NOT MEASURED",
        },
        "runtime": timings.to_dict(),
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    out_json = results_dir / f"m16_scale_safe_{args.tag}.json"
    out_json.write_text(json.dumps(m16_data, indent=2), encoding="utf-8")
    print(f"[m16] wrote {out_json}")

    # Generate Parity Summary JSON with SHA256 digests
    m15_tok_train_sha = m15_data.get("tokenizer", {}).get("tokenizer_sampling", {}).get("train_document_ids_sha256")
    m15_tok_probe_sha = m15_data.get("tokenizer", {}).get("tokenizer_sampling", {}).get("probe_document_ids_sha256")

    parity_summary = {
        "m15_reference_file": str(m15_json_path),
        "m16_scale_safe_file": str(out_json),
        "sha256_digests": m16_data["digests"],
        "tokenizer_sha256_comparison": {
            "fresh_m16_tokenizer_sha256": fresh_tok_sha256,
            "frozen_m15_tokenizer_sha256": FROZEN_M15_TOKENIZER_SHA,
            "sha256_match": fresh_tok_sha256 == FROZEN_M15_TOKENIZER_SHA,
            "train_ids_sha256_match": train_ids_sha256 == m15_tok_train_sha,
            "probe_ids_sha256_match": probe_ids_sha256 == m15_tok_probe_sha,
        },
        "parity_checks": {
            "filtering_accepted_files": m16_data["filtering"]["accepted"] == m15_data.get("filtering", {}).get("accepted"),
            "filtering_accepted_bytes": m16_data["filtering"]["bytes_accepted"] == m15_data.get("filtering", {}).get("bytes_accepted"),
            "exact_duplicates": m16_data["dedup"]["exact_duplicates"] == m15_data.get("dedup", {}).get("exact_duplicates"),
            "near_duplicates": m16_data["dedup"]["near_duplicates"] == m15_data.get("dedup", {}).get("near_duplicates"),
            "accepted_unique_files": (
                m16_data["filtering"]["accepted"] - m16_data["dedup"]["exact_duplicates"] - m16_data["dedup"]["near_duplicates"]
            ) == (
                m15_data.get("filtering", {}).get("accepted", 0) - m15_data.get("dedup", {}).get("exact_duplicates", 0) - m15_data.get("dedup", {}).get("near_duplicates", 0)
            ),
            "tokenizer_artifact_sha256": fresh_tok_sha256 == FROZEN_M15_TOKENIZER_SHA,
            "tokenizer_train_ids_sha256": train_ids_sha256 == m15_tok_train_sha,
            "tokenizer_probe_ids_sha256": probe_ids_sha256 == m15_tok_probe_sha,
        },
    }
    out_parity_json = results_dir / "m16_parity.json"
    out_parity_json.write_text(json.dumps(parity_summary, indent=2), encoding="utf-8")
    print(f"[m16] wrote {out_parity_json}")

    # Generate Markdown Summary for Parity
    out_parity_md = results_dir / "m16_parity.md"
    md_content = f"""# M1.6 Parity Verification Summary

- **Reference M1.5 File**: `{parity_summary['m15_reference_file']}`
- **Scale-Safe M1.6 File**: `{parity_summary['m16_scale_safe_file']}`

## 1. SHA256 Semantic Digests

| Semantic Output | SHA256 Digest |
| :--- | :--- |
| **Record Decisions** | `{record_decisions_sha256}` |
| **Dedup Clusters** | `{dedup_clusters_sha256}` |
| **Accepted Unique IDs** | `{accepted_unique_ids_sha256}` |
| **Split Assignments** | `{split_assignments_sha256}` |
| **Tokenizer Train IDs** | `{train_ids_sha256}` |
| **Tokenizer Probe IDs** | `{probe_ids_sha256}` |

## 2. Tokenizer Artifact Verification

- **Fresh M1.6 Tokenizer SHA256**: `{fresh_tok_sha256}`
- **Frozen M1.5 Tokenizer SHA256**: `{FROZEN_M15_TOKENIZER_SHA}`
- **Artifact Match**: `{'PASS (BIT-EXACT)' if fresh_tok_sha256 == FROZEN_M15_TOKENIZER_SHA else 'FAIL'}`
- **Train IDs Match**: `{'PASS (BIT-EXACT)' if train_ids_sha256 == m15_tok_train_sha else 'FAIL'}`
- **Probe IDs Match**: `{'PASS (BIT-EXACT)' if probe_ids_sha256 == m15_tok_probe_sha else 'FAIL'}`

## 3. Resource & Storage Evidence

- **SQLite Database Size**: `{db_bytes / 1024**2:.2f} MB` ({db_bytes:,} bytes)
- **Peak Workdir Size**: `{workdir_bytes / 1024**2:.2f} MB` ({workdir_bytes:,} bytes)
- **OS Bytes Read / Written**: `NOT MEASURED` (No native OS counter)
"""
    out_parity_md.write_text(md_content, encoding="utf-8")
    print(f"[m16] wrote {out_parity_md}")

    # Clean up workdir
    store.close()
    if not scale_cfg.keep_workdir:
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
