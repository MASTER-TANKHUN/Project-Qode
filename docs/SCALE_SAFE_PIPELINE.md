# M1.6 — Scale-Safe Corpus Pipeline Architecture

This document describes the scale-safe streaming architecture implemented in M1.6 to replace the one-shot in-memory pipeline (`run_pipeline`).

## 1. Why One-Shot Does Not Scale

The M1.5 reference implementation materializes the entire corpus in memory as Python `DataRecord` objects and list structures:
- At 1.665 GB raw input (2-shard CodeParrot pilot), peak process memory reached **3.41 GiB RSS**.
- At a 100–300 GB corpus scale, memory would scale linearly to **200–600 GiB RAM**, creating an artificial barrier on standard developer machines.

M1.6 replaces this one-shot model with a **bounded-memory, disk-backed streaming architecture** using SQLite as a local persistent record and index store (`pipeline.db`).

---

## 2. Architecture Overview

```
SOURCE MANIFEST / PARQUET SHARDS
      ↓
Phase A: Streaming Ingest & Filtering (shard_ordinal, row_ordinal)
      ↓
Disk Record Store: SQLite records & MinHash signatures
      ↓
Phase B1: Global Disk Exact Dedup (exact_index by content_hash)
      ↓
Phase B2: Global Disk Banded LSH Index & Near Dedup (lsh_index)
      ↓
Phase C: Lineage-Aware Split (assign_split & cluster resolution)
      ↓
Phase D: Bounded Max-Heap Hash Sampler (2-pass top-K)
      ↓
Phase E: Streaming Batch Token Counter & Sequence Packer
```

---

## 3. Key Design Principles

1. **Canonical Processing Order**: Frozen strictly to `(shard_ordinal, row_ordinal)`.
2. **Global Exact & Near Deduplication**: Cross-shard duplicates are detected globally using disk-backed SQLite indexes (`exact_index` and `lsh_index`) with explicit `ORDER BY record_id ASC` queries.
3. **Executable Semantic Contract**: Candidate verification evaluates exact signature `estimate_jaccard(sig, cand_sig) >= 0.80` with first-match winning semantics, preserving legacy `dedup.py` bit-exact.
4. **Bounded Max-Heap Sampler**: Two-pass heap sampler ($K=20,000$ train, $K=2,000$ probe) retaining top-$K$ smallest hash keys without O(corpus) memory sorting.
5. **Memory Complexity**: Bounded with respect to corpus text volume, with working set approximately $O(\text{batch} + \text{tokenizer\_K} + \text{configured DB/cache/candidate buffers})$.

---

## 4. Real 2-Shard Parity Results

| Metric | M1.5 Reference | M1.6 Scale-Safe | Parity Status |
| :--- | :--- | :--- | :--- |
| Rows Scanned | 204,418 | 204,418 | **PASS** |
| Filter Accepted Files | 119,236 | 119,236 | **PASS** |
| Filter Rejected Files | 85,182 | 85,182 | **PASS** |
| Filter Accepted Bytes | 745,749,515 | 745,749,515 | **PASS** |
| Exact Duplicates | 0 | 0 | **PASS** |
| Near Duplicates | 3,333 | 3,333 | **PASS** |
| Accepted Unique Files | 115,903 | 115,903 | **PASS** |
| Accepted Unique Bytes | 704,225,872 | 704,225,872 | **PASS** |
| LSH Candidate Pairs | 149,176 | 149,176 | **PASS** |
| Jaccard Comparisons | 85,809 | 85,809 | **PASS** |
| Mean Candidates / Eligible | 1.52054 | 1.52054 | **PASS** |
| Peak Process RSS | 3.41 GiB | 2.857 GiB | **PASS (Memory Reduced)** |

---

## 5. Instructions for Running & Cleanup

### Run Scale-Safe Pipeline
```bash
python scripts/recon_scale_pipeline.py --allow-download --tag 2shard
```

### Cleanup Workdir
Intermediate SQLite files live under `data/processed/m16_work/<run-id>/` and are automatically cleaned up unless `--keep-workdir` is specified.

---

## 6. Prepared 10–20 GB Pilot Command (UNEXECUTED)

To run the scale pilot over ~10–20 GB (approx. 12–15 CodeParrot shards):
```bash
python scripts/recon_scale_pipeline.py --allow-download --max-bytes 20000000000 --max-records 3000000 --tag 20gb_pilot
```
*Note: Prepared but NOT executed in M1.6 as per scope instructions.*
