# PQode 0.5B: Code LLM Architecture & Systems Exploration

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

> [!WARNING]
> **500M-SHAPED BENCHMARK WARNING**  
> The `d1024/L28` benchmarks reported in this repository are **500M-shaped random-weight memory, throughput, and systems feasibility benchmarks**, NOT a trained 500M model checkpoint. No trained weights are included.

> [!IMPORTANT]
> **CANONICAL BENCHMARK RULE**  
> Historical/superseded measurements must never be used as canonical benchmark results. Canonical results are identified explicitly in [`results/week0_findings.md`](results/week0_findings.md) and the [`profiling/BENCHMARK_PROTOCOL.md`](profiling/BENCHMARK_PROTOCOL.md).

---

## Overview

**PQode** is a research codebase exploring architecture choices, systems trade-offs, and memory-constrained training/decoding strategies for small code language models (specifically targeting the ~500M parameter scale).

The project focuses on empirical validation of sequence mixers, chunked loss functions, activation checkpointing, quantized optimizer state, and decoding acceleration under consumer hardware constraints.

---

## Current Research Status

- **Track**: Track A (Research exploration).
- **Default Mixer**: Full GQA is the current default mixer; GDN-2/KDA remain unmeasured pending Triton/FLA bring-up on Windows.
- **500M-Shaped Training Path**: **Systems-feasible** using chunked cross-entropy, 8-bit AdamW, and activation checkpointing. It remains scientifically and operationally ungated.
- **Phase 1 (Week-0 systems)**: Completed and frozen. Safe default recipe established at `d1024/L28` @ 4,096 context, 8,192 tokens/step microbatch, delivering a median of **~7,069 tokens/sec** at **~5.88 GiB VRAM** usage.
- **Phase 2 / M1 (tokenizer + data pipeline)**: Implemented and validated on a tiny fixture corpus — 97/97 tests. Frozen at commit `dca3b7e`. See [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) and the Phase-2 section of [`Road_map.md`](Road_map.md).
- **Phase 2 / M1.5 (real-corpus reconnaissance)**: A bounded 1.665 GB pilot over `codeparrot/github-code` (204,418 files, 132,336 repositories — 0.178% of that dataset). Filtering and tokenization were observed stable over this single measured doubling (no broader scaling law has been established), the repository-disjoint split held, and LSH showed no candidate explosion. Measured exact full-corpus token counts, so the token-supply question currently looks **plausible**. Three filter-precision defects were found and reported without changing any threshold. See [`results/real_corpus_recon.md`](results/real_corpus_recon.md). **Still no model has been trained.**

---

## System Requirements

### Reference Benchmark Hardware
*Measurements in `results/` were obtained on:*
- **GPU**: NVIDIA GeForce RTX 4070 (12 GB VRAM, Compute Capability 8.9)
- **CPU**: AMD Ryzen 7 7700X (8C/16T)
- **RAM**: 32 GB DDR5 6000 MHz
- **OS**: Windows 10 Pro

### Software / Runtime Requirements
- **Python**: 3.10+ (tested on Python 3.12.3)
- **PyTorch**: 2.0+ with CUDA support (tested on `2.6.0+cu124`)
- **Optimizer**: `bitsandbytes` (required for 8-bit AdamW training recipe)
- **Dependencies**: `numpy`, `transformers`, `tokenizers`

---

## Measured Empirical Results vs. Projections

The project strictly separates **measured empirical hardware metrics** from **derived wall-clock compute projections**.

### Measured Results (Canonical Week-0 Baseline)

| Measurement / Experiment | Context | Configuration | Key Metric | Memory Status |
|---|---:|---|---:|---|
| **d1024/L28 500M-shaped Training (Variant D)** | 4K | 8,192 tok/step, 8-bit AdamW + Checkpointing | **7,069 tok/s** (median) | `OK` (5.88 GiB) |
| **d1024/L28 Batch-1 Decode (CUDA Graphs)** | 4K | Steady-state decode step replay | **120.74 tok/s** | `OK` (0.79 GiB) |
| **d1024/L28 Batch-1 Decode (Eager)** | 4K | Steady-state decode step | **45.67 tok/s** | `OK` (0.77 GiB) |
| **Chunked Cross-Entropy (16K x 32K vocab)** | — | Chunk size 1,024 vs Full Logits | **8.2x VRAM reduction** (0.73 vs 6.06 GiB) | `OK` |

### Derived Projections (Wall-Clock Schedules)
*Derived assuming 26,782 tok/s measured throughput at d640/L16 microbatch:*
- **3B Tokens**: ~31 hours raw compute
- **5B Tokens**: ~52 hours raw compute
- **15B Tokens**: ~156 hours raw compute

---

## Repository Structure

```text
pqode/
├── configs/
│   ├── hardware.yaml          # Target hardware declaration & budget constraints
│   ├── data_pipeline.yaml     # Filter thresholds, dedup, split, tokenizer, FIM, packing
│   └── corpus_paths.example.yaml  # Template for machine-local corpus paths
├── data/
│   └── sample_corpus/         # Generated tiny fixture (no third-party code)
├── data_pipeline/             # Phase 2 corpus construction
│   ├── schema.py              # Canonical data record (master plan §26.1)
│   ├── ingest.py              # Adapter interface + local-directory source
│   ├── hf_source.py           # M1.5: bounded parquet adapter for public datasets
│   ├── language.py            # Source-language detection
│   ├── filters.py             # Filter chain with per-reason byte attribution
│   ├── dedup.py               # Exact + MinHash/LSH near-duplicate detection
│   ├── split.py               # Repository-disjoint, lineage-aware splitting
│   ├── tokenizer.py           # 32K code BPE + special-token registry
│   ├── fim.py                 # Lossless fill-in-the-middle transform
│   ├── pack.py                # Deterministic sequence packing
│   ├── exclusions.py          # Private-eval contamination protection
│   ├── audit.py               # M1.5: filter-precision sampling (shape, not content)
│   ├── report.py              # MEASURED / NOT MEASURED quality reporting
│   ├── recon_report.py        # M1.5: reconnaissance report rendering
│   └── pipeline.py            # Stage orchestration
├── docs/
│   └── DATA_PIPELINE.md       # Data pipeline operator documentation
├── eval/
│   └── README.md              # Private Evaluation Policy & held-out test set guidelines
├── model/
│   └── chunked_ce.py          # Memory-efficient chunked cross-entropy implementation
├── profiling/
│   ├── BENCHMARK_PROTOCOL.md  # Standardized benchmark protocol & spill detection rules
│   ├── bench_decode_graph.py  # Batch-1 eager vs CUDA graph decode benchmark
│   ├── bench_memory_recipe.py # 2x2 ablation matrix for 8-bit AdamW & checkpointing
│   ├── bench_mixers.py        # Sequence mixer pre-screen harness
│   └── memory_guard.py        # Three-state CUDA memory classifier (OK / TIGHT / SPILL)
├── results/
│   ├── week0_findings.md      # Canonical Week-0 findings source of truth
│   ├── decode_graph.csv       # Decode benchmark raw results
│   ├── env.json               # Verified hardware & package environment probe
│   ├── kernel_bench_gqa.csv   # GQA kernel benchmark data
│   ├── memory_recipe_500m.csv # 500M-shaped recipe ablation results
│   └── archive/               # Superseded & contaminated benchmark records
│       ├── README.md
│       └── memory_recipe_500m_contaminated_first_pass_2026-08-08.csv
├── scripts/
│   ├── check_env.py           # Environment probe & smoke test script
│   ├── make_sample_corpus.py  # Generates the tiny fixture corpus
│   ├── build_dataset.py       # End-to-end M1 driver
│   ├── recon_corpus.py        # M1.5: bounded real-corpus reconnaissance
│   └── audit_filter_precision.py # M1.5: per-predicate precision measurement
├── tests/
│   ├── test_chunked_ce.py     # Correctness & memory unit tests for chunked CE
│   ├── test_memory_guard.py   # Unit tests for memory status classification
│   ├── test_data_pipeline.py  # 97 checks across the M1 data pipeline
│   └── test_recon.py          # 55 checks across the M1.5 additions (no network)
├── CONTRIBUTING.md            # Contributor guidelines
├── LICENSE                    # Apache-2.0 License
├── PQode_0.5B_Master_Plan_v0.5.1.md # Master research plan
└── README.md                  # Main repository documentation
```

---

## Reproducibility Instructions

### 1. Verify Environment
Run the environment probe to confirm PyTorch, CUDA, and package availability:
```bash
python scripts/check_env.py --json results/env.json
```

### 2. Execute Unit Tests
Verify chunked cross-entropy gradient correctness and memory classifier logic:
```bash
python tests/test_chunked_ce.py
python tests/test_memory_guard.py
```

### 3. Run Benchmark Suite
- **8-bit AdamW Trajectory Correctness**:
  ```bash
  python profiling/bench_memory_recipe.py --correctness
  ```
- **500M-Shaped Recipe Benchmark (Variant D)**:
  ```bash
  python profiling/bench_memory_recipe.py --d-model 1024 --layers 28 --seq 4096 --variants D
  ```
- **CUDA Graph Decode Benchmark**:
  ```bash
  python profiling/bench_decode_graph.py --d-model 1024 --layers 28 --ctx 4096
  ```

---

## Private Evaluation Policy

To avoid evaluation dataset contamination and ground-truth answer leakage, all held-out test sets (including hidden FIM, ExecTrace, and Repair instances) are maintained in private external repositories. For details, see [`eval/README.md`](eval/README.md).

---

## License

This project is licensed under the **Apache License, Version 2.0**. See the [`LICENSE`](LICENSE) file for details.
