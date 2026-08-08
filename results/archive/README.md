# Superseded & Contaminated Benchmark Archive

## Archive Policy

Historical or superseded benchmark measurements **must never be used as canonical benchmark results** for recipe selection, compute budgeting, or architectural decisions.

Canonical results are identified explicitly in `results/week0_findings.md` and governed by `profiling/BENCHMARK_PROTOCOL.md`.

## Contents

- `memory_recipe_500m_contaminated_first_pass_2026-08-08.csv`:
  - **Reason for Archive**: Contaminated first-pass run on Windows WDDM. In this early pass, all four variants were executed sequentially within a single Python process. Prior spilling variants altered allocator caching state and memory fragmentation for subsequent cells in the same process, and driver memory residency (`device_used`) was misclassified as physical WDDM spill.
  - **Canonical Replacement**: `results/memory_recipe_500m.csv`, generated using fresh single-cell processes and the three-state memory classifier (`OK`, `TIGHT`, `SPILL`) defined in `profiling/memory_guard.py`.
