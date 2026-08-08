# Benchmark protocol — frozen 2026-08-09, corrected memory semantics

Any measurement used for a gate, recipe choice, or compute budget must follow
this protocol. The correction on 2026-08-09 replaces every earlier binary
`ok/SPILL`, 90%-of-VRAM, or `SATURATED` rule.

## Contamination failures this protocol prevents

1. **WDDM spill can masquerade as a completed run.** Windows can back logical
   CUDA allocations with shared system memory instead of raising OOM. Such a
   run completes but does not measure normal GPU-resident execution.
2. **Filtering stdout does not select work.** A command such as
   `--all | Select-String '^D '` still executes A/B/C before D. A prior spill
   contaminated the allocator state of every later cell in the same process.
3. **Near-full residency is not proof of spill.** `device_used` includes the
   CUDA context, libraries, workspaces, allocator cache, and other processes.
   It is capacity-pressure information only.

## Required execution procedure

```text
1. Fresh process per benchmark cell: one variant, one interpreter, one CUDA context.
2. Select the cell with a CLI option; never select by filtering output.
3. Warm up in-process and discard at least 5 warmup iterations.
4. Use at least 20 timed iterations per repeat and at least 5 repeats per final cell.
5. Randomize cell order across rounds for comparisons.
6. Record GPU memory, temperature, clocks, and competing CUDA processes.
7. Keep every completed run row. Derive medians from retained rows.
```

`empty_cache()` is not a substitute for process exit after a WDDM spill.

## Required memory measurements

Record all counters in bytes internally and report GiB (`bytes / 1024**3`):

```text
torch.cuda.max_memory_allocated()   peak live bytes owned by torch
torch.cuda.max_memory_reserved()    peak torch allocator pool
torch.cuda.mem_get_info()           driver free/total; device_used = total - free
physical_vram                       torch device property total_memory
```

`allocated` and `reserved` provide positive allocator-over-physical evidence.
`device_used` describes physical capacity pressure. It must remain in every row,
but near-full `device_used` alone must never produce `SPILL`.

## Exactly three memory states

The implementation source of truth is `profiling/memory_guard.py`.

### `SPILL`

Assign `SPILL` only when at least one positive-evidence condition holds:

```text
max_memory_allocated > physical_vram
OR max_memory_reserved > physical_vram
OR an external memory monitor directly observed paging/shared-memory migration
```

The timing is invalid for performance comparison and recipe selection. Preserve
the row as failure evidence. A throughput collapse can motivate inspection, but
throughput is neither a sufficient nor the primary spill criterion.

### `TIGHT`

Assign `TIGHT` when no `SPILL` condition holds and either capacity threshold is
met:

```text
max(allocated, reserved) >= 90% of physical_vram
OR device_used >= 95% of physical_vram
```

The timing is valid and remains in the dataset. The cell is not eligible as a
research-safe default because a workspace change, evaluation pass, longer
context, recurrent core, or concurrent desktop load may cross the boundary.

### `OK`

Assign `OK` when neither `SPILL` nor `TIGHT` applies. Timing is valid and the
cell may be considered for recipe selection, subject to the other validity
rules below.

OOM and Python/runtime errors are run outcomes, not fourth memory states. They
are stored separately as `run_status` and have no completed memory status.

## Corrected classification of verified Week-0 cells

| config | alloc GiB | reserved GiB | device GiB | tok/s | memory status |
|---|---:|---:|---:|---:|---|
| A @8192 | 17.41 | 18.10 | 11.99 | ~294 | `SPILL` |
| B @8192 | 15.52 | 15.83 | 11.99 | ~410 | `SPILL` |
| B @4096 | 9.45 | 10.19 | 11.73–11.99 | 7,630–7,815 | `TIGHT` |
| C @8192 | 6.60 | 8.12 | 9.52–9.67 | 6,834–6,878 | `OK` |
| D @8192 | 3.98 | 4.68 | 5.88 | historical median 7,069 | `OK` |
| D @16384 | 5.35 | 6.52 | 7.71 | 6,858–6,891 | `OK` |
| D @32768 | 8.63 | 9.96 | 11.58–11.60 | 7,009–7,011 | `TIGHT` |

The B@4096 and D@32768 classifications demonstrate the rule: high physical
residency means capacity pressure, not WDDM spill.

## Timing and statistical summaries

```text
PRIMARY    median tok/s across all valid retained run rows
REPORT     mean, CV%, min, max, n, plus every run row
PAIRED     compute each within-round ratio (D/B, D/C, ...) and summarize ratios
```

The eight retained clean D@8192 rows are:

```text
7,082 / 6,962 / 7,095 / 7,025 / 7,056 / 6,667 / 7,083 / 7,105 tok/s
median 7,069 tok/s
```

The 6,667 tok/s row is valid and must not be removed post-hoc. The three paired
D/C rounds suggest a small benefit or no obvious checkpointing-plus-8-bit
penalty, but three rounds do not establish a statistically reliable +3% win.

## Gate A systems pre-screen is not Gate A

The next mixer benchmark is named the **Gate A systems pre-screen**. It may
measure only training/decode throughput, VRAM, kernel viability, numerics, and
platform stability. It must not select or change the architecture by itself.

```text
kernel unavailable or unstable
    -> hybrid branch blocked; retain the GQA default

training clearly below GQA AND decode < 0.9x GQA
    -> do not advance on systems evidence alone

training >= approximately 1.10x GQA AND decode >= 0.9x GQA
    -> eligible for the quality-controlled Gate A comparison

important pre-declared architecture/quality rationale
    -> may advance to the quality comparison despite missing the speed threshold
```

Advancing means only that the mixer has earned a trained, quality-controlled
comparison. Gate A still evaluates held-out quality, quality improvement,
identifier retrieval, generation health, compile rate, and decode under the
master plan's frozen criteria.

## Validity and rejection rules

A timing is rejected only for a pre-declared reason:

```text
memory_status == SPILL
run exited with OOM or another error
a competing CUDA process was present
thermal throttling or anomalously low clocks were recorded
the command did not execute the declared cell/protocol
```

`TIGHT` timings are kept but excluded from safe-default selection. An unusual
throughput value alone is retained, annotated, and rerun; it is not deleted or
converted to `SPILL` after inspection.

## Provenance and artifact rules

Every canonical row must identify: run/summary record type, run group, round or
repeat, shape, context, tokens per step, optimizer/checkpoint settings, CE chunk,
throughput, all three memory views, physical VRAM, memory status, timing validity,
selection eligibility, date, and source provenance.

If historical stdout contains only a verified range, store it as a
`verified_summary` row with explicit low/high fields. Do not invent missing
run-level values. Raw rows and derived summaries must be distinguishable.

Never overwrite a contaminated artifact. Move it under `results/archive/` with
a dated name and create a new canonical file. The canonical Week-0 memory source
is `results/memory_recipe_500m.csv`; the archived first pass has no standing for
recipe or throughput claims.
