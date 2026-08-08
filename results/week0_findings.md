# Week-0 findings — reconciled source of truth

**Measured:** 2026-08-08 to 2026-08-09  
**Reconciled:** 2026-08-09  
**Hardware:** RTX 4070 11.99 GiB, Ryzen 7 7700X, 31.2 GiB RAM, Windows 10  
**Software:** Python 3.12.3, torch 2.6.0+cu124, bf16; Triton/FLA absent

This file supersedes its earlier same-day draft. Historical conclusions are
retained in the supersession ledger at the end rather than left contradictory.
Memory terms follow `profiling/BENCHMARK_PROTOCOL.md`: exactly `OK`, `TIGHT`,
or `SPILL`.

## Current Week-0 conclusions

1. The master plan's 35/60/200 effective-TFLOP/s budget table is unreachable on
   this 29.1-TFLOP/s-peak card. Budget from measured tokens/s.
2. Canonical d1024/L28/4K decode is 45.674 tok/s eager and 120.739 tok/s with
   CUDA graphs. CUDA graphs still remove launch overhead decisively; neither
   decode result can decide Gate A by itself.
3. The 500M-shaped d1024/L28 training path is **systems-feasible** with chunked
   CE, 8-bit AdamW, and activation checkpointing. It remains scientifically and
   operationally ungated; memory feasibility alone does not pass Gate S.
4. Activation checkpointing is load-bearing and is not free. At the same
   4,096-token microbatch, B (8-bit, no checkpointing) is about 17% faster than
   D (8-bit plus checkpointing).
5. D at 8,192 tokens/step recovers most of that throughput while retaining about
   6.11 GiB of physical device headroom. It is the current research-safe default.
6. Near-full `device_used` alone is capacity pressure (`TIGHT`), not WDDM spill.
7. The clean historical D@8192 median is 7,069 tok/s across all eight retained
   runs, including the 6,667 tok/s run.
8. Three paired D/C rounds suggest a small benefit or no obvious penalty; they
   do not establish a statistically reliable +3% advantage.

## F1. Measured training throughput replaces the plan's wall-clock table

The master plan budgets at 35/60/200 effective TFLOP/s. The RTX 4070's dense
bf16 tensor peak is 29.1 TFLOP/s, so even the lowest column is above hardware
peak. Measured effective throughput was 5.2–12.9 TFLOP/s by the plan's
`6 × non_embedding_params × tok/s` approximation.

Clean model-shaped GQA measurements at 4,096 tokens/micro-step:

| Shape | Context | tok/s | effective TFLOP/s* | peak allocated |
|---|---:|---:|---:|---:|
| d384 L12 (~40M rung) | 2K | 64,457 | 7.08 | 3.19 GiB |
| d384 L12 | 8K | 47,110 | 5.17 | 5.92 GiB |
| d640 L16 (~120M rung) | 2K | 32,262 | 12.94 | 5.16 GiB |
| d640 L16 | 4K | 26,782 | 10.75 | 5.15 GiB |
| d640 L16 | 8K | 20,435 | 8.20 | 9.09 GiB |

\* This approximation excludes the LM-head GEMM and attention. Use tok/s, not
this TFLOP/s column, for scheduling.

At 26,782 tok/s, the Stage C d640/L16 4K ladder costs approximately:

| tokens | raw wall-clock |
|---:|---:|
| 3B | 31 h |
| 5B | 52 h |
| 8B | 83 h |
| 12B | 125 h |
| 15B | 156 h |
| 20B ceiling | 208 h |

Stage D1 costs about 16.5 fixed-depth runs under the plan's 2.25× recurrence
assumption. The adaptive Stage C stop remains the highest-leverage budget
decision: 5B versus 15B is roughly 46–71 versus 139–214 days including the
plan's 1.3–2.0 overhead factor.

## F2. Eager decode is launch-bound; CUDA graphs expose real scaling

Eager per-layer cost stayed near 0.8–0.9 ms across width and context, which made
width falsely appear free. CUDA graphs reduced launch overhead and exposed the
context/KV cost:

| Shape | ctx | eager ms/token | graph ms/token | graph tok/s | speedup |
|---|---:|---:|---:|---:|---:|
| d384 L12 | 2K | 10.32 | 1.67 | 597 | 6.16× |
| d384 L12 | 4K | 10.10 | 2.47 | 405 | 4.09× |
| d384 L12 | 8K | 10.01 | 4.69 | 213 | 2.13× |
| d640 L16 | 2K | 14.20 | 2.82 | 354 | 5.03× |
| d640 L16 | 4K | 14.00 | 3.96 | 253 | 3.54× |
| d640 L16 | 8K | 13.17 | 6.39 | 157 | 2.06× |

Consequences:

- Gate A decode comparisons must use CUDA graphs or an equivalent
  launch-overhead elimination for every mixer.
- Context cost dominates at longer contexts; width is neither universally free
  nor well measured by eager mode.
- These are fixed-position steady-state points, not averages over a growing
  generation sequence.

The earlier d1024/L28 4K result was reported only in prose as approximately
134 tok/s; no raw row existed. The required reconciliation rerun appended these
raw rows to `results/decode_graph.csv`:

| shape | ctx | mode | ms/token | tok/s | peak allocated |
|---|---:|---|---:|---:|---:|
| d1024 L28 | 4K | eager | 21.894 | 45.674 | 0.771 GiB |
| d1024 L28 | 4K | CUDA graph | 8.282 | 120.739 | 0.787 GiB |

Command: `bench_decode_graph.py --d-model 1024 --layers 28 --ctx 4096
--warmup 5 --iters 20 --inner 32 --out results/decode_graph.csv --append`.
The current raw result is about 10% below the prose-only historical value.
**120.739 tok/s is canonical from this point forward and must be used in every
new budget, projection, and document.** Retain ~134 only as a historical
observation. The earlier ~128 tok/s projection and ~134 tok/s prose result were
slightly optimistic, but the methodology survives: CUDA graphs still remove
launch overhead decisively. This variance does not support an architecture
change.

## F3. Chunked cross-entropy is correct and useful

`model/chunked_ce.py` computes logits in chunks and recomputes them in backward.
The existing correctness suite checks loss, hidden/weight gradients, chunk-size
invariance, ignore-index behavior, z-loss, bf16, and memory.

At 16,384 tokens × 32,768 vocab, d640:

| loss path | peak incremental memory | reduction vs full logits |
|---|---:|---:|
| full logits | 6.06 GiB | — |
| chunk 512 | 0.48 GiB | 12.5× |
| chunk 1024 | 0.73 GiB | 8.2× |
| chunk 2048 | 1.23 GiB | 4.9× |
| chunk 4096 | 2.23 GiB | 2.7× |

The full-model throughput cost was about 13–15%. Chunk size remains a
memory/throughput dial: use the largest chunk that fits.

## F4. Corrected memory semantics

The original `>90% physical VRAM => SPILL` rule was false. The driver view
contains allocator cache, context, libraries, and workspaces, and WDDM may show
near-full residency without paging.

```text
SPILL  allocator allocated/reserved exceeds physical VRAM, or paging is observed
TIGHT  within physical VRAM but >=90% torch usage or >=95% driver residency
OK     neither condition
```

Throughput is diagnostic context, not a spill classifier. TIGHT timing is valid
but the cell is excluded from safe-default selection. See the protocol and
`profiling/memory_guard.py` for the exact rule.

## F5. Clean 500M-shaped memory recipe

Shape: d1024/L28, 32K tied vocab, chunked CE, fresh process per cell. Variants:

```text
A  fp32 AdamW, no checkpointing
B  8-bit AdamW, no checkpointing
C  fp32 AdamW, activation checkpointing
D  8-bit AdamW, activation checkpointing
```

### Clean 8,192-token 2×2

| variant | memory status | tok/s runs | alloc | reserved | device |
|---|---|---|---:|---:|---:|
| A | `SPILL` | ~294 | 17.41 | 18.10 | 11.99 |
| B | `SPILL` | 417 / 407 / 406 | 15.52 | 15.83 | 11.99 |
| C | `OK` | 6,878 / 6,872 / 6,834 | 6.60 | 8.12 | 9.52–9.67 |
| D | `OK` | 7,082 / 6,962 / 7,095 | 3.98 | 4.68 | 5.88 |

The B and A timings at 8,192 are invalid because allocator demand exceeds
physical VRAM. Their rows remain as spill evidence.

The three paired D/C ratios are 1.0297 / 1.0131 / 1.0382. This consistent
direction suggests a small benefit or no obvious D penalty, but only three
paired rounds were collected. It is not a statistically established +3% win.

### Checkpointing cost at an equal, fitting microbatch

At 4,096 tokens/step, B is `TIGHT` but does not spill and delivers
7,630–7,815 tok/s. D delivers 6,511–6,565 tok/s. Therefore checkpointing is not
free: B is about 17% faster at the same microbatch.

D@8192 recovers to the clean historical median of 7,069 tok/s while holding
device usage to 5.88 GiB, leaving about 6.11 GiB of physical headroom. This is
why D@8192, rather than D@4096, is the current research-safe default.

### Retained D@8192 history

All eight clean D rows are retained:

```text
7,082 / 6,962 / 7,095 / 7,025 / 7,056 / 6,667 / 7,083 / 7,105 tok/s
historical median = 7,069 tok/s
```

The 6,667 row is not deleted. Removing it after seeing the result would be
post-hoc cleaning and would understate variance.

### Context/microbatch sweep for D and B

| config | tok/s | alloc | reserved | device | status |
|---|---:|---:|---:|---:|---|
| B @4096 | 7,630–7,815 | 9.45 | 10.19 | 11.73–11.99 | `TIGHT` |
| D @4096 | 6,511–6,565 | — | — | 5.27 | `OK` |
| D @8192 | median 7,069 | 3.98 | 4.68 | 5.88 | `OK` |
| D @16384 | 6,858–6,891 | 5.35 | 6.52 | 7.71 | `OK` |
| D @32768 | 7,009–7,011 | 8.63 | 9.96 | 11.58–11.60 | `TIGHT` |

D@32768 is not spill: allocator demand remains below physical VRAM and its
timing remains valid. It is TIGHT and unsuitable as the default because physical
residency leaves too little operational margin.

## F6. What memory optimization actually buys

The clean evidence reverses the contaminated first-pass diagnosis:

- Activation checkpointing is load-bearing at 8,192 tokens/step; without it,
  A and B exceed physical VRAM.
- The 8-bit optimizer still matters, reducing the C→D allocator footprint by
  about 2.62 GiB at the measured point.
- The optimizer is not the dominant remaining memory blocker. Checkpointing
  changes the activation footprint more, while 8-bit state provides additional
  headroom.
- The selected recipe is the combination, not either feature in isolation.

The old `results/memory_recipe_500m.csv` was the contaminated in-process pass.
It is archived under `results/archive/` and has no standing. The regenerated
canonical CSV preserves clean run rows, derived summaries, provenance, and
explicit range-only summaries where raw stdout was never saved.

## F7. Current gate and milestone status

| item | status after reconciliation |
|---|---|
| Hardware declaration | GPU/VRAM filled; hours/week, dedicated status, deadline still TODO |
| Track | A (research) |
| Gate A | not decided; GQA remains default because Triton/FLA hybrid path is unavailable |
| GQA decode method | CUDA graphs required and measured |
| 500M-shaped status | **systems-feasible, scientifically and operationally ungated**; D@8192 is `OK` |
| Gate R / R+ | not started |
| Gate S | **not evaluated and not passed**; R, R+, 300M replication, schedule, data, and budget prerequisites remain |

Memory is no longer the stated blocker for Gate S. That does not open Gate S:
the measured object is a random-weight shape benchmark, and the plan requires
the earlier scientific gates plus an operator-supplied availability budget.

## F8. Dependency constraint

Triton is absent on this Windows environment. This blocks FLA GDN-2/KDA and
`torch.compile`, but not CUDA graphs or the full-GQA default. Therefore Gate A
can currently default to GQA but cannot claim that a measured hybrid lost.

No architecture change follows from this dependency state.

## Week-0 freeze

Week-0 is complete. Do not continue local throughput tuning or chase a higher
D median without new evidence that it blocks the research. Freeze this default:

```text
d1024 / L28
context 4096
8192 tokens per micro-step
chunked CE
AdamW8bit
activation checkpointing

planning throughput    historical median ~7,069 tok/s
device footprint       ~5.88 GiB
memory status          OK, with recurrence headroom
```

B@4096 (about 7,630–7,815 tok/s, `TIGHT`) remains the maximum-throughput
fixed-depth reference. It is not the default training recipe.

## Explicit supersession ledger

| stale statement | status | corrected conclusion |
|---|---|---|
| `>90% VRAM means SPILL` | **superseded** | only allocator-over-physical or observed paging is SPILL; near-full residency is TIGHT |
| `checkpointing is free` | **superseded** | B is ~17% faster than D at the same 4,096-token microbatch |
| `4,096 tokens/step is the default` | **superseded** | it was a conservative early point; D@8192 is the current safe default |
| `optimizer memory is the dominant remaining blocker` | **superseded** | checkpointing is load-bearing; 8-bit state adds headroom |
| `D/C has a proven +3% paired advantage` | **superseded** | three paired rounds only suggest a small benefit/no obvious penalty |
| `500M is memory-blocked / Gate S memory prerequisite failed` | **superseded** | 500M is systems-feasible but scientifically and operationally ungated; Gate S remains unpassed |
| contaminated four-row CSV is canonical | **superseded** | archived; clean run-level/provenance CSV is canonical |
| eager decode argues for wider/shallower architecture | **retracted** | eager measured launch overhead; frozen d1024/L28 architecture remains unchanged |

## Open items

- Operator must fill `hours_per_week`, `dedicated`, and `deadline` in
  `configs/hardware.yaml` before any long-run schedule is authorized.
- Raw individual stdout rows were not saved for several context-sweep cells;
  their verified ranges are stored as summary records rather than invented
  run values.
- Gate A still lacks GDN-2/KDA training and CUDA-graph decode measurements on
  this hardware.
- CUDA graphs have not been integrated into training; current training steps
  are not launch-bound enough to justify that experiment yet.

## Artifact map

- `scripts/check_env.py` → `results/env.json`
- `profiling/bench_mixers.py` → `results/kernel_bench_gqa.csv`,
  `results/kernel_bench_d640_4k.csv`
- `profiling/bench_decode_graph.py` → `results/decode_graph.csv`
- `profiling/bench_memory_recipe.py` → `results/memory_recipe_500m.csv`
- `profiling/memory_guard.py` + `tests/test_memory_guard.py` → corrected status semantics
- `configs/hardware.yaml` → hardware declaration and remaining operator inputs

## Next work after the Week-0 freeze

First fill `hours_per_week`, `dedicated`, and `deadline`; these convert GPU-days
into real calendar months. Then create a separate `.venv-fla` or
`.venv-triton`. Do not modify the main environment or `.venv-bnb`.

Run smoke checks in this order and stop on the first failure:

```text
Triton compile + launch
FLA import
GDN-2 forward
GDN-2 forward + backward
KDA forward
KDA forward + backward
finite numerics
tiny correctness/reference check
```

Only after every smoke check passes, run the **Gate A systems pre-screen** for
GQA/GDN-2/KDA at d384 and d640. Training uses fresh processes, randomized order,
at least five repeats per cell, median-primary reporting, and paired ratios.
Decode uses CUDA graphs for every mixer at matched context/dtype/batch. Record
tok/s, ms/step, allocated, reserved, device, `OK/TIGHT/SPILL`, temperature, and
SM clock.

This pre-screen cannot pass or fail Gate A. It measures kernel viability,
systems stability, throughput, decode, and VRAM only. A mixer with training
throughput around 1.10× GQA and decode at least 0.9× GQA merely earns entry into
the quality-controlled comparison. An important architecture/quality rationale
may also justify entry below the speed threshold. Gate A itself still requires
the held-out quality and quality-improvement criteria in the master plan.
