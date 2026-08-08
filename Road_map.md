# PQode Roadmap — Phase 1: Systems & Research Foundation

> **Status:** ✅ Complete / Frozen  
> **Scope:** This file records only the first phase of PQode — the systems, benchmarking, memory, reproducibility, and repository work completed before real model training begins.
>
> **Rule:** Results in this phase may change implementation choices, but must not silently change the frozen model architecture. Any architectural change requires explicit measurement evidence.

---

## Phase 1 Goal

Before spending days or weeks training real models, prove that:

1. the target hardware can run the planned model shapes,
2. benchmark results are trustworthy,
3. Windows/WDDM memory behavior is understood,
4. training memory has a workable recipe,
5. decode benchmarking measures the model rather than Python/CUDA launch overhead,
6. the repository is reproducible and safe to publish,
7. stale or contaminated measurements cannot become the source of truth again.

This phase is intentionally about **systems feasibility**, not model quality.

---

# 1. Environment & Hardware Baseline

Reference machine:

```text
GPU:     NVIDIA RTX 4070 12 GB
CPU:     Ryzen 7 7700X
RAM:     ~31 GB usable
OS:      Windows 10
Python:  3.12.3
PyTorch: 2.6.0+cu124
CUDA:    12.4 build
bf16:    supported
```

Initial environment probe also established:

```text
Triton:     missing
FLA:        missing
flash-attn: missing
```

This means the default GQA path was usable, but GDN-2/KDA could not yet be benchmarked through FLA.

Artifacts:

```text
scripts/check_env.py
results/env.json
configs/hardware.yaml
```

---

# 2. Clean GQA Training Throughput Baseline

Model-shaped stacks were benchmarked using:

```text
RMSNorm
GQA
SwiGLU
tied 32K embedding
bf16
AdamW
```

Important clean measurements:

```text
d384 / L12 @ 2K context  ≈ 64,457 tok/s
d384 / L12 @ 8K context  ≈ 47,110 tok/s

d640 / L16 @ 2K context  ≈ 32,262 tok/s
d640 / L16 @ 4K context  ≈ 26,782 tok/s
d640 / L16 @ 8K context  ≈ 20,435 tok/s
```

The measured `d640/L16 @4K = 26,782 tok/s` replaced an earlier interpolation and became the real Stage-C/D planning baseline.

Artifacts:

```text
profiling/bench_mixers.py
results/kernel_bench_gqa.csv
results/kernel_bench_d640_4k.csv
```

---

# 3. Wall-Clock Budget Correction

The original planning table assumed effective throughput levels above what this RTX 4070 could physically provide.

Therefore:

```text
Old theoretical wall-clock tables → superseded
Measured tok/s                   → canonical planning basis
```

Using the measured 120M-shaped baseline:

```text
3B tokens   ≈ 31 h
5B tokens   ≈ 52 h
8B tokens   ≈ 83 h
12B tokens  ≈ 125 h
15B tokens  ≈ 156 h
20B tokens  ≈ 208 h
```

This established an important project rule:

> Token budgets must be derived from measured throughput on the actual hardware, not optimistic FLOP tables.

---

# 4. Decode Benchmark Investigation

## 4.1 Eager decode result

Initial batch-1 eager decode showed approximately constant per-layer latency across width and context.

Example:

```text
d384 / L12 @2K  ≈ 99 tok/s
d640 / L16 @2K  ≈ 75 tok/s
```

At first this looked like:

> depth dominates and width is nearly free.

That conclusion was **retracted**.

## 4.2 Root cause

The eager benchmark was dominated by CUDA kernel-launch overhead.

Therefore eager mode was measuring runtime overhead more than architecture scaling.

## 4.3 CUDA graphs

A CUDA-graph decode path was implemented.

Representative results:

```text
d384 / L12 @2K
eager   ≈ 10.32 ms/token
graph   ≈ 1.67 ms/token
speedup ≈ 6.16×

d640 / L16 @4K
eager   ≈ 14.00 ms/token
graph   ≈ 3.96 ms/token
speedup ≈ 3.54×
```

The graph measurements revealed the real behavior:

- context length matters strongly,
- width is not free,
- launch overhead had hidden architecture scaling,
- speedup shrinks as real GPU work increases.

## 4.4 500M-shaped decode

Canonical rerun:

```text
shape: d1024 / L28
context: 4096

eager:       45.674 tok/s
CUDA graph: 120.739 tok/s
```

A historical prose-only ~134 tok/s result is retained only as a historical observation.

### Frozen methodological rule

> **Gate A decode comparisons must use CUDA graphs or equivalent launch-overhead elimination.**

Artifacts:

```text
profiling/bench_decode_graph.py
results/decode_graph.csv
```

---

# 5. WDDM Spill Discovery

Windows WDDM can silently move CUDA allocations into shared/system RAM instead of producing a clean CUDA OOM.

This created benchmark runs that:

- appeared to execute successfully,
- reported plausible numbers,
- were actually paging through system memory,
- could become dramatically slower.

Example of true spill:

```text
A
allocated: 17.41 GB
reserved:  18.10 GB
device:    11.99 GB
throughput: 294 tok/s
```

This was more than 20× slower than a healthy configuration.

Task Manager also showed:

```text
Dedicated GPU memory ≈ full
Shared GPU memory    ≈ several GB
```

This established that a simple “did CUDA crash?” test is insufficient on Windows.

---

# 6. Benchmark Contamination Bug

The first memory-recipe 2×2 experiment was invalidated.

The problem:

```text
A → B → C → D
```

were run in the same process.

Variant A spilled first, leaving the process/allocator in a contaminated state for later measurements.

A second bug was also found:

```powershell
Select-String
```

was filtering output, not selecting which variant was executed.

Therefore old results that followed A were marked non-canonical.

### Fix

All important memory benchmark cells now use:

- fresh Python process per cell,
- explicit `--variants`,
- randomized order,
- warmup before timing,
- multiple repeats,
- no post-hoc outlier deletion.

The contaminated first-pass CSV was archived rather than deleted.

Artifacts:

```text
results/archive/
results/archive/memory_recipe_500m_contaminated_first_pass_2026-08-08.csv
results/archive/README.md
```

---

# 7. Benchmark Statistical Protocol

The benchmark protocol was frozen.

Core rules:

```text
fresh process per cell
warmup before timing
multiple repeats
randomized cell order
median as primary throughput statistic
report mean / CV / min / max
paired ratios where appropriate
no post-hoc outlier deletion
```

One D variance sample included:

```text
7025
7056
6667
7083
7105
```

The 6,667 run was **not deleted**.

Reported noise:

```text
median ≈ 7,056 tok/s
CV     ≈ 2.6%
```

This became the honest current noise floor.

Artifacts:

```text
profiling/BENCHMARK_PROTOCOL.md
```

---

# 8. Chunked Cross-Entropy

The LM head/logit tensor was identified as a major memory cost.

A custom chunked CE implementation was built:

```text
model/chunked_ce.py
```

Design:

- produce logits one chunk at a time,
- avoid materializing the full logits tensor,
- recompute logits during backward,
- analytic backward path.

Correctness suite:

```text
11 / 11 passed
```

Verified:

- loss
- hidden gradients
- weight gradients
- chunk-size invariance
- ignore_index
- z-loss
- bf16 behavior

Standalone memory reduction at large token count was approximately:

```text
full logits:   6.06 GB
chunk 1024:    0.73 GB
chunk 512:     0.48 GB
```

Chunked CE became part of the memory-efficient training recipe.

Artifacts:

```text
model/chunked_ce.py
tests/test_chunked_ce.py
```

---

# 9. 8-bit AdamW

`bitsandbytes 0.50.0` was installed in an isolated environment:

```text
.venv-bnb
```

The environment inherited the existing PyTorch installation instead of duplicating it.

A correctness smoke test compared fp32 AdamW against AdamW8bit on a learnable task.

Final verification:

```text
4 / 4 passed
```

The initial random-target test was discarded because random targets make “does loss descend?” meaningless.

Important conclusion:

> 8-bit AdamW is usable on this Windows + RTX 4070 setup, but correctness smoke tests are not proof of long-run optimizer equivalence.

---

# 10. Activation Checkpointing

Activation checkpointing was implemented for the 500M-shaped stack.

The first interpretation incorrectly suggested checkpointing was nearly free.

Clean measurements later showed:

> checkpointing has a real recomputation cost when compared at the same microbatch.

Example at 4,096 tokens/micro-step:

```text
B: 8-bit only              ≈ 7.6–7.8k tok/s
D: 8-bit + checkpoint      ≈ 6.5k tok/s
```

So checkpointing is **not free**.

However it provides extremely large memory savings and enables a larger practical microbatch.

---

# 11. Clean 500M-Shaped Memory 2×2

Target shape:

```text
d_model = 1024
layers  = 28
context = 4096
```

Variants:

```text
A = fp32 optimizer, no checkpoint
B = 8-bit optimizer, no checkpoint
C = fp32 optimizer, checkpoint
D = 8-bit optimizer, checkpoint
```

Clean results at 8,192 tokens/micro-step:

```text
A
SPILL
294 tok/s
alloc 17.41
reserved 18.10
device 11.99

B
SPILL
~406–417 tok/s
alloc 15.52
reserved 15.83
device 11.99

C
OK
6,878 / 6,872 / 6,834 tok/s
alloc 6.60
reserved 8.12
device ~9.5

D
OK
7,082 / 6,962 / 7,095 tok/s
alloc 3.98
reserved 4.68
device 5.88
```

### Findings

At 8,192 tokens/micro-step:

- 8-bit optimizer alone is insufficient.
- checkpointing is load-bearing.
- checkpointing + 8-bit gives substantial VRAM headroom.
- D showed no obvious throughput penalty relative to C.
- the observed ~3% D/C advantage is suggestive, not statistically established.

---

# 12. Corrected Memory Guard

A critical false-positive was later discovered.

`B @4096` initially triggered SPILL because `device_used` was near full VRAM.

But:

```text
allocated: 9.45 GB
reserved: 10.19 GB
throughput: ~7.6–7.8k tok/s
```

showed that it still fit logically and was not undergoing the catastrophic WDDM thrashing seen in true spill cases.

The classifier was therefore changed from binary to three states:

```text
OK
TIGHT
SPILL
```

Examples after correction:

```text
B @4096 → TIGHT
D @8192 → OK
B @8192 → SPILL
```

Regression test:

```text
8 / 8 passed
```

Artifacts:

```text
profiling/memory_guard.py
tests/test_memory_guard.py
```

---

# 13. Clean Microbatch Study

## B — 8-bit without checkpointing

At 4,096 tokens/micro-step:

```text
B @4096
TIGHT
~7,630–7,815 tok/s
alloc 9.45 GB
reserved 10.19 GB
device near full
```

This is the maximum-throughput fixed-depth regime observed so far, but it leaves almost no practical device headroom.

At 8,192:

```text
B @8192
SPILL
~410 tok/s
```

Therefore B cannot safely scale to the larger microbatch.

## D — 8-bit + checkpointing

Measured sweep:

```text
4096
~6,511–6,565 tok/s
device 5.27 GB

8192
historical planning median ~7,069 tok/s
device 5.88 GB

16384
~6,858–6,891 tok/s
device 7.71 GB

32768
~7,009–7,011 tok/s
device ~11.6 GB
TIGHT
```

### Decision

🔒 **D @8192 is the research-safe default.**

Reason:

- better throughput than D@4096,
- faster than D@16384,
- approximately as fast or faster than D@32768,
- vastly more VRAM headroom than D@32768,
- leaves room for future recurrent-state/TBPTT memory.

Current default:

```text
chunked CE
AdamW8bit
activation checkpointing
context 4096
8192 tokens/micro-step
```

---

# 14. 500M-Shaped Systems Feasibility

The Phase-1 result is:

> **The d1024/L28 500M-shaped configuration is systems-feasible on the reference RTX 4070 12 GB.**

This means:

```text
memory fit:     demonstrated
forward/backward: demonstrated
optimizer:      demonstrated in smoke tests
decode:         measured
benchmarking:   reproducible enough for research use
```

It does **not** mean:

```text
500M trained model exists
30B-token stability proven
Gate S passed
real data pipeline complete
recurrence validated
quality demonstrated
```

Historical D@8192 planning throughput:

```text
~7,069 tok/s
```

At this rate, a hypothetical 30B-token continuous run is on the order of ~49 raw GPU-days before operational overhead.

Therefore 500M moved from:

```text
"Can this card run it?"
```

to:

```text
"Would spending this much calendar/GPU time be scientifically justified?"
```

---

# 15. Public Repository Preparation

Phase 1 also converted the project into a public-ready research repository.

Completed:

- [x] Git repository initialized at `pqode/`
- [x] Apache-2.0 license
- [x] README
- [x] CONTRIBUTING
- [x] `.gitignore`
- [x] private-evaluation policy
- [x] machine-specific path sanitization
- [x] contaminated-results archive policy
- [x] canonical results separated from historical results
- [x] secret scan
- [x] unit/regression verification
- [x] master plan moved to repo root
- [x] initial release commit created

Initial release commit:

```text
4459c2e
feat: initial release of PQode 0.5B research codebase
```

Remote:

```text
https://github.com/MASTER-TANKHUN/Project-Qode.git
```

---

# 16. Phase-1 Verification Summary

Completed verification:

```text
Memory guard tests:       8/8 passed
Chunked CE tests:        11/11 passed
AdamW8bit correctness:    4/4 passed
Python syntax compile:    passed
Result CSV schemas:       validated
Canonical invariants:     passed
Environment probe:        passed
```

Windows CP874 console encoding caused one test invocation to stop; rerunning with UTF-8 enabled passed.

---

# 17. Superseded Conclusions

These statements must NOT be reused:

### ❌ “Depth dominates decode; width is nearly free.”

Superseded by CUDA-graph measurements.

### ❌ “Any device usage near 90–100% VRAM is SPILL.”

Superseded by the `OK / TIGHT / SPILL` classifier.

### ❌ “8-bit optimizer alone makes the 500M recipe fit at 8192.”

False. B@8192 spills.

### ❌ “Checkpointing is free.”

False. It has measurable recomputation cost at equal microbatch.

### ❌ “4096 tokens/micro-step is the default 500M recipe.”

Superseded by the clean D microbatch study.

### ❌ “The optimizer is the dominant remaining memory blocker.”

Clean 2×2 measurements showed activation checkpointing is the load-bearing optimization at the tested 8192-token workload.

### ❌ “Historical ~134 tok/s is the canonical 500M-shaped CUDA-graph decode result.”

Canonical rerun is 120.739 tok/s.

---

# 18. Frozen Phase-1 Decisions

The following decisions are frozen unless later measurements directly require revision:

```text
Benchmark cells use fresh processes.

No post-hoc outlier deletion.

CUDA-graph/equivalent launch-overhead elimination
is required for architecture decode comparisons.

Memory classification uses:
OK / TIGHT / SPILL.

Contaminated measurements remain archived and
must not be used as canonical results.

500M-shaped research-safe recipe:
chunked CE
+ AdamW8bit
+ activation checkpointing
+ context 4096
+ 8192 tokens/micro-step.

Do not optimize Phase-1 plumbing further unless
it blocks a later scientific experiment.
```

---

# 19. Phase-1 Open Items

These are intentionally left for later phases rather than extending Phase 1 indefinitely:

- [ ] Fill `availability.hours_per_week`
- [ ] Record dedicated-machine availability
- [ ] Record project deadline if one exists
- [ ] Triton-Windows bring-up in a separate environment
- [ ] FLA / GDN-2 / KDA measurement
- [ ] Real tokenizer
- [ ] Real training dataset
- [ ] Real 40M trained baseline
- [ ] Private FIM / ExecTrace / Repair suites
- [ ] Recurrence implementation
- [ ] Long-run optimizer stability
- [ ] Gate A
- [ ] Gate R
- [ ] Gate R+
- [ ] Gate S

These belong to later roadmap phases.

---

# 20. Phase-1 Final Status

```text
SYSTEMS FOUNDATION             PASS
BENCHMARK HYGIENE              PASS
MEMORY FEASIBILITY             PASS
500M-SHAPED EXECUTION          PASS
500M MODEL QUALITY             NOT TESTED
REAL PRETRAINING               NOT STARTED
RECURRENCE HYPOTHESIS          NOT TESTED
SCALE-UP GATES                 NOT PASSED
```

## Phase-1 conclusion

PQode now has a trustworthy enough systems foundation to begin real model research.

The next phase should move away from synthetic/random-weight systems work and begin the actual tokenizer/data/training pipeline.

**Phase 1 is frozen.**
