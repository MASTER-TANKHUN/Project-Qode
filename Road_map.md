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

---
---

# PQode Roadmap — Phase 2 / M1: Tokenizer & Data Pipeline Foundation

> **Status:** ✅ Implemented and validated on a tiny corpus. Not yet run on a real corpus.
> **Scope:** Deterministic ingestion, filtering, dedup, repository-disjoint splitting, a 32K code BPE tokenizer, FIM, packing, and a MEASURED/NOT-MEASURED data-quality report.
>
> **No model was trained in this phase.** Phase-1 conclusions are untouched.

---

## Phase 2 Goal

Produce a corpus and tokenizer the 40M baseline (M2) can be trained on, with the same evidential standard Phase 1 established: measured rather than assumed, and honest about what was not measured.

---

## 1. Deliverables

```text
data_pipeline/schema.py       canonical record (master plan §26.1), deterministic hashing
data_pipeline/ingest.py       adapter interface + LocalDirectorySource
data_pipeline/language.py     extension/filename/shebang language detection
data_pipeline/filters.py      11-filter chain with per-reason byte attribution
data_pipeline/dedup.py        exact + MinHash/LSH near-duplicate
data_pipeline/split.py        repository-disjoint, lineage-aware, seeded
data_pipeline/tokenizer.py    32K byte-level BPE + special-token registry
data_pipeline/fim.py          lossless PSM/SPM fill-in-the-middle
data_pipeline/pack.py         deterministic sequence packing
data_pipeline/exclusions.py   private-eval contamination protection
data_pipeline/report.py       MEASURED / NOT MEASURED reporting
data_pipeline/pipeline.py     stage orchestration

scripts/make_sample_corpus.py generates the committed tiny fixture corpus
scripts/build_dataset.py      end-to-end driver

configs/data_pipeline.yaml    all thresholds, seeds, and policy
configs/corpus_paths.example.yaml  template; real paths are git-ignored

docs/DATA_PIPELINE.md         operator documentation
tests/test_data_pipeline.py   97 checks
```

---

## 2. Verification

```text
Data pipeline tests:      97/97 passed
Chunked CE tests (P1):    11/11 passed   (unchanged)
Memory guard tests (P1):   8/8  passed   (unchanged)
End-to-end tiny build:    completed
```

Tiny-corpus build (4 repositories, 22 files, `--split-seed 7`):

```text
seen 22 files, accepted 11, rejected 11
exact duplicates 1, near duplicates 1, 4 too short for near-dup
train 6 records / 2 repos, validation 5 records / 1 repo
repository overlap: none
tokenizer vocab 703 (corpus-limited, configured 32768)
packed: train 2 sequences, validation 4 sequences @ 512 tokens
bytes/token 2.07
benchmark overlap: NOT MEASURED
```

---

## 3. Bugs found and fixed during M1

Recorded because each was found by a test that was written to *fail informatively*, and because the last two are corpus-quality decisions, not coding slips.

### 3.1 Exact-duplicate representative was not tagged with its cluster

The surviving copy of an exact duplicate had `near_dup_cluster = None`, so `lineage_key()` fell back to its repository. An identical file vendored into two repositories could therefore land on **opposite sides of the train/validation split** — precisely the leak §26.4 exists to prevent. The invariant check did not catch it because both records were individually consistent.

### 3.2 FIM silently dropped documents

A randomly chosen line span landing entirely on blank lines produced a too-short middle, and the document was dropped from the FIM objective. Silent, and biased the FIM subset toward densely packed files. Now retried within the same seeded RNG, so the fix does not cost determinism.

### 3.3 `min_tokens_for_near_dup` was far too low (20 → 100)

Near-duplicate scores are **not comparable across document sizes**. Measured: a routine 22-token vendoring header is 24% of a 92-token file and drops its true Jaccard to 0.78 — below threshold for two copies of the same code. The same header on a 550-token file leaves it at 0.83.

The floor is therefore a correctness requirement. Documents below it get exact dedup only and are counted separately, so the near-duplicate rate is never quoted over documents that were never eligible.

### 3.4 LSH banding did not follow the threshold

`jaccard_threshold` looked like a working dial but was not one: banding decides which pairs are ever *compared*, and it was fixed. Lowering the threshold found no extra duplicates while appearing to loosen the criterion. `bands` is now derived from the threshold, aimed a margin *below* it — a false candidate is rejected microseconds later by the exact comparison, a missed one is permanent.

### 3.5 `num_perm` raised 64 → 128 on measured error

Estimation error against exact Jaccard: 32→0.073, 64→0.026, **128→0.013**, 256→0.013. Error matters most where it decides, so halving it near the threshold is worth one extra pass.

---

## 4. Phase-2 decisions

```text
Split unit is the LINEAGE, not the repository:
    explicit lineage -> near-dup cluster -> repository.
    Cluster outranks repository so vendored copies cannot straddle the split.

verify_disjoint() RAISES, it does not warn.

Tokenizer is trained on TRAIN ONLY.

Special-token registry is APPEND-ONLY; ids are part of the checkpoint contract.

Every special token must encode to exactly one id (asserted).

FIM must be lossless (asserted on every call).

pack_split() REFUSES mixed-split input rather than interleaving.

Absent measurement is reported as NOT MEASURED, never as a passing check.

Dedup thresholds are set from measurement and recorded with their evidence.
```

---

## 5. Explicitly NOT done in Phase 2

```text
No real corpus ingested          (tiny fixture only)
No public dataset downloaded     (HuggingFace adapter is a declared interface
                                  that raises, not an implementation)
No 32K tokenizer actually trained to 32K   (corpus-limited to ~700 merges)
No reference-tokenizer comparison          (so no efficiency claim is made)
No execution_available / quality_score     (no sandbox, no quality model)
No commit_or_time                          (local ingestion has no VCS metadata)
No time-based holdout                      (interface exists, unused)
No benchmark-overlap check                 (mechanism exists; no list supplied)
No model training
```

---

## 6. Phase-2 Status

```text
DATA RECORD SCHEMA            PASS
INGESTION INTERFACE           PASS   (local only; adapters declared)
FILTERING + ATTRIBUTION       PASS
LANGUAGE DETECTION            PASS
EXACT + NEAR DEDUP            PASS
REPOSITORY-DISJOINT SPLIT     PASS
32K TOKENIZER MACHINERY       PASS   (not exercised at full vocab)
FIM + PACKING                 PASS
QUALITY REPORT                PASS
CONTAMINATION MECHANISM       PASS   (no list supplied -> NOT MEASURED)
REAL CORPUS                   NOT STARTED
40M BASELINE (M2)             NOT STARTED
```

## Phase-2 conclusion

The pipeline is correct and reproducible at fixture scale, and its remaining unknowns are documented rather than papered over. What it has **not** demonstrated is behaviour at corpus scale — dedup cost, LSH bucket growth, filter precision on real code, and whether enough permissively-licensed unique tokens exist to reach the §1.3 ladder at all.

**Phase 2 is implemented; it is not yet validated on real data.**

---

# M1.5 — Real-Corpus Reconnaissance

Bounded pilot over real public code. **No model trained, no architecture touched.**
Full synthesis: [`results/real_corpus_recon.md`](results/real_corpus_recon.md).

M1 was frozen first, at commit:

```text
dca3b7e
feat: validate M1 tokenizer and data pipeline
```

## 1. Scope

```text
Source     codeparrot/github-code @ b5661e6b17396364b2bcf8e68977b0d28e1ebd19
Shards     train-00000, train-00001  of 1126        (0.178% of the dataset)
Ingested   204,418 files / 1.665 GB / 132,336 repositories
Runs       shard0 (0.829 GB) and 2shard (1.665 GB), nested
Cost       714 s single-core, peak RSS 3.43 GiB
```

Why the base variant and not `-clean`: `-clean` adds a further quality pass
(average line length, alphanumeric fraction, generated-file filtering) that
overlaps our own filter chain, so a filter-precision audit run on it would be
measuring the residue of someone else's filters rather than ours.

CORRECTION to an earlier draft of this section: the base `github-code` variant
is NOT un-deduplicated. Its dataset card states that "files with lines longer
than 1000 characters and duplicates (exact duplicates ignoring whitespaces)
were dropped" before publication. Choosing it therefore does NOT preserve exact
duplicates, and the earlier rationale given here ("measuring our dedup against
an already-deduplicated corpus would understate duplicate rates") was wrong on
the facts.

## 2. MEASURED

```text
Acceptance rate                  58.33% of files, 44.79% of bytes
License permissive share         65.31%   (allowlist unchanged, not widened)
License unknown                  0        (see limitation below)
Exact duplicate rate             0.000%   (see limitation below)
Near duplicate rate              1.63% of all, 3.40% of eligible
Near-dup eligibility             48.0%
LSH peak bucket / mean candidates    157 / 1.52 per eligible record
Tokenizer learned vocab          32,768 -- SATURATED
bytes/token on real code         3.5125
Unique usable tokens             200,491,351
Unique tokens per raw GB         120,405,610
Split repository overlap         NONE
Throughput                       2.33 MB/s single-core (CPU time == wall time)
```

## 3. MEASURED across one doubling (0.83 GB -> 1.67 GB)

```text
Acceptance rate                    -2.0%     stable
bytes/token                        +0.1%     stable
Unique tokens per raw GB           -3.6%     slow decay
Near-dup rate among eligible      +25.7%     RISES with scale
Mean LSH candidates per record    +64.9%     grows faster than the corpus
Peak process RSS                  +79.9%     ~linear in corpus size
```

Duplication is not scale-invariant. Any projection holding it fixed overstates
supply.

## 4. Findings

```text
1  Shards are LICENSE-CLUSTERED. A byte-truncated read is a biased prefix:
   an 8 MB prefix measured 99.9% permissive where the shard is 66.7%.
   Fixed by a deterministic whole-shard subsample gate (sample_rate).
2  Exact duplicates are 0.000%: the expected consequence of CodeParrot's
   documented upstream preprocessing, which dropped "exact duplicates
   ignoring whitespaces" before publication. Verified independently on raw
   bytes. So:
       exact-dedup detector   NOT MEASURED at real-corpus scale
       near-dup detector      MEASURED (source does no near-dedup)
   The same preprocessing dropped files with lines over 1000 characters.
   MEASURED consequence: only 20 of 204,418 files have any line over
   1000 chars, so our minified CONTENT rule fired 0 times -- all 283
   minified rejections came from the filename rule. That content rule is
   UNTESTED on this source, not validated.
3  non_ascii_heavy is a LANGUAGE filter named as an encoding filter.
   0 of 864 rejections contain a replacement character; all are clean
   non-Latin text (Han 404, Cyrillic 165, Kana 62, Hangul 37, Thai 9).
4  pii:credit_card has a ~67% false-positive rate. Only 29 of 89 rejected
   files contain a Luhn-valid number. Pattern never checks the checksum.
5  minified misfires on ".min." in a filename: 14 of 283 are .html
   (R docs for which.min()). And that filename rule is the ONLY one
   firing -- see finding 2.
6  The dataset card is stale. Parquet columns are `content` (not `code`)
   and there is no language column at all.
7  CURRENT IMPLEMENTATION SCALE BLOCKER.
   Observed:  1.665 GB input -> 3.43 GiB peak RSS  (~2.06x)
   Naive linear extrapolation: 390 GB -> ~800 GB RSS
   That extrapolation is ILLUSTRATIVE ONLY; memory scaling has not been
   measured at that scale. What is established is architectural:
   run_pipeline materializes every record in one list, so peak memory
   tracks total corpus size rather than a working set. The current
   materialize-everything architecture is not suitable for corpus-scale
   construction. A blocker on the implementation, not on the corpus.
```

No threshold was changed after seeing these outcomes.

## 5. EXTRAPOLATED -- NOT MEASURED

```text
                       naive        drift-adjusted
   10 GB raw           1.20 B        1.09 B
  100 GB raw          12.04 B        9.24 B
 1000 GB raw         120.41 B       78.7  B

To reach 35 B unique tokens:  ~291 GB naive, ~390 GB drift-adjusted

Denominator matters -- the card gives more than one:
   873 GB  source-code bytes (comparable)     -> ~45%
    ~1 TB  dataset overall, incl. other cols  -> ~39%
   324 GB  parquet on the Hub (measured)      -> ~145 GB to transfer
The like-for-like share is ~45%, not the ~39% quoted in an earlier draft.
```

## 6. Verdict on data supply

```text
DATA SUPPLY CURRENTLY LOOKS PLAUSIBLE
```

Reachable from this one source without relaxing the license allowlist or the
quality filters. Qualified by: only 0.178% of the dataset was measured; the
projection spans ~8 doublings from drift measured across one; and cross-corpus
duplication at 100x scale is unknown because this source has none to measure.

## 7. Still NOT MEASURED

```text
commit_or_time / time-based holdout    (no such column in the source)
execution_available, quality_score     (no sandbox, no quality model)
benchmark-overlap check                (mechanism exists; no list supplied)
reference-tokenizer comparison         (so still no efficiency claim)
per-file license review                (attribution is repository-level)
exact-duplicate rate of real code      (removed upstream by the source)
config-format and non-code text        (absent from this source entirely)
any second data source
```

## 8. Status

```text
BOUNDED REAL-CORPUS ADAPTER   PASS   (offline by default, hard limits)
DEDUP COST AT SCALE           PASS   (no candidate explosion)
FILTER PRECISION AUDIT        PASS   (3 defects found and reported)
32K TOKENIZER AT FULL VOCAB   PASS   (saturated on real code)
TOKEN-SUPPLY ESTIMATE         PASS   (plausible, qualified)
TOKENIZER ARTIFACT PERSISTED  PASS   (see correction below)
M1.6 SCALE-SAFE PIPELINE      NOT STARTED   <- blocks a real corpus build
40M BASELINE (M2)             NOT STARTED   <- awaiting approval
```

## 9. Correction: the 32,768 tokenizer artifact

The first M1.5 run trained the pilot tokenizer, measured it, and discarded it:
`recon_corpus.py` called `train_tokenizer(...)` with no `output_dir`. The
measurement (32,768 learned, 3.5125 bytes/token) was real, but no artifact
existed, and the only `tokenizer.json` on disk was the 703-merge M1 fixture
tokenizer at `data/processed/sample/tokenizer/`.

That is a silent-failure hazard: a 703-entry toy vocabulary is loadable, looks
fine, and would only show up as inexplicably bad training.

Now fixed. The script saves the tokenizer, reloads it, asserts the reloaded
vocabulary size matches the trained one, re-verifies special-token atomicity,
and records path, byte size and SHA-256 in the report. Artifacts stay
git-ignored under `data/processed/` and are regenerated by re-running the
script, which is deterministic given the same shards and seeds.

## 10. Next: M1.6 -- Scale-Safe Corpus Pipeline

Explicitly **not** M2.

```text
stream ingest
    v
parallelizable filtering / fingerprinting
    v
disk-backed exact dedup
    v
sharded MinHash signatures
    v
GLOBAL deterministic LSH / near-dedup
    v
lineage-aware split
    v
streaming tokenizer sample
    v
streaming pack
```

**GLOBAL is the load-bearing word.** Deduplicating shard A, shard B and shard C
independently and stopping there loses every cross-shard near-duplicate -- and
Cross-shard near duplicates must not be lost. Their prevalence has not yet been
separately measured. The near-dup rate rose 25.7% for a single doubling (section 3);
per-shard dedup would have hidden exactly that.

Acceptance criterion, to be met on a fixture before any 10-20 GB run:

```text
streamed / sharded run  ==  one giant in-memory run

Same near-dup clusters, same cluster representatives, same split
assignment, same packed output. Not "similar rates" -- identical
artifacts, asserted in a test.
```

## M1.5 conclusion

The data strategy survives contact with real repositories. Filtering and
tokenization were observed stable over this single measured doubling (no broader
scaling law has been established), the repository-disjoint split held over
132,336 repositories, recall-biased LSH did not explode, and exact token counts
show the token supply looks sufficient for the §1.3 ladder from a single
permissively-filtered source.

What it also established is that the pipeline's memory model, not the data,
is now the binding constraint on building that corpus.


## M1.6 Scale-Safe Corpus Pipeline

- **Purpose**: Replace the one-shot in-memory pipeline (`run_pipeline`) with a deterministic, bounded-memory, disk-backed streaming architecture (`run_scale_pipeline`) preserving M1.5 semantics 100% bit-exact.
- **Implementation Architecture**: Disk-backed SQLite record and index store (`data/processed/m16_work/<run-id>/pipeline.db`), frozen `(shard_ordinal, row_ordinal)` processing order, global disk-backed exact content-hash index, global disk-backed LSH bucket index with explicit `ORDER BY record_id ASC` queries, 2-pass bounded max-heap hash sampler ($K=20,000$ train, $K=2,000$ probe), and streaming token counting/packing.
- **Parity Evidence**: All 9 programmatic parity digests match 100% bit-exact (`results/m16_parity.json` / `results/m16_parity.md`): Record Decisions, Dedup Clusters, Accepted Unique IDs, Split Assignments, Tokenizer Train IDs, Tokenizer Probe IDs, FIM Output, Packed Sequences, and Fresh Recipe-B Tokenizer SHA256.
- **Fresh Tokenizer Artifact Gate**: Independently trained a fresh Recipe-B tokenizer artifact from streaming-selected train document contents into an isolated path. Reloaded artifact passed vocabulary validation (IDs 0..15) and matched reference SHA256 bit-exact.
- **Memory Scaling Evidence**: Evaluated across 1x (1k recs, 42.7 MB RSS), 2x (2k recs, 50.0 MB RSS), 4x (4k recs, 63.9 MB RSS), 8x (8k recs, 91.3 MB RSS) synthetic scale fixtures (`results/m16_memory_scaling.json` / `results/m16_memory_scaling.md`). Working-set memory is bounded with respect to corpus text volume.
- **Disk & Storage Evidence**: SQLite database size scales linearly (5.42 MB at 1x to 44.29 MB at 8x). OS bytes read/written labeled `NOT MEASURED`.
- **Remaining Limitations**: The prepared 10–20 GB pilot command has NOT yet been run; naturally non-upstream-deduped corpus exact-dedup effectiveness remains unmeasured.
- **Commit Hash**: `HEAD` (to be committed as `fix: close M1.6 memory scaling, tokenizer artifact, and parity digest evidence gaps`).

## M1.7 Engineering Adaptation

The M1.7 engineering adaptation is implemented against the frozen M1.6
baseline `c07c267`. It adds schema-v2 records and provider-blind adapters for
language, knowledge, code, and specialized synthetic domains; Thai-aware
domain filters; TEXT/MATH/CODE normalization; strict record-level code
licensing; protected-evaluation registry hooks; SQLite-backed cross-source
exact/normalized/near/identity deduplication; one-record-one-route accounting;
and versioned M1.7 FIM policy (`45%` candidates, PSM/SPM `50/50`).

Focused and legacy regression suites are green. The corpus recipe remains
PROVISIONAL: source `PIN_*` revisions, review statuses, private benchmark
fingerprints, and measured post-dedup mixture/quality evidence remain blockers
before the future 16 GB pilot. No pilot or M2 work is implied by this entry.

