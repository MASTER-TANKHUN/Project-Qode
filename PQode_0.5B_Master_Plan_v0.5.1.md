# ForgeMoE-0.5B Master Plan v0.5.1 — Experimental Accounting Fix

> **Status:** revised research specification after external adversarial review  
> **Date:** 2026-08-08  
> **Project family:** Forge / ForgeMoE  
> **R0 model:** dense hybrid code LM with recurrent-depth experiments  
> **500M status:** scale-up target, **not** the first expensive run  
> **Primary research question (v0.5.1 restatement — see §P.3.1):** Split into two, because the original single question was not answerable as posed.
>
> **H1 (test-time scalability):** Within a single trained recurrent checkpoint, does spending more test-time recurrent compute improve executable repair/execution accuracy at sub-1B scale?
>
> **H2 (compute superiority):** Is recurrence a better use of a marginal FLOP than adding fixed depth, at matched training compute and matched data?

> **Why the original phrasing had to go.** v0.4/v0.5 asked for improvement "after controlling for data, parameters, and training compute." **Those three cannot be held constant simultaneously against a recurrent model.** For a dense model, training FLOPs ≈ 6ND — so once parameters and tokens are fixed, training compute is fixed too. Recurrence exists precisely to add compute *without* adding parameters or tokens (§2.1b: ~2.25× at f=0.25, r̄=6). A control matching all three is therefore impossible by construction, and any gate claiming to enforce it was unsatisfiable. H1 matches data and parameters and *reports* training compute; H2 matches data and training compute and *reports* parameters. Each is clean; the conjunction never existed.

---

# P. v0.5 patch — hard prerequisites and what changed

v0.4 was methodologically mature but had gaps that would make its own experiments unreadable. v0.5 changes nothing about the research philosophy; it closes the gaps that would have made Gate A and Gate R return uninterpretable answers.

## P.0 Two blanks that must be filled before any section below is actionable

### P.0.1 Hardware declaration — **REQUIRED, currently unfilled**

The entire document budgets in GPU-hours but never states what GPU exists. Fill this in before freezing scope:

```text
GPU model / count:        ______
VRAM per device:          ______
Interconnect (if >1):     ______
Hours available per week: ______
Hard project deadline:    ______
Shared or dedicated:      ______
```

Without this, §2, §31, §32, and Gate S are not decidable. Every escalation rule in this plan is a function of these six numbers.

### P.0.2 Goal declaration — research or artifact

These are different projects and this document only serves the first:

| Track | Goal | Correct approach | Honest expected outcome |
|---|---|---|---|
| **A — Research** | Answer "does recurrent latent compute help executable code reasoning at sub-1B?" | This document | Model weaker than Qwen2.5-Coder-0.5B by a wide margin; the *finding* is the deliverable |
| **B — Artifact** | Best usable local code model per GPU-hour | Continued pretraining / distillation from an existing strong open base + FIM + repo data + execution SFT + quantization | Far stronger model, ~10× less compute, no publishable architecture claim |

This document is **Track A**. Recurrent depth *spends* inference compute to buy accuracy; it is the opposite of a latency optimization. If the actual objective is a fast local coding assistant, Track A is the wrong instrument and the correct move is to fork Track B as a separate plan rather than bend this one.

State the chosen track here: `TRACK = ____`

## P.1 Change list

| # | Section | Change | Reason |
|---|---|---|---|
| 1 | §2.1 | Added recurrence-multiplied compute table | The 6ND table budgets the *baseline*; Stage D reruns the recurrent core 4–8× per token and was never costed. Stage D was the single largest hidden line item. |
| 2 | §2.2 | Added hardware-declaration precondition | See P.0.1 |
| 3 | §6.1 | Default vocab 49,152 → **32,768**, with 16K option for the 40M rung | At d_model=384 a 49K tied embedding is ~47% of all parameters, diluting exactly the differences the §8 bake-off is trying to measure |
| 4 | §7.x | Mandatory non-embedding parameter reporting | Same reason; "40M model" is not a meaningful unit when half of it is a lookup table |
| 5 | §8 | Bake-off gains a long-context measurement point, a per-variant LR sweep, and the optimizer factor is separated | At 2K context linear attention has no advantage to demonstrate, and a single fixed LR measures "which architecture likes this LR" |
| 6 | §9A (new) | Training hyperparameters section | v0.4 specified no LR, batch size, precision, init, or positional encoding at all |
| 7 | §10.3 | Names which compute-matching is *decisive* | "Report all three" is not a decision rule |
| 8 | §12 | MTP is **off** for Stage D, not "off if unstable" | Removes one confounder from the central experiment for free |
| 9 | §16 Stage C | 120M token budget 3–5B → **15–20B**, plus a dynamic-range precheck | A 120M model at 40 tokens/param will score near zero on real repair; the recurrence curve would then measure noise around a floor — the same floor effect §20 correctly criticizes HumanEval for |
| 10 | §16 Stage D | Decides from-scratch vs retrofit instead of deferring it | It changes M5/M6 and doubles Stage D cost if left open |
| 11 | §23 | All gates converted to pre-registered numeric thresholds | "materially", "catastrophically" are post-hoc arguable; a falsification plan cannot use them |
| 12 | §30 | Names the paired within-checkpoint r-sweep as the primary statistical test | This is where the power actually is; 3 seeds alone cannot resolve a 1–2 point effect |
| 13 | §31A (new) | Inference/serving targets | No quantization, runtime, or decode-latency target existed |
| 14 | §33 | Evaluation suites moved before the recurrence study | §33 placed them at M9, *after* the M8 gate that consumes them — internal contradiction with §41 item 7 |
| 15 | §43 | Unverified references flagged | Several load-bearing citations are post-cutoff and unconfirmed; §8's entire framing rests on one of them |

## P.2 Unchanged and deliberately protected

Falsification gates as a concept, negative-result acceptance (§36), verifier hierarchy (§18), sandbox isolation tests (§34.4), repository-disjoint splits (§13.3/§26.4), licensing analysis (§4.1), refusal to benchmark against trillion-token models (§1.2), and the "good loss, broken generation = hard stop" rule (§21/§35.4). These are the strongest parts of v0.4.

---

## P.3 v0.5.1 — Experimental Accounting Fix

Citations verified (§43.0 updated: S03, S04, S05, S06 all confirmed). Architecture is settled and does not change again. This patch fixes experimental accounting only.

### P.3.1 The remaining P0: Stage D never controlled training compute

v0.5 stated a research question that promised control over data, parameters, **and** training compute, then designed a Stage D that controls the first two and silently varies the third by ~2.25×. If RD wins, "recurrence is better" and "recurrence got 2.25× the training FLOPs" are indistinguishable.

Compounding it: Gate R condition 3 required the recurrence curve to beat a *depth-scaling control curve* at r = 2, 4, 8 — which implies training roughly three additional fixed-depth models (× seeds). **Those models appear in no budget in this document.** The gate demanded an experiment that was never costed and would have roughly doubled the largest line item in R0.

The fix is not a bigger budget. It is recognizing that the impossible triple-control (see header) was hiding two separate questions:

| | H1 — test-time scalability | H2 — compute superiority |
|---|---|---|
| Question | does the *same checkpoint* improve with more test-time compute? | is recurrence a better FLOP sink than depth? |
| Comparison | paired, within-checkpoint, r=1→8 | across models, matched training FLOPs |
| Controls for | data, params (exactly — same weights) | data, training compute |
| Varies | test-time compute | parameter count |
| Cost | ~0 extra training; eval sweep only | 1 additional trained control model |
| Gate | **Gate R** | **Gate R+** |

H1 is nearly free and is the question Huginn-style recurrence is actually about. H2 is the expensive one and is only worth buying **after** H1 passes. v0.5 bundled them and priced neither.

### P.3.2 Change list

| # | Section | Change | Reason |
|---|---|---|---|
| 1 | header | Research question split into H1/H2 | The triple-control it promised is impossible for a recurrent model by construction |
| 2 | §16 Stage D | H1/H2 separation; all Stage D variants pinned to identical token counts; RD `r=1` sanity check added | The r=1 check closes a loophole: a rising curve can be recovery from a recurrence-training handicap rather than a gain |
| 3 | §23 | Gate R split into **Gate R** (H1, cheap, decides whether research continues) and **Gate R+** (H2, expensive, decides whether to scale) | v0.5's single gate demanded an uncosted depth-control curve |
| 4 | §23 Gate S | Now depends on **Gate R+**, not Gate R | Scaling on test-time scalability alone risks scaling something a deeper model beats |
| 5 | §16 Stage C | Fixed 15–20B → **adaptive ladder 3→5→8→12→15→20B with 20B as ceiling** | 15–20B was a guess. Stop at the first checkpoint with usable dynamic range; the rest is unspent budget |
| 6 | §16 Stage C | Difficulty strata **L0–L4 frozen before any evaluation** | Choosing the stratum after seeing scores is post-hoc benchmark engineering |
| 7 | §1.3, §4.1 | Stale `3–5B` / `8–10B` / `120M/5B` numbers corrected | An agent reading the ladder before Stage C would have budgeted from numbers superseded two sections later |
| 8 | §23 Gate A | Full GQA is the **default**; hybrid must prove a benefit R0 actually needs | R0's question is recurrence, not long-context architecture. S05 confirms hybrid trades throughput for loss rather than dominating — carrying kernel risk for an unneeded memory win is a bad trade |
| 9 | §31A | Decode arithmetic relabelled **roofline upper bound**; state and KV traffic added to the denominator | Recurrent models read/write state every token; weights-only bandwidth math overstates decode speed for exactly the architecture being built |
| 10 | §32 | Depth-control runs given explicit line items | They were required by a gate and absent from the budget |
| 11 | §42, §37, §44 | Resolved questions marked; stale v0.4 titles fixed | Handoff hygiene — an agent cannot tell which section is authoritative when the doc argues with itself |
| 12 | §43.0 | Verification status → **PASSED** for S03/S04/S05/S06, with the S04 and S05 caveats recorded | Verified 2026-08-08 |

### P.3.2b Stale-reference cleanup (post-audit, same patch)

A consistency audit after the D1/D2 restructure found three places still running v0.5 logic. All are clerical, none change the design — but each could have made an implementing agent build the wrong experiment:

| Where | Was | Now |
|---|---|---|
| §10.3 / §10.3b | Multi-way matching scheme + "decisive criterion = beat the depth-scaling control curve at r ∈ {2,4,8}" — the exact requirement §P.3.1 removed as uncosted | Rewritten as two controls, one per hypothesis. `depth-scaling curve`, `parameter-matched baseline`, and `wall-clock-matched baseline` are explicitly listed as **removed** so their absence reads as deliberate rather than as an oversight |
| §23 Gate S | `300M replication ... same decisive criterion (§10.3b)` — pointed at the section that had just been superseded, and would have sent an agent back to building three depth-control models at 300M | Points at Gate R / Gate R+ directly: 300M re-runs the Gate R criterion; 500M requires H2 to still hold at r=8. Carries an explicit "do NOT construct a depth-scaling curve at 300M" |
| §23 Gate R | Conditions written as if RD were the only candidate, though RD and WS compete; and GENERALITY read "condition 1 also holds, with effect >= +2.0 pts" while condition 1 requires ≥ +3.0 — self-contradictory as written | Gate R is evaluated per candidate; every condition applies identically to RD and WS, and a WS-only pass is valid. GENERALITY is now a standalone criterion (≥ +2.0 pts, paired CI excludes 0, on ≥ 2 of 3 families) with the reason for the lower bar stated |

Consequential detail surfaced by the third fix: if **both** RD and WS pass Gate R, exactly one is carried into D2, chosen by condition-1 effect size and declared before D2 begins. D2 buys one control model, not two — otherwise the conditional stage silently doubles again, which is the failure this patch exists to prevent.

### P.3.3 Document freeze

**This is the last documentation patch before implementation.** Architecture is settled; accounting is settled; gates are pre-registered. Further planning refinement now has negative expected value relative to running Week 0 and M0. Any subsequent change should come from a *measurement*, not a re-read.

---

# 0. Executive correction from v0.3

v0.3 was intentionally broad. It combined hybrid linear memory, MoE, latent workspace reasoning, phase-conditioned routing, execution feedback, diffusion drafting, MTP, specialist training, RLVR, and repository-agent training. That was useful as an idea map, but too many hypotheses were coupled for a realistic small-team or single-researcher program.

v0.4 changes the project philosophy:

> **R0 must answer one scientifically sharp question before any expensive feature is allowed back in.**

The R0 question is not “Can we build a 500M model that beats frontier 500M code models?” Under a 30–50B-token budget that comparison is structurally unfair: Qwen2.5 itself was pretrained on up to 18T tokens, and Qwen2.5-Coder then used over 5.5T tokens of code-oriented continued pretraining. Forge cannot plausibly close a two-order-of-magnitude data gap merely through a clever block design.

Therefore, R0 success means:

1. **Beat matched baselines trained on the same data and compute**, not trillion-token public models.
2. Demonstrate a statistically readable **accuracy-vs-recurrent-compute curve** on code repair/execution tasks.
3. Preserve or improve generation behavior, compile rate, FIM quality, and held-out loss.
4. Prove the system is computationally feasible in GPU-hours before scaling.
5. Publish negative results if recurrence does not help.

The following v0.3 components are **removed from R0** and deferred:

- sparse MoE;
- phase-conditioned routing;
- block-diffusion drafter;
- editable diffusion canvas;
- full RLVR infrastructure;
- long-horizon repository-agent RL;
- specialist ×4 training and unification;
- ContextShare across latent cycles;
- custom D²M memory equations.

The following remain in R0:

- a strong causal code model;
- hybrid efficient sequence mixing, using a known implementation rather than inventing a near-duplicate;
- FIM and repository-aware pretraining;
- MTP as an auxiliary objective and optional inference accelerator;
- execution-grounded SFT;
- failure replay;
- Plan → Implement → Verify → Repair trajectories;
- recurrent latent-compute experiments;
- compiler/test execution as the highest-confidence verifier;
- strict generation sanity testing;
- explicit falsification gates.

---

# 1. Hard constraint: data scale

## 1.1 What frontier-small code models actually consumed

The most important correction to v0.3 is that architecture is not the dominant missing resource.

Relevant public examples:

- Qwen2.5 reports pretraining on **up to 18T tokens**.
- Qwen2.5-Coder reports **over 5.5T tokens** of additional code-oriented continued pretraining on top of the Qwen2.5 family foundation.
- OLMoE-1B-7B was trained for **5T tokens**.
- Gated DeltaNet-2's controlled 1.3B experiments used **100B tokens** even though they were architecture studies rather than frontier code-model training.
- A recent 350M-scale linear-attention comparison used **15B tokens** merely to distinguish architectural behavior at modest scale.

A Forge 500M run at 30–50B tokens is therefore a **research-scale model**, not a fair attempt to reproduce the knowledge/coding breadth of trillion-token public models.

## 1.2 What we are allowed to claim

Allowed claim:

> “At the same 5B/15B/30B-token budget, architecture/training variant X improves repair accuracy per FLOP over baseline Y.”

Not allowed:

> “Our 500M architecture is better than Qwen2.5-Coder-0.5B because one small benchmark is higher.”

Public pretrained models have vastly different data, filtering, synthetic-data pipelines, contamination exposure, post-training, and compute.

## 1.3 Data-budget ladder

R0 uses a ladder rather than immediately burning 50B tokens:

| Scale | Main purpose | Initial token budget | Escalation condition |
|---|---|---:|---|
| 40M | implementation + signal sanity | 0.5–1B | only if generation is healthy |
| 120M | primary architecture experiment | 3B, laddered | adaptive: 3→5→8→12→15→20B, stop at first usable dynamic range (§16 Stage C) |
| 300M | intermediate scaling check | 10–15B | only if recurrence survives 120M |
| 500M | final research prototype | 30B first | extend toward 50B only if earlier gates pass |

The 120M stage is the real scientific center of R0. A failed 120M hypothesis should **save** the 500M budget.

---

# 2. Hard constraint: compute in GPU-hours

FLOPs without wall-clock estimates are not a plan.

A first-order dense-training estimate is:

```text
training FLOPs ≈ 6 × N_parameters × N_tokens
```

This does not fully model GDN/KDA kernels, attention, checkpointing, optimizer overhead, data stalls, evaluation, or failed runs. It is a budgeting baseline only.

## 2.1 Reference compute table

Approximate forward+backward compute:

| Model | Tokens | Approx FLOPs |
|---:|---:|---:|
| 40M | 1B | 2.4e17 |
| 120M | 5B | 3.6e18 |
| 120M | 10B | 7.2e18 |
| 300M | 15B | 2.7e19 |
| 500M | 30B | 9.0e19 |
| 500M | 50B | 1.5e20 |

Approximate **pure-compute lower-bound wall time** at representative sustained effective throughput:

| Run | 35 TF/s effective | 60 TF/s effective | 200 TF/s effective |
|---|---:|---:|---:|
| 40M / 1B | 1.9 h | 1.1 h | 0.33 h |
| 120M / 5B | 28.6 h | 16.7 h | 5.0 h |
| 120M / 10B | 57.1 h | 33.3 h | 10.0 h |
| 300M / 15B | 214 h | 125 h | 37.5 h |
| 500M / 30B | 714 h / 29.8 d | 417 h / 17.4 d | 125 h / 5.2 d |
| 500M / 50B | 1190 h / 49.6 d | 694 h / 28.9 d | 208 h / 8.7 d |

## 2.1b Recurrence multiplier — the line item v0.4 omitted

The `6ND` table above prices **fixed-depth baselines only**. Stage D reruns the recurrent core `r` times per token, with mean training recurrence 4–8. That cost was never entered anywhere in v0.4, including in §32.

For a recurrent core of `f` = fraction of non-embedding parameters, mean recurrence `r̄`, the training-cost multiplier is approximately:

```text
multiplier ≈ (1 − f) + f × r̄        (forward)
```

Worked example at 120M, core = 4 of 16 layers (f ≈ 0.25), r̄ = 6:

```text
multiplier ≈ 0.75 + 0.25 × 6 = 2.25×
```

Corrected Stage D budget at 35 TF/s effective:

| Item | v0.4 implied | v0.5 corrected | × 1.3–2.0 overhead |
|---|---:|---:|---:|
| 120M recurrence run, 5B tokens | 28.6 h | 64 h | 83–128 h |
| Stage D, 6 runs incl. seeds | ~170 h | **~390 h** | 500–780 h |
| Stage D, 6 runs at the §16 revised 15B tokens | — | **~1,170 h** | 1,500–2,340 h |

Two consequences:

1. **Stage D, not the 500M run, is the largest discretionary cost in R0.** Choose `f` deliberately — a smaller recurrent core (1–2 layers) is not just an architecture choice, it is the difference between an affordable and unaffordable experiment.
2. `f` and `r̄` must be reported alongside every recurrence result, because two variants with different `f` are not compute-matched even at the same `r`.

Also note: **35 TF/s effective is optimistic at the 40M/120M rungs.** Small hidden dimensions at 2–4K context are launch-overhead and bandwidth bound; 15–25% MFU is a more realistic planning assumption than 35–40%, and chunked linear-attention kernels degrade further at small head dimensions. Do not adopt the 35 TF/s column until §31 has measured it.

Real project time is normally higher. For planning, multiply by roughly **1.3–2.0×** for:

- less-than-assumed MFU;
- evaluation;
- checkpointing;
- compiler/kernel fallback;
- dataloader stalls;
- failed/restarted runs;
- ablations;
- post-training.

The table is deliberately on page one because it changes architecture decisions.

## 2.2 Compute rule

**Precondition for the whole document:** §P.0.1 hardware declaration is filled in. Every rule below compares an estimate against a budget that does not exist until then.

No 500M run starts unless:

- the exact code path has a measured sustained throughput **on the declared hardware**;
- the token budget has a GPU-hour estimate **including the §2.1b recurrence multiplier**;
- the expected wall-clock fits the actual project budget;
- the 120M experiment has already produced a result worth scaling.

Sanity anchor for a single-device project: the full ladder through 500M/30B, with a corrected Stage D and the §2 overhead factor, lands in the **2,000–3,000 GPU-hour** range — roughly 3–4 months of continuous single-GPU occupancy before any failed run is counted. If that does not fit the declared budget, the correct response is to make **120M the terminal scale** (§32 already permits this) rather than to compress the statistics.

---

# 3. Revised research thesis

R0 asks:

> **Can a code LM use repeated latent computation to improve executable correctness without paying the full latency and context cost of explicit chain-of-thought?**

The model is trained as a normal causal language model first. Recurrent computation is then introduced as a controlled variable.

The core R0 behavior is:

```text
Task
 ↓
Causal/hybrid encoding
 ↓
Optional recurrent latent refinement
 ↓
Plan or structural intent
 ↓
Implementation
 ↓
Compiler/tests/runtime
 ↓
Failure feedback
 ↓
Repair
 ↓
Final answer
```

The novelty claim, if any, should be narrow:

- not “new linear attention”;
- not “new MoE”;
- not “new diffusion LM”;
- but potentially a **code-specific recurrent-compute training/evaluation recipe** demonstrating when latent recurrence helps executable repair at small scale.

---

# 4. Evidence-backed pieces vs hypotheses

## 4.1 Strongly evidence-backed building blocks

### Gated DeltaNet-2

GDN-2 already separates channel-wise key-side erase and value-side write controls. v0.3's D²M was too close to this mechanism and risked both duplication and an incorrect formulation.

R0 therefore uses the established GDN-2 formulation directly.

Important implementation/license note:

- the official NVlabs repository is under NVIDIA's non-commercial source license;
- Flash Linear Attention (FLA) now includes GDN-2 and the FLA repository is MIT-licensed.

Default engineering choice: **use FLA's implementation/API when compatible**, while citing the GDN-2 paper for the method.

### Hybrid recurrent/linear mixing + periodic attention

Efficient recurrent/linear memories reduce KV growth and sequence cost but exact recall can suffer. Hybrid stacks are therefore a sensible default.

However, “GDN-2 is always best” is not assumed. A July 2026 controlled comparison at 350M/15B found architecture/optimizer interactions: KDA+Muon achieved the best final validation loss in that sweep, while hybrid stacks generally improved loss at throughput cost.

Therefore R0 includes a **small sequence-mixer bake-off** before freezing GDN-2.

### Recurrent-depth latent compute

Huginn / recurrent-depth work shows that a weight-tied recurrent block can be unrolled for more inference compute, and importantly trains with:

- a random recurrence count drawn from a heavy-tailed distribution;
- truncated backpropagation through only the last recurrent iterations;
- input/prelude reinjection each recurrent step.

The 3.5B proof-of-concept used 800B tokens — roughly 230 tokens/parameter, and about 70× the token count of this project's 120M rung. Its scaling behavior cannot simply be assumed to transfer to 120M at 3–20B tokens. R0 explicitly treats transfer to small code models as an open question, and §16 Stage C's ladder exists because the transfer point is unknown.

Note also that S06 uses TBPTT `k=8` in its main experiment. This plan starts at `k=4` (§11.2) as a memory concession, which is a deliberate deviation from the source recipe and must be reported as such — §42 Q5 asks what failure signature would reveal `k=4` as too short, and that question remains open.

### Execution feedback

Compiler/test/runtime outcomes are stronger evidence than the model's own natural-language statement that code is correct. R0 preserves the hierarchy:

```text
trusted execution > static analysis > learned verifier > self-report
```

### FIM and software-evolution data

Code models benefit from fill-in-the-middle, repository context, bug-fix commits, tests, issues, documentation, and before/after patch pairs.

### MTP

Multi-token prediction remains attractive because it adds a useful auxiliary training signal and can later support speculative decoding without requiring a separate diffusion subsystem.

## 4.2 Forge-specific hypotheses

Only these hypotheses are considered R0 research claims:

1. **Recurrent latent compute can improve code repair/execution reasoning at matched model/data scale.**
2. A code-specific execution-grounded curriculum can make the recurrent-compute curve more positive than generic LM pretraining alone.
3. Failed-attempt replay can improve repair behavior more efficiently than adding more generic code tokens late in training.
4. An adaptive halt/compute policy can recover part of recurrent compute cost after fixed-depth recurrence has already been proven useful.

Everything else is implementation detail or deferred research.

---

# 5. R0 architecture overview

R0 is deliberately boring in the right places.

```text
Tokens
  ↓
Tied embedding
  ↓
Hybrid causal backbone
  ├─ efficient memory mixer (GDN-2 or winner of bake-off)
  ├─ periodic global/sliding GQA
  └─ dense SwiGLU FFN
  ↓
Optional recurrent refinement module
  ↓
LM head (tied)
  ↓
MTP auxiliary heads/modules
```

There is **no MoE in R0**.

There is **no diffusion drafter in R0**.

There is **no phase-conditioned router in R0**.

---

# 6. Tokenizer

## 6.1 Default

Use a code-oriented byte-level BPE / BPE-with-byte-fallback vocabulary in the approximate range **32K–49K**.

R0 should not spend research capital inventing a tokenizer. The tokenizer must instead satisfy:

- robust UTF-8 fallback;
- efficient indentation/newline representation;
- common programming punctuation;
- common code keywords and identifier fragments;
- FIM control tokens;
- repository/file boundary tokens;
- chat/instruction control tokens for post-training.

Recommended default if training from scratch: **32,768 tokens**, revised down from v0.4's 49,152.

### Why the revision

With a tied embedding, vocabulary size is a fixed parameter tax that is scale-invariant in absolute terms and therefore ruinous at the small rungs where the actual experiments happen:

| Rung | d_model | Tied embedding @49,152 | Total params | Embedding share |
|---|---:|---:|---:|---:|
| 40M | 384 | 18.9M | ~40M | **47%** |
| 120M | 640 | 31.5M | ~111M | 28% |
| 500M | 1024 | 50.3M | ~476M | 11% |

At the 40M rung — which is where §8 freezes the sequence mixer for the entire project — **roughly half the model is a lookup table**, so differences between GQA, GDN-2, and KDA are measured against a diluted denominator. The bake-off risks concluding "no meaningful difference" for a reason that has nothing to do with the mixers.

At 32,768 the 40M embedding share falls to ~34%; at 16,384 it falls to ~20%.

### Rule

```text
32,768 is the project default across all rungs (keeps the tokenizer constant, per §7)

Permitted exception: a 16,384-vocab variant may be used for the 40M rung ONLY IF
the bake-off is re-confirmed at 120M with the 32K tokenizer before Gate A is closed
```

Do not change the tokenizer between 120M and 500M under any circumstance.

### Mandatory reporting

Every model in this project is reported as a pair, never as a single number:

```text
total parameters / non-embedding parameters
e.g. "40M / 21M non-emb", not "40M"
```

All scaling comparisons, compute matching, and parameter-matched controls use the **non-embedding** figure. This resolves §42 Q10, which v0.4 raised and left unanswered.

## 6.2 Required special tokens

```text
<fim_prefix>
<fim_suffix>
<fim_middle>
<repo>
<file>
<diff>
<plan>
<implement>
<verify>
<repair>
<tool>
<tool_result>
```

Phase tokens are data-format markers only. They are **not** separately injected into a router in R0.

---

# 7. Model-size ladder

Keep tokenizer and training code as constant as practical across scales.

## 7.1 40M implementation model

Starting target:

```text
d_model       ≈ 384
layers        ≈ 12
FFN width     ≈ 1024
vocab         32,768, tied          (v0.5: was 49K — see §6.1)
heads         chosen for kernel compatibility
context       2K default, 8K profile point required for §8
params        ~34M total / ~21M non-embedding
```

Purpose:

- catch tensor/layout bugs;
- verify generation;
- compare full attention vs efficient mixer quickly;
- establish throughput;
- test FIM transforms;
- validate checkpoint/resume determinism.

## 7.2 120M research model

Starting target:

```text
d_model       ≈ 640
layers        ≈ 16
FFN width     ≈ 1728
vocab         32,768, tied          (v0.5: was 49K — see §6.1)
context       4K → 8K
params        ~101M total / ~80M non-embedding
```

This is the main ablation scale.

Recurrent-core sizing (feeds §2.1b):

```text
recurrent core: 1-2 layers preferred, 4 maximum
f = core_non_emb_params / total_non_emb_params   must be reported
```

`f` is a budget decision as much as an architecture decision. At f=0.25 and r̄=6, Stage D costs 2.25× baseline per run; at f=0.10 it costs 1.5×. Pick the smallest core that still produces a measurable per-cycle state change (§11.2 metrics) — §10.1 already says this, §2.1b now prices it.

## 7.3 500M scale-up target

Starting envelope:

```text
d_model       ≈ 1024
layers        ≈ 28
FFN width     ≈ 3584
vocab         32,768, tied          (v0.5: was 49K — see §6.1)
context       8K initial; longer only after need is demonstrated
params        ~460M total / ~426M non-embedding
```

Note that 8K is short for a repository-aware code model. Do not treat "longer only after need is demonstrated" as a reason to skip planning it: the RoPE base and extension method are fixed in §9A and must be chosen at 40M, not retrofitted at 500M.

Target LM parameter envelope:

```text
~470–510M parameters including the causal backbone
+ small MTP/recurrent-control modules as explicitly reported
```

Parameter accounting must report:

1. **core LM parameters**;
2. **auxiliary train-time parameters**;
3. **inference system parameters**.

If a future drafter is added, it is reported separately as system budget and never hidden inside “500M”.

---

# 8. Sequence-mixer bake-off before architecture freeze

Do not assume GDN-2 wins merely because it is newer.

At 40M, run matched short experiments:

| Variant | Mixer | Attention schedule | Optimizer |
|---|---|---|---|
| A | full GQA | all layers | AdamW |
| B | GDN-2 | recurrent-only | AdamW |
| C | GDN-2 | 3 recurrent : 1 GQA | AdamW |
| D | KDA | 3 recurrent : 1 GQA | AdamW |

## 8.1 Three v0.5 corrections to the bake-off protocol

Without these, Gate A returns an answer to the wrong question.

### 8.1.1 Per-variant LR sweep — mandatory

Different sequence mixers have different optimal learning rates; linear-attention and softmax-attention stacks especially so. Running all variants at one fixed LR measures *which architecture happens to suit that LR*, not which architecture is better. §4.1 already cites architecture×optimizer interaction as a known effect, so a single-LR comparison contradicts the document's own premise.

```text
for each variant: 3-point log-spaced LR sweep on a short token budget
compare variants at each one's own best LR
report the sweep, not just the winner
```

Cost: 4 variants × 3 LRs at a reduced token budget. This is cheap relative to being wrong about the mixer for the rest of the project.

### 8.1.2 Long-context measurement point — mandatory

v0.4 ran the bake-off at 2K context. **The entire claimed advantage of GDN-2/KDA is that state does not grow with sequence length — at 2K there is no advantage to observe, and a well-implemented flash-attention GQA will win both loss and throughput.** Deciding the mixer on 2K evidence pre-determines variant A.

Every variant is therefore profiled at:

```text
2K   (training regime)
8K   (target regime)
32K  (stress point — throughput and state memory only, no full training run)
```

Gate A is evaluated on the 8K numbers, with 32K as the extrapolation check.

### 8.1.3 Optimizer is a separate factor, not a fifth row

v0.4's "variant E = best of B/C/D with Muon" cannot distinguish an optimizer effect from an architecture effect, and cannot detect the interaction it was added to test.

```text
Option 1 (preferred if budget allows): run the optimizer as a proper 2nd factor
                                       on at least 2 mixers → 2×2 design
Option 2 (default): fix AdamW for the entire bake-off, drop the optimizer
                    question to R1, and say so explicitly
```

Do not run a single Muon cell and draw a conclusion from it.

## 8.2 Decision metrics

- held-out loss by data domain **at matched best-LR**;
- training tokens/sec **at 2K / 8K**;
- decode state/KV memory **at 8K / 32K**;
- exact identifier retrieval (§29.4);
- FIM loss;
- generation sanity;
- compile rate on a small fixed code suite.

Do not select solely by validation loss.

The winner becomes the R0 hybrid mixer. GDN-2 is the default prior, not a sacred choice.

---

# 9. Dense FFN design

R0 uses dense SwiGLU FFNs.

Why:

1. Removes router collapse and load-balancing confounders.
2. Avoids tiny-expert gather/scatter overhead on a single GPU.
3. Makes matched parameter/FLOP baselines easier.
4. Concentrates the experiment on recurrence rather than sparse capacity.
5. Avoids falsely attributing gains/losses to latent reasoning when they are actually routing effects.

MoE remains an R1 branch if the dense R0 establishes a positive scientific result.

---

# 9A. Training hyperparameters (v0.5 addition)

v0.4 specified no learning rate, batch size, precision, initialization, or positional encoding anywhere in 2,000 lines. These are not details to fill in later — several of them silently determine whether §8 and §10 produce interpretable results, and all of them are required by §40's reporting standard.

## 9A.1 Optimizer and schedule

```text
optimizer        AdamW, β = (0.9, 0.95), eps 1e-8
weight decay     0.1 on 2D weights only; 0 on norms, biases, embeddings
grad clip        1.0 global norm
schedule         linear warmup → cosine decay to 10% of peak
warmup           ~1% of total tokens, minimum 200 steps
peak LR          set by §8.1.1 sweep, not assumed
```

Record the LR sweep results per rung. Do not carry a 40M LR to 120M unscaled — either re-sweep or adopt muP so that LR transfers across width by construction. If muP is adopted it must be adopted before M2, not midway.

## 9A.2 Batch size

Specify in **tokens**, never in sequences — sequence-count batch sizes are not comparable across the 2K/4K/8K context curriculum and will silently change the effective batch mid-run.

```text
global batch     ~0.25-0.5M tokens at 40M
                 ~0.5-1M tokens at 120M
                 ~1-2M tokens at 500M
gradient accumulation used to reach the target on limited VRAM
```

## 9A.3 Precision and stability

```text
compute dtype    bf16
master weights   fp32
optimizer state  fp32
norms/softmax    fp32 accumulation
loss             fp32
z-loss           1e-4 on the LM head logits
```

bf16 rather than fp16: recurrent unrolling in §10 accumulates state across cycles and fp16 dynamic range is a known failure source there. Log recurrent-state norm per cycle (§11.2 already requires this) — it is the early-warning signal for a precision problem.

## 9A.4 Initialization

```text
linear layers    normal(0, 0.02), output projections scaled by 1/sqrt(2 * n_layers)
embeddings       normal(0, 0.02)
norms            RMSNorm, weight init 1.0
recurrent core   initialize the core such that the r=1 forward closely matches
                 the fixed-depth control at step 0 — otherwise the recurrence
                 experiment starts from a different model, not a controlled variant
```

The last line matters for §10.3: if RD and the fixed-depth control do not start from comparable function, the comparison is confounded at initialization.

## 9A.5 Positional encoding — decided at 40M, never retrofitted

```text
scheme      RoPE, applied in the GQA layers
base theta  10,000 for a 2-4K native context
            100,000+ if 8K+ is the native training context
extension   choose ONE now and keep it: native long-context training,
            or NTK/YaRN-style extension at the 4K→8K curriculum boundary
```

The linear/recurrent mixer layers carry position implicitly and take no RoPE. Document which layers receive it — this is a common source of silent 4K→8K degradation.

## 9A.6 Memory and parallelism

Declare for each rung, and verify against §P.0.1 VRAM before the run starts:

```text
activation checkpointing    on/off, and which blocks
sharding                    none / ZeRO-2 / ZeRO-3 / FSDP
sequence packing            on (per §16 Stage A)
peak VRAM measured          ______
```

Recurrence interacts with this: TBPTT window `k` directly sets retained activation memory (§11.2). Measure peak VRAM at `k=4` and `k=8` before committing to either.

---

# 10. The central experiment: two forms of latent recurrence

The v0.3 side-register workspace is not assumed to work. It must compete with a more established recurrent-depth construction.

R0 tests two recurrence substrates at 120M.

## 10.1 Variant RD — full-sequence recurrent-depth block

Concept:

```text
prelude
  ↓
recurrent core
  ↻ r times
  ↓
coda
```

Each recurrent step receives:

- the current recurrent hidden state;
- a persistent representation derived from the prelude/input.

Training recurrence count is randomized using a heavy-tailed distribution inspired by recurrent-depth work.

Critical training rule:

> **Backpropagate only through the last k recurrent iterations.**

Starting values:

```text
mean recurrence during training: 4–8
heavy-tail occasional recurrence: > mean
TBPTT k: 4 initially, test 8 if memory allows
```

At inference, evaluate:

```text
r ∈ {1, 2, 4, 8, 16, 32}
```

The exact block can be 1–4 layers; choose the smallest configuration that gives a measurable signal without turning every recurrent cycle into a near-full-model pass.

## 10.2 Variant WS — side-workspace registers

The v0.3 idea remains as a competitor, not the default.

Structure:

```text
context hidden states
       ↓
8 workspace registers
       ↕ cross-attend/read context
shared reasoning block
       ↻ r times
       ↓
readout back into generation state
```

Important R0 simplification:

> **No ContextShare/index reuse in the first experiment.**

Every cycle may reread context. This is intentionally less optimized so we can first ask whether extra cycles add information at all. ContextShare is introduced only after a positive recurrence curve exists.

Training also uses randomized recurrence and TBPTT.

## 10.3 Required controls (v0.5.1 — rewritten to match D1/D2)

**This section previously specified a multi-way matching scheme and a depth-scaling control curve. Both are obsolete.** They belonged to the version of the plan that believed data, parameters, and training compute could be matched simultaneously. They cannot be (see header), and the curve they implied was never budgeted. The controls are now exactly two, one per hypothesis.

### D1 / H1 — test-time scalability

```text
VARY        test-time compute only (r = 1,2,4,8,16,32)
MATCHED     data and parameters — EXACTLY, because it is the same weights
CONTROL     the checkpoint is its own control; comparison is paired per item
REPORTED    training compute (the recurrent variants received ~2.25× the
            training FLOPs of the fixed-depth model — state this, do not
            attempt to correct for it here)

The fixed-depth model appears in D1 only to supply the r=1 no-handicap
check and generation-health parity. It is NOT a compute-matched control
and must never be described as one.
```

### D2 / H2 — compute superiority

```text
COMPARISON  one pre-committed operating point, r = 8, declared before
            D1 results are seen
MATCHED     data, token count, and training FLOPs (within ±10% of the
            recurrent variant's MEASURED training FLOPs)
FLOATS      parameter count — the FD-matched control will have more
            parameters, and that gap is disclosed in every statement
            of the result, not relegated to an appendix
```

### What is no longer required

```text
REMOVED  depth-scaling control curve at r ∈ {2,4,8}   (never budgeted; D1
                                                       supplies curve shape)
REMOVED  separate parameter-matched baseline           (D1 is parameter-matched
                                                       by construction)
REMOVED  wall-clock-matched baseline as a decision input
```

Wall-clock is still **measured and reported** (§31A) because deployability depends on it, but it does not decide any gate: at this scale wall-clock is dominated by kernel maturity and would penalize recurrence for implementation immaturity rather than for the property under test.

If the FD-matched control wins at D2 — a live possibility at this scale — that is a clean negative result under §36 and Gate R+ fails. It is not grounds for substituting a different comparison after seeing the data.

---

# 11. Recurrent training details

## 11.1 Random recurrence

Use a distribution that exposes the model to variable compute. Recurrent-depth literature uses a log-normal-Poisson style distribution with a heavy tail.

R0 need not copy the exact hyperparameters blindly. Start with a mean recurrence that is computationally affordable, then evaluate stability.

## 11.2 Truncated BPTT

This is mandatory, not optional documentation.

For recurrence count r and TBPTT window k:

```text
forward through r cycles
retain full gradient graph only for last k cycles
older recurrent state is detached
```

Starting point:

```text
k = 4 at 120M
ablate k = 8 on a smaller subset if feasible
```

Metrics:

- activation memory vs r;
- gradient norm by cycle;
- recurrence-state norm;
- convergence/fixed-point behavior;
- quality vs r;
- training instability frequency.

## 11.3 Input reinjection

The recurrent core should not be forced to remember the entire prompt solely through its previous state. Maintain a persistent input/context representation and reinject it each iteration, following the motivation of recurrent-depth architectures.

## 11.4 Adaptive halting is deferred within R0

First prove that a fixed recurrence budget helps.

Only after:

```text
accuracy(r=8) > accuracy(r=2) beyond confidence interval
```

should a halt head be trained.

Otherwise adaptive halting optimizes a nonexistent benefit.

---

# 12. MTP

MTP stays because it is relatively low-risk and separable.

R0 trains:

```text
main next-token objective
+ token t+2 auxiliary prediction
+ optionally t+3 after t+2 is stable
```

Rules:

- LM head weights should be shared when reasonable;
- MTP modules are counted explicitly in the parameter table;
- primary quality evaluation uses the main causal model;
- speculative-speed claims require real wall-clock measurement.

MTP is not allowed to obscure the latent-recurrence experiment.

**v0.5 decision (resolves §42 Q9):** MTP is **off for the entire Stage D recurrence study**, not "off if instability appears". Waiting for visible instability is the wrong trigger — the cost of MTP here is a confounder in the project's single most important comparison, whether or not it also causes instability. It is re-enabled at Stage E and evaluated on its own at M11 against Gate MTP.

```text
Stage B (bake-off)      MTP off
Stage C (baseline)      MTP off
Stage D (recurrence)    MTP off      ← the control that matters
Stage E onward          MTP on, evaluated separately
```

This costs nothing: MTP is an auxiliary objective with a separable evaluation, and removing one variable from Stage D is free statistical power.

---

# 13. Data strategy: quality before scale

At 30–50B tokens, data curation has unusually high leverage.

## 13.1 Base mixture target

Initial guideline, not immutable law:

```text
65–75% source code
8–12% docs / README / API text
5–10% tests
5–10% software evolution: commits / diffs / issues / PR-style data
3–6% algorithms / math / CS explanatory text
2–5% high-quality general natural language
```

## 13.2 Language emphasis

Favor languages that have:

- high-quality open repositories;
- executable toolchains available in sandbox;
- enough tests/commits for repair data.

Suggested first tier:

```text
Python
TypeScript / JavaScript
C / C++
Java
Go
Rust
```

Second tier can include Lua, Shell, SQL, HTML/CSS/config languages.

## 13.3 Deduplication

Perform at least:

- exact file hashing;
- normalized duplicate detection;
- near-duplicate/minhash or equivalent;
- repeated boilerplate suppression;
- benchmark contamination checks;
- train/validation split by repository, not random code chunk alone.

## 13.4 Time/repository holdouts

For research validity:

- hold out entire repositories;
- hold out a time slice where possible;
- never let before/after versions of the same patch leak across train and eval;
- record provenance and license per source bucket.

## 13.5 Synthetic data

Synthetic data is allowed where automatically verifiable.

High-value synthetic tasks:

- generate code → execute → keep only passing samples;
- mutate correct code into controlled bugs;
- generate tests for known reference code, then verify tests against reference behavior;
- produce execution traces from real runnable programs;
- create FIM spans from verified repositories;
- generate multiple candidate repairs and label by hidden tests.

Avoid unverified teacher prose becoming ground truth merely because a larger model produced it.

---

# 14. FIM as a first-class objective

FIM is required from base training.

Transform a large subset of code documents into:

```text
<fim_prefix> prefix
<fim_suffix> suffix
<fim_middle> target_middle
```

Starting ratio:

```text
30–50% of eligible code samples
```

Track separately:

- token exact match;
- AST-valid completion;
- compile rate;
- execution/test pass rate when runnable;
- identifier consistency;
- hallucinated API rate.

FIM performance is a better low-scale signal than relying on HumanEval alone.

---

# 15. Base-training objectives

R0 base loss starts simple:

```text
L = L_NTP + λ_fim L_FIM + λ_mtp L_MTP
```

Suggested initial weights:

```text
L_NTP : 1.0
L_FIM : implicit through transformed examples, or explicit weight near 1.0
L_MTP : small auxiliary weight, e.g. 0.05–0.2
```

Do not introduce recurrent-specific regularizers until a plain recurrent model is understood.

No MoE load loss exists in R0.

No diffusion loss exists in R0.

---

# 16. Training curriculum

## Stage A — infrastructure

Deliverables:

- deterministic tokenizer/data pipeline;
- packed sequence loader;
- FIM transform tests;
- checkpoint/resume exactness;
- metric logging;
- generation sanity suite;
- compiler/test sandbox;
- throughput profiler;
- parameter/FLOP counter.

No architecture research begins before this passes.

## Stage B — 40M mixer bake-off

Train A/B/C/D variants for enough tokens to separate gross failures.

Recommended:

```text
0.5–1B tokens each
at least 2 seeds for finalists
```

Do not burn 3 seeds on clearly broken variants.

Select the sequence-mixer recipe.

## Stage C — 120M fixed-depth baseline

Train the chosen hybrid dense model:

```text
adaptive ladder: 3 → 5 → 8 → 12 → 15 → 20B tokens
20B is a CEILING, not a target
4K context first
8K only for later segment if justified
```

This becomes the control checkpoint for the recurrence study.

### Why an adaptive ladder rather than a fixed budget (v0.5.1)

v0.4 budgeted 3–5B (≈40 tokens/param), which floors the primary metric. v0.5 over-corrected to a fixed 15–20B, which was equally a guess — just an expensive one in the other direction. Neither number was measured.

The dynamic-range precheck already tells you when you have enough model. Run it *during* base training instead of after:

```text
3B  → evaluate on frozen strata → in range? STOP, proceed to Stage D
 ↓ no
5B  → evaluate → in range? STOP
 ↓ no
8B  → evaluate → in range? STOP
 ↓ no
12B → evaluate → in range? STOP
 ↓ no
15B → evaluate → in range? STOP
 ↓ no
20B → evaluate → still floored? Stage C has failed; see below
```

If 120M reaches usable dynamic range at 6B tokens, there is no reason to spend the remaining 14B. This is the §37 philosophy — information per GPU-hour — applied to the plan's own token budget. Checkpoints are cheap; the evaluation is CPU-side sandbox work that overlaps training.

If the ladder reaches 20B still floored, the correct conclusions in order of likelihood are: the suite's easiest stratum is still too hard; 120M is genuinely too small for executable repair and the experiment belongs at 300M; or the base recipe is broken (check §21 generation sanity first — a model failing sanity will floor every downstream metric and the token budget is not the problem).

### Difficulty strata — frozen before any evaluation

Freeze these definitions, with a date, **before the first Stage C checkpoint is evaluated**:

```text
L0  trivial            syntax-only error, single character
L1  1-token mutation   operator/boundary/variable swap (§27.2)
L2  1-line mutation    dropped return, wrong initialization, off-by-one
L3  local semantic     wrong logic within one function
L4  multi-line/state   cross-function, mutation, or state-dependent bug
```

Pre-registered selection rule:

```text
the operative stratum is the FIRST (easiest-to-hardest) stratum
in which the Stage C baseline scores 20-80% repair@1
```

This ordering must be fixed in advance. Choosing the stratum after seeing scores — or redefining a stratum's contents to land in range — is post-hoc benchmark engineering and would invalidate Gate R. The rule selects; you do not.

### Blocking precheck

Stage D does not start until the operative stratum is identified and the baseline sits inside 20–80% on it.

Burning ~400–1,200 GPU-hours on Stage D to measure noise around a floor is the single most expensive avoidable mistake available in this plan.

### Token count is then pinned

Whatever rung the ladder stops at becomes **the** Stage C token count, and every Stage D variant trains on exactly that many tokens in the same order. The ladder chooses the budget once; it does not give different variants different budgets.

## Stage D — 120M recurrence study

Split into D1 and D2. **D2 is not funded until D1 passes Gate R.**

### Stage D1 — H1: test-time scalability (cheap)

Train, at the pinned Stage C token count, MTP off (§12), randomized recurrence + TBPTT:

```text
RD  full-sequence recurrent-depth core     3 seeds
WS  side-workspace recurrence              3 seeds
FD  fixed-depth control (= Stage C recipe) 3 seeds
```

D1's primary result comes from the **paired within-checkpoint r-sweep** (§30.1) on RD and WS. FD exists here not as the compute-matched control — it cannot be, see below — but to answer two sanity questions that a within-checkpoint sweep cannot:

```text
1. r=1 SANITY (closes a real loophole) — applies to EVERY recurrent
   candidate independently, RD and WS alike
   repair@1 of the candidate at r=1  must be >= 0.9 × repair@1 of FD

   Otherwise a rising r-curve may be nothing more than recovery from a
   handicap that recurrence training imposed on the model. A variant that
   is 30% worse at r=1 and merely catches up by r=8 has demonstrated
   nothing about latent computation.

2. GENERATION HEALTH parity at r=1 (§21)
```

Note honestly what D1 does **not** establish: RD and WS receive ~2.25× the training FLOPs of FD (§2.1b). D1 therefore makes no claim of compute superiority, and neither Gate R nor any D1 text may state one.

### Stage D2 — H2: compute superiority (expensive, conditional)

Only if Gate R passes. Pre-commit to **one** operating point before running:

```text
chosen operating point: r = 8   (declare before D1 results are seen)

carry ONE Gate-R-passing candidate into D2 (RD or WS, whichever had the
larger condition-1 effect; declare the choice before D2 begins)

train ONE fixed-depth control matched to THAT CANDIDATE's TRAINING FLOPs:
    FD-matched: wider/deeper dense model, same data, same token count,
                training FLOPs within ±10% of the candidate's actual
                measured FLOPs
                → more parameters than RD; report that, do not hide it
```

This is the honest version of the comparison. Since matching data + params + training compute simultaneously is impossible (see header), D2 matches **data and training compute** and lets parameters float — then reports the parameter gap as part of the result.

v0.5 required a full depth-scaling *curve* at r = 2, 4, 8, implying ~3 additional models × seeds. That was never budgeted (§32) and would have roughly doubled Stage D. One pre-committed operating point answers H2 at roughly a third of the cost, and the r-curve shape is already supplied by D1.

### Cost consequence

```text
D1  9 runs (3 variants × 3 seeds), RD/WS at ~2.25× baseline cost
D2  1-3 runs (FD-matched, ± seeds), conditional on Gate R

v0.5 implied  D1 + an uncosted 9-run depth curve
v0.5.1        D1 + up to 3 conditional runs
```

Run at least **3 seeds** for RD and WS. Do not spend seeds on variants already failing the r=1 sanity check.

### v0.5 decision: from-scratch, not retrofit (resolves §42 Q6)

v0.4 said "from a common initialization where possible" and deferred the question. It cannot be deferred: it determines M5/M6 and, if both paths are run, doubles the most expensive stage in R0.

**Recurrence is trained from scratch.** The recurrent-depth literature this design draws on trains recurrence from initialization; grafting a recurrent core onto a converged fixed-depth checkpoint is a materially different and largely unevidenced procedure, and a null result from a retrofit would not falsify the actual hypothesis.

```text
Stage C baseline and Stage D variants share:
    data, data order, tokenizer, seed set, LR schedule, non-emb param count
Stage D variants do NOT initialize from the Stage C checkpoint
Stage C remains the control, not the parent
```

Per §9A.4, initialize the recurrent core so that its `r=1` forward is close to the fixed-depth control at step 0. Retrofit-from-checkpoint moves to the R1 queue as a separate, cheaper question ("can existing models be converted?") rather than being tangled into the primary experiment.

## Stage E — code-intelligence mid-training

Mix high-signal tasks:

- FIM;
- docstring/spec → code;
- tests → code;
- code → tests;
- code → execution output;
- compiler error → diagnosis;
- buggy code → patch;
- issue/commit message → diff;
- before/after commit pairs;
- repository symbol/context retrieval.

## Stage F — execution-grounded SFT

Train explicit trajectories:

```text
<TASK>
...
<PLAN>
...
<IMPLEMENT>
...
<VERIFY>
<tool call>
<tool_result>
...
<REPAIR>
...
<VERIFY>
...
<FINAL>
...
```

Include both successful and failed attempts.

## Stage G — rejection-sampling self-improvement

R0 deliberately avoids full RLVR.

Procedure:

1. sample N candidate solutions/repairs;
2. compile/run hidden tests;
3. rank by trusted execution outcomes;
4. keep passing or materially improved candidates;
5. add failure→repair trajectories to replay;
6. SFT again;
7. repeat for a small number of rounds.

This captures much of the benefit of verifiable feedback without building a large policy/critic RL stack.

## Stage H — scale decision

Only if recurrence is positive at 120M:

```text
120M → 300M / 10–15B
```

Only if the positive effect survives:

```text
300M → 500M / 30B
```

Only extend 500M toward 50B if the additional tokens are scientifically or practically justified.

---

# 17. Plan → Implement → Verify → Repair without phase routing

The behavior remains central, but it is learned through data rather than an architectural router.

The phase tokens are visible in context:

```text
<plan>
<implement>
<verify>
<repair>
```

A normal hidden state already contains this information. v0.4 therefore removes a separate phase embedding from the router because there is no router in R0 and because the extra phase channel was likely redundant.

Research question later:

> If MoE returns in R1, does explicit phase conditioning add anything beyond the phase token already present in hidden state?

That becomes an ablation, not an assumption.

---

# 18. Execution verifier hierarchy

## Tier 1 — trusted external execution

Best evidence:

- compiler;
- type checker;
- unit tests;
- property tests;
- fuzzing;
- runtime output;
- resource/time limits.

## Tier 2 — static analysis

Useful when full execution is unavailable:

- syntax parser;
- linter;
- type analysis;
- undefined symbol checks;
- dependency/API checks.

## Tier 3 — learned verifier

Optional small head/model that predicts:

```text
P(compiles)
P(test_pass)
P(needs_repair)
```

Never outranks trusted execution.

## Tier 4 — self-report

“Looks correct” is diagnostic text only and receives no privileged reward.

---

# 19. Failure Replay Buffer

This survives v0.3 unchanged in spirit because it is high-value and cheap.

For every failed generation store:

```text
prompt/task
model checkpoint
candidate code
compiler output
runtime trace
failed tests
bug category
repair candidate(s)
final passing patch if found
```

Prioritize recurring categories:

- off-by-one;
- null/empty input;
- wrong return type;
- mutation bug;
- identifier mismatch;
- invalid API;
- import/dependency error;
- timeout/complexity;
- state leakage;
- concurrency/race issues when the sandbox supports them.

Use the buffer for:

- supervised repair;
- hard-example mining;
- regression evaluation;
- curriculum updates.

---

# 20. Evaluation: replace low-signal gates

HumanEval+ and LiveCodeBench are useful sanity checks, but they are **not primary gates at low scale**.

Reasons:

- small N;
- floor effects;
- high sampling variance;
- possible contamination;
- a 2–3 point apparent difference can be meaningless at weak-model scale.

## 20.1 Primary low-scale metrics

### Language/modeling

- held-out NLL/perplexity by language;
- held-out NLL by source type: code/docs/tests/diffs;
- FIM loss;
- long-context retrieval loss/probes.

### Generation health

- syntax-valid percentage;
- compile rate;
- repetition rate;
- stop-token correctness;
- structured-output compliance;
- identifier consistency;
- API hallucination rate.

### FIM

Use thousands of examples, ideally >10K:

- exact match;
- edit similarity;
- AST match;
- compile rate;
- hidden test pass.

### Execution prediction

Create CRUXEval-style large evaluation sets:

- predict program output;
- predict intermediate state;
- identify runtime error class;
- locate failing statement.

Prefer 5K–50K examples so confidence intervals are useful.

### Repair

Build a private/held-out bug suite:

```text
N >= 5K preferred
```

Metrics:

- repair@1;
- repair@k;
- compile-after-repair;
- hidden-test pass;
- patch size;
- regression introduction rate.

This is the primary target for recurrent-compute scaling.

## 20.2 Public sanity benchmarks

Keep:

- HumanEval+;
- MBPP+;
- CRUXEval public split;
- selected MultiPL-E;
- a time-filtered LiveCodeBench slice when compatible with cutoff.

Report them, but do not let them decide Gate R at 120M.

## 20.3 Confidence intervals and seeds

For key comparisons:

- at least 3 seeds when affordable;
- bootstrap confidence intervals for task metrics;
- paired evaluation on identical prompts;
- report checkpoint-to-checkpoint variance, not one lucky snapshot.

---

# 21. Generation sanity suite

Run this repeatedly during pretraining, not only at the end.

At fixed checkpoints test:

- natural text continuation;
- Python completion;
- JS/TS completion;
- FIM;
- indentation;
- brackets/quotes;
- function signature preservation;
- simple arithmetic/code execution;
- multiple choice balance;
- repetition loops;
- EOS/stop behavior;
- JSON/structured output;
- short repair;
- compile rate.

A checkpoint can have good perplexity and still fail generation behavior. Such a checkpoint does not graduate.

---

# 22. Primary recurrent-compute experiment

This is the centerpiece of the project.

For each recurrence variant measure:

```text
r = 1, 2, 4, 8, 16, 32
```

on the same hard repair/execution suite.

Record:

- accuracy;
- repair@1;
- compiler success;
- hidden-test success;
- latency;
- FLOPs;
- GPU time;
- peak memory;
- latent-state change magnitude;
- output entropy/confidence;
- whether the answer changes after additional cycles.

Desired graph:

```text
Executable accuracy
  ^
  |               *
  |           *
  |       *
  |    *
  |  *
  +--------------------> recurrent compute
```

Failure graph:

```text
Executable accuracy
  ^
  | * * * * * *
  +--------------------> recurrent compute
```

If the curve is flat within CI, the central R0 hypothesis fails.

---

# 23. Falsification gates

**v0.5 change:** every gate below is stated as a pre-registered numeric threshold. v0.4 used "beyond confidence interval", "materially", and "catastrophically inefficient" — phrases that can be argued either way once the results are in front of you. A falsification plan whose gates are settled by interpretation is not a falsification plan.

**Thresholds are frozen before the corresponding stage begins.** Record them, with a date, in the run log. Revising a threshold after seeing results converts this document into a post-hoc narrative.

## Gate A — sequence mixer

Evaluated at **8K context** (§8.1.2), at each variant's **own best LR** (§8.1.1).

**v0.5.1 change — the default is now full GQA, and the hybrid carries the burden of proof.**

v0.5 let a hybrid in on any one of three advantages, including "uses less memory" — even when GQA fits the target context comfortably and the memory saving buys the project nothing. That is a bad trade: R0's research question is **recurrence**, not long-context architecture. Adopting GDN-2/KDA means carrying kernel dependency, kernel-performance risk (§43.0's S04 caveat: functional ≠ fast at d_model 384–640), and an extra confounder through every subsequent stage. S05 confirms hybrids trade throughput for loss rather than dominating, so there is no axis on which the choice is free.

```text
DEFAULT: full GQA with flash-attention.
         The hybrid must earn its way in. A GQA outcome is a GOOD outcome —
         it removes the project's largest external dependency and its
         largest kernel risk, at no cost to the recurrence question.
```

A hybrid variant is adopted only if it passes **A, B, or C** — each of which requires the benefit to be one R0 actually needs:

```text
A. NECESSITY
   GQA cannot fit the target context within the §P.0.1 VRAM budget
   at the planned batch size, and the hybrid can.
   (A memory saving that is not needed does not qualify.)

B. THROUGHPUT
   training tokens/sec at 8K >= 1.10 × GQA
   AND held-out NLL not worse by > 0.005 nats
   AND identifier retrieval >= 98% of GQA
   AND compile rate >= 98% of GQA

C. QUALITY
   held-out NLL lower by >= 0.02 nats at throughput within 10% of GQA
   (raised from v0.5's 0.01 — at a 10% throughput cost, 0.01 nats
    is not worth a kernel dependency)
```

And in every case, fails none of:

```text
identifier retrieval (§29.4)   >= 95% of GQA baseline accuracy
generation sanity (§21)        no category below GQA baseline by > 2 pts absolute
compile rate                   >= 95% of GQA baseline
decode speed                   batch-1 tok/s at 8K >= 0.9 × GQA (§31A)
```

The last line is new: S05 explicitly contains **no** inference-speed benchmark, so its loss/throughput findings say nothing about decode. Measure decode yourself before adopting a hybrid — training throughput and decode throughput diverge sharply for recurrent-state architectures (§31A.2).

If no variant passes, R0 uses full GQA and the recurrence question is entirely unaffected.

## Gate R — H1, test-time scalability (decides whether the research continues)

Evaluated on Stage D1 only. Costs no additional training. Primary metric: `repair@1` on the operative Repair-5K stratum (§16 Stage C), paired per item across `r` on the same checkpoint (§30.1).

Pass only if **all five** hold:

**Gate R is evaluated independently for each candidate recurrent variant.** RD and WS compete; either, both, or neither may pass. Throughout the conditions below, *"the candidate"* means whichever recurrent variant is under evaluation — every condition applies identically to RD and to WS, and a WS that passes while RD fails is a valid Gate R pass that carries WS into Stage D2.

```text
1. EFFECT SIZE  (on the operative Repair-5K stratum)
   repair@1(r=8) − repair@1(r=1) >= +3.0 points absolute
   and the 95% bootstrap CI of the paired difference excludes +1.0

2. GENERALITY  (independent criterion — NOT a restatement of condition 1)
   on >= 2 of 3 families (Repair-5K / ExecTrace-10K / FIM-10K-hard):
       repair@1(r=8) − repair@1(r=1) >= +2.0 points absolute
       and the 95% bootstrap CI of the paired difference excludes 0

   The lower bar is deliberate: condition 1 is the primary claim on the
   primary metric; condition 2 asks only that the effect is not confined
   to a single task family. The primary family may of course count toward
   the 2-of-3, since it already clears the stricter bar.

3. NO r=1 HANDICAP        ← replaces v0.5's uncosted depth-curve condition
   repair@1 of the candidate at r=1 >= 0.9 × the fixed-depth control
   Otherwise the curve measures recovery from a self-inflicted deficit,
   not a gain from latent computation.

4. GENERATION HEALTH
   no §21 sanity category degrades by > 2.0 pts absolute at r=8 vs r=1
   no increase in repetition rate or stop-token failure at any tested r

5. REPRODUCIBILITY
   conditions 1 and 3 hold for that candidate in >= 2 of its 3 seeds
   (seed agreement on direction AND on clearing the threshold)
```

If both RD and WS pass, carry **one** into Stage D2 — chosen by condition 1 effect size, declared before D2 begins. D2 buys one control model, not two.

Monotonicity is **not** required — a curve that rises to r=8 and falls at r=32 still passes if 1–5 hold, and §35.2 covers the interpretation.

**What passing Gate R does and does not license.** It licenses funding Stage D2 and writing that additional test-time recurrent compute improves executable repair within a fixed checkpoint. It does **not** license any claim that recurrence is a better use of compute than depth — the D1 recurrent variants received ~2.25× the training FLOPs of the control (§2.1b), and that comparison is Gate R+'s job. Do not blur these in the §40 report.

If Gate R fails at 120M, **stop.** Do not fund D2, do not train 300M or 500M recurrent models. Publish per §36 — a clean "test-time recurrence does not scale at this size on executable repair" is a genuinely useful negative result.

## Gate R+ — H2, compute superiority (decides whether to scale)

Evaluated on Stage D2. Only runs if Gate R passed. Operating point `r=8` declared before D1 results were seen.

```text
1. MATCHED-COMPUTE WIN
   repair@1 of the carried candidate at r=8  >  repair@1 of FD-matched
   with the 95% bootstrap CI of the paired difference excluding 0
   where FD-matched trained within ±10% of that candidate's measured
   training FLOPs

2. PARAMETER HONESTY
   the parameter gap between RD and FD-matched is reported in every
   statement of this result, not just in an appendix
   (RD wins at fewer parameters, or it does not win in a way worth scaling)

3. INFERENCE COST DISCLOSED
   measured batch-1 decode tok/s at r=8 vs FD-matched, per §31A
   a win that costs 3× decode latency is reported as such
```

Failing Gate R+ while passing Gate R is an informative and publishable outcome: *recurrence scales at test time, but for this compute budget you are better off training a bigger dense model.* That result is worth having and should not be treated as a project failure.

## Gate MTP

Evaluated at M11, after Stage D, on its own.

```text
quality    main-model held-out NLL not worse than no-MTP control by > 0.005 nats
overhead   training tokens/sec penalty <= 15%
speed      measured batch-1 decode speedup >= 1.3× with speculative use enabled,
           on the §P.0.1 hardware, at equal output (lossless verification)
```

Pass all three → MTP stays with speculative decoding. Pass quality+overhead only → keep as auxiliary loss, drop the speed claim. Fail quality → remove.

## Gate S — scale to 500M

```text
Gate R and Gate R+      BOTH passed at 120M      ← v0.5.1: R alone is not enough
                        scaling on test-time scalability without compute
                        superiority risks scaling a model that a plain
                        dense model of the same training cost beats
300M replication        H1 replicated: paired r-sweep effect reproduced in
                        DIRECTION, magnitude >= 50% of the 120M effect,
                        r=1 no-handicap check still satisfied
                        → this is the Gate R criterion re-run at 300M,
                          NOT a new control-model comparison
500M authorization      H2 must still hold at r=8: either the 120M Gate R+
                        result stands unchallenged, or — if 300M raises doubt —
                        one FD-matched control at 300M before 500M is funded

                        Do NOT construct a depth-scaling curve at 300M.
                        That requirement was removed in v0.5.1 (§10.3).
GPU-hour budget         measured 500M estimate (incl. §2.1b multiplier)
                        <= 60% of remaining declared budget (§P.0.1)
data supply             >= 30B unique post-dedup licensed tokens verified
                        available at the §13.1 mixture ratios
throughput              measured on the declared hardware, not extrapolated
```

All five, or 120M/300M becomes the terminal deliverable.

---

# 24. What is explicitly deferred to R1

## 24.1 MoE

MoE is not declared bad. It is declared **non-essential to the first causal question**.

Reasons for deferral:

- single-GPU tiny-expert dispatch may erase theoretical FLOP savings;
- routing introduces extra instability and metrics;
- it complicates parameter/compute matching;
- specialization may or may not emerge at this scale/data regime;
- the latent-recurrence hypothesis can be tested without it.

The strong argument against R0 MoE is systems/confounding cost, not a proven claim that every expert is data-starved.

R1 MoE experiment should report:

```text
total params
active params
tokens/sec
expert utilization
routing entropy
quality at matched wall-clock
quality at matched active FLOPs
```

## 24.2 Phase-conditioned routing

Only test if MoE itself wins.

Correct ablation:

- phase token present in context in both conditions;
- condition A router sees hidden state only;
- condition B router sees hidden state + explicit phase embedding.

## 24.3 Diffusion drafter

Defer until the target model exists and measured decoding shows drafting is worth optimizing.

For a 500M target, a 40–65M separate drafter can be a large fraction of system size, and speedup ceilings may be much smaller than DFlash results on larger targets.

First compare:

- ordinary AR;
- MTP/self-speculation;
- tiny AR drafter if needed.

Only then train a block-diffusion drafter.

## 24.4 Full RLVR

R0 uses rejection sampling + executable selection + SFT replay.

Full RLVR becomes worthwhile only if:

- supervised/execution self-improvement saturates;
- rollout infrastructure already exists;
- reward hacking is instrumented;
- enough compute remains.

## 24.5 Specialist-then-distill

Planner/Coder/Verifier/Repair specialist training multiplies runs. Defer until a single unified model demonstrates a measurable bottleneck that specialist distillation could address.

## 24.6 ContextShare

Do not reduce context refresh frequency until recurrent cycles are proven to help. Otherwise a flat recurrence curve is uninterpretable: the recurrence mechanism and stale-context optimization are confounded.

---

# 25. R1 research queue if R0 succeeds

Priority order:

1. **Adaptive halting** for recurrent compute.
2. **MoE** at matched wall-clock.
3. **Phase-conditioned MoE** only if MoE wins.
4. **ContextShare** only if recurrence wins.
5. **MTP scaling / self-speculation**.
6. **Diffusion/block drafter** only if decoding remains bottlenecked.
7. **Editable diffusion/code canvas**.
8. **Full RLVR**.
9. **Long-horizon repository agent training**.
10. **Specialist→distill** if unified policy shows mode interference.

Every feature must earn its place by passing the previous gate.

---

# 26. Data pipeline implementation details

## 26.1 Ingestion record

Every document/sample should carry metadata:

```text
source
repository_id
commit/time
license
language
file_path
content_hash
near_dup_cluster
source_type
quality_score
execution_available
```

## 26.2 Filtering

Reject or downweight:

- generated/vendor files;
- huge lockfiles;
- minified JS;
- repeated dependency snapshots;
- secrets/PII;
- corrupted encodings;
- low-information boilerplate;
- files dominated by machine-generated blobs;
- license-incompatible data.

## 26.3 Repository packing

For repository examples, preserve useful structure:

```text
<repo> name
<file> path/a.py
...
<file> path/b.py
...
```

Selection can use:

- import graph;
- symbol references;
- same-directory proximity;
- test↔implementation relations;
- commit-touched file sets.

## 26.4 Validation split

Primary validation must be repository-disjoint.

A random chunk split is inadequate because near-identical code from the same repository can make architecture differences look better than they are.

---

# 27. Execution-grounded dataset construction

## 27.1 Correct-program pool

Collect runnable programs/tests in containers.

For each sample record:

```text
source code
input
stdout/stderr
exit code
runtime
memory
unit-test result
```

## 27.2 Bug synthesis

Apply controlled mutations:

- boundary change `<` ↔ `<=`;
- wrong operator;
- wrong variable;
- dropped return;
- swapped argument;
- missing branch;
- state mutation;
- wrong initialization;
- index shift;
- type conversion error.

Keep a mutation only if:

- original passes trusted tests;
- mutation fails at least one test;
- failure is reproducible.

## 27.3 Real bug-fix commits

Use before/after commits where license/provenance permits.

Prevent leakage by grouping all versions of one repository/patch lineage in the same split.

## 27.4 Repair trajectories

For a bug:

```text
buggy code
→ model proposal
→ compiler/tests
→ feedback
→ revised patch
→ tests
```

Store failures, not only final successes.

---

# 28. Rejection-sampling / STaR-like loop

For each task:

```text
sample 4–16 candidates
```

Run trusted evaluation.

Classify:

```text
PASS
COMPILE_FAIL
RUNTIME_FAIL
WRONG_OUTPUT
TIMEOUT
PARTIAL_TEST_PASS
```

Construct SFT data from:

- shortest/high-quality passing solutions;
- successful repairs of initially failing candidates;
- informative failure→repair pairs;
- hard cases where only a minority of candidates pass.

Do not train equally on trivial repeated successes.

Hard-example curriculum:

- solved by nearly all samples → downsample;
- solved by some → high priority;
- solved by none → keep some, but avoid drowning training in zero-signal problems.

---

# 29. Benchmark design for statistical power

The project should build its own large, contamination-controlled evaluation suites.

## 29.1 FIM-10K+

At least 10K repository-disjoint infill cases with categories:

- expression;
- statement;
- function body;
- API call;
- test body;
- multi-line algorithm;
- cross-file symbol use.

## 29.2 ExecTrace-10K+

Programs small enough to execute deterministically.

Tasks:

- output prediction;
- variable state prediction;
- exception prediction;
- branch/path prediction.

## 29.3 Repair-5K+

At least 5K held-out bugs.

Stratify by:

- language;
- bug family;
- lines changed;
- local vs cross-function;
- test coverage;
- difficulty.

## 29.4 Retrieval/identifier suite

Measure exact recall of:

- function signatures;
- imports;
- class names;
- variable bindings;
- definitions at long distance.

This specifically tests hybrid memory vs attention trade-offs.

---

# 30. Statistical protocol

For every primary comparison:

1. freeze data order where appropriate;
2. log random seed;
3. evaluate same prompt set;
4. bootstrap 95% CI;
5. use paired differences when possible;
6. report multiple checkpoints around the selected step;
7. report at least 3 seeds for final 120M recurrence comparison if feasible;
8. never choose a checkpoint only because one benchmark peaked.

If a gain is smaller than the observed seed/checkpoint noise band, call it **inconclusive**, not a win.

## 30.1 Where the statistical power actually is (v0.5)

v0.4 leaned on "3 seeds" as the basis for detecting a 1–2 point effect (§42 Q14). Three seeds gives very little power against between-run variance, and Stage D cannot afford enough seeds to fix that.

The design has a much stronger test available and should name it as primary:

```text
PRIMARY TEST — paired, within-checkpoint
    the r-sweep evaluates ONE checkpoint at r = 1,2,4,8,16,32
    on the SAME items, so every item is its own control
    → paired bootstrap over items, N = 5,000+
    → seed variance, data-order variance, and checkpoint luck all cancel
    → this is what detects a 2-3 point effect

SECONDARY TEST — across seeds
    does the paired effect replicate in direction and magnitude
    across 3 independently trained models?
    → this is a ROBUSTNESS check, not the significance test
    → 3 seeds is adequate for this role and inadequate for the other
```

Practical consequences:

- evaluate every `r` on an identical, frozen prompt set — never resample per `r`;
- report per-item deltas and the paired CI, not two independent accuracy figures with overlapping error bars;
- report the number of items whose verdict *changes* between `r` values (§22 already asks for this) — a real effect flips items in one direction more than the other, while noise flips them symmetrically. This asymmetry test is nearly free and is strong evidence.

The between-seed test is what Gate R condition 5 checks. The paired test is what Gate R conditions 1–3 check. Do not conflate them.

---

# 31. Hardware profiling protocol

Before each scale:

Measure on actual target GPU:

```text
tokens/sec training
tokens/sec prefill
tokens/sec decode
MFU or effective TFLOP/s
peak VRAM
activation memory
KV/recurrent-state memory
kernel time breakdown
CPU/dataloader utilization
```

Profile separately for:

- 2K;
- 4K;
- 8K;
- batch sizes that fit;
- full attention vs hybrid mixer;
- recurrence r=1/2/4/8.

If a theoretically efficient mixer loses wall-clock speed on target hardware, report it and use the faster baseline unless memory/context is the research target.

---

# 31A. Inference and serving targets (v0.5 addition)

v0.4 profiled training thoroughly and inference barely at all. Decode behavior needs targets for two independent reasons: it is half of the Gate R compute-efficiency argument, and it is the only thing that determines whether the resulting model is usable.

## 31A.1 Declare targets before Stage D

```text
target runtime          ______  (e.g. llama.cpp / vLLM / exllama / custom)
target quantization     ______  (bf16 / int8 / int4-AWQ / GGUF Qn)
target batch-1 decode   ______ tok/s at r=1
acceptable at r=8       ______ tok/s   ← if this number is unacceptable,
                                          Gate R passing does not make the
                                          model deployable, and you should
                                          know that before Stage D, not after
```

## 31A.2 Roofline upper bound — **not** a performance estimate

**v0.5.1 correction.** v0.5 wrote `tok/s ≈ bandwidth / weight_bytes` and derived ~1,000 tok/s at bf16, ~360 tok/s at r=8. That formula counts **weight traffic only**, which is defensible for a plain dense transformer and misleading for exactly the architecture this project is building. Treat every number below as a **ceiling that will not be reached**, never as a projection.

The denominator has at least four terms:

```text
                              memory bandwidth
tok/s  ≲  ────────────────────────────────────────────────────────────
          weight_traffic + state_traffic + KV_traffic + kernel_overhead
```

- **weight_traffic** — ~1.0 GB/token at 500M bf16, ~0.25 GB at int4.
- **state_traffic** — GDN/KDA read *and write* the full recurrent state every token, at every recurrent layer. This is unavoidable per-token traffic that a softmax-attention model does not pay, and it does not shrink with quantization if the state is kept at higher precision.
- **KV_traffic** — the hybrid still has periodic GQA layers, so KV cost does not vanish; it grows with context.
- **kernel_overhead** — at d_model 384–640 with small head dimensions and batch 1, chunked linear-attention kernels are frequently *launch-bound rather than bandwidth-bound*. In this regime the roofline is not even the binding constraint, and measured throughput can fall far below it.

Recurrence then multiplies the whole forward pass by roughly the §2.1b factor at inference.

Two consequences for this plan:

1. **Do not use published loss/throughput comparisons as decode evidence.** S05 states outright that it contains no empirical inference-speed benchmark — its throughput figures are *training* throughput. Gate A's decode condition must be satisfied by your own measurement.
2. **Batch-1 decode for recurrent-state models is a known hard case**, to the point that it motivates keeping state on-chip in specialized hardware. On a general-purpose GPU, expect the gap between roofline and reality to be widest exactly here.

The honest framing of the trade this project is testing: recurrence buys accuracy by spending decode throughput, and at this model size there is throughput to spend — but **how much** is an empirical question that §31A.3 answers, not an arithmetic one.

## 31A.3 Required measurements per rung

```text
batch-1 decode tok/s at r = 1, 2, 4, 8
prefill tok/s at 2K / 8K
peak VRAM at inference, weights vs KV vs recurrent state
quantized quality delta: repair@1 and compile rate, bf16 vs int8 vs int4
time-to-first-token at 8K context
```

Quantization is measured at M11, not assumed. A recurrence gain that vanishes under int4 is a relevant finding and belongs in the §40 report.

---

# 32. Practical GPU-hour milestone budget

The exact values depend on measured throughput, but planning should look like this:

| Milestone | Runs | Budget character |
|---|---:|---|
| 40M smoke | many short | hours, not days |
| 40M mixer finalists | ~4–8 | tens of GPU-hours |
| 120M baseline | 1–3 | tens to low hundreds of GPU-hours |
| 120M Stage D1 (RD/WS/FD × 3 seeds) | 9 | hundreds of GPU-hours; RD/WS at ~2.25× baseline (§2.1b) |
| **120M Stage D2 compute-matched control** | **1–3, conditional on Gate R** | **explicitly budgeted in v0.5.1 — v0.5 required this class of run at Gate R and costed none of it** |
| 120M execution SFT | several | comparatively cheap vs pretraining |
| 300M scale check | 1–2 | days to weeks depending GPU |
| 500M / 30B | 1 | large commitment; only after gates |
| 500M / 50B | 1 | very large commitment; optional extension |

R0 should be considered successful research even if it stops at 120M with a clear positive or negative result.

---

# 33. Implementation order

## M0 — repository/infrastructure

Create:

```text
configs/
data/
model/
train/
eval/
sandbox/
profiling/
tests/
scripts/
```

## M1 — tokenizer + data quality report

Deliver:

- vocab/token efficiency;
- language distribution;
- source distribution;
- duplicate rate;
- license report;
- benchmark overlap report.

## M2 — 40M full-attention baseline

Must generate coherent code before any exotic layer is trusted.

## M3 — GDN-2/KDA integration via established kernels

Prefer FLA where possible.

Maintain a slow/reference path for correctness tests.

## M4 — 40M mixer bake-off

Freeze R0 sequence mixer.

## M4.5 — evaluation suites (v0.5: moved earlier)

Build FIM-10K, ExecTrace-10K, and Repair-5K **here**, before the 120M baseline finishes.

v0.4 placed this at M9, *after* the M8 recurrence study — but Gate R at M8 consumes Repair-5K, and §41 item 7 separately says to build them before 120M training completes. §33 and §41 contradicted each other; §33 was wrong.

Two further reasons this must come early:

- the Stage C dynamic-range precheck (§16) is blocking and needs Repair-5K to exist;
- suite construction is sandbox and CPU work, not GPU work, so it runs **concurrently** with M5 training instead of competing with it. Placing it late wastes the one resource this project has in surplus.

Budget note: building three execution-verified suites at 5K–10K items each is a substantial engineering effort, comparable to the model work. It is absent from the §32 GPU-hour table because it costs engineer-time, not GPU-time — which for a small team is the binding constraint.

## M5 — 120M fixed-depth baseline

This checkpoint anchors every later comparison.

## M6 — recurrent-depth implementation

Implement:

- stochastic recurrence;
- state/input reinjection;
- TBPTT;
- cycle metrics;
- fixed recurrence inference.

## M7 — side-workspace implementation

Only after RD works.

No ContextShare yet.

## M8 — 120M recurrence study

Run matched experiments and seeds.

Decision: stop, revise, or scale.

## M9 — execution SFT data

Build Plan→Implement→Verify→Repair training trajectories.

The *evaluation* suites moved to M4.5. Keep training-trajectory construction here and evaluation-suite construction there — they must not share source repositories, and building them at the same time invites exactly the leakage §13.4 prohibits.

## M10 — rejection-sampling self-improvement

No PPO/GRPO required.

## M11 — MTP finalization

Test speed/quality separately.

## M12 — 300M replication

Only if Gate R passed.

## M13 — 500M / 30B

Only if Gate S passed.

## M14 — R1 decision

Choose at most **one** next major research feature: MoE, adaptive halt, or draft acceleration.

---

# 34. Unit tests before expensive training

## 34.1 Model math

- tied embeddings behave correctly;
- GDN-2/KDA output shapes;
- recurrent state reset;
- recurrent cache update;
- attention causal mask;
- GQA KV shapes;
- FIM special-token handling;
- MTP target shifts.

## 34.2 Recurrence

- r=1 matches single-core application;
- detached early cycles truly stop gradient;
- last-k TBPTT gradients exist;
- input reinjection occurs every cycle;
- state norm remains finite;
- recurrence count sampling reproducible under seed;
- eval with r outside training range does not crash.

## 34.3 Generation

- greedy deterministic decoding;
- EOS termination;
- no context overwrite;
- FIM generation;
- code indentation;
- cache vs no-cache numerical equivalence within tolerance.

## 34.4 Sandbox

- timeout enforced;
- filesystem isolation;
- hidden tests inaccessible to generated program;
- network disabled where required;
- resource limits enforced;
- stdout/stderr captured;
- evaluator cannot be modified by candidate code.

---

# 35. Failure modes

## 35.1 Recurrence curve is flat

Likely interpretations:

- model learned a fixed-point map too quickly;
- recurrence supervision is weak;
- scale/data too small;
- task does not require iterative computation;
- recurrent block cannot access enough context;
- side-workspace capacity too small.

Response:

- inspect state change per cycle;
- compare RD vs workspace;
- add intermediate/iterative supervision only as a separate experiment;
- do **not** automatically increase cycles to 64 and claim deeper thinking.

## 35.2 More cycles make output worse

Potential causes:

- state drift;
- overthinking;
- train/test recurrence mismatch;
- recurrent core destabilization;
- readout poorly calibrated at large r.

Response:

- constrain training recurrence distribution;
- examine fixed-point dynamics;
- supervise readout at multiple r values;
- train halting only after understanding the curve.

## 35.3 Hybrid memory loses identifiers

Response:

- increase GQA frequency;
- use local/sliding attention;
- adjust state dimensions;
- select KDA/full-attention baseline if it wins;
- add exact-retrieval training probes.

## 35.4 Good loss, broken generation

Immediate stop condition.

Run sanity suite, investigate:

- tokenizer;
- position handling;
- cache;
- normalization;
- output head;
- training objective mismatch.

Do not continue billions of tokens because validation loss looks smooth.

## 35.5 Execution self-improvement overfits evaluator

Keep hidden tests inaccessible and rotate problem variants.

A candidate that can read evaluator artifacts invalidates the experiment.

---

# 36. Novelty discipline

R0 must not claim novelty for:

- GDN-2;
- KDA;
- FIM;
- MTP;
- truncated BPTT;
- stochastic recurrence;
- execution feedback;
- rejection sampling.

Possible contribution if supported by evidence:

> A controlled sub-1B study showing when recurrent latent computation does or does not improve code repair/execution correctness, including compute-normalized curves, execution-grounded post-training, and large private evaluation sets designed to avoid HumanEval floor/noise effects.

A high-quality negative result is acceptable:

> “At 40M–300M and ≤15B tokens, recurrent-depth variants did not beat matched fixed-depth hybrids beyond seed noise on executable code repair; additional cycles converged to a fixed point without improving correctness.”

That is more valuable than forcing a positive story.

---

# 37. Why this plan shape beats v0.3

v0.3 optimized for architectural ambition.

v0.4 optimizes for **information gained per GPU-hour**.

Every removed feature reduced one of:

- confounding;
- engineering surface;
- kernel risk;
- extra training runs;
- parameter-accounting ambiguity;
- reward-hacking surface.

The project now has a crisp causal chain:

```text
Does the efficient mixer work?
        ↓
Does recurrence work?
        ↓
Does execution-grounded post-training strengthen recurrence?
        ↓
Does it scale from 120M → 300M → 500M?
        ↓
Only then: what additional feature gives the best return?
```

This is far more falsifiable than testing a giant composite system.

---

# 38. Explicit response to the external critique

## Accepted

- data scale is the largest strategic constraint;
- trillion-token public code models are not fair performance targets;
- HumanEval should not be a primary low-scale gate;
- D²M should be removed as a novelty claim and replaced by known GDN-2/KDA implementations;
- recurrent training must specify randomized depth + TBPTT;
- side-workspace recurrence must be compared against full recurrent-depth blocks;
- ContextShare should not confound the first recurrence test;
- phase-conditioned routing is deferred;
- drafter/system params must be reported separately;
- GPU-hour estimates belong near the front;
- full RLVR, diffusion drafting, and specialist×4 are too expensive for R0;
- failure replay, trusted execution, licensing, scale ladder, sanity suite, and falsification gates should remain.

## Accepted with correction

### “MoE is data-starved at 50B”

Not proven as stated.

With Top-2/8 balanced routing, an expert is selected for roughly 25% of token assignments, so a 50B-token run can imply roughly 12.5B expert assignments on average. For ~1M-parameter experts that is not obviously insufficient data.

The stronger reason to defer MoE is:

- hardware dispatch overhead;
- small GEMM inefficiency;
- routing instability;
- comparison complexity;
- extra hypotheses.

### “50B implies HumanEval+ 2–8%”

Treat this as an unsupported numerical prediction unless backed by a controlled scaling experiment. The broader conclusion—50B is far below the data scale of Qwen2.5/Qwen2.5-Coder—is correct.

### “Use the NVlabs kernel directly”

Methodologically yes, but licensing matters. The official repository is non-commercial licensed. FLA now provides GDN-2 in an MIT-licensed framework and is a better default dependency for a project that may later want permissive distribution.

---

# 39. Stop conditions

Stop R0 scale-up if any of the following occurs:

1. 120M recurrence curve is flat within CI on the operative repair stratum (Gate R fails).
2. Recurrence loses to the training-compute-matched fixed-depth control (Gate R+ fails) — **stop scaling, but publish; this is a result, not a failure.**
3. Generation health degrades persistently.
4. Data pipeline cannot supply enough unique licensed high-quality code.
5. Measured 500M GPU-hours exceed project capacity.
6. Reproducibility across seeds is poor enough that architecture differences cannot be resolved.
7. Stage C reaches the 20B ceiling with the primary metric still floored (§16) — the experiment belongs at 300M, or the base recipe is broken.

Stopping is a valid research outcome.

---

# 40. Minimum report to publish/share

For every claimed win report:

- model parameter count;
- tokenizer/vocab;
- exact data token count;
- source mixture;
- data licenses/provenance;
- optimizer/schedule;
- context curriculum;
- GPU model/count;
- measured training GPU-hours;
- effective throughput;
- random seeds;
- recurrence distribution;
- TBPTT k;
- inference recurrence count;
- held-out loss by domain;
- FIM results;
- compile rate;
- repair@1;
- execution prediction;
- public benchmark sanity checks;
- confidence intervals;
- negative results;
- failure examples.

---

# 41. Recommended immediate action list

### Week 0 — before any code (v0.5 additions, all cheap, all blocking)

```text
0a. Fill in §P.0.1 hardware declaration
0b. Declare TRACK = A or B (§P.0.2)
0c. [DONE 2026-08-08] S03/S04/S05/S06 verified — see §43.0.
    Remaining, and it is a BENCHMARK not a literature check:
    does the FLA GDN-2 kernel beat flash-attention GQA on YOUR hardware
    at d_model 384-640, in training AND batch-1 decode? Existence is confirmed;
    efficiency is not, and Gate A now requires the decode number.
0d. Record the §23 numeric gate thresholds with a date — including which
    operating point (r=8) Gate R+ will use, declared before D1 results exist
0e. Estimate available unique post-dedup tokens per language (§13.2);
    if the total is under ~35B, the 500M rung is already out of reach
0f. Freeze the L0-L4 difficulty strata definitions with a date (§16 Stage C)
```

### Then

1. Freeze v0.5.1 scope. **This is the last documentation change before code** (§P.3.3).
2. Build data/provenance pipeline before model experimentation.
3. Train/finalize the tokenizer at **32K** (§6.1).
4. Implement 40M full-attention baseline; report total / non-embedding params.
5. Integrate FLA GDN-2 and KDA; keep a slow reference path (§33 M3).
6. Run the mixer bake-off **with per-variant LR sweep and 8K/32K profiling** (§8.1). Full GQA is the default; the hybrid must earn adoption (§23 Gate A).
7. Build FIM-10K, ExecTrace-10K, and Repair-5K — concurrently with step 8, on disjoint repositories (§33 M4.5).
8. Train 120M fixed-depth baseline on the **adaptive ladder 3→5→8→12→15→20B**, evaluating dynamic range at each rung (§16 Stage C).
9. **Stop at the first rung inside 20–80% on the operative frozen stratum.** Pin that token count for all Stage D variants.
10. Implement recurrent-depth + stochastic recurrence + TBPTT; MTP off.
11. Run Stage D1: RD / WS / FD × 3 seeds, from scratch, not retrofit.
12. Run the paired within-checkpoint r-sweep as the primary test; check the `r=1` no-handicap condition (§30.1, §23 Gate R condition 3).
13. Evaluate **Gate R** against the thresholds recorded in step 0d. If it fails, stop and publish.
14. Only if Gate R passes: fund Stage D2, train the one training-compute-matched control, evaluate **Gate R+**.
15. Only if both pass: decide whether a 300M/500M run is rational (Gate S).

---

# 42. Questions another AI/reviewer should attack

When handing this document to another model/researcher, ask the OPEN questions below. The resolved ones are listed separately so a reviewer does not spend effort re-deciding settled matters — and so an agent can tell which sections are authoritative.

## 42.1 Resolved — do not reopen without a measurement

| # | Question | Resolution | Where |
|---|---|---|---|
| 1 | Is Stage D controlled enough to separate recurrence from extra compute? | **No, in v0.5 — that was the v0.5.1 P0.** Split into H1 (Gate R, within-checkpoint) and H2 (Gate R+, training-compute-matched). The triple-control originally promised is impossible for a recurrent model. | header, §P.3.1, §16 D1/D2, §23 |
| 4 | What is the fairest compute-matched fixed-depth control? | Match **data + training FLOPs**, let parameters float, report the gap. One pre-committed operating point (r=8), not a curve. | §16 Stage D2 |
| 6 | From scratch or retrofit? | **From scratch.** Retrofit moves to R1 as a separate cheaper question. | §16 Stage D |
| 8 | How should difficulty be stratified? | L0–L4, frozen with a date before any evaluation; the operative stratum is selected by pre-registered rule, not by inspection. | §16 Stage C |
| 9 | Disable MTP during the recurrence study? | **Yes, hard off for all of Stage D**, not "off if unstable". | §12 |
| 10 | Is 49K vocab too large? | **Yes.** 32,768 project-wide; at d=384 a 49K tied embedding was 47% of the model. | §6.1 |
| 14 | What statistics detect a +1–2 pt gain? | Paired within-checkpoint bootstrap over 5,000+ items is the primary test; 3 seeds is a robustness check, not the significance test. | §30.1 |

## 42.2 Still open — attack these

1. Is the full-sequence recurrent block or side-workspace recurrence more likely to scale on code tasks?
2. Should the recurrent core use GDN-2, GQA, or a mixed 3:1 mini-block?
3. Is TBPTT `k=4` too short? What failure signature would show it? (S06 uses `k=8`; this plan's deviation is a memory concession — §4.1.)
4. Which large-N executable benchmark gives the strongest signal at 120M?
5. Should KDA be preferred to GDN-2 after the 350M/15B comparative results — **and does either survive Gate A's decode condition on the target hardware?**
6. What GPU-hour budget makes 300M a better final target than 500M?
7. Can iterative-target supervision improve recurrent-depth scaling without turning the task into hidden textual CoT?
8. What negative result would be publishable/useful even if the project never reaches 500M?
9. **New:** what recurrent-core fraction `f` maximizes the chance of detecting an H1 effect per GPU-hour? `f` sets both the training multiplier (§2.1b) and the amount of computation recurrence can actually perform — small `f` is cheap but may have nothing to iterate on.
10. **New:** if Gate R passes but Gate R+ fails, is the test-time-scalability result alone worth a 300M replication?

---

# 43. Bibliography / evidence sources

All time-sensitive claims should be rechecked before publication.

## 43.0 Verification status — checked 2026-08-08

The load-bearing citations were verified before scope freeze, as v0.5 required. **All passed.** No architecture decision in this document rests on a citation that does not exist or that says something other than what is quoted.

| Ref | Status | Notes |
|---|---|---|
| [S03] GDN-2 | **PASS** | 1.3B / 100B FineWeb-Edu tokens, channel-wise erase/write separation, chunkwise WY, gate-aware backward — all as quoted |
| [S04] FLA includes GDN-2, MIT | **PASS, with an asterisk** | GDN-2 ops/layer/tests merged, refactored to `gdn2`; MIT license confirmed. **But fused GDN-2 inference/prefill kernels are still in-flight.** Record this as *"functional implementation verified; target-hardware efficiency unverified"* — never as "FLA GDN-2 is fast" |
| [S05] 350M/15B comparison | **PASS** | KDA+Muon lowest final validation loss in sweep; pure GDN+AdamW highest normalized *training* throughput; hybrids trade throughput for loss. **The paper states it contains no empirical inference-speed benchmark** — it is inadmissible as decode-speed evidence anywhere in this plan (§23 Gate A, §31A) |
| [S06] Huginn / recurrent depth | **PASS** | 3.5B / 800B tokens, log-normal Poisson recurrence sampling, per-cycle input reinjection, TBPTT over the last `k=8` in the main experiment. This plan's `k=4` is a deliberate deviation (§4.1, §42.2 Q3) |
| [S15] DFlash, [S16] DiffusionGemma | not verified | R1 only — verify if and when R1 is funded |

### What remains unverified, and it is not a literature question

```text
OPEN: does the FLA GDN-2 kernel actually beat flash-attention GQA
      on the §P.0.1 hardware at d_model 384-640,
      in training throughput AND in batch-1 decode?
```

"The kernel exists" and "the kernel is fast at our dimensions" are different claims, and only the first is established. A functional-but-slow kernel at small head dimensions has the same practical consequence for this project as no kernel at all — which is why §23 Gate A now makes full GQA the default and requires the hybrid to produce a measured decode number before adoption.

This is a benchmark task in Week 0 (§41 step 0c), not a reading task.

## [S01] Qwen2.5 Technical Report

- An Yang et al., 2024.
- Reports Qwen2.5 high-quality pretraining data scaled to 18T tokens.
- https://arxiv.org/abs/2412.15115

## [S02] Qwen2.5-Coder Technical Report

- Binyuan Hui et al., 2024.
- Reports code-specific continued pretraining on over 5.5T tokens.
- https://arxiv.org/abs/2409.12186

## [S03] Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention

- Ali Hatamizadeh, Yejin Choi, Jan Kautz, 2026.
- Channel-wise erase and write gates; 1.3B models trained on 100B tokens.
- https://arxiv.org/abs/2605.22791
- Official repo: https://github.com/NVlabs/GatedDeltaNet-2

## [S04] Flash Linear Attention (FLA)

- MIT-licensed implementation framework for linear attention architectures.
- 2026 releases include GDN-2 support.
- https://github.com/fla-org/flash-linear-attention

## [S05] Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing

- Cerruti et al., 2026.
- Controlled 350M/15B-token comparisons of DeltaNet/GDN/KDA/GDN-2 and optimizers/hybrid stacks.
- https://arxiv.org/abs/2607.07953

## [S06] Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach

- Geiping et al., NeurIPS 2025.
- 3.5B model, 800B tokens; stochastic recurrence; TBPTT through the last 8 recurrent iterations.
- https://arxiv.org/abs/2502.05171

## [S07] OLMoE: Open Mixture-of-Experts Language Models

- Open 1B-active/7B-total MoE trained for 5T tokens.
- Useful for MoE scaling/specialization evidence, not a reason to force MoE into R0.
- https://arxiv.org/abs/2409.02060

## [S08] DeepSeek-Coder

- Project-level code pretraining and FIM/code-specialized training evidence.
- https://arxiv.org/abs/2401.14196

## [S09] StarCoder2 and The Stack v2

- Code data curation, repository context, software-development artifacts, permissive/open training research.
- https://arxiv.org/abs/2402.19173

## [S10] Teaching Large Language Models to Self-Debug

- Execution feedback and iterative correction evidence.
- https://arxiv.org/abs/2304.05128

## [S11] RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning

- Execution-grounded iterative code improvement.
- https://proceedings.mlr.press/v267/gehring25a.html

## [S12] Better & Faster Large Language Models via Multi-token Prediction

- Multi-token auxiliary prediction and inference acceleration motivation.
- https://arxiv.org/abs/2404.19737

## [S13] EvalPlus / HumanEval+

- Strengthened execution-based evaluation for HumanEval/MBPP.
- https://github.com/evalplus/evalplus

## [S14] CRUXEval

- Code execution reasoning benchmark; useful template for building larger private execution-prediction suites.
- https://arxiv.org/abs/2401.03065

## [S15] DFlash: Block Diffusion for Flash Speculative Decoding — deferred R1 evidence

- Demonstrates strong lossless speculative speedups using a block-diffusion drafter on larger target models.
- Not assumed to transfer economically to a 500M target.
- https://arxiv.org/abs/2602.06036

## [S16] DiffusionGemma — deferred R1 evidence

- Demonstrates non-sequential block/canvas language generation.
- Useful future direction, not R0 dependency.
- Official Google documentation/model materials should be checked for the latest release details.

---

# 44. Final design philosophy

The project should resist the temptation to look frontier-shaped.

A 500M research model does not become better because its diagram contains every mechanism used by trillion-parameter systems. At small scale, every additional mechanism consumes scarce resources:

- data;
- GPU-hours;
- debugging time;
- statistical power;
- interpretability of ablations.

The best R0 architecture is therefore not the most exotic one. It is the **simplest architecture capable of falsifying the most interesting hypothesis**.

For this project, that hypothesis is recurrent latent computation for executable code reasoning.

If it works, the project earns the right to become more ambitious.

If it fails, we learn that 500M should be spent on better data/post-training or a different architectural axis rather than adding more recurrent cycles.

Either result is useful.

---

# 45. One-paragraph handoff summary

**This plan deliberately removes MoE from R0.** The research model is a 40M→120M→300M→500M dense causal code LM, **defaulting to full GQA** with an efficient hybrid mixer (GDN-2/KDA) adopted only if it proves a benefit R0 actually needs (§23 Gate A), plus FIM, MTP, repository-aware data, execution-grounded Plan→Implement→Verify→Repair SFT, failure replay, and rejection-sampling self-improvement. Vocabulary is 32K tied; all models are reported as total/non-embedding parameter pairs.

The central experiment splits into **two questions that v0.5 wrongly bundled**. **H1 (Gate R):** within a single trained checkpoint, does more test-time recurrent compute improve executable repair? This is tested by a paired within-checkpoint r-sweep over 5,000+ items — nearly free, and clean because the model is its own control. **H2 (Gate R+):** is recurrence a better use of a marginal training FLOP than fixed depth? This needs one training-compute-matched dense control and is funded only after H1 passes. The two cannot be merged: matching data, parameters, and training compute simultaneously is impossible for a recurrent model, since recurrence exists precisely to add compute without adding parameters or tokens.

The 120M baseline trains on an **adaptive ladder (3→5→8→12→15→20B tokens)**, stopping at the first checkpoint whose repair@1 lands in 20–80% on a difficulty stratum frozen in advance — the token budget is a measurement, not a guess, and 20B is a ceiling. Recurrence is trained **from scratch, not retrofitted**, with MTP off throughout Stage D, and must clear an `r=1` no-handicap check so a rising curve cannot be mistaken for recovery from a self-inflicted deficit.

HumanEval is a sanity metric, not a gate; primary evaluation uses large private FIM, execution-trace, repair, and retrieval suites with pre-registered numeric thresholds, bootstrap CIs, and three seeds as robustness rather than as the significance test. No 300M or 500M run occurs unless **both** Gate R and Gate R+ pass and a 300M replication survives. Decode performance is measured, never derived from weights-only bandwidth arithmetic — recurrent-state traffic is real and published training-throughput results say nothing about it. MoE, phase routing, ContextShare, diffusion drafting, full RLVR, and specialist distillation are R1 features that must earn their way back through measured need and wall-clock benefit. A clean negative result at any gate is a publishable outcome and an acceptable end state.

