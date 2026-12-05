# M2 Checkpoint & Resume

**Status:** implemented, tested, GPU-verified 2026-08-15. Final Gate passed.
**Modules:** `train/checkpoint.py`, `train/history.py`, `train/trainer.py`, `scripts/train_pqode.py`

The standard this is built to:

> A run stopped at step N and resumed from its step-N checkpoint continues as
> **the same run** — bitwise-identical subsequent steps where deterministic
> execution permits, the same data position, the same optimizer moments, the
> same RNG streams, and an ETA that still means something.

---

## Why it looks like this

Three failure modes drive the design. All three are **silent** — the run
completes, the loss curve looks normal, and no metric flags a problem.

**1. A half-written checkpoint that looks valid.** Killing a process mid-write
over the only good checkpoint destroys days of work. So a checkpoint is a
*directory*, built under an `.incomplete_` prefix the scanner does not match,
fsynced, hashed, read back, and only then renamed into place.

**2. Resuming into the wrong inputs.** A model resumed onto a different
tokenizer's ids trains to a normal-looking loss on nonsense. This cannot be a
warning, so identity mismatches fail closed.

**3. Bit-rot or truncation.** Every component is SHA-256'd with its byte length,
verified on write and again on resume.

---

## Layout

```text
checkpoints/
  latest.json                     atomic pointer
  step_000001000/
    model.pt        optimizer.pt   rng.pt
    scaler.pt?      grads.pt?      (conditional — see below)
    state.json      identity.json  manifest.json
    integrity.json                 sha256 + bytes for every component
  .incomplete_step_000002000/      in-flight; structurally unselectable
```

Split into components rather than one blob so the run position can be read
without loading weights, each file is fsynced individually, and a corrupt
component is named precisely instead of invalidating everything.

`scaler.pt` appears only when a `GradScaler` exists. §9A.3 selects **bf16**,
which has fp32's exponent range and needs no loss scaling — the slot exists so
that switching to fp16 cannot silently drop scaler state.

`grads.pt` appears only on a mid-accumulation save (below).

### Save sequence

```text
write components to .incomplete_<step>/
  → fsync each file
  → compute sha256 + size for each → integrity.json → fsync
  → fsync staging dir (POSIX; Windows has no directory fsync)
  → verify: re-hash every component, then torch.load model/optimizer/rng
  → os.rename(staging, step_<N>)        atomic; destination cannot pre-exist
  → write latest.json.tmp → fsync → os.replace                atomic
  → prune old checkpoints                        only now, never before
```

Hashes prove the bytes are what was written; the `torch.load` readback proves
they *deserialize*. A `torch.save` that succeeded onto a nearly-full disk can
still produce an unloadable file, so both checks are run.

**There is no instant at which a partial checkpoint is selectable.** A crash
before the rename leaves debris the scanner ignores; a crash after it leaves a
fully verified checkpoint.

---

## What is in a checkpoint

| Group | Contents |
|---|---|
| **Training state** | `global_step`, `micro_step_in_cycle`, `micro_steps`, `tokens_seen`, `supervised_tokens`, `sequences_seen`, model weights, optimizer state (Adam moments + per-parameter step), scheduler position, GradScaler state (when present), accumulated gradients (mid-cycle only) |
| **Reproducibility** | Python / NumPy / torch-CPU RNG, **torch-CUDA RNG for every device**, data cursor: `shard_id`, `shard_index`, `index_within_shard`, `next_sequence_index`, `offset_in_epoch`, `epoch`, `sequences_consumed`, and the shuffle reconstruction state |
| **Input identity** | `tokenizer_id`, `tokenizer_revision`, **`tokenizer_artifact_sha256`**, `vocab_size`, `dataset_manifest_sha256`, per-shard hashes, `architecture_sha256`, `optimizer_identity_sha256`, `loader_identity_sha256`, `precision_sha256`, git commit + dirty flag |
| **Run manifest** | `run_id`, creation timestamp, resume lineage (`resume_count`), host, GPU model, CUDA/torch/driver versions, precision mode |
| **History** | loss and LR series, per-step compute/wall time, tok/s, MFU, VRAM allocated + reserved, elapsed wall-clock, rolling / recent / best / worst throughput, total and target tokens, checkpoint count/bytes/duration, ETA |

### The scheduler has no state of its own

The LR is a **pure function of the step** (`train/optim.py`). torch schedulers
carry a mutable internal counter whose interaction with resume is a recurring
source of off-by-one drift; here there is no second copy of the position to fall
out of sync with the checkpointed step.

### The data cursor is reconstruction state, not a captured RNG

The permutation is `Generator(PCG64(SeedSequence([seed, epoch]))).permutation(n)`
— a pure function of `(seed, epoch)`. Recording the inputs is strictly stronger
than snapshotting a live generator, because there is no stream that could drift.
The cursor also names a concrete position (`shard synth_train / row 19 / epoch 1`)
because a report saying `sequences_consumed: 4194304` is not something a human
can check, and resuming into the wrong position is only ever caught by someone
noticing.

### Gradient accumulation

Checkpoints normally land at an optimizer-step boundary, where gradients have
been consumed and `micro_step_in_cycle == 0`. Persisting them there would store
noise, so `grads.pt` is absent.

A **mid-cycle** save (second Ctrl-C) persists the partial gradients. Without
that, a mid-cycle resume would silently apply a short step — an untracked change
to the effective batch size, which is exactly what §9A.2 specifies batch size in
tokens to prevent.

---

## Fail-closed identity

| Field | On mismatch |
|---|---|
| tokenizer id / revision / **artifact hash** / vocab | **BLOCK** |
| dataset manifest hash, shard hashes | **BLOCK** |
| architecture hash | **BLOCK** |
| optimizer identity (LR, betas, decay, **total_steps**, warmup) | **BLOCK** |
| loader identity (micro-batch, seed, shuffle, drop_last) | **BLOCK** |
| precision | **BLOCK** |
| git commit, dirty tree | report as context |
| host, GPU, driver, torch version | report as context |

`total_steps` blocks because it sets the cosine decay — resuming a 20k-step run
as a 40k-step run produces a different LR schedule from the resume point on, so
it is not the same run. This surprised the tests before it surprised a run.

A driver update or a code change does **not** invalidate a run: neither changes
what the run *is*. Both are surfaced in the resume report.

`--allow-identity-mismatch` overrides the block deliberately, and records the
override as a warning rather than passing silently.

A refused resume prints **which fields differ** — a bare hash mismatch tells a
user their run is incompatible but not why, which in practice leads to deleting
the checkpoint.

---

## ETA

Four throughput views, kept apart because conflating them is how checkpoint
overhead disappears from a budget:

```text
compute      tokens / time inside optimizer steps      — what the hardware can do
end_to_end   tokens / wall-clock incl. all overhead    — what the run achieves
rolling      end_to_end over the last 100 steps        — what it achieves NOW
recent       the window since this process started     — post-resume only
```

**ETA uses `rolling`**, falling back `rolling → recent → end_to_end`. A run that
slowed down four hours ago should not still be quoting an average that includes
the fast part. The rolling window is checkpointed, so ETA is meaningful from the
first step after a restart; `recent` starts empty on purpose, so a resume that
runs at a different speed is visible rather than blended away.

Elapsed time spans restarts but does not count the hours a run spent stopped.

---

## Cadence and storage policy

Frozen in `configs/m2_train/checkpoint_policy_v1.yaml`. The key separation:
**implementation default** (what the trainer uses absent instruction) is not the
**canonical per-rung cadence**.

```text
checkpoint when   steps_since_save >= interval_steps
             OR   wall_seconds_since_save >= interval_seconds
```

A step-only rule makes the crash-loss window a function of step duration, which
varies by more than an order of magnitude across the ladder. The wall-clock
ceiling bounds what a crash costs in the unit that matters, identically at every
rung. The checkpoint records which rule fired (`reason: interval_steps` /
`interval_seconds`).

| rung | step_seconds | steps | seconds | crash window | checkpoint size | keep_last |
|---|---|---|---|---|---|---|
| 40M  | 0.37 *(measured)* | 1000 | 900 | 6.2 min | 0.35 GiB | 3 |
| 100M | 0.80 *(measured)* | 1000 | 900 | 13.3 min | 1.00 GiB | 3 |
| 360M | *not profiled* | 500 | 900 | 15.0 min | 3.61 GiB | 2 |
| 676M | *not profiled* | 250 | 900 | 15.0 min | 6.62 GiB | 2 |

### Rung names are nominal; arithmetic uses actual

```text
RUNG NAME:      676M      (MHA-equivalent convention, from §7)
ACTUAL PARAMS:  592.5M    (the GQA model actually built)
```

This is bigger than a storage footnote. **Every** parameter-derived quantity
must use the actual count: checkpoint storage, FLOPs, tokens/parameter,
Chinchilla-style budgets, training-compute accounting, parameter-efficiency
plots, comparisons against 360M, and model metadata. Writing
`target_tokens = 20 × 676M` for this rung over-budgets it by ~12%, and the error
would look like a modelling choice rather than a units mistake.

| rung name | actual total | nominal MHA-equivalent | gap |
|---|---|---|---|
| 40M  | 31,466,880  | 33,826,176  | 7.0% |
| 100M | 89,805,440  | 100,291,200 | 10.5% |
| 360M | 323,011,584 | 360,760,320 | 10.5% |
| 676M | 592,528,640 | 676,414,720 | 12.4% |

The ladder therefore declares both, and says which one is authoritative:

```yaml
rung_name: "676M"
parameter_count_convention: actual
actual_total_parameters: 592528640
actual_non_embedding_parameters: 555283968
nominal_mha_equivalent_parameters: 676414720
```

`ModelConfig.token_budget(tokens_per_parameter)` is the one blessed way to do
this arithmetic and can only use the actual count; a gate test asserts it
differs from the nominal result by 10–15% at 676M. `accounting()` labels its own
convention so a number copied out of a report carries its units.

**Audited:** nothing in the current code computes from the nominal figure — it
appears only where the ladder is validated against §7. The dual metadata exists
so that stays true.

### Checkpoint size is `params_actual × 12`

```text
model.pt      params × 4    fp32 weights
optimizer.pt  params × 8    two fp32 Adam moments
```

`12 bytes/parameter` is an **empirical rule for the current trainer layout, not
a universal constant.** It moves if the optimizer changes (SGD, Lion, 8-bit
Adam), if the master-weight policy changes, or if optimizer state is stored in
anything other than fp32. Treat it as a measured property of this configuration
that must be re-measured when any of those change.

Derived from the **actual GQA** parameter count. (An earlier draft of this
document said "~7.6 GB" for 676M because it used the nominal figure; the correct
value is **6.62 GiB**, and `×5 ≈ 33.1 GiB` rather than 38 GB.) Verified against a
real 40M checkpoint: predicted 120.04 / 240.07 MB, measured 120.07 / 240.16 MB —
0.03%. A gate test asserts the formula against a live save so it cannot drift
again, and a second asserts the policy file's per-rung sizes match
`ModelConfig.checkpoint_bytes()`.

### Retention classes

```text
rolling      keep_last 2-3, auto-pruned only after a newer checkpoint
             has been verified AND promoted
milestone    permanent until deliberately pruned; opt-in per run
             via keep_every_n_steps, which defaults to null
best         metric winners; selection not automated yet
emergency    interrupt / session-limit saves; treated as rolling
```

One 676M run at `keep_last=3` is ~19.9 GiB in rolling checkpoints alone. Add
milestones every 10k steps over a 100k-step run and it is +66 GiB; across three
seeds and an experimental branch, several hundred GiB. **Do not retain every
1000-step checkpoint permanently** — this is why `keep_every_n_steps` defaults
to `null` rather than to a number.

---

## Usage

```bash
python scripts/train_pqode.py --rung 40M --data results/shards/train \
  --steps 20000 --peak-lr 6e-4 --lr-provenance "sweep <date>, §8.1.1" \
  --run-id pqode-40m-001 --checkpoint-interval 1000 --keep-last 3 \
  --keep-every-n-steps 10000 --abort-on-spill
```

```bash
python scripts/train_pqode.py --rung 40M --data results/shards/train --steps 20000 --peak-lr 6e-4 --lr-provenance "sweep <date>, §8.1.1" --run-id pqode-40m-001 --resume latest
```

`--resume <path>` resumes a specific checkpoint. `--max-session-seconds N` stops
cleanly after N seconds with a checkpoint written, for time-limited slots.

Starting a run whose directory already holds checkpoints **errors out** rather
than overwriting — those checkpoints are the only record of however many days
that run already spent.

---

## What the GPU test proves — and what it does not

```text
PROVEN:      STATE-EXACT RESUME INPUTS
             + EXECUTION CONTINUITY

NOT CLAIMED: BITWISE-IDENTICAL CUDA TRAJECTORY
```

Every input to the computation — weights, optimizer moments, scheduler position,
all four RNG streams, the data cursor — is restored exactly, and the run
continues from the right place with the right numbers. The bf16 *arithmetic*
itself may differ in the last bits, because CUDA reduction order is not
deterministic. Exact equivalence is asserted only where it is meaningful: the
CPU/fp32 tests.

## Verified on the RTX 4070

40M rung, bf16, 2048 context, micro-batch 8. Session 1 stopped by
`--max-session-seconds 6` at step 9; session 2 resumed and ran to step 60.

```text
RUN:                  gpu_ckpt
RESUMED FROM STEP:    9
TOKENS SEEN:          147.46K / 983.04K
LOSS:                 10.4029
LR:                   1.017e-04
ROLLING THROUGHPUT:   20,695 tok/s
ELAPSED:              0.01 h
ETA:                  0.01 h (basis: rolling)
DATA POSITION:        shard synth_train / row 19 / epoch 1 / offset 8
CHECKPOINT INTEGRITY: PASS
IDENTITY:             PASS
```

Measured:

```text
checkpoint size          360.3 MB   (model 125.9 MB + optimizer 251.8 MB)
write duration           0.60-0.98 s
verify duration          0.33-0.40 s
total save duration      0.93-1.38 s  (mean 1.10 s)
disk throughput          367-609 MB/s
compute throughput       28,348 tok/s
end-to-end throughput    20,361 tok/s
```

The optimizer state is **2× the model** — Adam keeps two fp32 moments per
parameter. Budget checkpoint disk as ~3× model size, not 1×.

**Overhead at the real interval.** The 27% figure above is an artefact of
`--checkpoint-interval 5` on a short test. At the default 1000 steps and 40M
(~0.55 s/step), a 1.1 s save every ~550 s is **≈0.2% of wall-clock**. At 676M
the checkpoint grows ~20× but so does step time, keeping the same order.

---

## Test coverage

**Canonical counts** (2026-08-15 — the single statement; earlier drafts quoted
473 and 475 as tests were added mid-session):

```text
M2 checkpoint suite   (test_m2_checkpointing.py)   54 / 54  PASS
M2 checkpoint gate    (test_m2_checkpoint_gate.py) 32 / 32  PASS
M2 training suite     (test_m2_training.py)        21 / 21  PASS
M2 data pipeline      (test_m2_data_pipeline.py)   20 / 20  PASS
M2 ladder             (test_m2_ladder.py)          29 / 29  PASS
M2 SUBSYSTEMS                                     156 / 156 PASS

REPOSITORY:  507 PASS, 1 SKIPPED, 1 KNOWN UNRELATED FAILURE
             (test_educational_corpus.py — wants a file in ~/Downloads
              that is not present on this host)
```

Stated as "1 known unrelated failure" rather than "repo all pass", because
technically it is not all-pass and a future reader deserves the distinction.

Every exactness test has a negative control: if removing the thing under test
does *not* break the comparison, the comparison was not measuring it.

| # | Required test | Test |
|---|---|---|
| 1 | uninterrupted == checkpoint→resume | `test_1_uninterrupted_matches_checkpoint_resume` |
| 2 | model weights match | `test_2_resumed_model_weights_match` |
| 3 | optimizer moments match | `test_3_optimizer_moments_match` |
| 4 | scheduler position matches | `test_4_scheduler_position_matches` |
| 5 | RNG sequences match | `test_5_*` (+ negative control, per-device CUDA) |
| 6 | dataloader exact, nothing skipped/repeated | `test_6_*` (+ cursor, epoch boundary) |
| 7 | tokens_seen / global_step exact | `test_7_step_and_token_counters_are_exact` |
| 8 | grad accumulation resumes | `test_8_*` (+ mid-cycle round-trip) |
| 9 | removing optimizer state breaks exactness | `test_9_*` (+ data-cursor control) |
| 10 | tokenizer mismatch fails closed | `test_10_*` (artifact hash, revision bump) |
| 11 | dataset mismatch fails closed | `test_11_dataset_mismatch_fails_closed` |
| 12 | architecture/config mismatch fails closed | `test_12_*` (+ context-vs-blocking, override) |
| 13 | corrupted hash fails closed | `test_13_*` (corrupt, truncate, missing, coverage) |
| 14 | incomplete checkpoint never selected | `test_14_*` |
| 15 | interrupted save leaves previous usable | `test_15_*` (+ promotion, pointer fallback) |

Plus retention, history/ETA preservation, Ctrl-C recovery, and resume-by-path.

### Final Gate — `tests/test_m2_checkpoint_gate.py`

The unit tests exercise the checkpoint *mechanism*. The gate exercises the
places where a correct mechanism still produces a wrong run, against a genuinely
multi-shard shuffled dataset with **uneven shard sizes (13, 7, 21 = 41
sequences)** — a single shard cannot exercise a transition, and an evenly
divisible one cannot exercise a boundary.

| Gate | Boundary | Result |
|---|---|---|
| G1 | end-of-shard: resume exactly at a shard transition; flat-index→(shard,row) at every boundary | PASS |
| G2 | end-of-epoch: resume *on* the wrap and one step *before* it; tail dropped consistently | PASS |
| G3 | shuffle permutation: reconstructed not replayed; each sequence exactly once per epoch; 3 chained resumes == 1 uninterrupted run | PASS |
| G4 | **partial-batch policy enforcement** (see below) | PASS |
| G5 | grad-accum boundary: resume at each cycle position; mid-cycle save *across* a shard boundary | PASS |
| G6 | worker restart: **N/A by construction** — no worker pool exists | PASS |
| G7 | ungentle crash: real `TerminateProcess` kill mid-run, fresh process resumes; partial-B-then-restart ignores B and resumes A | PASS |

**G4 is a policy-enforcement result, not a resume result.**

```text
G4 PARTIAL-BATCH POLICY ENFORCEMENT: PASS

PROVEN:
  A run configuration capable of producing a token-count-changing
  partial batch is rejected before training begins.

NOT CLAIMED:
  Resume through variable-size partial batches.
```

Worth stating precisely: "G4 partial batch PASS" could be read as *the trainer
resumes correctly across partial batches*. It does not, and is not meant to —
the trainer prevents entry into a partial-batch state that §9A.2's frozen
token-batch semantics do not allow.

**G6 is not a skipped test.** The loader is single-process over a memmap, so
there is no per-worker RNG or prefetch queue whose contents would need
checkpointing — the state that would have to be restored never exists. The test
asserts this structurally (the whole mutable position is one integer), so adding
workers later must confront it.

Tests run on **CPU in fp32** by design: bf16 on CUDA has non-deterministic
reduction orders, so bitwise comparisons there would fail for reasons unrelated
to resume logic. The state machine under test is device-agnostic; the GPU path
is covered by the smoke test above.

---

## Bug found and fixed during implementation

`TrainingHistory.state_dict()` folded elapsed time back onto the live object and
rebased the session clock, which turned `session_seconds()` into "time since the
last checkpoint". `max_wall_seconds` is enforced against that value, so **a
session time limit would silently never fire on any run that checkpointed
regularly** — precisely the runs that use it.

Caught by the first GPU smoke test: a `--max-session-seconds 3` run completed all
20 steps. Fixed so the persisted total carries the sum while the live object
keeps the previous-sessions / current-session split. Regression tests:
`test_saving_does_not_rebase_the_session_clock`,
`test_max_session_seconds_stops_a_checkpointing_run`.

---

## Data-consumption trace — the instrument for the next gate

Because CUDA weights are not bitwise reproducible, a control-vs-resumed
comparison cannot be made on weights. `train/trace.py` records the **logical**
trajectory instead, which is exact regardless of reduction order:

```text
global_step, tokens_seen, epoch, shard_id, row_id, offset,
identities of the next N sequences, LR, optimizer step
```

Each step's record folds into a **chained** SHA-256 (chained, not a set hash, so
two swapped steps are caught), with the hash retained per step so two runs can
be compared over an overlapping range rather than only end-to-end. Divergence is
reported as *the first divergent step*, since "diverged immediately on resume"
and "drifted later" have different causes.

```text
CONTROL TRACE HASH == RESUMED TRACE HASH   over the same step range
```

Enabled by default — one small dict and one hash per optimizer step — and
written to `data_trace.json` at the end of a run. It survives checkpoint/resume
and continues the chain rather than restarting it. The lookahead peeks at the
permutation directly and does **not** consume data, so tracing cannot perturb
the cursor it describes (asserted).

Already tested control-vs-resumed on synthetic data, with a negative control
that a silently wrong cursor is detected. **Not yet run against a real corpus** —
that is the M2 training-pipeline integration gate, not a checkpointing test.

## Known limits

- **Bitwise exactness on CUDA is not guaranteed** and is not claimed. bf16
  reduction order is non-deterministic; resume restores every input to the
  computation, but the arithmetic itself may differ in the last bits. The CPU
  tests assert the state machine; the GPU test asserts continuity.
- **Resuming onto a different GPU count** cannot restore the CUDA RNG streams.
  This is reported as a warning rather than silently ignored.
- **Multi-GPU / sharded state is not implemented.** Single-device only, matching
  `configs/hardware.yaml`. `capture_rng_state` already handles N devices.
- **Retention is count-based**, not size- or age-based.
- **360M / 676M cadence is projected, not measured.** `configs/m2_train/checkpoint_policy_v1.yaml`
  marks both `NOT_PROFILED`; the wall-clock ceiling is what bounds their
  crash-loss window until they are.
