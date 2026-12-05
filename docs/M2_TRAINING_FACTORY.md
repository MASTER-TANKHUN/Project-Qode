# M2 Training Factory — Stage A

**Status:** built and measured on this host, 2026-08-14.
**Scope:** master plan `§16 Stage A` — the infrastructure that must pass *before*
any architecture research or real pretraining begins.

> `§16 Stage A`: "No architecture research begins before this passes."

This is deliberately **not** M2 pretraining. Real pretraining still waits on the
pre-data corpus and on `PQ2.6 Gate D` closing the tokenizer. Nothing here touches
either. The point is that when those land, the only remaining work is plugging
them in.

---

## Stage A deliverables

| `§16 Stage A` item | Where | State |
|---|---|---|
| deterministic tokenizer/data pipeline | `data_pipeline/` (existing) + `train/shards.py` | done, tested |
| packed sequence loader | `train/data_loader.py` | done, tested |
| FIM transform tests | `data_pipeline/fim.py` (existing) | pre-existing |
| checkpoint/resume exactness | `train/checkpoint.py` | done — see [M2_CHECKPOINTING.md](M2_CHECKPOINTING.md) |
| metric logging | `train/metrics.py` | done |
| generation sanity suite | `eval/harness.py` | done, passes on GPU |
| compiler/test sandbox | — | **not built** (EGCP track, see below) |
| throughput profiler | `profiling/profile_training.py` | done, measured |
| parameter/FLOP counter | `model/config.py` | done, exact |

Plus, from the request that framed this work:

| item | where |
|---|---|
| training loop + optimizer + scheduler | `train/trainer.py`, `train/optim.py` |
| mixed precision / VRAM / WDDM safeguards | `train/metrics.py` + `profiling/memory_guard.py` |
| evaluation harness | `eval/harness.py` |
| reproducibility test | `tests/test_m2_training.py` |
| production checkpoint/resume | `train/checkpoint.py`, `train/history.py` |
| config/manifest/hash per run | `train/manifest.py` |
| architecture ladder 40M→100M→360M→676M | `configs/m2_train/model_ladder_v1.yaml` |

---

## The ladder, and how it was reconciled

The two plan documents name different rungs:

```text
master plan §7    40M -> 120M -> 500M
M2 plan §2        40M -> 100M -> 360M -> 676M
```

They are not in conflict about architecture, only about naming and count. `§7`'s
figures reproduce exactly under a **full-attention** parameter convention:

| rung | d_model | layers | ffn | heads/kv | native ctx | params (MHA convention) |
|---|---|---|---|---|---|---|
| 40M  | 384  | 12 | 1024 | 6/2  | 2048 | 33,826,176 |
| 100M | 640  | 16 | 1728 | 10/2 | 4096 | 100,291,200 |
| 360M | 1024 | 24 | 3072 | 16/4 | 8192 | 360,760,320 |
| 676M | 1280 | 32 | 3456 | 20/4 | 8192 | 676,414,720 |

`§7.1` states "~34M total / ~21M non-embedding" and `§7.2` states "~101M / ~80M".
Both reproduce to the digit. **The M2 "100M" rung is the master plan's "120M"
rung** — `§7.2` names it by a rounded envelope, M2 names it by its actual count.

`360M` and `676M` are **derived here**, not copied from `§7.3`, whose 500M
envelope M2 supersedes. They use the same formula and conventions, which is what
makes the derivation checkable — and `tests/test_m2_ladder.py` asserts every
count rather than trusting the table above to stay true.

Two accountings are reported everywhere, because they differ:
`params_mha` (the `§7` convention, for comparison against the plan) and
`params_actual` (the GQA model actually built). Reporting only the smaller GQA
number against a "~34M" target would make the ladder look like it had drifted.

**"40M" is nominal.** `§7.1` fixes d=384/L=12/ffn=1024 verbatim, and that is
33.8M. The gap is recorded rather than closed — closing it would mean changing
shapes the plan states explicitly, in order to make a label true.

---

## Measured on this host — the compute budget

`configs/hardware.yaml` states that **no row of the `§2.1` compute table applies
to this card**: `§2.1`'s most pessimistic column is 35 TF/s effective, and this
RTX 4070's *dense theoretical peak* is 29.1 TF/s. Budgets must come from
measurement. These are the measurements.

RTX 4070 (11.99 GB), bf16, torch 2.6.0+cu124, SDPA flash backend:

```text
 rung  mixer    ctx   mb      tok/s   s/step     MFU  allocGB   resvGB    mem
   40M    gqa   2048    1     35,562    0.058   30.0%     1.47     1.57     OK
   40M    gqa   2048    2     42,545    0.096   35.9%     1.97     2.12     OK
   40M    gqa   2048    4     44,290    0.185   37.4%     2.95     3.27     OK   <- best
   40M    gqa   2048    8     42,754    0.383   36.1%     4.94     5.04     OK
  100M    gqa   4096    1     20,441    0.200   55.5%     3.96     4.24     OK
  100M    gqa   4096    2     20,526    0.399   55.8%     6.22     6.47     OK   <- best
  100M    gqa   4096    4     17,098    0.958   46.4%    10.58    10.87  TIGHT
  100M    gqa   4096    8        929   35.273    2.5%    19.44    19.91  SPILL
```

Wall-clock for a 10B-token budget at the best usable configuration:

```text
   40M  ctx=2048  mb=4    44,290 tok/s  ->   62.7 h  (2.61 d)
  100M  ctx=4096  mb=2    20,526 tok/s  ->  135.3 h  (5.64 d)
```

These are **measured, not projected**. They are also *pre-Gate-D*: they assume
the `§6.1` default vocabulary of 32,768. A different Gate-D vocab moves the
embedding row and the LM-head matmul, so these figures must be re-measured once
the tokenizer is frozen. 360M and 676M have not been profiled yet.

### The WDDM safeguard, demonstrated

The last row above is the reason the safeguard exists. At 100M/mb=8 the allocator
reserved **19.9 GB on a 12 GB card**. Under WDDM the driver oversubscribes into
host RAM rather than raising OOM, so:

- the run did **not** crash;
- throughput fell from 20,526 to 929 tok/s — a **22× silent slowdown**;
- MFU read 2.5%, which looks like a model problem rather than a memory one.

`profiling/memory_guard.py` classified it `SPILL` and the profiler marked its
throughput unusable. `TrainerConfig.abort_on_spill` makes a training run refuse
to continue producing meaningless numbers. Note that `SPILL` requires positive
evidence (allocator-over-physical or observed paging) — near-full residency
alone only earns `TIGHT`, which is a valid full-speed run.

---

## What is enforced rather than documented

Each of these prevents a failure that is **silent** — the run completes, the loss
curve looks normal, and nothing in the metrics indicates a problem.

**Peak LR cannot be defaulted.** `§9A.1` puts it behind the `§8.1.1` sweep, so
the ladder ships `peak_lr: null`, `OptimConfig` raises `LearningRateNotSet`, and
the CLI additionally requires `--lr-provenance` saying where the number came
from. "A guess" is a legal answer; an unrecorded guess is not.

**Tokenizer version lock.** Token ids are meaningless without knowing which
tokenizer produced them, and a model trained on mismatched ids converges to a
plausible loss on nonsense. The binding lives in the shard header; shards from
two tokenizers cannot form a `ShardSet`; preflight re-checks model against data.
A *revision bump on the same tokenizer id* is also a mismatch — that is the case
most likely to slip through, because the name still looks right.

**Batch size is in tokens.** `§9A.2`: never in sequences, because sequence counts
are not comparable across the 2K/4K/8K curriculum. Grad accumulation is derived
from a token target, and the *achieved* token count is what gets logged and
manifested — it rarely equals the requested one.

**Resume refuses across a config change.** The config hash covers model,
tokenizer, data fingerprint, optimizer and seeds. Host, driver and timestamp are
hashed separately, so resuming after a driver update is allowed while resuming
into a different model is not. A refused resume prints which fields differ,
because a bare hash mismatch leads to deleting the checkpoint.

**Loss going non-finite stops the run.** Continuing would poison every subsequent
checkpoint while still producing a curve.

---

## Reproducibility standard

Asserted in `tests/test_m2_training.py`, bitwise:

> A run stopped at step N and resumed from its step-N checkpoint produces
> bitwise-identical subsequent steps to a run that was never stopped.

Anything weaker cannot distinguish a correct resume from one that silently
reseeds the data order or drops the Adam moments — both produce a plausible
curve. The test has a **negative control**: dropping the optimizer state must
break it, or the test is not measuring what it claims.

Checkpoints carry model, optimizer, step, loader position, and all four RNG
streams (python / numpy / torch-cpu / torch-cuda). Writes are atomic via
`os.replace` — a checkpoint truncated mid-write is worse than none, because it
looks resumable.

Tests run on CPU in fp32 by design: bf16 on CUDA has non-deterministic reduction
orders, so a bitwise comparison there would fail for reasons unrelated to resume
logic.

---

## Flexibility: many tokenizers, many architectures

Both were explicit requirements, and both are config seams rather than code
branches.

**Tokenizers.** `vocab_size` is not baked in. `ModelConfig.bind_tokenizer()`
takes vocab *from the tokenizer artifact*; the ladder's 32,768 is only the `§6.1`
default used for parameter accounting. Binding a 49,152 vocab moves the embedding
row and leaves the non-embedding count untouched — asserted in tests. Shard dtype
follows automatically (`uint16` to 65,536, then `uint32`).

**Architectures.** `model/registry.py` is the seam the `§8` bake-off varies. A
mixer supplies `build()` and an **analytic** `params()` — analytic so a 676M
variant's budget can be checked on a machine that cannot hold one, and so a mixer
that silently adds parameters is caught by a test rather than by a surprising
VRAM number. `model/transformer.py` contains no variant knowledge at all, which
is what guarantees `§8` variants differ *only* in the factor under test.

Registered: `gqa` (R0 baseline), `mha` (accounting parity with `§7`). Declared
but unimplemented: `gdn2` (blocked on triton per `hardware.yaml`), `sliding_gqa`.
These are registered as placeholders so the bake-off protocol can name them and
`available()` reports the real state of the branch — an unimplemented mixer fails
loudly rather than being invisible.

`§4.2`'s split between evidence-backed blocks and Forge-specific hypotheses is
carried into the registry as `evidence_backed`, so a hypothesis does not become
the default merely by being implemented first.

---

## Usage

Smoke test — proves the factory turns, on synthetic random ids:

```bash
python scripts/train_pqode.py --rung 40M --smoke --steps 25 --micro-batch 8 --peak-lr 6e-4 --lr-provenance "SMOKE ONLY"
```

Generation sanity suite:

```bash
python scripts/train_pqode.py --rung 40M --smoke --sanity-only --peak-lr 1 --lr-provenance n/a
```

Profile throughput and VRAM:

```bash
python profiling/profile_training.py --rungs 40M 100M --micro-batches 1 2 4 8
```

Full Stage A test suite:

```bash
python -m pytest tests/test_m2_ladder.py tests/test_m2_data_pipeline.py tests/test_m2_training.py -q
```

A real run (once data and tokenizer exist):

```bash
python scripts/train_pqode.py --rung 40M --data results/shards/train --val-data results/shards/val --steps 20000 --peak-lr 6e-4 --lr-provenance "sweep <date>, §8.1.1" --eval-every 500 --abort-on-spill
```

---

## Not built, and deliberately so

- **Real pretraining.** Blocked on pre-data and `PQ2.6 Gate D`. Untouched.
- **Peak LR values.** `§8.1.1` sweep. `§9A.1` also forbids carrying a 40M LR to a
  larger rung unscaled, and muP is *not* adopted (`§9A.1` requires that decision
  before M2, not midway), so each rung owes its own sweep.
- **Compiler/test execution sandbox.** `§16 Stage A` lists it, but it serves
  Stage F and the EGCP track rather than pretraining, and it is a security
  surface that deserves its own design pass.
- **Recurrent core, MTP heads, activation checkpointing, sharding.** `§10`/`§12`
  research, and `§9A.6` decisions per rung. `parameter_report()` already carries
  the `§7.3` three-way accounting with auxiliary and inference-system budgets
  present and zero — "measured, none" rather than "not measured".
- **360M / 676M profiling.** Needs a VRAM plan; at 100M/mb=4 this card is already
  `TIGHT` at 4K.
- **KV-cache decoding.** `greedy_generate()` is deliberately cache-free so that a
  cached decoder can later be tested against it without sharing a bug.

---

## Open decision recorded, not silently made

`§9A.5` requires choosing **one** RoPE extension method now and never
retrofitting: native long-context training, or NTK/YaRN-style extension at the
4K→8K boundary. The ladder commits to **native long-context training**, marked
`PROVISIONAL_DECISION`. Under that choice `§9A.5`'s own rule sets theta from each
rung's native context (10,000 at 2–4K, 100,000 at 8K), so per-rung theta is the
rule being followed rather than a retrofit — and a test asserts the two stay
consistent. Switching to NTK/YaRN later is a registered architecture decision,
not a config edit.
