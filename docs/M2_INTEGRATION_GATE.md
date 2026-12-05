# M2 Training Pipeline Integration Gate — PASS

**Run:** 2026-08-22, RTX 4070. **Inputs:** QTok-16k V2 + Gate-D `lm_train`, both frozen.

Steps 1–2 of the gate sequence (freeze tokenizer identity, freeze corpus
identity) arrived via `HANDOFF_TO_M2_PIPELINE.md`. Steps 3–9 are recorded here.
Steps 10–12 (complete both runs, compare final eval, promote) are **not** done —
see the bottom of this file.

```text
1  Freeze authoritative tokenizer identity      DONE (handoff) · re-verified here
2  Freeze authoritative corpus/dataset identity DONE (handoff) · re-verified here
3  Build real training shards                   DONE
4  Verify shard/tokenizer hashes                DONE
5  40M control run                              DONE (60 steps)
6  Identical 40M interrupted run                DONE
7  Hard-stop after nontrivial progress          DONE (kill -9 at step 30)
8  Resume                                       DONE
9  Compare state/data/scheduler continuity      DONE — IDENTICAL
10 Complete both runs                           NOT DONE (60 steps is a gate, not a run)
11 Compare final eval + training curves         NOT DONE
12 Promote training pipeline                    pending 10–11
```

---

## Independent verification of the handoff

Everything below was re-checked against disk rather than copied from the handoff.

```text
tokenizer.json        e2941db75e8203a9…   MATCH
vocab.json            03066843afb0be94…   MATCH
merges.txt            341f06050e6747ec…   MATCH
qtok1.tiktoken        cbed899591f52698…   MATCH
qtok1.tiktoken.json   0a2b5d4b0aefccd6…   MATCH

lm_train manifest     ef231e3e656b8394…   MATCH (also matches the pack's own record)
lm_train.bin blob     6512c1d61b6a1aec…   MATCH (recorded blob_sha256)
index                 141,467 entries, contiguous, sums to 1,680,389,198 B exactly
```

### Three corrections to the handoff

**1. `vocab_size` is 16,384 — not 16,416.** The handoff reads "16384 (+ special
32 ตัว รวม 16416 ids ที่ใช้จริง)". The artifact disagrees and the artifact wins:
mergeable ranks occupy ids 32–16383, the 32 specials occupy 0–31, disjoint,
`tiktoken.Encoding.n_vocab == 16384`. A 16,416-row embedding would carry 32 rows
no token can reach. `train/tokenizer_qtok.py` derives this empirically and
asserts it, rather than reading it off prose.

**2. `lm_train.bin` is raw text, not tokens.** `DATASET_INVENTORY.md` lists it as
"พร้อมเทรนทันที". It is 1,680,389,198 bytes of concatenated UTF-8 with a
byte-offset index — exactly the manifest's *document byte* total. It is ready to
**tokenize**, not ready to feed a model. `scripts/build_gate_d_shards.py` is the
step that was missing.

**3. The pack is domain-sorted.** The index is three contiguous runs: 52,163
code, then 1,421 english, then 87,883 thai. Packing in file order would have
given the model 165M tokens of pure code, then pure english, then pure thai.
Documents are shuffled with a seeded permutation before packing; shard contents
were then spot-checked by decoding and are mixed.

---

## Shards built

```text
source        GATE_D_ROLE_PARTITION_V1 / lm_train   (lm_held untouched)
tokenizer     QTok-16k@V2   artifact 8bd17034a88d64c9   vocab 16,384
out           D:\PQode\M2Data\work\M2_SHARDS_2048
build time    50 s   (including full blob re-hash)

split        shards   sequences    documents    tokens
train             7     213,449      140,760    437,143,995
validation        1       1,349          707      2,764,739

sequence_length 2048 · dtype uint16 · framing BOS + document + EOS
tail dropped    443 tokens (train), 1,987 (validation)
domain docs     code 51,870 · english 1,411 · thai 87,479
```

**Measured `bytes/token` = 3.820** over the whole corpus (handoff assumed 3.9).
Per domain, from a 400-doc sample per domain: code 3.385, english 3.498,
thai 4.797.

**Total usable training tokens = 439,906,304** (train + validation), of which
437.1M are in the train split.

The validation split is **carved from `lm_train`**, not from the protected
holdout, and is labelled `carved_from: lm_train` in its shard header.
`lm_held`, `FINAL_UNTOUCHED`, `calibration` and `builder` are refused by path in
the builder — it exits rather than warns.

---

## Corrected token budget

The handoff's tokens/param table used the **rung names** as parameter counts
(430/40, 430/100, 430/360, 430/676). Rung names are nominal MHA-equivalents; the
models built are GQA, and at QTok-16k's 16,384 vocab the embedding shrinks
further. Both corrections push every number up.

| rung | actual params @ vocab 16,384 | tokens/param | handoff said |
|---|---|---|---|
| 40M  | 25,175,424  | **17.47** | 10.8 |
| 100M | 79,319,680  | **5.55**  | 4.3  |
| 360M | 306,234,368 | **1.44**  | 1.2  |
| 676M | 571,557,120 | **0.77**  | 0.64 |

The conclusion does not change, only its size: **676M on this corpus is ~26×
short of Chinchilla** (20 tok/param would need 11.4B tokens; we have 0.44B).
The handoff said 29×. Use `ModelConfig.token_budget()` for this arithmetic — it
can only take actual params.

---

## The gate itself

Two runs, identical config (`config_hash 322c52e0c7b92ed4`), 60 steps,
40M rung, seq 2048, micro-batch 8, grad-accum 2, effective batch 32,768 tokens.

```text
control       ran 60 steps uninterrupted
interrupted   ran to step 30, checkpoint promoted, then kill -9 (no signal
              handler, no unwinding), then resumed in a fresh process
```

Resume report:

```text
RESUMED FROM STEP:    30
TOKENS SEEN:          983.04K / 1.97M          PROGRESS: 50.00%
LOSS:                 7.8766                   LR: 3.051e-04
DATA POSITION:        shard train_0001 / row 11345 / epoch 0 / offset 480
CHECKPOINT INTEGRITY: PASS
IDENTITY:             PASS
```

### Data-consumption trace — the decisive comparison

```text
DATA TRACE COMPARISON: IDENTICAL
  shared steps:   60 (steps 0..59)
  control hash:   6be5f0efe290591d
  resumed hash:   6be5f0efe290591d
```

Verified at the resume boundary specifically:

```text
step  29  shard train_0005  row    607  tokens   950,272  lr 3.050847e-04  next-8 MATCH
step  30  shard train_0001  row  11345  tokens   983,040  lr 3.152542e-04  next-8 MATCH
step  31  shard train_0001  row  25189  tokens 1,015,808  lr 3.254237e-04  next-8 MATCH
```

**The loss values differ slightly between the two runs** (control step 15 =
8.9239, interrupted step 15 = 8.8714) and this is expected, not a defect: bf16
reduction order on CUDA is not deterministic across processes. This is precisely
why the trace exists.

```text
PROVEN:      STATE-EXACT RESUME INPUTS + EXECUTION CONTINUITY
             identical data stream, cursor, schedule and counters across a kill
NOT CLAIMED: BITWISE-IDENTICAL CUDA TRAJECTORY
```

---

## Measured on real data (not synthetic)

```text
compute throughput     54,155–54,323 tok/s        MFU 38.7–42.6%
peak VRAM              4.79 GB                     memory status OK
checkpoint size        288.4 MB                    (25.2M params × 12 B)
checkpoint duration    2.61 s mean (write 2.30 s, verify 0.30 s, ~124 MB/s)
loss                   8.92 → 6.58 over 60 steps   ln(16384) = 9.70
```

Throughput is ~55k tok/s versus ~35k on the earlier synthetic smoke, because the
LM head halved: vocab 16,384 instead of the ladder's 32,768 default.

Checkpoint overhead reads 16–23% here only because the gate used
`--checkpoint-interval 10/20`. At the default 1000 steps this is ~0.4%.

---

## Defect found and fixed during the gate

**`ShardSet.from_dir` globbed every `*.json`** and tried to parse the build
receipt as a shard header, so a shard directory containing any sidecar file
failed to load. Now a shard must be a `(.json, .bin)` pair, and a JSON that is
not a header is skipped rather than fatal.

**`global_batch_tokens` was not part of the resume identity.** The effective
batch sets how much data each optimizer step consumes, so changing grad-accum
changes the trajectory as surely as changing the LR — but a resume with a
different grad-accum passed every existing check. Now blocking, with a test.

---

## Unrelated breakage noticed, not fixed

`tests/test_gate_d_eval_machinery.py` and `tests/test_thai_wikipedia_text_policy.py`
(added 2026-08-19 by another session) are standalone scripts that call
`sys.exit()` at import time. pytest treats that as `INTERNALERROR` during
collection, so **`python -m pytest tests/` now aborts for the whole repository**.
The M2 suites still run when named explicitly (157/157 PASS). Fix is either
renaming them out of the `test_*.py` pattern or guarding the exit behind
`if __name__ == "__main__":` — left alone because they are another session's files.

---

## Canonical test statement

```text
M2 SUBSYSTEMS: 157/157 PASS
  checkpointing 54 · checkpoint gate 33 · training 21 · data pipeline 20 · ladder 29

REPOSITORY: cannot currently be collected as a whole — see "Unrelated breakage"
```

---

## What this gate does NOT establish

- **No new corpus was acquired.** Every gap in `DATASET_INVENTORY.md` §6 is still
  open: modern English, TypeScript/web code, math & science, Thai beyond
  Wikipedia, and instruction/reasoning data. TACO (4.5 GB) and CodeContests
  (2.9 GB) remain un-extracted on `F:`; `educational_corpus` is still 28/28
  `acquisition_ready: false`.
- **60 steps is a gate, not a training run.** No claim about model quality.
- **`peak_lr 6e-4` is not a swept value.** Recorded as
  `INTEGRATION GATE ONLY — §8.1.1 sweep still owed`.
- **The 7-arm 40M proposal in the handoff §4 has not been run.**
