# M2 final two-arm training lock

Date locked: 2026-08-22

## Experimental question

Which complete package is better at the 40M rung?

| Arm | Architecture | Tokenizer | Packed data |
|---|---|---|---|
| L-Mod | Legacy GQA, full causal attention | Modern-32k `V2-plain` | `M2_SHARDS_lmod_2048` |
| C-QTok | Full-v7 MLA, anchored sliding window, sequential MTP | QTok-16k `V2` | base `M2_SHARDS_q40m_2048` + masked grounded overlay |

This is a diagonal package comparison. Architecture and tokenizer change
together, so the result identifies a winning package but cannot estimate the
independent effect of either factor.

## C-QTok architecture

- Frozen factory: `L=8`, `d_model=512`, SwiGLU hidden `1344`, 8 heads of width 64.
  The shape is supplied only by `model/coqtok_v7.py`; production commands may
  not duplicate or override its fields.
- DeepSeek-style MLA: query low-rank 128, joint KV latent 128, decoupled RoPE
  width 64, value width 64. The decoder-cache-compatible state is therefore
  `128 + 64 = 192` elements per token per layer.
- Sliding window 1024 on layers 0-6; layer 7 is global.
- Anchoring is semantic: the latest preceding
  `<|im_start|> ... <|im_end|>` segment, capped at 256 tokens, is unioned with
  the recent window. Supporting the latest pair avoids making later packed
  documents attend the first document's instruction. Position zero is not an
  arbitrary attention sink.
- Sequential MTP depth 6 predicts `t+2 ... t+7`. Each depth has two RMSNorms,
  a `2d -> d` fusion projection, and one MLA/SwiGLU block; embedding, final norm,
  and tied LM head are shared. Training loss is
  `NTP + 0.1 * mean(MTP_depth_losses)`. Evaluation reports NTP only.
- Byte-marginal KD is an auxiliary term at `k=4`, using the frozen local
  SmolLM2-135M byte-level BPE teacher, non-renormalized top-K=64 mass, four
  aligned positions per sequence, weight 0.05, and a 2,048-teacher-token
  causal cap. Prompt padding and every `label=-100` position are excluded.

The implementation follows the joint compressed KV and decoupled-RoPE design
in the [DeepSeek-V2 technical report](https://arxiv.org/abs/2405.04434) and the
sequential shared-head MTP construction in the
[DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437).

## Tokenizer locks

- QTok-16k artifact identity:
  `8bd17034a88d64c93467cfd4fd0079b97d07679343598590f1f5a217225e4604`.
- Modern-32k artifact identity:
  `76578609023e933c8c947ae472b28747108533e70faebf062741e1e0841e22a4`.
- Modern-32k is frozen to the plain package whose provenance is
  `sweep2/qtok2_V2_32768.json`. It is not a Thai-boosted sweep.

Every shard header carries tokenizer ID, revision, vocabulary size, and
artifact identity. The runner refuses mixed or mismatched shards.

## Grounded Full-v7 data gate

The base QTok corpus contains no semantic anchor markers. The overlay at
`D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048` adds execution-gated
PQR trajectories without rewriting the frozen base:

- 1,000 accepted records / 500 unique problems, split evenly between first-try
  traces and controlled repairs; this includes the admitted mixed and
  medium/hard/very-hard batches plus the final 118-record addition;
- 1,093 unique 2,048-token windows, materialized once as 1,093 rows (repetition
  minimum and maximum are both 1; no duplicate-row inflation);
- every row has exactly one marker pair; long continuations repeat the
  instruction and recent context as context-only tokens;
- failed code, environment output, separators, BOS, and padding have target
  mask zero; every admitted target token is supervised once without counting
  repeated copies as new evidence.

The materialization and implementation pass, but the **Full-v7 data-axis claim
is still provisional**. Section 15 names mutation+tests on 2,565 frozen modules
as the primary axis and gives 12,825 jobs as its smallest concrete operating
point. The current data has 270 unique repair jobs (2.11% of that point) and is
mostly TACO-derived, not the frozen-repository mutation machine. Repeating rows
does not create new evidence.

Production C-QTok therefore fails closed. `--allow-provisional-v7-data` exists
only as an explicit, manifest-recorded exception; using it means the run must
not be described as Full-v7 data.

## Run lock

- Sequence length: 2048.
- Target: 553,859,328 tokens.
- Global batch: 131,072 tokens.
- Steps: 4,226; planned consumption 553,910,272 tokens.
- Seed: 20260822.
- Optimizer: AdamW, betas `(0.9, 0.95)`, weight decay 0.1 only on 2D
  non-embedding weights, gradient clipping 1.0.
- Peak LR: `6e-4`, explicitly provisional and not sweep-selected.
- Same steps and global tokens across arms. Micro-batch differs for memory.
- Frozen micro-batches: L-Mod 4, C-QTok 1; global batch remains identical.
- This is not equal-FLOP training: MTP adds train-time blocks and repeated tied
  head evaluation.

Analytic parameter lock:

| Arm | Total | Core LM | Train-time auxiliary |
|---|---:|---:|---:|
| L-Mod | 31,466,880 | 31,466,880 | 0 |
| C-QTok | 50,094,080 | 30,419,456 | 19,674,624 |

The machine-readable source of truth is
`results/m2_2arm_40m/preregistration.json`. Generate or verify it with:

```powershell
python scripts/run_2arm_comparison.py --plan
```

Resume the already-checkpointed L-Mod arm only after explicit user approval:

```powershell
python scripts/run_2arm_comparison.py --resume-existing --run L-Mod
```

Do not queue C-QTok as Full-v7 until the grounded data-axis gate passes. The
zero-step implementation/data/KD validator is:

```powershell
python scripts/validate_coqtok_v7_full.py --device cpu
```
