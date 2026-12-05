# Corpus V2 acquisition + the 40M seven-arm protocol

**Started 2026-08-22.** Two things at once, by request: pull the corpus the three
`dataset_*.md` plans specify, and while that runs, read the goal documents and
stand up the 40M arm experiment so it can start the moment the data lands.

Status is tracked by receipts on disk, not by this file:

```bash
bash pqode/scripts/corpus_queue/pipeline.sh --status
```

---

## 1. What was read, and what each document actually decides

| document | what it settles | what it leaves open |
|---|---|---|
| `Downloads/dataset_lang.md` | QUALITY-FIRST recipe, 45% Thai / 55% English; the **cross-lineage dedup rule** | which single English web lineage (GneissWeb *or* DCLM) |
| `Downloads/dataset_knowledge.md` | Recipe A: 34% FineWeb-Edu, 7% math, 5% code, synthetic ≤10% to start | the synthetic sweep 10/20/30 |
| `Downloads/dataset_code.md` | P0 = rights/contamination infra **before** corpus; Stack-v2 not required | RunBugRun / CommitPack licensing revalidation |
| `CODE_CORPUS_ACQUISITION_FINAL_CORRECTED.md` | 2.70 GB unique admitted; S21–S23 are **zero-byte logical channels** | pilot gates, all still unchecked |
| `CODE_CORPUS_ACQUISITION_CHECKLIST.md` | 5 of 10 boxes unchecked, and they are *intentional blockers* | — |
| `CODE_CORPUS_CODEX_HANDOFF.md` | authoritative plan + its SHA-256 | source lock not yet created |
| `FinalTokenizer/10_COQTOK_V6.md` §15 | **spec `QODE-676M-v7`** — the architecture this project is actually building | depth: burden of proof moved onto 40 layers |
| `FinalTokenizer/10_COQTOK_V6.md` §16 | the depth Pareto, measured on one shape family | how L\*(N) moves with scale — one scale cannot say |
| `md for extra m2/ExtraCodeCorpus.md` | 38-repo portfolio, license-drift and monorepo-domination risks | TypeScript is absent from it too |
| `md for extra m2/…Master_Plan_R2.md` | 40M's job is `CognitiveRoutineV1` with `ACT = internal` | §2.6 routine-causality experiment |
| `md for extra m2/…Code_Practice_Plan.md` | EGCP is **post-training** for 360M/676M | — |
| `md for extra m2/qwen3.8-27B-architecture.md` | the comparison class trains on 36T tokens, ~180–360 tok/param | — |
| `goal/conversation.md` | the 676M target table (MMLU 54+, GSM8K 69+, HumanEval 52+) | — |

### The one line that matters most

Every architecture document in this project is downstream of a data fact:

```text
Qwen3 family      36,000B tokens
SmolLM2-360M       4,000B tokens
PQode, before        0.44B tokens
PQode, after        ~8B tokens (this build)
```

The 676M targets in `goal/conversation.md` are targets for a model trained on
something in the first two rows. Closing 0.44B → 8B is an 18× improvement and
still leaves a 500× gap to SmolLM2-360M. **No architecture choice closes that**,
which is why this work is an acquisition run and not an architecture run.

---

## 2. The acquisition queue

`scripts/corpus_queue/queue.sh`, sequential, resumable, fail-soft. Ordered
cheap-and-scarce first so an interrupted run keeps the material the corpus is
most short of.

| job | source | gap it closes | budget |
|---|---|---|---|
| J01 | `HuggingFaceFW/fineweb-edu` sample-10BT | modern English web — was **100% Gutenberg** | 11 G |
| J02 | `aisingapore/WangchanLION-Curated` | Thai curated — the plan's #1 "First" source, had 0% | 3 G |
| J03 | `HuggingFaceTB/finemath` 4plus | math — **zero files on disk** | 9 G |
| J04 | `allenai/peS2o` v3 | academic English | 9 G |
| J05 | `HuggingFaceTB/cosmopedia` non-web | synthetic educational prose | 9 G |
| J06 | `wikimedia/wikipedia` 20231101.en | English Wikipedia (only Thai was held) | 11 G |
| J07 | `open-r1/OpenR1-Math-220k` | reasoning traces | 3 G |
| J08 | `aisingapore/WangchanLION-Web` chunk_0 | Thai web — the largest single gap | 46 G |
| J09 | 14 permissive git repos | **TypeScript, which was literally 0%** | ~2 G |

Every slice pins the **resolved commit**, not the moving branch, and writes a
receipt with per-file sizes. A file that would overshoot its budget is skipped
rather than truncated, so the slice is deterministic: re-running with a larger
budget appends instead of reshuffling.

### Sources deliberately not taken

- **Nemotron-CC** — its licence is a training-purpose agreement, not a
  redistribution licence, and v2.1's translated/synthetic slices would need
  separate tagging.
- **Stack Exchange current dump** — the download flow requires affirming the
  data will not be used for LLM training. `dataset_code.md` says the same.
- **FineWeb2 Thai** — `dataset_lang.md` marks it a top-up *after* cross-dedup
  against Mangosteen, because Mangosteen already consumed it. Taking both now
  would inflate byte count without adding diversity.
- **The Stack v2 / Software Heritage** — optional A/B, never a prerequisite.

---

## 3. Extraction, dedup, mixture

`extract_to_jsonl.py` normalizes every container to one document stream and
applies only the filters that need no cross-document knowledge: per-row licence
(NC/ND dropped, unresolved dropped rather than guessed), minimum length, and for
git trees the generated/minified heuristics. It writes a `.h64` sidecar — 8
bytes per document — which is what makes global dedup affordable later.

`build_corpus_v2_shards.py` does the three passes that need global knowledge:
exact dedup in declaration order (so a page in both Wikipedia and a web crawl is
admitted once, as encyclopedic text), byte budgets from **measured**
bytes-per-token per component, then framing and packing to 2048.

The mixture is a config file, `configs/m2_train/corpus_mix_v1.yaml`, not code.
Prose split lands at **Thai 48 / English 52**, next to QUALITY-FIRST's 45:55;
code takes 18% on top, which is why the headline Thai number reads 35%.

Two recipe components have no source and are recorded as missing rather than
reallocated: conversation/dialogue (10%) and standalone Thai gov/legal (6%).

---

## 4. The 40M seven-arm protocol

`scripts/run_40m_arms.py`. Everything is fixed across arms — tokenizer, corpus,
steps, LR horizon, optimizer, seed — except the one factor named.

| arm | L | d | ffn | params | varies |
|---|---:|---:|---:|---:|---|
| A1 REFERENCE | 12 | 384 | 1024 | 25,175,424 | nothing |
| A2 DEPTH-SHALLOW | 6 | 512 | 1408 | 25,303,552 | depth ÷2, width matches size (+0.51%) |
| A3 DEPTH-DEEP | 24 | 256 | 896 | 25,440,512 | depth ×2, width matches size (+1.05%) |
| A4 CTX-1024 | 12 | 384 | 1024 | 25,175,424 | context length |
| A5 DATA-33 | 12 | 384 | 1024 | 25,175,424 | ⅓ unique data (~3 epochs) |
| A6 EPOCH-9 | 12 | 384 | 1024 | 25,175,424 | ⅑ unique data (~9 epochs) |
| A7 LR-SENSITIVITY | 12 | 384 | 1024 | 25,175,424 | peak LR ×2 |

`ffn_hidden` is the size absorber for the depth arms: it is the only shape that
does not also move head count, head dim, or the KV cache, so A2/A3 still differ
from A1 in depth and width alone.

### Two deviations from `HANDOFF_TO_M2_PIPELINE.md` §4

The handoff says plainly it is a proposal. Both changes are recorded in
`PREREGISTRATION.json` rather than absorbed silently.

**A4 measures 2048 → 1024, not 1024 → 2048.** The handoff assumed the reference
arm inherits the probe stack's 1024 context. Our ladder declares 2048 for the
40M rung and the shards are packed at 2048, so the reference *is* 2048 and A4 is
the cheaper half. The quantity measured is the same. `repack_context.py` reslices
the same tokens in the same order, so A4 varies context and not packing.

**A6 is EPOCH-9, not EPOCH-3.** As written, A5 ("⅓ of the data, equal steps") and
A6 ("⅓ of the data, three passes, equal steps") are the same run — at a fixed
step count, using a third of the data *is* three epochs over it. Running both
would have bought one data point at twice the price. A1/A5/A6 now give
repetition 1/3/9, three points on the curve that decides whether the 676M rung is
reachable at all: it would need ~29 epochs at Chinchilla on this corpus.

### Token budget

The ladder declares 393,216 tokens/step for the 40M rung, which at these step
counts makes one arm a 15-hour run and the protocol a five-day one. The arms use
**131,072 tokens/step × 2,000 steps = 262M tokens = 10.4 tok/param** — above the
5.8 tok/param the §16 depth experiment used to rank depths, and below
Chinchilla's 504M. `--steps 4000` reaches Chinchilla if the extra ~10 GPU-hours
are wanted.

### Read-out criteria, preregistered before any arm ran

```text
A7 (LR) moves >= the A2/A3 gap  -> the depth result is hyperparameter noise.
                                   This check comes FIRST.
A5 ~= A1                        -> unique data is not the bottleneck; spend on
                                   diversity, not volume.
A6 ~= A1                        -> repetition is cheap; 676M is reachable.
A6 clearly worse                -> 676M does not belong in the ladder until the
                                   corpus grows.
|delta| < 0.5%                  -> read as a tie. Per-arm score files means
                                   there is no cross-arm confidence interval.
```

---

## 5. Owed, and not silently resolved

**The vocab question is reopened by this build.** `10_COQTOK_V6.md` §15.2
attaches a rule to QTok-16k: *"corpus grows more than 3× → reopen the vocab
question, because the answer is a function of the data regime."* This build takes
the corpus from 1.68 GB to roughly 60 GB of text, about **36×**. QTok-16k is
still used for the arms — changing it would mean the arms differ in two factors
— but the tokenizer bake-off it won is now measured on a corpus that no longer
exists, and that is a separate gate, not a footnote.

**`peak_lr` is still not swept.** 6e-4 is carried from the integration gate.
Arm A7 exists precisely because that value is unjustified; if A7 moves more than
A2/A3, no depth conclusion survives.

**The v7 architecture is not fully built.** §15.2 specifies MLA, local-window
attention with anchored instruction segments, and an MTP head at depth ~6. The
model today is GQA with full attention and tied embeddings. Tied embeddings and
SwiGLU 8/3 match; MLA, the local window, and MTP do not exist. They are not part
of the seven-arm protocol — adding one would be an eighth factor — but the spec
is not satisfied by these runs and should not be reported as if it were.

**`PQR-Train.yaml` does not parse as YAML** (line 14, an unquoted JSON string
containing `": "`), and it is post-training data regardless: 123 artifacts → 20
admitted, ~570 KB total. It cannot feed a pretraining arm and is not in the mix.
The v2 pipeline already routes around it via `PQR-Train.ready.jsonl`.

**The 2.70 GB code-corpus plan is untouched.** Five of its ten checklist boxes
are unchecked and the document calls them intentional blockers. J09's 14 repos
close the TypeScript hole; they are not that plan.
