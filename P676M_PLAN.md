# P676M plan (living document — update on every decision)

Last update: 2026-10-01. Owner decisions are marked **[user]**.

## 0. Target
- Model: 676M rung, d1280 L32, 20 heads / 4 KV, SwiGLU 3456, QK-norm, tied QTok-16k
  → 571,557,120 actual params (+ MTP module).
- **[user 2026-10-02] Context: pretrain mostly at 4K → last ~8–10% of tokens at 16K → 32K, using long docs (whole repos,
  books, Thai PDFs) and a raised RoPE theta; post-train at 32K. Later goal: 64–128K. Beyond that, self_compact lets the
  model keep working without a limit (goal/conversation.md).** Old values are superseded: ctx 2048 here, 8192 in model_ladder_v1.yaml.
- **[user 2026-10-02] MTP depth 1** (training aux, ~+3% compute). Main purpose: speed. It drafts tokens for speculative
  decoding when prompt-lookup n-gram does not fire. Needs serving code (serving/speculative.py has lookup only). Speedup to be measured.
- Pretrain tokens: **25–30x = 14.3–17.1B [user]**, top tiers only (**S = tier 5, A = tier 4 [user]**).
- Post-train: **[user 2026-10-02] 72 h A100 in total (~390 CU est.), done in rounds of ~24 h; measure after each round
  before starting the next.** Code-heavy. Stretch target: approach Qwen2.5-Coder-0.5B on HumanEval+ (base ≈24%,
  instruct ≈57%; numbers from memory, verify). Realistic aim: reach or beat the base model.
- **Baselines MEASURED 2026-10-03** (4070; same progress suite; `D:/PQode/M2Data/work/baselines/progress_baselines.jsonl`):
  - Coding sets are 20 items each (HE+/MBPP+/LCB, given as x/20). The MC sets are hellaswag/arc/piqa 500, belebele 400, xnli 600, xcopa 500.
  - **Main target = Qwen3-0.6B-Base.** It is the best all-round model and leads on Thai by far.
  - The PQode row is the 8L LR proxy at 1e-3, 105M tokens. It is not comparable in compute; it is shown for scale only.

  | model | bpb code/en/th ↓ | arc | hella | piqa | belebele | xnli | xcopa | bugspot | HE+ | MBPP+ | LCB |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | SmolLM2-135M | .572/1.100/1.074 | 54.6 | 40.2 | 69.2 | 22.8 | 34.7 | 55.2 | 71.5 | 0 | 2 | 0 |
  | SmolLM2-360M | .465/1.032/.965 | 65.0 | 52.2 | 73.4 | 31.5 | 34.2 | 52.8 | 82.6 | 0 | 5 | 1 |
  | Qwen2.5-0.5B | .404/1.071/.562 | 55.8 | 47.4 | 71.8 | 32.5 | 40.0 | 56.2 | 90.7 | 3 | 5 | 7 |
  | Qwen2.5-Coder-0.5B | .352/1.104/.648 | 53.0 | 45.2 | 70.6 | 28.5 | 38.7 | 54.8 | 91.3 | 6 | 3 | 5 |
  | Qwen3-0.6B-Base | .378/1.056/.546 | 55.0 | 49.4 | 71.2 | 48.3 | 46.0 | 53.6 | 91.3 | 4 | 6 | 8 |
  | PQode 8L proxy 1e-3 | 1.031/2.100/.797 | 29.6 | 22.2 | 52.8 | 24.8 | 30.2 | 58.2 | 26.7 | 0 | 0 | 0 |
- Cost estimate (not measured): pretrain 650–950 CU + post-train ~130 CU; 68 CU now, +200/month.
- Licence: personal research **[user]**; SFT data includes cc-by-nc rows → non-commercial.

## 1. Data already on disk
| source | where | status |
|---|---|---|
| old pool (FineWeb-Edu, Wikipedia, FineMath, StackExchange, WangchanLION-Curated Thai, Thai Wikipedia, GitHub code, TS) | `D:/PQode/M2Data/extracted/J*` | in builder |
| Common Pile stackv2_edu (code, has `int_score` 0–5) | `D:/PQode/M2Data/raw/common_pile/stackv2_edu_filtered` | downloaded; language map in `file_language_map.json` |
| Common Pile OER books: DOAB, PressBooks, OERCommons | `D:/PQode/M2Data/raw/common_pile/*_filtered` | downloaded |
| PQR-Code (own reasoning traces, 1,000 records / 500 problems) | `pqode/md for extra m2/PQR-Code/…v5.jsonl` | decontam PASSED → post-train |
| my_own_Ui_dataset (own websites, 50 sites) | `D:/PQode/my_own_Ui_dataset` | to convert; tier S; anti "UI slop" |

## 2. Hand-style code written by agents — **RUNNING since 2026-10-02 on the main account (see §8)**
Spec: `D:/PQode/M2Data/raw/claude_code_v1/SPEC.md` (80–300 lines, small chained functions, std lib only,
~1 in 5 files with Thai comments, no benchmark problems). One agent per language, check-compile every 10 files.

| language | files [user] |
|---|---|
| Python | 100 |
| C, C++, C#, Rust | 50 each |
| + 1–2 popular languages (proposed: Java, JavaScript) | 50 each |

Use: tier S, small share in pretrain (late/anneal) + material for post-train code tasks.

## 3. Converters + tiers (to write)
Nothing is ever deleted from disk; "drop" below only means *not selected for training*.
- stackv2_edu: int_score 4–5 → S, 3 → A, ≤2 not used. Skip auto-generated files (protobuf/lexer output,
  lockfiles, migrations) and minified files (whole program squeezed onto a few very long lines).
  **No hard line cap [user]**: long files can be legit. Instead write an automatic classifier that flags
  generated / minified / data-dump files by their content (generated-file markers, very long lines, low
  identifier ratio, mostly numbers/strings, huge array literals). Markdown shards unused.
- OER books: strip front matter / bibliography / broken PDF-extraction pages → A.
- my_own_Ui_dataset: html/css/js as files → S.
- New Thai sources (section 4) → per-source tier.

- **[2026-10-01] stackv2_edu converter WRITTEN + RUNNING** (detached): `scripts/corpus_queue/extract_stackv2_edu.py`
  → job **J19** at `D:/PQode/M2Data/extracted/J19` (log `extracted/J19_run.log`, ends with "J19 ALL DONE";
  receipt `manifests/CORPUS_QUEUE_V1/J19.extract.json`; examples of set-aside files `J19/J19.review.jsonl`).
  Re-running skips finished files (per-file `.stats.json`). Next: add J19 to corpus_mix_v2.yaml.
  **DONE 2026-10-01 (474 s)**: 5,642,184 files, 19.2 GB text (tier A 5,292,319 / S 349,865); set aside: generated 131,214
  (2.3%), data 983, minified 606, short 16,600; score<=2 9,135,381. Review sample looks right; a few false "generated"
  (IDE template banners) — accepted, <3% loss.
- **my_own_Ui_dataset/linewise-elearning-final reviewed + repaired 2026-10-01**: 66 Python snippets (lessons 20–60) had
  indentation flattened to 1 space (17 examples crashed) → rebuilt to 4 spaces, every example re-run, starters parse,
  lesson 33 checked in-browser (4/4 tests). Backup of old data: `%TEMP%/lw/curriculum.js.bak`. README updated (C = 38 lessons).
  Converter plan for this site: UI code (app.js, css, html) → UI tier S; lesson content (curriculum*.js, ~1.8 MB TH/EN
  teaching text + code) → extract as text documents (Thai edu, tier S). Exclude `_fix_*.js` scratch scripts.
  Thai downloads DONE (6.5 GB in `raw/thai_extra`); their converters not written yet.

## 4. More Thai — **download approved [user] 2026-10-01** → `D:/PQode/M2Data/raw/thai_extra` (fetch.py, fetch.log)
| source | size | licence | use |
|---|---|---|---|
| HuggingFaceFW/finepdfs-edu `tha_Thai` (Thai PDFs scored educational) | 6.4 GB parquet (~3B tokens est.) | ODC-By | Thai teaching material / knowledge → A |
| pythainlp/thailaw-v1.0 | 0.21 GB | CC0 | laws → A |
| pythainlp/thaigov-corpus | 0.17 GB | CC0 | gov news → A |
| pythainlp/thai-oldbooks | 0.04 GB | CC0 | old books → A |
| Thai Wiktionary dump (dictionary) | small | CC-BY-SA | dictionary → A |

## 5. Corpus build
Dry run → show final proportions to user → build only after OK → `D:/PQode/M2Data/work/M2_SHARDS_p676m_2048`.
Thai target ~25%+ (more if section 4 lands).

### 5a. Pretrain stages and CU (estimate 2026-10-02, main account)
Basis:
- measured 33.1k tok/s on the Colab A100 (LR sweep, 4K, micro-batch 4);
- 5.3 CU/h;
- 17.1B tokens total (30×).

The 16K/32K speed is NOT measured; it comes from attention FLOPs. At d1280 L32, attention is ~30% of the per-token compute at 4K, ~55% at 16K and ~70% at 32K, so throughput falls to ~0.6× and ~0.4×.

| stage | share | tokens | speed | hours | CU |
|---|---|---|---|---|---|
| 1. main 4K | ~85% | ~14.5B | 33.1k tok/s (measured) | ~122 | **~645** |
| 2. long-context 16K→32K (doc masking, RoPE theta up) | ~9% | ~1.5B | ~19.5k (16K) / ~12.5k (32K), est. | ~28 (20–40) | **~150 (105–210)** |
| 3. anneal (4K) | ~6% | ~1.0B | 33.1k | ~9 | **~45** |
| total | 100% | 17.1B | | ~160 | **~840 (800–900)** + ~5% session overhead |

Before stage 2, measure 16K/32K tok/s on the 4070 (smoke test), or with a 10-minute A100 probe; the stage-2 row is the least certain.

**MEASURED 2026-10-04 on the 4070.** Setup: causal GQA, cuDNN SDPA, mb=1, synthetic rows. Run with 2- and 8-layer slices of the 676M shape; the per-layer cost is the difference between them.
- Per token per layer: 4K 5.25µs, 8K 7.09µs, so 16K ≈ 10.6µs and 32K ≈ 18.1µs (linear fit).
- Head + MTP + embedding: ~47.5µs per token (fixed).
- Projected for L32 relative to 4K: **16K ≈ 0.56×**, **32K ≈ 0.34×**. The estimate above said 0.6× / 0.4×.
- Memory: activations ≈ 94KB per token per layer. On an 80GB A100:
  - 16K at mb=1 fits without checkpointing (~62GB);
  - 32K does NOT fit (~100GB), so it needs the new `--activation-checkpointing` flag.
  - On the 4070, the L8 slice with checkpointing ran 32K at 9.5GB. The checkpointing cost at 4K was 0.84×.
- A100 projection:
  - 16K: 33.1k × 0.56 ≈ 18.5k tok/s, so 0.5B ≈ 7.5h;
  - 32K with checkpointing: ≈ 0.26× ≈ 8.7k tok/s, so 0.95B ≈ 30h;
  - total ≈ 38h ≈ **~200 CU** (the plan said ~150).
- Ways to lower it, the user's call:
  - move tokens from 32K to 16K (e.g. 16K 0.95B + 32K 0.5B ≈ 30h ≈ 160 CU);
  - or a 10-min A100 probe first (~1 CU) to replace these 4070 ratios.
- The doc mask uses flex_attention only where triton exists (Colab). Windows falls back to a dense mask (fine for tests only).
- **Code status 2026-10-04:**
  - `train_pqode.py` LC flags restored after the git reset (see memory state); `--activation-checkpointing` added.
  - `build_corpus_v2_shards.py` was being restored from transcript replay (dry-run of p676m_lc16k in progress).

### 5b. Anneal converters — PLAN (2026-10-02, not written yet)
The anneal is ~1.0B tokens (stage 3 above). The old `anneal` profile in corpus_mix_v2.yaml (80M, ctx 2048) is for the old ladder, so it needs a new `p676m_anneal` profile.
Target mix (draft, to confirm with the user):
- ~45% S-tier replay;
- ~15% Wikipedia 2026 (all of TH, a little new EN);
- ~10% docs / textbooks (J25–J28);
- ~5% own material (J30 linewise, J31 own sites, claude_code_v1, about-PQode);
- **~12% instruction-style (mid-training)**;
- ~13% code S tier.

**[user 2026-10-02, Q&A]**
- The mix stays as drafted.
- Math: build the local generator AND list open sets with licences (ask before any download).
- Claude writes ~20 about-PQode docs now.
- Next code to write: converters 1–2.

**DONE 2026-10-02 (main account):**
- **1. `train/anneal_render.py`:**
  - Renders chat text with special spellings.
  - `matches_chat_format` checks the rendering token for token: 200/200 identity chats are identical to `chat_format.encode_conversation` (think, tools, multi-turn).
  - A component that uses it must list `anneal_render.SPECIALS` under `special_tokens`.
- **2. `scripts/corpus_queue/convert_stackexchange_qa.py` → `extracted/J33/stackexchange_qa`:**
  - Selection: the top-voted answer (`sort=votes`); meta sites and non-English sites dropped; answer ≥300 chars; STEM sites need code/math/numbers.
  - Licence: Dolma spells out CC BY-SA, which the shared `license_ok` rejects, so the script has its own check.
  - Dry run on 20k records: 4,736 kept (24%), ~1.5 KB/doc, plain/chat 50/50.
  - The full run is NOT done yet: `--max-mb 300`, CPU only, writes ~300 MB.
- **3a. `scripts/corpus_queue/gen_math_worked.py`:**
  - 13 families: discount chain, reverse VAT, recipe scaling, trip arrival, work together, compound interest, two-item price system, saving series, ladder, score needed, marbles, buses, fence cost.
  - Every item is checked by a second, independent computation; 0 check failures.
  - Output: 100,000 problems, TH 42%, 57.8 MB anneal text.
    - `work/MATH_GEN_V1/problems.jsonl` (also usable for PQ-Gym F6, via `answer_value`);
    - `extracted/J34/math_worked` (plain/chat 50/50; needs `special_tokens`).
  - ladder and vat_reverse ran out of distinct items (~800 each).
- **3b. Open math sets with worked solutions** (checked 2026-10-02 on HF pages; NOTHING downloaded, the user must approve):

  | set | licence | size | solutions | risk / note |
  |---|---|---|---|---|
  | microsoft/orca-math-word-problems-200k | MIT | 200k rows, 84 MB | yes, step by step (GPT-4 Turbo) | Seeded from Lila + DMath, and Lila aggregates benchmark sets. No overlap statement, so 13-gram + semantic decontam vs GSM8K/MATH is a MUST. **Best fit.** |
  | nvidia/OpenMathInstruct-2 | CC-BY-4.0 | 14M pairs, 12.6 GB | yes (Llama-3.1-405B) | Includes the ORIGINAL GSM8K/MATH train problems: drop them, keep only the augmented ones. Answers come from majority vote, so some are wrong. Subsample ~300k. |
  | TinyGSM/TinyGSM | MIT | 11.8M rows, 3.75 GB | Python-code solutions | GSM-style synthetic with no decontam statement. Good for math+code (program-of-thought). Subsample. |
  | deepmind/math_dataset | unclear on HF | 130 GB | answers only | Skip: our own generator covers this style with worked steps. |

  Excluded:
  - MGSM: the GSM8K test set translated, including Thai. It is a benchmark.
  - GSM8K/MATH themselves.
  - NuminaMath/OpenR1: contaminated, per the corpus V2 rules.
  - camel-ai/math: NC.

  No open Thai worked-math set was found, so Thai comes from gen_math_worked (and later, translation, with credits).
- **2026-10-03:** the user approved all 4 math sets and left the choice and the amounts to Claude.
  - Downloaded to `raw/math_open` (~3.9 GB):
    - Orca (all);
    - OMI-2 shards 0/16/31;
    - TinyGSM shards 0/9;
    - the DeepMind tarball. Only train-easy/medium were extracted, for 10 modules.
  - **J36 `convert_math_open.py` DONE:** 320,505 docs, 367 MB, made of Orca 120k / OMI-math 100k / OMI-gsm 50k / TinyGSM 50.5k.
    - Our own checks:
      - an arithmetic re-check, which caught real Orca errors such as "$1250 + $2360 = $3710";
      - boxed answer = expected answer;
      - TinyGSM code executed in a sandbox.
    - Dropped:
      - 268k original GSM8K/MATH train items;
      - **GSM8K 13-gram hits: Orca 37,497 (~19%)**, TinyGSM 39,796, OMI-gsm 3,930;
      - TinyGSM run failures 41k;
      - arithmetic errors 247.
    - Verified answers are in `work/MATH_OPEN_V1/verified_answers.jsonl`, also usable for PQ-Gym F6.
  - **J37 `gen_deepmind_worked.py`:** our own step-by-step solvers for 10 modules, checked against DeepMind's answers. WRITTEN but NOT run yet (user paused for tokens). Next: `--per-file 300 --dry-run --preview 4`, fix any parse issues, then `--per-file 3000`.
- J35 code_explained DONE by an Opus subagent: 4,351 docs, 20.2 MB.
  - It found a real bug in hand-code c/008 (a Thai string cut mid-character). Fixed and rerun.
- J33 StackExchange full run (sampled 15% + per-site cap) was started in the background. Check `work/J33_run.log` and the receipt.
- **6. About-PQode docs:** 24 docs (12 TH + 12 EN), structure only, no numbers, in `raw/about_pqode_v1/about_pqode_v1.{md,jsonl}`. They still need registering as a job (register_small_sets).

- **2026-10-03 DONE:**
  - **Decontam gate:** `decontam_anneal.py` → `manifests/decontam/anneal.deny.h64` (281 docs; the builder drops them).
  - **`p676m_anneal` profile + dry run PASS:** 1.001B tokens, no SHORT (`work/p676m_anneal_dryrun.log`).
    - Groups: replay 46.5 / Wikipedia 15 / docs 10 / own 3.5 / instruction 12 / code S 13.
    - Languages (by component lang): TH 29.9 / EN 53.0 / code 17.1.
    - Two changes from the draft:
      - english_web takes FineWeb-Edu 4–5, because score 5 is only 7.3M tokens.
      - The own sets are sized to their supply (5% → 3.5%).
    - The builder no longer applies FIM to components with `special_tokens` (chat/repo rows).
    - Wikipedia still uses the OLD dumps (GATE_D:thai, J06) until the 2026 converter exists.
    - The enwiki 20260901 dump is complete (SHA-1 matches Wikimedia).
    - **Not built yet:** waits for the user's OK.

Converters, in build order (all local, no credits unless marked):
1. **chat renderer (shared):** `train/chat_format.py` already defines the specials. Add a doc-level renderer, so that instruction-style anneal rows use the same `<|im_start|>`/`<think>` tokens as SFT. Loss on all tokens, since it is pretraining. EOS after every row.
2. **StackExchange J12 → Q/A docs:**
   - The Dolma text has no scores, so split on the first blank line into question / answer.
   - Keep a row only if:
     - the answer is ≥ 300 chars;
     - it has code or numbers in tech/science sites;
     - it is English;
     - it passes exact + near dedup.
   - Drop "thanks/see link only" answers.
   - Render about half as plain `Question: … Answer: …` docs and half in the chat format.
3. **Math with worked solutions:** J03 is web pages, not problem→solution pairs. Two sources:
   - (a) A local generator (PQ-Gym F6 style). Templates cover arithmetic, ratio, percentage, units, algebra, sequences, geometry and probability, in TH and EN. Python computes the answer, and the solution steps come from the template. No credits.
   - (b) An open set with solutions. List candidates with licences and ask before downloading. OpenR1/NuminaMath are out ([[corpus V2 rules]]: contaminated).
4. **Code with explanations:**
   - claude_code_v1 files become "what this file does + the file";
   - linewise explain pairs;
   - mutation 4,096 reformatted (bug → failing test output → diagnosis → fix; already decided);
   - PQR-H when done.
5. **Wikipedia 2026:**
   - The TH dump is on disk. The EN dump is downloading (12.2 GB of ~24 GB).
   - Use the same MediaWiki-parser stripping as the Thai policy.
   - For EN, keep only articles new or much changed since the J06 snapshot (small).
6. **About-PQode docs** (TH+EN, structure only, no numbers): written by Claude. Light credits, so ask first.
7. **Decontam gate, for every anneal source:**
   - 13-gram against all eval sets;
   - a semantic check for math/MCQ-like rows (PQ_GYM_PLAN §7);
   - the Thai sources checked against A-level-68 + ThaiExam.
   - Hits are dropped.
8. **Profile + dry run:**
   - Add `p676m_anneal` to corpus_mix_v2.yaml.
   - Run the builder dry run, then show the proportions table to the user, then build after OK.

## 6. Heavy post-train (draft — to research)
Budget ~2.6B tokens / 24 h. Stages:
1. **SFT (~70%)**: English chat (full smoltalk), Thai chat (WangchanThaiInstruct + more Thai instruct to find),
   EN↔TH translation (scb-mt-enth), code (PQR-Code multi-epoch, agent-written files turned into
   "write/explain/fix" tasks), UI (my_own_Ui_dataset as "build a site for X" tasks), math word problems
   (contamination-checked; no MATH/AIME/olympiad-derived sets), + 10–15% pretrain replay.
   - **[user 2026-10-04] Competitive-programming + SWE additions:**
     - `raw/lcb_v1/`: OpenCodeReasoning, rStar-Coder sft/rl, open-r1/codeforces + cots-py, TACO, LeetCodeDataset;
     - `raw/swe_v1/`: SWE-rebench OpenHands trajectories (Qwen3-Coder) for 32K SFT;
     - our own SWE-smith-style bug injection on the J29 repos in Docker.
     - Thinking traces are kept (less thinking = less smart). Cap ~16K tokens, prefer the shortest correct trace, mix short and long.
     - Evals run think-on and think-off.
2. **Preference (DPO, ~10%)**: UltraFeedback binarized is DOWNLOADED (2026-10-04).
   - Location `raw/dpo_v1/ultrafeedback_binarized`, MIT, 61,135 train / 2,000 test pairs, English.
   - Plan (user): restyle the chosen answers into the PQode voice, translate part into Thai, and decontam the prompts (TruthfulQA and FLAN are inside).
   - Later: on-policy pairs from PQ-Gym (pass vs fail).
3. **RL with checked answers (~20%)**: code graded by running tests (PQR executor), math graded by final answer.
   - Gym supply on 2026-10-04: KodCode 441k (train 397k), doctest F1/F3 3.6k, PQR-H incl. very_hard 80, and F1-F10.
   - SFT pools waiting for mix decisions: sft_v1 29M tok, sft_exercise_v2 ~450M, sft_kodcode (R1 126k + 4o 224k) ~550M.
   - Pretrain token budget now: 4K 14.57B, long context 1.45B, anneal 1.1B (J43 + J44 added on top).
   - 2026-10-24: anneal rebuilt as `work/M2_SHARDS_p676m_anneal_v2` = 1.204B (en 47.4 / code 27.4 / th 25.2%):
     + J45 realworld, J46 own projects x4, **J47 OpenR1 traces 57.9M** (user re-admitted J07 filtered: no
     amc_aime/aops_forum, no 8-gram hit on MATH-500/AIME/GSM8K/MMLU-math, shortest verified R1 trace <=4K tok,
     no CJK). Thai dialogue slot dropped (user). The old `M2_SHARDS_p676m_anneal` is superseded; user deletes it.
   - **DECIDED 2026-10-24 (user): option C.** The 4K stage stays at peak LR to step 13,887 (no decay);
     long context runs at peak (or slightly lower); the anneal is the decay stage (`--schedule wsd
     --decay-fraction 1.0 --final-lr-fraction 0`, linear to 0 over the anneal; checked locally). Consider 10-20%
     long docs in the anneal so long context survives the decay.
     Implemented in `scripts/colab/p676m_remote.py`: `PQODE_DECAY_FRACTION` default 0 (from round 8; steps
     0-~6,300 ran with 0.2 but decay would only start at 11,110, so the LR they saw is identical). Resume does
     not check decay_fraction (only run_manifest.json records it). On a clean finish `keep_final()` copies
     `checkpoints/step_000013887` to `runs/p676m_main/keep/` on Drive (outside `--keep-last` pruning).
   - **[user 2026-10-28]** Anneal gets **15% long docs**. Do NOT rebuild anneal yet: Kibo7th is being improved
     (bigger code base, more git commits) → rebuild after that. Long context may run first. Anneal size
     (keep 1.2B or grow) still under consideration; goal = portfolio for a computer-engineering university application.
   - **[user 2026-10-28] Anneal → ~1.5B.** The extra ~0.3B is HAND-PICKED (no ready-made datasets), S–SSS level:
     coding (any language) + Thai academic knowledge. Claude proposes sources + licences; download only after OK.
     User picked: **code 200M** = teacher-grade permissive repos (SQLite, Lua, PostgreSQL, xv6, musl, zstd, curl,
     Redis<=7.2 BSD, Django, Flask, FastAPI, pydantic, TypeScript, React, Vue, Svelte, tokio, ripgrep, Zig std; not in
     sss_code) + Kibo-style git history (commit msg + diff) of repos with good commits + open-licence course code
     (CS50, xv6/6.S081 labs, Crafting Interpreters). **Thai 100M** = ThaiJO journals whose licence is CC BY / BY-NC /
     BY-SA (ND out; per-journal check) + Thai Wikibooks + Thai Wikisource. Dedupe vs J19/J20, decontam, no copyleft code.
   - **[user 2026-10-28, supersedes 1.5B] Anneal → ~2.0B.** The hand-picked extra = **code 0.5B + Thai academic 0.3B**
     (same source types as above, more repos / more journals). Plus 15% long docs. Build after Kibo7th update.
   - **[user 2026-10-28] Long context: 16K 0.95B + 32K 0.5B** (was 0.5B + 0.95B; saves ~40 CU). The built
     `M2_SHARDS_p676m_lc16k` (500.4M) / `_lc32k` (949.4M) must be rebuilt/resized to match before stage 2.
   - Downloads for the extra anneal go to `D:/PQode/M2Data/raw/anneal_extra_v1/` (list + fetch script + log there).
   - ThaiJO survey (first 51/1,000): most journals show no licence or CC ND → unusable. **[user 2026-10-28] If Thai
     0.3B falls short, in order:** (a) hand-pick the best of existing Thai PDFs (J20 finepdfs-edu S tier, ODC-By),
     science/math/computing textbooks first; (b) use Thai Wikibooks + Wikisource + Thai law fully; (c) cut the Thai
     target and move the rest to code.
   - **2026-10-29 status (Claude, user asleep):**
     - 4K stage DONE: step 13,887 exit 0, `keep/step_000013887` on Drive, VM released (294.27 CU left).
       Bench: `work/benchmark_13887_comparison.md` (BPB better on all 3; MC/codegen flat/noisy at peak LR).
     - LC v2 shards built: `work/M2_SHARDS_p676m_lc16k_v2` (0.95B, 57,944 rows) and `_lc32k_v2` (0.50B, 15,271 rows).
       User copied lc16k_v2 to Drive `PQode-676M/`. Launcher ready: `p676m_remote.py` now reads PQODE_CONTEXT /
       PQODE_ROPE_THETA / PQODE_DOC_MASK / PQODE_ACT_CKPT / PQODE_INIT_FROM. 16K plan: run_id p676m_lc16k, init from
       `runs/p676m_main/keep/step_000013887`, theta 1e6, doc mask, LR 3e-4 const, warmup 100, 905 steps, **mb2** (user
       asked mb8: 8x16K = 131K tok per micro-batch cannot fit 96 GB; mb2 = the same 32K tok/micro as mb8 at 4K).
       NOT launched: the Drive mount needs the user's consent click, and a G4 left waiting for it bills ~9 CU/h.
       Local `--preflight-only` (CPU) PASSED: strict init-from load, seq 16384, grad_accum 32, 948.96M planned tokens.
       Launch (from pqode/, WSL): `GPU=G4 PQODE_RUN_ID=p676m_lc16k PQODE_SHARDS=M2_SHARDS_p676m_lc16k_v2
       PQODE_DRIVE=/content/drive/MyDrive/PQode-676M PQODE_CONTEXT=16384 PQODE_ROPE_THETA=1000000 PQODE_DOC_MASK=1
       PQODE_INIT_FROM=runs/p676m_main/keep/step_000013887 PQODE_STEPS=905 PQODE_WARMUP=100 PQODE_MICRO_BATCH=2
       PQODE_MAX_SECONDS=82800 PQODE_LR_PROVENANCE="lc16k from 4K keep/13887, LR = 4K peak, 2026-10-29"
       GRANT_FLAG=/tmp/pqode_grant DRIVE_LOG=/tmp/pqode_drive.log bash scripts/colab/p676m.sh train`.
     - ThaiJO survey 1,000/1,000: 681 no licence, 293 BY-NC-ND, 2 BY-ND; non-ND only ~25 journals, ~7 of them
       Thai-majority (health/nursing/social). Too small → fallback (a)+(b) applied.
     - (b) Thai Wikibooks J49 (1,204 docs, 7.0M chars) + Wikisource J50 (1,405 docs, 20.2M chars), same MediaWiki policy.
     - (a) `select_thai_stem_pdf.py` → J51 thai_stem_pdf: J20 tier>=4, >=3,000 chars, >=10 distinct STEM terms and
       >=4 hits/1k Thai chars (calibrated on 4,000 docs: ~2.5-4% pass). Replaces part of thai_edu_pdf, not on top.
     - Code: 70/70 repos, licences checked (zstd dual → BSD; redis pinned to tag 7.2.4). `convert_anneal_extra_code.py`
       → J48/snap + J48/git (vendored dirs out, e.g. taskflow/3rd-party = Eigen MPL). Registered in corpus_mix_v2.yaml
       (weight 0): anneal_code_snap, anneal_code_git, thai_wikibooks, thai_wikisource, thai_stem_pdf.
     - **MEASURED tokens (QTok bpt, before deny/dedupe):** code snap 175.9M + git 392.1M = **568M** (target 0.5B OK;
       git is ~77% sqlite+curl+django, cap them). Thai: Wikibooks 4.3M + Wikisource 11.6M + STEM PDF 62.7M = **78.6M**
       (target 0.3B: short ~220M → fallback (c) = move to code; user to confirm at anneal build).
     - Decontam done: 'anneal_extra_th' (46 flagged, mostly ONET/A-level in J51) and 'anneal_extra_code' (34, 26 HE+).
       Exact dupes vs J19/sss_code are dropped by the builder's hash pass; near-dupes not checked.
Each new dataset: ask user before download; decontam vs benchmarks before use.
4. **Identity (user wish 2026-10-01: model knows itself + its creator)**: mainly SFT — a few hundred to ~1k TH/EN
   identity conversations (many phrasings, multi-turn, "are you ChatGPT?" → no), mixed through SFT, not a separate
   stage. Optional: a handful of "about the model" documents in the pretrain anneal.
   **Identity spec [user] 2026-10-01:**
   - Name: **PQode**. Own architecture **CoQTok** (said "โค-คิว-ต๊อก", named to sound like Cocytus). Own tokenizer **QTok**.
   - Creator: **Master T** (nickname แทนคุณ / คุณแทน / Tankhun) — male programmer from Chonburi, student at โรงเรียนชลราษฎรอำรุง.
   - Praises Master T + light jokes that he gives Claude tons of work (always end with credit to him).
   - **VOICE REFERENCE (user-approved, 100 chats): `D:/PQode/M2Data/raw/identity_v0/identity_draft_v0.jsonl`.**
     At post-train: use all 100 in SFT and write more in the same voice; don't invent facts about Master T.
   - Persona: **kind**, voice of a bright, cheerful teenage girl (Thai: ค่ะ/คะ register, light and friendly), but still accurate.
   - Facts above are approved by the user to be spoken publicly by the model.

## 6b. Assistant runtime + website — **[user 2026-10-02]**
- Tools for 676M: **web_search, calculator, self_compact, ask_user** only. Not used: python, translate, web_open.
- web_search returns title + site + 1–2 line snippet. It never opens or reads pages.
- Keep the serving extras, which are model-agnostic: prompt-lookup n-gram (`serving/speculative.py`) and the adaptive
  candidates "debate" (`serving/adaptive_candidates.py`: start with 2 answers, 0.2–0.8 agreement → 6 + separate arbiter;
  <0.2 → say "not sure"). The user's own idea, which they love. Re-measure the headroom on the real 676M.
- **[user 2026-10-02] Web UI for thinking, tools and candidates:**
  - Everything streams live, token by token, while the model thinks.
  - When the final answer starts, the thinking panel collapses by itself. The user can reopen it with "ดูกระบวนการคิด".
  - Thinking is a timeline with tool steps in order: think X → web_search (cards) → think Y → ask_user → think Z → answer.
  - Training format: interleaved assistant turns. Each turn can hold `<think>` + one tool call, then the tool turn, then the next assistant turn (`train/chat_format.py` already supports this). The UI merges the turns into one timeline.
  - Candidate split animation: one answer card splits into N cards (N chosen by the model), each streaming its answer → critic notes pop up → the judge highlights the winner while the others fade and fold → the final verifier tick. This is also visible live and collapsible like thinking.
- **[user 2026-10-02] Candidate training plan (agreed):**
  - Pretrain: nothing.
  - Post-train round 1 (SFT): make single answers good first.
  - Round 2: use the GRPO rollouts on verifiable code/math as candidate sets, with labels from tests/answers. SFT the critic, the 6-way judge and the fresh-prompt verifier roles.
  - Round 3: measure HumanEval+/GSM8K with vs without the debate.
  - **CHANGE [user]:** the MODEL decides whether to split and how many candidates (1–6), instead of fixed 0.2/0.8 thresholds deciding 2→6. It must be smart enough to know when to split.
    - Proposed mechanism: a learned budget step before answering.
    - Labels: the empirical per-prompt pass rate p from the GRPO rollouts gives the smallest k whose best-of-k success saturates. High p → 1; mid p → more; p≈0 → "not sure" / search.
    - SFT on those labels first, then RL with reward = correctness − compute cost.
    - Keep sum-p² only as an input feature/fallback.
    - For code, agreement = same results when the candidates run on tests. For math, agreement = same final answer.
- Chat model hosting: the user's PC (RTX 4070) + Cloudflare Tunnel; the web `/api/chat` proxies to it. The user approves the tunnel setup.
- SFT must teach a visible `<think>` block (shown as the reasoning timeline on the web) + tool-call format + EOS supervised.
- The website is out of date versus the plan. It still shows MLA, anchors, MTP-6, the 30M C-QTok checkpoint and "428M tokens / 32× gap",
  has no p138m, lists 7 tools, and the chat is a stub that always answers "สวัสดี". Fix the content and UI to match this plan.
- User wish: the model should know some **current events** and **facts about its own architecture**. Own architecture → identity
  chats + "about the model" docs in the anneal, once the spec is final. Current events → mainly web_search + an honest
  knowledge-cutoff answer; a recent-data source is still to be decided.
  **[user 2026-10-02] Decided: (1) latest TH + EN Wikipedia dumps (2026) in the late pretrain, replacing the old dumps —
  ask once more before the actual download; (2) web_search for anything newer + an honest knowledge-cutoff answer.**
- **[user 2026-10-02] PQR +350 problems:** 50 easy (Sonnet low) / 100 medium (Sonnet med) / 200 hard (Opus extra). Write the SPEC
  first and wait for go, because it uses credit. Each problem: real executed tests, decontam vs HumanEval/MBPP/LiveCodeBench,
  answer ends with a supervised EOS.
- **[user 2026-10-02] Website:** fix the content pages now (home / architecture / tools / benchmarks). Wiring the chat to a
  real model comes later.
- **[user 2026-10-02] J19 share = 25% of pretrain tokens** (~3.5–4.3B), after GPT's admission gate:
  protected-eval scan on ALL languages, drop blank licences, exact + near dedup, validation split by repo,
  per-language cap, S tier fully in ×3, A tier subsampled.
- **[user 2026-10-02] Pretrain tiers:** S–A, plus **StackExchange (tier 3) allowed**. Any other tier-2/3 source may come in
  if Claude judges it very good, with the reason written down. Stages: main at 4K (~85%) → long-context 16K→32K (~8–10%,
  long docs) → anneal (S tier, Wikipedia 2026, about-the-model docs, own sites). Anneal mix to be designed carefully.
- **[user 2026-10-02] HumanEval benchmaxx, done legitimately (no benchmark items in training), all three pushed to the max:**
  (1) PQR +350 mostly in HumanEval format (signature + docstring → body, hidden tests), easy–medium heavy, with real
  reasoning (old PQR: 996/1000 are STDIN_STDOUT and 960 have a templated [P]); (2) open function-style datasets with tests
  (KodCode, OSS-Instruct…), licence check + ask before download; (3) RL graded by running tests.
- **[user 2026-10-02, Q&A round]**
  - Thai share of pretrain **~30%** (post-train is Thai-heavy anyway).
  - `<think>` follows the effort level: Low = little or none, Medium/High = longer, Auto = the model picks.
  - Release: chat on the website first; weights later if it is well received.
  - The persona may switch to ครับ when asked (sample 051 stays).
  - Run a **short LR sweep** before the real pretrain (3 LRs × ~300 steps, ~15–25 CU estimated).
  - Checkpoints: keep the latest 2 + the pre-decay one (in keep/; = step 13,887, the end of 4K, since option C).
  - Light eval every ~10% of the run: per-language loss + small HellaSwag/ARC.
  - **Sensitive topics:** no blanket refusals and never a bare "I can't answer that"; answer truthfully and neutrally.
    Claude's caveat, still to settle with the user: on a public Thai site the monarchy (§112) and real how-to harm
    (weapons, self-harm methods) need care. Suggested: answer the facts neutrally and redirect harmful how-to to safe
    help, without the refusal phrase.
- **[user 2026-10-02, Q&A round 2]**
  - Pretrain budget **30× ≈ 17.1B tokens**.
  - LR schedule **WSD**.
  - Global batch **~1M tokens** (~17k steps).
  - **FIM on ~20% of code files** (needs builder support + 3 special tokens).
  - Chat/think/tool tags use the **reserved QTok special IDs**, one token each.
  - **Document masking only in the 16K/32K stage.**
  - Data order: uniform random mix in the 4K stage; the anneal carries the quality.
  - Post-train: Claude writes **~10k high-quality Thai chats** with `<think>` (credit → wait for go).
- **[user 2026-10-02, Q&A round 3]**
  - The model calls itself **PQode** (and says "PQode1, 676M" only when asked about the version).
  - `<think>` is mainly **English**; the final answer is in the user's language.
  - Answers are **short first, expanded on request**.
  - SFT teaches "I don't know" + offering web_search.
  - Web quota: as built (15/day anonymous, more when signed in). **Max 5 concurrent generations, the rest queue.**
    A **live stats panel**: users online now; totals since launch of input / output / think tokens, etc.
  - Thai evals: **A-level 68 (own benchmark, `A-level-68/dataset`), ThaiExam, Belebele-th, XNLI/XCOPA-th**
    (user picked them = OK to download; eval only).
  - Size **frozen at 571.6M actual (0.55B non-embedding)**; the web keeps the "676M" name with the counting note.
  - Claude-written ~10k Thai chats cover: **TH↔EN translation (heavy, the user expects lots of use)**, M.4–6 tutoring,
    coding taught in Thai, daily life + writing tasks, and only a little Thai general knowledge.
  - RL = **GRPO**.
  - Code SFT = **Python 60% / others 40%**.
  - Math/science SFT: Claude writes new problems + solutions (checked by Python), **plus find more open sets on the web**
    (list them with licences, ask before downloading).
  - Long-context stage: build **repo-level code docs** (the files of one repo concatenated) + long books/PDFs.
  - Wikipedia 2026: **Thai full dump + only a small amount of new English** to supplement J06 (no 25 GB full EN).
  - Anneal "about PQode" docs: Claude writes them, TH+EN, covering **only the frozen architecture + tokenizer structure,
    no numbers**; the model must be able to explain its own structure.
- **[user 2026-10-02, Q&A round 4]**
  - Sensitive topics settled: **state facts + steer to safe help, with no refusal phrase.** The monarchy gets official facts
    only (no invention, no opinion). Harm how-to gets care + real help (e.g. hotline 1323).
  - **Lesson from GPT's 138M post-train:** PQR looks nothing like HumanEval, so the model looped without EOS. GPT fixed EOS
    by training "function signature → body → EOS". EOS then worked, but HumanEval stayed 0/10 because the model is too weak.
    → For 676M, have function-completion format + supervised EOS in SFT from day 1.
  - **Smoke-test the full pipeline (shard → train 676M with MTP/FIM/special tokens → checkpoint → resume) on the local
    4070 before any A100 CU.**
  - Agent-written code (400 files): use late (anneal + SFT tasks); running it still waits for go.
- **[user 2026-10-02, Q&A round 5]**
  - English Wikipedia ~10% of the 4K stage.
  - If J20 tier 4–5 is short, admit the upper part of tier 3 (edu 1.2–1.5, clean).
  - Train **in chunks as CU arrives** (pretrain will run past the end of 2026; the user may buy 200–300 CU at most, rarely).
  - While pretrain runs, Claude does ALL of: post-train data prep, the web chat part, serving code (MTP + n-gram
    speculative, the candidate debate), and a unified eval suite (+ Qwen/SmolLM baselines on the same machine).
  - **PQR +350 and the agent-written code (claude_code_v1) will run on the user's OTHER Claude account.** Claude must
    write self-contained prompts + specs for it (clear rules, outputs, checks).
- **[user 2026-10-02, Q&A round 6]**
  - Long-context stage mix (balanced): repo-level code 35% / EN books+PDF 25% / TH PDF+law 25% / short-doc replay 15%.
  - Anneal includes **~10–15% instruction-style data (mid-training)**: math with solutions, code with
    explanations, decontaminated.
  - Mutation 4,096: **reformat** to buggy code + failing test output → diagnosis + fixed code. Local, no credit.
    The current form leaks the mutation in [C] and trains on sha256 JSON in [A].
  - Web chat: think is streamed live, then folds away and can be reopened.
  - J28 engineering docs: 3,582 docs / 61.5 MB (~16M tokens) incl. GPT's Python docs (404 rst); 3 epochs, 0.33% weight.
  - Cleanup list for the user: `D:/PQode/CLEANUP_LIST_2026-10-02.md` (A ~105 GB safe, B ~58 GB probably).
- **2026-10-02 DONE:**
  - J20–J24 Thai: J20 18.0 GB / 228,840 docs; J21 law 0.91 GB; J22 gov 0.25 GB; J23 old books 75; J24 dict 20,225 groups.
  - J19G gate: 5,617,511 files kept of 5,642,184; dropped missing licence 22,462, protected-eval 2,174, near-dup 37.
  - Scripts: `extract_thai_extra.py`, `extract_oer_books.py` (J25–J27), `gate_j19.py`. Builder gained profile
    `sequence_length` + `min_quality_overrides`.
  - **MUST: decontam J20 (Thai PDFs, CC up to 2025) and all Thai sources against A-level-68 + ThaiExam before shards.**
- Other corpus pieces: the mutation repair corpus (4,096 pairs, `D:/PQode/M2Data/mutation_gold_v2/target4096`) goes to post-train code SFT.

## 6c. PQ-Gym: benchmark-shaped corpus + RLVR — **[user 2026-10-02] PLAN ONLY, no code yet**
Full plan: **`pqode/PQ_GYM_PLAN.md`**.
- Cover EVERY bench shape with NEW tasks + our own verifiers. Never use real benchmark items.
  - Families: F1 function (HumanEval+/MBPP+), F2 algorithm (LCB), F3 repair, F4 exec-predict (CRUXEval), F5 multi-lang (MultiPL-E),
    F6 math (GSM8K/MATH-500), F7 MCQ (MMLU-Pro/ThaiExam), F8 logic (ZebraLogic), F9 IF (IFEval), F10 tool (BFCL),
    F11 long (RULER/LongBench at 4K–32K).
  - F12 Terminal-Bench and F13 SWE-bench: **deferred [user]** (they need a sandboxed shell tool).
- One Task/Episode/Verifier schema shared by SFT, repair, RFT and GRPO. Rewards are gated on outcome, never on length.
  Split by generator family. Private eval is frozen.
- Rollouts: **export to HF Qwen3 format + vLLM [user]**, with a logit parity test.
- Build order (§8 of that file) starts with schema + converting existing data, then generator-only families (no credits).
- GPT's proposal was checked:
  - Agreed: the no-real-items rule, schema first, gated rewards, group-based splits.
  - Added families: F4, F5, F8, F9, F10, plus Thai variants.
  - Caveats: LongBench v2 is mostly longer than 32K; RL gains may be spurious (run a random-reward control); MMLU gains come mostly from pretrain.

## 7. Rules that always apply
- Tell the user before any download, credit use, upload.
- Never train on: lm_held, final_untouched, calibration, builder, eval_reserve, baseline_models; J07 (OpenR1) weight 0.
- Decontam every new source against benchmarks.

## 8. Handoff to the user's other Claude account (2026-10-02) — `D:/PQode/M2Data/raw/handoff_other_account/`
- **PQR-H (replaces "PQR +350"; the old PQR is weak: STDIN-only, templated plans)**: 500 items.
  - Tiers: easy 100 (Sonnet low ×1), medium 200 (Sonnet medium ×2), hard 120 + very_hard 80 (Opus xhigh ×1).
  - Format: HumanEval-style function (~75%) / stdin (~25%); ~20% Thai prompts.
  - Each item has ≥10 tests (reference-generated), an English `think`, and attempts with REAL `pqr_runner.py` output.
  - **Repair twins for medium and above (user, 2026-10-02):** `NNN.repair.json` = a controlled_mutation bug, a real failing run, analysis, then the fix → 500 pass@1 + 400 repair.
  - Out: `raw/pqr_h_v1/`. Files: GENERAL_PQR.md (orchestrator plans MANIFEST.jsonl, delegates, verifies), WORKER_PQR.md.
- **Hand code**: Python 100, C/C++/C#/Rust/Java/JS 50 each.
  - **MOVED to the MAIN account [user 2026-10-02] and RUNNING.**
    - Python: 1 Opus agent. The other 6 languages: 1 Sonnet agent each. Claude wrote TOPICS.md.
    - Checker: `handoff_other_account/check_handcode.py <lang|all>` (80–300 lines, zero-warning build, run exit 0, stdlib-only).
    - Rust (GNU toolchain) and .NET SDK 8 were installed, so all 7 languages compile and run for real.
  - Out: `raw/claude_code_v1/`.
- Agent definitions are in `.claude/agents/` (model + effort); README_TH.md tells the user how to start.
- When it returns: re-run the tests, decontam vs HumanEval/MBPP/LCB, then convert to SFT/anneal records.

## 9. State before compaction (2026-10-02 late)
- J20 re-tiered: S 38,469 / A 77,887 / t3 (edu 1.2–1.5) 93,329 / t2 19,155 docs. p676m_4k admits t3 for J20 only.
- linewise-elearning-final (148 lessons + junior-real-job J01–J08) audited and fixed (details in memory pqode-own-datasets).
  Re-extract J14 before the anneal build so the fixed curriculum goes in.
- Next: dry-run table → user OK → build `work/M2_SHARDS_p676m_4k` → 4070 smoke test → Colab LR sweep → LC + anneal profiles.
- **Dry run p676m_4k PASSED (2026-10-02):**
  - 14.574B planned of 14.574B; no component SHORT.
  - TH 29.0 / code 29.5 / math 12 / EN 29.4.
  - J20 0.80 epochs (S 291M + A 1,040M + t3 928M of 1,484M).
  - Deny list dropped 297 docs.
  - Waiting for the user's OK to build. Re-extract J14 first (linewise fixes).

## State 2026-11-02: p676m_anneal2b finished
- Run `p676m_anneal2b`: init from `runs/p676m_lc32k/keep/step_000000477`, shards `M2_SHARDS_p676m_anneal2b_v2`, seq_len 16384, LR 3e-4 linear to 0, 50 warmup.
- Finished at step 1886 of 1886 at about 01:25 (+07), 14.087 h, 1,977,493,632 supervised tokens, 38,995 tok/s end to end.
- Mean logged loss: 1.949 over steps up to 200, 1.713 over the last 200 steps. These are noisy training batches, not an eval. No NaN or traceback in the log.
- Final save: `runs/p676m_anneal2b/checkpoints/step_000001886`, 6,780.3 MB, logged `[final]` with its verify step. 15 saves in total.
- VM released; 92.75 CU left.
- Local log: only an excerpt, `results/p676m_anneal2b/train_tail.log`. The full local copy was lost from WSL /tmp; the remote script mirrors the log to Drive (not checked).
- NOT VERIFIED: the Drive copy at `runs/p676m_anneal2b/keep/step_000001886` and the Drive sync. The launcher's own stdout (exit code, `keep` lines) was not captured and Drive is not readable from this PC. First action next time the Drive is mounted: list `keep/`, and load the checkpoint.
- Benched 2026-11-02 (local 4070): report `work/benchmark_anneal2b_1886_comparison.md`, next benches in `HANDOFF_BENCH_ANNEAL2B_2026-11-02.md`. Math is still unmeasured.
- **[user 2026-11-02] Stop benching, plan post-train.** The math run was stopped at GSM8K ~650/1319 (running count 22 right, not a score); Qwen3 math was not run.
- **Leak scan (`scripts/math_leak_scan.py`, `work/math/leak_scan.json`):** 16-token windows of test problems found in the trained shards: GSM8K 104/1319, MATH-500 218/500. 275 come from the 4K shards, 47 more first appear in anneal2b. Positive control passed. Rerun with locations (`work/math/leak_trace.json`): all 322 hit train shards; at >=50% of a problem's windows, GSM8K 72 and MATH-500 41; the low-coverage rest includes stock phrases and LaTeX. The strong GSM8K block (64 of 72 in `train_0045`) comes from J03 FineMath, web pages that copied the HF viewer of `qwedsacf/grade-school-math-instructions`. Some MATH-500 near-copies are in anneal chat rows; those sources are not traced. Quote math only on the unflagged subset, for every model.
- **SFT round 1:** builder `scripts/corpus_queue/build_sft_676m.py`, raw HE+/MBPP+ shapes `gym/raw_shapes.py`, output `work/M2_SHARDS_p676m_sft1`. Mix approved by the user 2026-11-02 for the goal HE+/MBPP+ 10/20: verified competitive only, no SWE, OCI cut to 40M, F10 tool-call rows only, F6_math_open out. Then scan the new shards with `math_leak_scan.py --dirs`.
  - **Own-data review, fixes approved the same day (`fix_own` in the builder):** mutation 1 copy with `run_tests` listed in system; identity x20 and realworld x10 with the four web tools in system; linewise x10, ครับ→ค่ะ; PQR-H x5 with `run_tests` removed; calculator prose results recomputed to numbers; function_eos 1 copy without methods, stubs or syntax errors. Serving must send the same tool list, and its calculator must accept comma-separated expressions.
  - **Status 22:20:** full shards built in `work/M2_SHARDS_p676m_sft1`: 73,710 rows, 1.208B tokens, 711.66M supervised, 3.41 GB. Leak scan 0 flagged (`work/math/leak_sft1.json`). Thai 14.5% of supervised tokens. Uploaded to Drive by the user 2026-11-02; location not recorded and not verified, ask before training. Training not started. Projected ~8.6 h, ~46 CU. Train with `PQODE_DOC_MASK=1 PQODE_CONTEXT=16384 PQODE_ROPE_THETA=1000000 PQODE_MICRO_BATCH=2`, init from anneal step 1886; LR not chosen yet (the p138m note suggested 1e-4 to 2e-4).
  - **Post-train order [user 2026-11-02]:** SFT 1, then rollouts on the local 4070 checked by tests in Docker, then SFT 2 with passing answers. DPO, GRPO and debate later. The 72 h / 390 CU plan does not fit 92.75 CU; buy more only after round 1 is measured.
  - **Name [user]:** PQode-555M for the model and the website. The website still needs updating.

## State 2026-12-01: SFT2 redo
- SFT1 done (1151). SFT2-old (1043) broken: half data (train_0001 skipped), thinking collapsed. Plan "SFT2 redo": SFT2_PLAN.md last section + TODO_MASTER "NEW PLAN SFT2 (redo)".
- Phase 0 data-loss fixes DONE 2026-12-01 ~23:30 (ShardTruncated, receipt+SHA preflight, Drive size re-check, launch_sft2r.sh eval 150/ckpt 275). Next: think-rule fix + rebuild M2_SHARDS_p676m_sft2r. CU 187.12.

## State 2026-12-02 03:25: SFT2 redo stage A DONE
- Run p676m_sft2r: 1043 steps on M2_SHARDS_p676m_sft2r (think rule fixed, all 3 train shards, receipt+SHA checked on VM), G4 01:49-03:16, ~57k tok/s.
- Final ckpt local: D:/PQode/runs/p676m_sft2r/checkpoints/step_000001043 (weights, no optimizer), ALL SHA OK. Drive: PQode-676M/runs/p676m_sft2r.
- CU 187.12 -> 170.34. No Colab session left. Not benched. Next: bench sft2r vs SFT1/SFT2-old (think length, HE+/MBPP+, chat probe), then stage B (SFT3 data).
- BENCH SFT2r 2026-12-02 (work/benchmark_sft2r.md): code = SFT2-old (HE+ 34/34/35, MBPP+ 129/140/136 raw/think-off/think-on); chat probes always think now (0/14 zero at medium+high, SFT2-old 11/14 and 5/14) but short (6-89 tok); code-bench prompts still 0 think on 542/542 (code rows mostly f1_chat low + auto). NIAH 16K 80%. GGUF D:/PQode/llamacpp/gguf/p676m_sft2r_1043-f16.gguf. SFT3 needs code rows with real think at medium/high.
- 2026-12-02 20:15 SFT3 prep: profile sft3 (open SmolTalk2/Nemotron/OCR + own corpora + native Thai), ~920M tokens ~51-55 CU; waiting for Gemini v2 + reason v1; details SFT2_PLAN.md end + TODO_MASTER "SFT3 data/training".
