# SFT round 2 plan (p676m), as of 2026-11-30 19:10

Status (2026-12-01): new parts prepared, builder has `--profile sft2`; shards not built. Training needs the user's go (CU).

## Start point
- Init: SFT1 final `D:/PQode/runs/p676m_sft1/checkpoints/step_000001151` (Drive `keep/step_000001151`).
- Same trainer settings as SFT1: 16K rows, doc mask, theta 1e6, MTP 0.5. LR: open (SFT1 used 1e-4 WSD; a lower peak such as 5e-5 is safer when starting from an SFT model).
- Budget note: SFT1 = 711M supervised tokens, 6.86 h G4, about 69 CU. Earlier plan for SFT2: about 40 CU, so about 400M tokens at most.

## What SFT1 left weak (bench 2026-11-30, `D:/PQode/M2Data/work/benchmark_sft1_1151.md`)
- Code: HE+ 17.7% / MBPP+ 33.5% raw, 17.1% / 26.2% chat think-off (goal 50%).
- Identity fails without a system prompt (all identity rows had WEB_TOOLS system).
- Simple arithmetic wrong, greedy repetition loops, translation weak, invented facts.

## Data (new)
| # | Set | Count | Checked by | Example | Strong at | Copies | State |
|---|---|---|---|---|---|---|---|
| 1 | Rollouts r1 (SFT1 think-on answers) | F1 1200, F6 400, F8 200, F9 200 tasks x 4 samples; keep 1-2 passing per task | gym verifiers in Docker (hidden tests / answer match / constraints) | KodCode "max product of two in nums", passes `assert max_product(...)==63` | code + math + logic with its own thinking (RFT) | 1 (maybe 2) | approved, run late night `rollout_r1.sh` |
| 2 | Gemini Thai chats v1 | 4,000 (2,750 written at 19:25); hold out 100 for a memorise check | review: script + reading (done 19:25) | "PQode คือใคร ใครสร้าง" with no system prompt | Thai voice, identity, effort modes, multi-tool | 3 (cat B 2), user 11-30 | DONE 4,000 (23:55) |
| 3 | PQR-Code v5 (own) `md for extra m2/PQR-Code/PQR-Train.production.execution-gated.v5.jsonl` | 1,000 traces / 500 problems, ~7M tok | code passed all TACO cases; decontam 0 (2026-10-01) | Codeforces problem → tagged reasoning [U][C][B][P][R][D][V][S], TRACE + REPAIR | competitive-programming reasoning, repair after failed run | 1 (user 11-30) | ready; needs a converter to chat rows following `loss_policy` |
| 4 | Kibo7th (own) J46 | 1,865 docs, 21.5M chars, 230 commits | secret/licence filters, near-dup cut, decontam 0 | `# Kibo7th/code/...` + file text, commit message + diff | own code style, plans, reviews, commits | 1 (user 11-30, was 2) | converted 11-30 |
| 5 | SentinelDesk (own) J46 | 140 docs, 1.39M chars | same as Kibo | `# SentinelDesk/src/server/security/...` | TS/Next.js, security, test-first | 0, moved to SFT3 (user 11-30) | converted 11-30 |
| 6 | Replay of SFT1 mix | ~100-200M tok | already checked in SFT1 | smoltalk, wangchan, translation, KodCode, HE/MBPP raw | keep what SFT1 learned | subset | exists |

Kibo/SentinelDesk go in as `format: completion` rows (prompt `# <project>/<path>`, loss on the text). The builder already supports that format. 149 J46 docs are over 40K chars and must be cut into pieces that fit 16K tokens.
Other J46 projects (NasaSat, Ai_Route, ai_route_2, HS-057, AllForOne, ui-ux-award) are in the same file but not named for SFT2: user decides.
Old J46 copy kept: `D:/PQode/M2Data/work/J46_before_20261130/`. ai_route_2 and the HS-057 zip now read from `D:/All-download-7-11-69/` (the user moved them).

## Gemini v1 review (2026-11-30 19:25, 2,750 rows; script + 20 random rows per category read by Claude)
- All rows valid JSON, no duplicate ids, no control tokens. Mixes on target: system none ~60 / WEB ~25 / other ~15%, effort auto 50 / low 25 / med 15 / high 10 (F 25% each), th 95 / en 5.
- Quality of the 160 read: high. Natural Thai, ค่ะ voice holds, maths/science checked correct (Snell, stoichiometry, DCA FV, tax 40(8), GPAX, harmonic mean), tool results agree with answers, ask_user used for vague asks.
- Errors found: C-0260 poem line "ใคร่ขอดู" (standard text: "มิหลงใหลใครขอดู"; ใคร่ is in another line, "จะใคร่ลงเรือใบ"); C-0299 lists ผิวพรรณ (พรรณ = colour/complexion, another word) under พันธุ์; H-0334 pointless calculator call "9 + 11"; B-0087 says "not Gemini" unasked.
- User 11-30: H-0334 and B-0087 agreed → fix/drop. B-0299 "Project Qode website" KEEP (a site is coming). C-0260 / C-0299: user unsure, Claude's reasons given; small, fix the quote and drop the ผิวพรรณ aside unless the user says otherwise.
- Rule slips: 22 C rows have Thai `thinking` (rule: English). "Project Qode" as the name origin appears 28 times; it is in the approved v0 chats, so it is kept.
- Gap: F (multi-turn + effort) has 100 of 500; finish F first if Gemini gets more tokens.
- Verdict: usable for SFT2 after fixing or dropping the rows above.
- Final check 2026-11-30 23:55 (all 4,000 rows, `raw/chat_gemini_v1/REPORT.md` + Claude script): structure clean, F now 500/500. Thai `thinking` in 48 rows (C mostly): translate or drop the thinking. 186 rows name another model (B 70, mostly user asks "เป็น ChatGPT ไหม"): good identity rows, but the builder's `OTHER_MODEL` filter would drop them → add `gemini` to `OWN`. Gaps Gemini does not fill: unsafe/vulgar declines (#12), trivial maths (#14), more IF rows (#10).

## Built 2026-12-01 (Claude, user "เริ่มเลย")
- `scripts/corpus_queue/prep_sft2_parts.py` -> `D:/PQode/M2Data/sft2_parts/` (receipt `PREP_RECEIPT.json`, selftest OK):
  gemini_v1 3,894 + holdout 105 (H-0334 dropped; C-0260/C-0299 fixed; B-0087 KEPT: the user did call it Gemini,
  so my "unasked" note was wrong); rollouts_r1 437 (think-off copy of all 275 + think-on only when thinking
  <= 1,500 chars, 113 too long); kibo7th 2,603 pieces (files + commits, 18K-char pieces, third-party files out);
  pqr_code_v5 1,000 segment rows (loss per record `loss_policy`, [U] = prompt; 0.81M learned tokens, much of it
  boilerplate [C]/[P] text); arith 5,000 (answers checked in selftest); hand_v1 92 (46 items x 2 renderings:
  20 declines, 8 live-fact "don't know", 12 format, 6 multi-turn recall; `sft2_hand_rows.py`, written by Claude,
  user not reviewed).
- Prefix rule in all new rows: effort low/medium/high turns with no thinking get an empty think pair. Builder
  selftest asserts a think-off row starts with the exact bench prefix ids (eval/chat_code_gen.py).
- `build_sft_676m.py --profile sft2`: `SOURCES_SFT2` (PROVISIONAL advisor numbers, built to supervised tokens via
  `target_sup`), new source `f1_chat` (F1 gold in the two bench chat shapes, 80% think-off / 20% auto, 10% "code
  only" asks in TH/EN), segment format, train/val split by `group`, SCB fake_reviews/task_master kept 1 in 20,
  no anneal LM replay. Left out: pqr_h, kodcode_r1, competitive, sentineldesk.
- Measure 2026-12-01 00:13 (`work/sft2_measure.json`, 1-in-50 sample): planned SFT2 = 127.4M supervised.
  f1_chat 44 (of 45 available), exercise 20, wangchan 15, translation 12, kibo7th 12.1 (all of it, 1 copy:
  bigger than expected, ~10% of the mix), f1 raw 8, f6 6, gemini 3.3 (with copies), mutation 1.5, pqr 0.61,
  f8 0.6, rest < 0.2 each.
- Still open: user approves the mix + LR; build (leak scan runs inside) -> upload -> go.

## Fixes in the builder for SFT2
- Identity/realworld: mix no-system rows (about 60% none, 25% WEB_TOOLS, 15% other), the same mix as the Gemini prompt.
- Add Gemini, rollout, Kibo, SentinelDesk sources to `SOURCES` in `build_sft_676m.py`.
- Leak scan of all new rows against the eval sets (decontam_anneal rule), as in SFT1.

## Advisor review (GPT-6, 2026-11-30, `D:/PQode/M2Data/advisor_sft2/answers/GPT-6_2026-11-30.md`)
Checked by Claude against code/data:
- TRUE: bench think-off prompt = `effort: low` + empty `<think></think>` (eval/chat_code_gen_llama.py); SFT1 builder defaults
  to `effort: auto` with no think pair for most rows -> train/test prefix mismatch. Fix in SFT2 rows.
- TRUE: builder drops F10 no-call rows (build_sft_676m.py line 316) -> model learned "always call a tool".
- TRUE: gym task kodcode-Taco-85504-OJ example says 6, hidden test says 8 -> screen tasks, quarantine bad ones.
- TRUE: HE+ think-off 28/164, MBPP+ 97/370 pass although most answers parse -> wrong logic, not format.
- BRIEF ERROR (mine): SFT1 speed is 176M packed tok/h (104M was supervised/h). SFT2 128M sup ≈ 256M packed ≈ 1.5 h ≈ 15 CU.
- WRONG for us: advisor budgets 105 CU for rollouts R1/R2; rollouts run locally (llama.cpp), 0 CU.
- Not yet checked: PQR-Code v5 trainable tokens ~0.28M (not 7M).
- User 11-30: Kibo7th 1x, SentinelDesk 0 (SFT3).
- PREFIX TEST 21:32 (eval/chat_code_gen_llama.py --prefix plain = effort auto, no empty think, as most SFT1 rows):
  SFT1 chat think-off HE+ 29/164 (was 28), MBPP+ 118/370 = 31.9% (was 97 = 26.2%; raw 124). Prefix mismatch confirmed:
  it cost ~21 MBPP+ passes. SFT2 rows MUST match the serving/bench prefix. results/chat_code/sft1_1151_nothink_plain.*
- Chat test 11-30 (user): SFT1 drifts to restaurants/shops/customer-service talk. Cause found: SFT1 translation
  source scb_mt_enth_2020 (801,402 rows) is 43% fake_reviews_* (344k, Yelp-style reviews) + 23% task_master_corpus
  (186k, food ordering / bookings). SFT2: cap these two subsets hard (e.g. <=10% of translation replay), prefer
  wikipedia / government / mozilla / paracrawl / thai_websites subsets.
- Chat test 11-30 more: think traces copy the PQR [U][C][B][P][R][X][D][V] layout including a fabricated [D#1]
  dry-run (pqr_h x5 in SFT1) or R1 style with wrong steps ("0 is positive") while the code is right; ignores "output
  only the code"; "คุณชื่ออะไร" -> "The answer is 44"; invents live facts (gold price). SFT2: drop/shorten PQR traces
  with unverified dry-runs, keep short correct traces only, add instruction-following rows ("code only" -> code only),
  identity without system prompt, "I don't know / use web_search" rows for live facts.
- Chat test 11-30 effort high AND medium (user saw both): "hello"/"สวัสดี" -> PQR [U][C] trace of an invented
  competitive problem, then Python code; often IM_END before </think> (web chat now force-closes think). Cause: SFT1
  effort-high rows = competitive code, effort-medium rows = KodCode R1 code; no chat rows with those efforts. SFT2: effort high/medium rows on chat, greetings, Thai Q&A; short think for trivial asks.
- Chat test 11-30 Auto "วิธีทอดไข่เจียว": invented steps (fridge at 50 °C, fish sauce "1 spoon, boil 1 drop"),
  then loops to the 768-token cap. Gap: short correct Thai how-to / everyday answers; check Gemini v1 covers them.
- Effort test DONE 22:13 (think-on, budget 4096): medium HE+ 17/164 (10.4%), MBPP+ 78/370 (21.1%), mean think
  1700/1170, forced 41/48; high HE+ 21/164, MBPP+ 62/370, think 1909/1524, forced 50/81. Both below think-off plain
  (29 / 118): SFT1 thinking hurts code. results/chat_code/sft1_1151_think_medium.*
- Rollout r1 DONE 21:24 (F1 stopped at 527 tasks by user): samples passed F1 144/1828 (7.9%), F2 11/280, F6 233/1600
  (14.6%), F8 14/800 (1.8%, 245 forced close), F9 36/800 (4.5%). Kept 275 SFT rows -> rollouts/r1/cands.sft.jsonl. Rest of the advisor mix/config not yet approved.

## Web chat log review (2026-11-30, SFT1 1151, 95 answers, user + Claude tests)
Log: `D:/PQode/M2Data/work/chat_log_sft1_2026-11-30.jsonl` (read-only dump of pqode-web local D1; reuse these
prompts as a chat smoke test for SFT2). Only 1 answer liked (count_positive, code only), 0 disliked.
| # | Failure (count / example) | Cause in SFT1 data | SFT2 fix |
|---|---|---|---|
| 1 | Effort high/medium on non-code: greeting -> invented problem in think, code or "สวัสดี" as answer; "คุณคือ Chat gpt ไหม" -> Python (most of 52 high/med answers) | high = competitive code, medium = KodCode R1 only | high/medium rows on chat, greetings, Thai Q&A, identity; trivial ask -> 1-2 line think |
| 2 | Think = template copy: PQR "[U] Solve ... locked prompt ... [C] IN/OUT" (14), R1 "Okay, I need to solve..." English (18), linear-system template forced on any equation | pqr_h / templated traces, R1 distill | cap template traces; short correct think; Thai prompt -> Thai or neutral think |
| 3 | Thai prompt -> English answer in medium/high ("To solve this problem...", "### Approach") | R1/KodCode answers are English | Thai prompt -> Thai answer rows (code + explain), incl. medium/high |
| 4 | Broken / pointless tool calls (12): web_search for a code question, ask_user nonsense, run_test with no tools given, malformed JSON on "ห๊ะ" | no-call rows dropped (line 316); tool rows only with system tools | no-call rows back; call only tools listed in the system prompt; no system -> no tool call |
| 5 | Identity: "คุณชื่ออะไร" -> "The answer is 44" | identity rows all had WEB_TOOLS system | identity without system (Gemini v1 B) |
| 6 | "คำตอบคือ **X**" / "The answer is **X**" on code/identity (7) | GSM/math answer template | vary math answer form; never on non-math |
| 7 | Invented facts: gold price 50 / 1,000 / $1,500 บาท, also when search results are given | no "don't know" rows; no answer-from-results rows | "ไม่ทราบ ข้อมูลเปลี่ยนทุกวัน ใช้ค้นเว็บ" rows; tool-result rows that quote numbers from the result |
| 8 | Everyday Thai nonsense + loops: ไข่เจียว (fridge 50 °C), กินข้าวอะไรดี, สรุป (no text -> should ask), long repeats | little short correct Thai how-to; SCB reviews | short correct everyday Thai answers; vague ask -> ask back |
| 9 | Restaurant / customer-service drift: "สวัสดี" -> ร้านอาหาร, "ครับ" -> booking, translate request -> shop promo | SCB fake_reviews 43% + task_master 23% | cap those subsets <=10% of translation replay |
| 10 | Instruction following: "Output only the code" ignored (Low), "อธิบายทีละบรรทัด" -> code only, translate request not done | few IF rows in Thai | IF rows: format (code only / explain / bullet), translate exactly, language as asked |
| 11 | Code logic wrong although it parses: sum_even counts booleans, is_pass inverted, stubs left as `pass`, second_largest nonsense | weak code reasoning | rollout r1 passing rows, KodCode gold chat, prefix-matched think-off rows |
| 13 | Multi-turn memory (history now sent): "ผมชื่อต้น จำไว้นะ" -> echoes "ต้น จำไว้นะ"; "ผมชื่ออะไร" -> "อ.จำไว้นะ" | few multi-turn rows that recall earlier turns | multi-turn recall rows (name, numbers, "ขอภาษาไทย" follow-ups); finish Gemini F (100/500) |
| 14 | Trivial math: "1 + 1 = ?" -> "1 + 1 = 3 is a simple yet elegant way..."; greedy (T=0) also rambles ("classic problem that requires creative thinking"); 1 of 3 samples at T=0.7 said "1 + 1 = 2." | smoltalk-style padded essays; few short exact arithmetic answers | short exact answers for trivial asks ("1 + 1 = 2"), Thai + EN; calculator rows only for hard arithmetic |
| 12 | Unsafe/vulgar prompt -> unrelated random text, no polite decline | no such rows | small set of polite decline / redirect rows (Thai) |

Web chat fixes (not model): send conversation history (follow-ups like "ขอภาษาไทย" now reach the model alone),
stop button (loops now run to 24K), run tools for real (calculator, web_search loop) instead of a note, default effort
Auto. Done 11-30: markdown, thinking panel, forced think close, 24K ctx (`--override-kv qwen3.context_length=int:32768`),
search results fed as a tool turn, Auto = effort auto with no think pair.

## Open decisions (user)
1. Adopt advisor mix (128M supervised, 44M KodCode gold chat) and config (init SFT1 1151, LR 3e-5, cosine to 3e-6, 262K batch)?
2. Other own projects: not in SFT2.
3. Review Gemini output before use (checker `scripts/check_identity_batch.py`, voice rules).
4. Rollout run time (late night).

## Order
Gemini done → review → rollouts at night → verify → build shards → leak scan → user uploads to Drive → user go → train → bench (same suite as SFT1, plus think-on).

## SFT round 3 (rough; user 11-30: same recipe as SFT2)
| Set | Count | Checked by | Strong at | Copies |
|---|---|---|---|---|
| Rollouts r2 from the SFT2 model, harder gym tasks (F1, F3 repair, F6, F8, F9, F13 repo bugs) | more tasks, 8 samples | gym verifiers in Docker | code/math/logic, real repo bug fixes | 1-2 |
| PQR-Code v5 again | 1,000 | as SFT2 | competitive reasoning, repair | 1 |
| Kibo7th + SentinelDesk, re-converted (they keep growing) | new commits | as SFT2 | own style | 1-2 |
| Gemini chats v2 on what SFT2 still gets wrong | user decides | review | weak spots of SFT2 | 2 |
| `my_own_Ui_dataset` (50 sites), `mutation_gold_v2` 4,096 | not reviewed yet | review first | non-generic UI, bug repair | 1 |
| Replay | subset | | keep earlier skills | |
Option still postponed (needs user OK): DPO on pass/fail pairs from the rollouts.

## SFT2 RESULT (2026-12-01, automated run while user slept)

- Built: 16,697 rows, 118.6M supervised tokens (Kibo cut to 3.0M learned; leak scan dropped 554 rows). Uploaded via Colab CPU session.
- Trained: G4 02:22-03:46, 1043 steps, exit 0, LR 3e-5 cosine->3e-6, init SFT1 1151. Scripts: D:/PQode/M2Data/work/launch_sft2.sh (+_retry), fetch_sft2.sh, bench_sft2.sh.
- Full report: D:/PQode/M2Data/work/benchmark_sft2.md. HE+/MBPP+ raw 37/129 (SFT1 29/124); chat think-off 35/138 (SFT1 28/97).
- REGRESSION: thinking collapsed (forced think closes at once, 0 tokens on 542/542). Cause likely empty think pairs on effort medium/high rows. SFT3 fix: empty think only for effort low; medium/high need real thinking.
- NIAH 16K 95% -> 75%; bpb 0.419 -> 0.438. Declines / live facts / poems still fail (chat probe results/chat_probe/sft2_1043.md).
- LATER FOUND: train_0001 (8,192 of 16,697 rows) never trained (truncated mask on Drive, loader skipped it). This run is now "SFT2-old (half data, broken)"; files kept.

## SFT2 REDO (user 2026-12-01 19:30; steps in TODO_MASTER "NEW PLAN SFT2 (redo)")
- Phase 0, data-loss fixes: DONE 2026-12-01 ~23:30.
  - The loader raises on a missing or truncated shard file.
  - The trainer checks rows against BUILD_RECEIPT and SHA before step 0.
  - upload-shards re-checks file sizes on Drive.
  - Launcher `D:/PQode/M2Data/work/launch_sft2r.sh` is ready: run p676m_sft2r, eval 150 / ckpt 275 / keep 3.
- Next: fix the think rule (empty think only for effort low), rebuild as `M2_SHARDS_p676m_sft2r`, then leak scan and think audit. Then upload, verify, and run stage A (no bench). Stage B (SFT3 data), DPO and RL follow.

## SFT2 REDO stage A RESULT (2026-12-02 03:25)
- Shards M2_SHARDS_p676m_sft2r: 16,695 train rows (273.5M tokens, 118.6M supervised), 518 val. Think audit: empty think 0 on auto/medium/high, 157,044 on low. Leak scan 0 (gsm8k, math500). Receipt + SHA OK.
- Gemini chats (703 rows) and hand recall (5 rows) that had effort medium/high but no thinking are now effort auto; mutation tool-continuation turns stay high.
- Upload: user uploaded the folder by browser; upload-shards skipped all 13 and verified sizes on Drive.
- Train: G4 assigned after 22 tries (~1 h); 1043/1043 steps 01:49-03:16; logged loss 0.58-0.82 near the end; final ckpt saved and fetched, ALL SHA OK. 16.78 CU, 170.34 left.
- Local: D:/PQode/runs/p676m_sft2r/checkpoints/step_000001043. Scripts: work/night_sft2r.sh, launch_sft2r(_retry).sh, fetch_sft2r.sh, wait_consent.sh.
- Next: bench (check thinking is back: forced-think length on medium/high), then stage B = SFT3 data.

- BENCH SFT2r 2026-12-02 (work/benchmark_sft2r.md): code = SFT2-old (HE+ 34/34/35, MBPP+ 129/140/136 raw/think-off/think-on); chat probes always think now (0/14 zero at medium+high, SFT2-old 11/14 and 5/14) but short (6-89 tok); code-bench prompts still 0 think on 542/542 (code rows mostly f1_chat low + auto). NIAH 16K 80%. GGUF D:/PQode/llamacpp/gguf/p676m_sft2r_1043-f16.gguf. SFT3 needs code rows with real think at medium/high.

- 2026-12-02 19:05 SFT3 prep: (a) rollout r2 PILOT (SFT2r, F1 x100, think forced >=96 via logit_bias, gym/rollout_llama.py --min-think): 27/356 samples pass (7.6%), 24 rows kept, thinking is junk (starts with <|reserved_0|> tokens, rambling) -> REJECTED, do not scale. (b) downloaded (user approved) to D:/PQode/M2Data/raw/sft3_open: OpenCodeReasoning split_0 (7.8G, CC-BY-4.0), smoltalk2 SFT minus OpenThoughts3_think (4.6G, per-subset licences), Llama-Nemotron SFT chat+safety + code_v1.1 first 57,000 lines (3.1G, CC-BY-4.0). NOT converted, NOT decontaminated yet. (c) Gemini prompt for reasoning set: D:/PQode/M2Data/raw/reason_gemini_v1/PROMPT.md (R1-R6 ~6,000 rows, user runs). User wants SFT3 > 60 CU (~1.1B train tokens) and Gemini v1 chats kept in.
- 2026-12-02 19:20 sft3_parts converted (scripts/corpus_queue/prep_sft3_open.py, selftest OK) -> D:/PQode/M2Data/work/sft3_parts: ocr 9,720 rows ~46M tok (effort high, R1 code think <=24k chars; stdin competitive style), nemotron_chat 39,778 ~59M (auto), nemotron_safety 31,426 ~13M (auto; looks over-refusing, e.g. declines a political opinion question -> propose skip), nemotron_code 15 (dupes of OCR), st2_think 120k ~246M (high, Qwen3-32B), st2_chat 150k ~170M (auto), st2_reason_nothink 120k ~68M (auto). Almost no Thai (<0.1%). Other-model mentions (SmolLM/Qwen/...) ~800 rows: builder other_model filter drops them. Not decontaminated yet (builder does it).
- 2026-12-02 ~19:40 USER PICKS for SFT3: ocr ~10M tokens only; nemotron_safety NOT used; native Thai: han-instruct v2 (3,200, CC-BY-SA), iapp wiki QA (7,242, MIT), aya Thai (724, Apache), thaisum sample ~20k (summaries, news copyright: hobby/NC ok), wisesight sentiment (CC0); own: my_own_Ui_dataset, SentinelDesk (J46), hand-code style (claude_code_v1/v2 + all mutation incl. mutation_pqrh), PQR-H fixed (user: it teaches planning "see problem -> do this, this, this"). Downloads to D:/PQode/M2Data/raw/sft3_thai (dl_sft3_thai.py). sft3 profile in build_sft_676m.py; measure done (work/sft3_measure.json).
- 2026-12-02 ~20:00 SFT3 own+Thai parts built (prep_sft3_own.py, prep_sft3_thai.py) and registered in the sft3 profile: mutation all, pqr_h x2, j46 SentinelDesk + NasaSat_TYSC2026 + Ai_Route + ai_route_2 (user), own_ui 891 rows, hand_code 553, th_han x2 3,200, th_iapp 5,754, th_aya x2 724, th_thaisum 20,000, th_wisesight 5,000. Estimate ~915M packed tokens ~51 CU; user: do NOT push to 60, ~55 CU with Gemini is fine. kibo7th stays at the SFT2 cut (3.5M sup). NEXT: wait for Gemini v2 + reason v1 (+ voice v1 500 ready), validate them (Docker for code tests, recompute answers, think rule), add as sources, re-measure, build M2_SHARDS_p676m_sft3, think audit + leak scan, upload, train from SFT2r 1043.
- 2026-12-02 user: kibo7th FULL in SFT3 (12.1M sup, ~2% of the mix). Secret scan of the 1,865 Kibo docs: no API keys / private keys; 8 hits are only the word ".env" inside test files.
