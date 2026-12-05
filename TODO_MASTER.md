# TODO MASTER: every open item, one list (built 2026-10-03)

Sources read for this list:
- `P676M_PLAN.md` (whole file) and `PQ_GYM_PLAN.md`;
- the memory folder;
- every user message since 2026-09-29, from both accounts (they share `~/.claude/projects/...Project-Qode`).

Status: ✅ done · 🟡 partial · ⏳ running · 🔴 not started · 🔒 needs the user's OK, credits or a download.

## User GO 2026-10-04 ~13:00 (picked in AskUserQuestion)
- GO:
  1. convert competitive sets (`raw/lcb_v1`, ~40G);
  2. SWE trajectories → 32K SFT;
  3. SWE-smith-style J29 bug injection;
  4. long-context prep;
  5. think-on/off benchmark harness;
  6. PQR-H very_hard → SFT.
- Downloads landed, all ALL_DONE with 0 FAILED:
  - `raw/lcb_v1`: OCR 9.1G, rStar 18G, TACO 6.7G, codeforces 4.9G, cots 0.9G, LeetCode 0.1G;
  - `raw/swe_v1`: 2.2G;
  - lbpp and bigcodebench → `eval_reserve`.
- HOLD: UltraFeedback voice conversion + generic chat base. It needs Claude tokens; the user said wait.
- **Progress 2026-10-04 evening:**
  - (4) ✅ code done:
    - LC flags restored in `train_pqode.py` (git-reset loss) and `--activation-checkpointing` added;
    - the builder and `chat_pqode.py` restored by replay;
    - 16K dry-run OK (0.501B);
    - speed measured (P676M_PLAN §5: ~200 CU vs 150);
    - 🔴 still to do: build the LC shards, the F11 long-context eval, and the user's choice on the 16K/32K split. 🔒 commit `scripts/`?
  - (6) ✅ very_hard is in SFT (71 train / 9 held) and in gym F1F2 (499 tasks, Docker selfcheck; 062 failed and was dropped).
  - (5) ✅ `eval/chat_code_gen.py` (GPU, think on/off with budget forcing) + `eval/chat_code_score.py` (Docker only). Self-test HE+ 164/164, MBPP+ 370/378 (8 excluded for all models), LCB controls OK.
  - (1) ✅ `competitive_v1_stage1.py` → `competitive_v1_verify.py` (Docker) → `competitive_v1_select.py` → `sft_competitive_v1/`, with think ≤16K and the shortest correct trace per problem.
    - VERIFIED 13,342 problems / 75.6M tokens: cots 2,641 (tested in Docker; 1,457 of 8,135 traces failed), rStar seed 8,348, LeetCode 2,353.
    - UNVERIFIED: OCR 12,568 (127M), cots checker-type 3,237 (29M), rStar synthetic 326k (2.9B; sample heavily).
  - LC shards BUILT:
    - `M2_SHARDS_p676m_lc16k`: 500.4M tokens, 16384 rows, 17 min.
    - `M2_SHARDS_p676m_lc32k`: 949.4M tokens, 18.5 min (code 38.0% / en 34.0% / th 28.0%).
  - `eval/niah.py` built (smoke p138m: 1K 0.9, 2K 0.4).
  - SWE `--clip 4000`: 7,794 fit, 1,641 instances, 45M tokens → `sft_swe_v1_clip4000`.
    - TACO test was dropped as a deny list (we never score on it).
    - Decontam rule: >= 20% of ONE eval item's grams.
  - (2) ✅ `convert_swe_v1.py` → `sft_swe_v1`: only 491 instances fit 32K unclipped (14M tok). A `--clip 4000` variant for tool output is running (~4.7x more).
  - (3) 🔴 APPROVED by the user 19:15 ("will definitely do"). J29 is not runnable, so:
    - download ~30-50 small Python repos with tests at the SWE-rebench commits;
    - pip-install deps at image build only;
    - inject bugs (FAIL_TO_PASS / PASS_TO_PASS) → agent tasks + SFT/RL.
    - 🟡 STARTED 2026-10-04. Pipeline is `scripts/corpus_queue/smith_v1_{fetch,env,bugs}.py`:
      - fetch: 43 repos, 38 MB of tarballs → `raw/swe_smith_v1/` + manifest.json (7 dropped: too big or network-heavy tests).
      - env (Docker): a py3.12 venv per repo under `work/swe_smith_v1/venvs`; install is the only step with network; baseline = tests passing twice, network none.
      - bugs (Docker, network none): edits at AST positions (op/compare/bool flip, const ±1, invert if, drop/swap stmts, swap if/else, swap args), plus same-file pairs → `work/swe_smith_v1/tasks/<repo>.jsonl`.
      - Leftover junk from a race in the first install run: `work/swe_smith_v1/src/_tmp/` (user may delete).
      - 2026-10-09: env + baseline OK for 36/43 repos.
        - Dropped: filters, humanize, pika, anyio, ec2-metadata, cherry-picker (collection/fixture errors).
        - Fixes that got the others working: the pinned pytest, `--continue-on-collection-errors`, test-file targets from the table, and `SETUPTOOLS_SCM_PRETEND_VERSION`.
        - faker (368s) and pydicom (403s) are skipped: their suites are too slow for 250 tries.
        - Smoke on sqlvalidator: 17/30 tries kept, ~11s per try.
      - RUNNING as detached containers (not --rm):
        - `smith_bugs1`: 22 repos, log `work/swe_smith_v1/bugs1.log`;
        - `smith_bugs2`: 13 repos, log `bugs2.log`.
        - Resumable: the tried list is in `tasks/<key>.tried.jsonl`.
      - 2026-10-10: `smith_bugs1` BUGS_DONE; `smith_bugs2` still running (restarted with `docker start` after Docker went down; resume works).
      - ✅ `gym/convert_smith.py` → `gym_v1/F13_smith_v1.jsonl` + `.report.json`. One bug becomes 3 shapes:
        - swe_func_repair (0.4): the buggy function(s) + failing tests → the fixed function(s);
        - swe_file_repair (0.6): the whole file, ≤400 lines;
        - swe_repo_agent (0.85): issue text only, the agent works in the repo;
        - +0.1 for 2-bug combos.
        - Split by REPO: the first 3 by sha1 rank → private_eval, the next 2 → val.
        - Drops:
          - tests that fail in ≥90% of a repo's bugs (model_bakery file-field tests, a worker-state artifact);
          - bugs inside test files (yapftests);
          - any bug where the offline swap check fails (reference → clean file, buggy funcs → buggy file).
        - Snapshot of the first partial run: 9,816 tasks (4,174 bugs).
      - ✅ `gym/repo_verifier.py` (Docker only), verifier `repo_func_patch`:
        - takes a clean copy of the tarball tree + bug_edits;
        - swaps the answer's defs in by name, class and def_index;
        - PYTHONPATH points at the copy;
        - then F2P+P2P must all PASS.
        - Bugs fixed during its self-check:
          - offsets were computed on `\n` text (CRLF);
          - indented methods needed dedent;
          - nested defs now resolve to their outer def;
          - pure-delete lines;
          - ```` fences;
          - @overload, via def_index;
          - defs under if/try.
        - Self-check: `docker run ... python -u /code/gym/repo_verifier.py --per-repo 3` → `work/swe_smith_v1/verify/selfcheck.json`.
      - ✅ 2026-10-12 FINAL. All bugs done.
        - Self-check: 101/102.
        - aiosmtpd `--validate-repo`: 69/73; 4 → `verify/drop.json`.
        - **10,249 tasks from 4,360 bugs:**
          - train: func 3,835 / file 1,279 / agent 3,835;
          - val: 344 / 82 / 344;
          - private_eval: 181 / 168 / 181.
        - Dropped: in test files 130, func >150 lines 137, swap check 11, env-fail-only 41.
      - NEXT (not started):
        - an agent harness for swe_repo_agent;
        - SFT rows (diagnosis + fix) from func_repair.
  - User 19:15: long context KEEPS 16K 0.5B + 32K 0.95B (~200 CU). Code committed (c676f13).
  - Competitive SFT = verified (full weight) + OCR + cots-unverified + ~100M rStar-syn sample (lower weight): "whatever makes the model smartest". SWE = clip4000.
    - ✅ Merged into `build_sft_v1` (row `weight` 1.0/0.5, SWE `system`). sft_v1 now has:
      - train 57,166 / held 2,257 rows;
      - 423M tokens, 351M trained;
      - rStar-syn 98M, OCR 134M, SWE 1,535 rows / 44M;
      - CJK rows dropped (rStar 486, SWE 44).

## A. Running right now (2026-10-04 ~11:45)
- ✅ **PQR-H very_hard 80/80 + 80 repair twins.**
  - Built by the 2nd account (001-070), by me in Docker (071-075), and by an Opus agent (076-080).
  - The Docker validator over 160 files: all execute. The author/effort errors are expected. [B] bounds are not in O() form for 061, 067, 068, 071 and 075; fix these in a fixed copy.
  - ✅ 2026-10-04: very_hard → SFT + gym (see Progress above). Mutation: hard/very_hard are not in mutate_pqrh TIERS either (easy+medium only).
- ⏳ **realworld warmth pass 2** (Sonnet, `patches_08_warmth2.py`) in `work/realworld_v1_voicefix/`. Re-run `apply.py`, the Docker validate, and `build_sft_v1`.
- ⏳ **Disk audit** `work/disk_audit.sh` → `disk_audit.txt` (restarted 10:57). Then give the user a list of unused D: paths; the `extracted/J14_old_*` folders are candidates. Never delete.
- **Proof run DONE** (`work/proof/eval.jsonl`), on bugspot /172 (chance 25%):

  | arm | bugspot |
  |---|---|
  | base | 52.9% |
  | A (replay) | 54.1% |
  | B (anneal mix) | 47.7% |
  | C2 (B + SFT) | **58.1%** |

  - HE+, MBPP+ and LCB are ~0 for every arm (1-2 passes, i.e. noise).
  - bpb rose for every arm; this is the LR-restart effect.
  - Conclusion: SFT and repair data help bug-spotting (C2 is +18 items over B). 138M cannot write runnable code.

## A2. Data scale-up, 2026-10-04 (the user said GO) — mostly DONE
- ✅ **J43 `sss_code`:** 14,640 docs, ~40M tok, decontam 'sss'. Registered (`corpus_mix_v2` `sss_code`, tier 4, anneal 0.04).
- ✅ **Doctest gym** `gym_v1/F1F3_doctest.jsonl`: F1 1,359 + F3 2,289, re-run 02:15 with the side-effect filter.
- ✅ **KodCode gym** `gym_v1/F1_kodcode.jsonl`: 441,003 tasks.
  - Splits: train 397,300; F1 mbpp-shape 251k, F1 HE-shape 150k, F2 LCB-shape 39.6k.
  - Every reference was verified, part on Windows (179k) and the rest in the Docker sandbox (284k).
  - Dropped: 34k failed runs, 8.8k overlap with benchmarks, 220 BLOCKED (dangerous).
  - **INCIDENT:** a task ran `shutdown /r`. See memory `feedback-sandbox-executed-code`.
- ✅ **KodCode SFT pool** `sft_kodcode/` (`gym/convert_kodcode_sft.py`, train-split questions only): R1 125,991 with thinking ≤12k chars; 4o 224,218. Not in `sft_v1`.
- ✅ **exercise_v2 → `sft_exercise_v2/`** (`gym/convert_exercise_v2.py`): oci 400k / sc2 50k / opc edu 117k / pkg 170k / mceval 36k.
  - It then becomes **J44 `code_exercise`** (`convert_exercise_anneal.py`): 773k docs, 1.5B chars, decontam 'exercise' (92 flagged).
  - Tiers: oci and edu = 4; sc2, pkg and mceval = 3.
  - Registered at anneal weight 0.06.
- ✅ **Anneal** = 1.1B tokens. J43 and J44 are ADDED on top; the user said not to cut the others, and the builder renormalizes.
- ✅ **Hand code v2** pipeline done.
  - 2026-10-12: rerun because 2 files changed after the first run. It now runs in Docker: `work/handcode_v2_docker/run.sh` + `steps34.sh`.
  - check: 150/150.
  - mutation: 1,871 items (held 205).
  - J41: 545 docs. J42: 4,982 docs.
  - decontam: 16 flagged.
  - ⚠️ build_sft_v1 NOT rerun (user: tomorrow). sft_v1 is still the old build.
- ✅ **ext1** = 13 web-AI files (fixed) + 10 teacher "Golden" files, in `work/ext_code_v1/python`.
  - Mutation: 242 items.
  - CVRP solver repo: 35 files as J41 docs.
  - Pipeline: `work/ext1_golden3.sh`.
- ✅ **Identity v1:** 500 chats (batches 06-10 by Sonnet). Total 600 with v0.
- ✅ **realworld 1-500 voice fix:** 98 chats patched (voice, Thai in thinking, telegraphic text, wrong language, emoji, the 0356 fact fix + truncate, dedent of 22). `build_sft_v1` prefers `fixed.jsonl`.
- **sft_v1 now:** 16,018 train / 1,361 held, 28.9M tokens.

## B. PQ-Gym (plan: PQ_GYM_PLAN.md)
- ✅ **Step 1 schema and verifiers.** `pqode/gym/schema.py` and `pqode/gym/verifiers.py` (py_tests, stdio_tests, exec_match, multi_lang, plus reward profiles).
- ✅ **Converted the existing data** (`gym/convert_existing.py` → `D:/PQode/M2Data/gym_v1/`). Every reference passes its own verifier.

  | set | train | private_eval |
  |---|---|---|
  | F1 PQR-H | 291 | 24 |
  | F2 PQR-H stdin | 93 | 12 |
  | F1 function_tests | 311 | 20 |
  | F3 repair pqrh | 1,791 | 178 |
  | F3 repair hand code | 3,074 | 412 |

- 🟡 **Not converted yet:**
  - old PQR 1,000 (its tests must come from TACO on F:);
  - Linewise practice (needs its graded tests);
  - mutation 4,096 (repo-level, so SFT only).
- ✅ **F4 exec-predict (CRUX-O/I).** Built from FUNCTION_EOS: 949 functions, 7,484 tasks (train 6,744 / val 420 / private_eval 320); 25% of the chat items are Thai.
  - Later: also build F4 items from hand code and Linewise.
- 🔴 **F5 MultiPL-E shape:** signature + doc → body in C++/Java/JS/Rust/C#.
- ✅ **Verifiers added** (2026-10-03): math_answer, logic_exact, if_constraints (21 kinds), tool_call.
  - Unit tests: `tests/test_gym_verifiers.py`, 5/5.
- ⏳ **F8 logic** (`gym/gen_f8_logic.py`): zebra, ordering, knights. 6k each, every puzzle has exactly one solution, TH 30%.
- ✅ **F9 IFEval-style** (`gym/gen_f9_if.py`): 12,000 tasks (train 10,925 / val 502 / private 573).
  - There is no gold answer; a teacher writes answers later, and only those that pass the verifier are kept.
- 🟡 **F10 tool** (`gym/gen_f10_tool.py`): 2,980 tasks: calculator 1,500, none 1,267, ask_user 115, web_search 98.
  - The search and ask_user template banks are too small. A teacher should write a few hundred more.
- ✅ **F6 math** (`gym/gen_f6_math.py`): generated 100,000, plus open 197,445 (gsm8k 100,424 / math500 97,021).
  - 2,920 dropped: nested-brace boxed answers.
  - ALL are train (the same items are anneal J34/J36). **A private F6 eval needs a fresh generator seed.**
- 🔴 **F11 long context** (NIAH, variable tracking, at 4K-32K).
- 🔴🔒 **F7 MCQ** from our documents (credits).
- 🔴 **Semantic decontam** (embedding check), needed for F6/F7.
- 🟡 **HF Qwen3 export + vLLM parity test** (rollout engine).
  - The export is done: `scripts/export_hf_qwen3.py --check`. p138m parity is max|diff| 2.9e-5 with argmax 75/75.
  - ✅ vLLM 0.30.0 is installed in WSL (`~/vllm-env2`), and greedy parity with HF is 4/4 identical. How to run it: the docstring of `scripts/vllm_parity.py`.
  - Next: the RFT rollout loop (PQ-Gym task → vLLM k samples → verifiers → keep passing ones).
- 🔴 **RFT and GRPO loop.** First check the share of tasks with 0<p<1 after SFT.
- ⏸ F12 Terminal / F13 SWE: deferred by the user.
- 🔴 **SWE-smith-style repo bug injection (user agreed 2026-10-04):**
  - inject bugs into the J29 repos that have their own test suites;
  - keep only the injections where the repo's tests go FAIL_TO_PASS / PASS_TO_PASS;
  - all of it runs in the Docker `pqode-sandbox` with network none;
  - use the result for SFT repair + RL reward.
  - This replaces downloading the SWE-smith images (~295GB, which doesn't fit on D:).
- 🔴 **Benchmarks WITH thinking (user 2026-10-04):** the proof runs scored with no think. Next time, let the model emit `<think>` (budget ~2-8K tokens) and report think-on and think-off side by side.

## C. Post-train data
- ✅ `sft_v1` merge (`build_sft_v1.py`): 13,798 rows, 6.5M trained tokens.
  - Held keys are aligned with the mutation sets.
  - Linewise is in; function EOS is kept at 1 in 4.
- 🟡 **realworld:** 1,000/1,000 written; the 2nd account wrote 501-1000 (in `work.jsonl` on 2026-10-04).
  - 2026-10-12: `validate.py` in Docker on all 1,000 found 0 problems.
  - Row 914 has `zone=入口` in a user log on purpose; build_sft_v1's CJK filter drops it.
  - 501-1000 got NO voice/language pass yet (Sonnet tokens; waits for the user).
  - 501-1000 will be written by the user's **2nd account** per `raw/realworld_v1/501-1000plan.md` (user, 2026-10-04).
  - When it lands: Docker validate, a scan for ครับ / Thai in thinking / telegraphic text, then sft_v1.
- ✅ **Identity / voice:** v0 100 + v1 500.
- ✅ **SFT round 1 TRAINED + BENCHED 2026-11-30**: HE+ 29/164, MBPP+ 124/370 (raw, full sets); report `D:/PQode/M2Data/work/benchmark_sft1_1151.md`. Ckpt `D:/PQode/runs/p676m_sft1/checkpoints/step_000001151`, GGUF `D:/PQode/llamacpp/gguf/p676m_sft1_1151-f16.gguf`.
- 🟡 **Gemini Thai chats v1 (user runs):** 4,000 chats, prompt `prompts/gemini_chat_v1_prompt.md` → `D:/PQode/M2Data/raw/chat_gemini_v1/`. Review before SFT 2.
- ✅ **Advisor review before SFT2:** GPT-6 answer `D:/PQode/M2Data/advisor_sft2/answers/GPT-6_2026-11-30.md`, checked by Claude (verdicts in SFT2_PLAN.md). 🟡 User still to approve its mix/config.
- ✅ **Rollouts r1 DONE 21:24** (F1 stopped at 527 by user): 275 SFT rows in `rollouts/r1/cands.sft.jsonl`.
- ✅ **Prefix test:** SFT1 chat think-off with training prefix MBPP+ 118/370 (was 97). 🟡 **Effort test (think-on medium)** running, `work/bench_effort_test.sh`.
- 🟡 **Web chat on SFT1** (pqode-web /th/chat, llama-chat.exe :8081): chat format, think panel, markdown, tool display, restore on reload, copy/like/dislike (messages.feedback). Open: feed web-search results to the model; fix header text "13,887 base" + ctx 4,096.
- 🟡 **SFT round 2 plan: `pqode/SFT2_PLAN.md`** (full mix, open decisions, SFT3 sketch). Kibo7th + SentinelDesk CONVERTED 2026-11-30 19:05 into J46 (3,282 docs, 38.1M chars; Kibo 21.5M, SentinelDesk 1.39M; decontam 0; old copy `work/J46_before_20261130/`).
- 🟡 **SFT round 2 mix, user 2026-11-30:** Gemini chats v1 repeat 2 (after review); Kibo7th (now 245 commits, was 120) re-convert then add 2 copies as `format: completion` rows (prompt = `# Kibo7th/<path>`, builder already supports it; long docs must be chunked to fit 16K); firebase_CRUD_BestPractice (SentinelDesk, Master T, Next16/Firestore security app, Phase 1 only: src 120K + tests 166K + docs 60K + Plan/DESIGN 81K chars ≈ 0.15M tok) = good quality, small → add to `convert_own_projects.py` skipping node_modules/reports/test-results/.env.local, re-read it at SFT2 build time (it grows daily).
- 🟡 **Rollouts for SFT round 2 (approved 2026-11-30):** SFT1 via llama.cpp, 4-8 think-on samples per gym task, verify in Docker / answer match, keep passing (mid pass rate first).
- ✅ (history) **SFT round 1 for 676M (2026-11-02):** `scripts/corpus_queue/build_sft_676m.py` assembles the chat base (smoltalk, WangchanThaiInstruct, scb-mt), the own sets with review fixes, and raw HE+/MBPP+ rows (`gym/raw_shapes.py`). Full shards built 22:14 and scanned (0 leak hits), uploaded by the user (Drive location not recorded yet), training not started, LR not chosen. Status and next steps: `P676M_PLAN.md`, section "State 2026-11-02".
- 🔴 **Own data not in SFT round 1 and not reviewed:** `my_own_Ui_dataset`, PQR-Code 1,000 traces, `mutation_gold_v2` 4,096.
- 🔴 **OCI quality check:** one sampled row has a wrong expected output; the error rate is unknown.
- 🔴 **Website + serving:** call the model PQode-555M; send the builder's `WEB_TOOLS` system text; calculator must accept comma-separated expressions.
- 🟡 **DPO data:** UltraFeedback binarized was DOWNLOADED (`raw/dpo_v1/ultrafeedback_binarized`, MIT, train 61,135 / test 2,000 pairs).
  - To do (user idea): restyle the chosen answers into the PQode voice and/or translate part into Thai, and improve them.
  - Decontam the prompts (TruthfulQA and FLAN are inside).
  - Later: on-policy pairs from PQ-Gym (676M samples, pass vs fail).
- 🟡 **Competitive-programming SFT/RL sources (Qwen deep research, user OK 2026-10-04):** downloading by `work/download_lcb_v1.py` into `raw/lcb_v1/`:
  - OpenCodeReasoning;
  - rStar-Coder (sft + rl problems; the testcases are skipped);
  - open-r1/codeforces (data + verifiable);
  - codeforces-cots (py, decontaminated);
  - TACO;
  - LeetCodeDataset.
  BigCodeBench + LBPP go to `eval_reserve/code_benchmarks/` (eval only).
  - To do: decontam against HE+/MBPP+/LCB, date-filter against the LCB windows, test splits are eval only.
  - **Thinking-length rule (user agreed):** keep thinking. Cap traces ~16K tokens, prefer the shortest correct trace per problem, mix short and long, keep long traces for hard problems. Less thinking = less smart.
- 🟡 **SWE trajectories (text only):** `nebius/SWE-rebench-openhands-trajectories` (Qwen3-Coder, cc-by-4.0) + `nebius/SWE-rebench` tasks → `raw/swe_v1/` (`work/download_swe_v1.py`). For SFT at 32K. Check their repos against SWE-bench test repos.
- 🔴🔒 **About 10k Claude-written Thai chats with `<think>`** (translation-heavy, M.4-6 tutoring, coding in Thai). Credits.
- 🔴 **Candidate-debate training data** (critic, judge, verifier, budget k 1-6 from GRPO pass rates). Comes after RL.
- 🔴 **Thai coding benchmark.** "Thai coding 175" never existed. Write a new held-only set with tests (credits?).
- ⏳ **Scale exercise-shaped data to 100M+ tokens.** The user said GO on 2026-10-04. They will make the anneal and post-train bigger without worrying about CU, and want about 20M more tokens of SSS raw code.
  - A Sonnet agent is researching sources → `work/research/s_tier_code_sources.md`.
  - Prompts for Perplexity and web AI: `prompts/external_ai_prompts.md`.
  - B. RFT from PQ-Gym (needs the HF/vLLM export; 676M).
  - C. KodCode / OSS-Instruct: licence and size check first, then ask before downloading.
  - A. Anneal share of exercise rows from 1.4% to 10-15% once there is supply.
  - Details: memory `pqode-exercise-data-scale.md`.
- 🟡 **function_tests_v1:** 331 items, of which only 22 are doctest-trusted. Better used as F4 than as F1.

## D. Pretrain / corpus (676M)
- ✅ `M2_SHARDS_p676m_4k_v2` built (14.57B).
- 🟡 **Anneal `p676m_anneal`:** the dry run passed (1.001B). **Not built: waits for the user's OK.**
  - Before building:
    - re-extract J14 (Linewise fixes);
    - register about_pqode (24 docs);
    - switch Wikipedia to 2026 (J39 EN done; J40 TH must never be trained on);
    - finish the wiki2026 decontam;
    - add the new J41/J42.
- ✅ **J37 DeepMind worked solutions:** 60,000 docs (17 MB). 25 lcm items disagreed with DeepMind's answer and were dropped. The anneal decontam was re-run.
- ✅ **J14 re-extracted** with the fixed Linewise (13 docs changed).
  - The old copy is in `extracted/J14_old_2026-10-03`.
  - The source overlay is `work/raw_overlay/` (raw stays untouched).
  - j14 decontam: 14 flagged (LCB 8, MBPP+ 6) → `j14.deny.h64`.
- ✅ **J41 hand_code and J42 mutation_repair** are registered in `corpus_mix_v2.yaml`; anneal weights are 0.0016 / 0.012, taken from english_web.
  - Resize them when hand code v2 lands.
- ⚠️ **The anneal waits for the teacher-written sets:** realworld, PQR-H very_hard, hand code v2. Build once, after they land.
  - 2026-10-24: very_hard ✅ and hand code v2 ✅ (pipeline done). realworld 501–1000 voice pass still open.
  - Prompts for the 2nd account: `raw/handoff_other_account/PROMPT_REALWORLD_VOICE_501_1000.md`, `PROMPT_HANDCODE_V2_REVIEW.md` (optional polish).
- 🟡 **User's own projects → anneal (user asked 2026-10-24).** Not converted yet. Own text after skipping vendored dirs (before dedupe):
  - `~/Downloads/NasaSat_TYSC2026` 27 MB (many duplicate copies: AFTER/BEFORE/backup/drive-download; 443 .h likely vendored ESP32/Arduino libs).
  - `~/3D Objects/Kibo7th` 27 MB (11 MB csv data; cpp may include Astrobee/organizer code; many AI-written plan/review md).
  - `Downloads/Ai_Route` 5 MB, `Downloads/ai_route_2` 12 MB (mostly json/csv data), `Downloads/HS-057-…zip` 0.7 MB.
  - `Downloads/AllForOne/{video 0.7, japan-demo 0.1, chudthai 1.6} MB` — chudthai has `app/.env.local`: EXCLUDE.
  - Converter needs: dedupe by content hash, drop binaries, secret scan, decontam, tag `own`.
  - User decision 2026-10-24 (ticked every option):
    - **Kibo7th = top tier (S+)**, the user's best-funded project: its PLAN / REVIEW / AUDIT / refactor-plan docs and its code. AI-written docs are IN.
    - **Ai_Route / ai_route_2 won a national championship**: include.
    - Third-party code that came along: IN only after a license check; copyleft stays OUT (standing rule).
    - csv/json data: IN as small samples, not whole dumps.
    - **NasaSat: use `AFTER/` only** (3rd in the country; the user rates its code above the winner). AFTER = 16 MB own text, still has duplicate copies inside (TYSC vs ดาวเทียม/drive-download): dedupe by hash.
    - **Kibo7th git history is IN:** `Kibo7th/code/.git`, 94 non-merge commits by MASTER-T, ~5 MB of patch text, detailed messages (review id → fix). `code-wt/*` are worktrees of the same repo: read it once. Render as commit message + diff docs.
- 🔴 **Long-context 16K/32K stage data** (repo-level code 35 / EN books 25 / TH PDF + law 25 / replay 15). Measure 16K/32K tok/s first.
- 🔴 **4070 smoke test** of the full 676M pipeline (MTP, FIM, specials, checkpoint, resume) before any A100 CU.
- 🔴 **Checkpoint per stage:** base-pretrain, base-annealed, 1.0-SFT/RFT/RL/final, 1.1-…
- 🟡 **LR:** the 8-layer proxy says 1e-3. The 16-layer deep check was cancelled by the user.
- 🔒 **CU:** about 10 left. Pretrain needs about 840 CU, post-train about 390.

## E. Evaluation
- ✅ Progress suite and baselines: 5 models, full code (HE+ 164 / MBPP+ 378 / LCB-easy 43 / bugspot 172).
- ⏸ (2026-10-04: the user said do not run it for now; the queued script `work/eval_code_full_eosfix.sh` was cancelled) **Re-score the 5 HF code baselines.** They were scored before the 2026-10-03 EOS-stop fix in `greedy_complete`.
- 🔴 **Eval adapters:** CRUXEval (downloaded), MultiPL-E (downloaded), and our own private_eval split from gym_v1.
- 🔒 **Downloads still to ask for:** IFEval, RULER, FLORES, BFCL, LongBench, ThaiExam extras (MATH-500 is already on disk).
- ⏸ **Math bench (user stopped it 2026-11-02):** `scripts/eval_math.py` is ready, no full score exists. Quote math only on items not flagged in `work/math/leak_trace.json`.
- 🔴 **Candidate-system eval:** pass@1 vs best@k vs oracle, on HE+ and GSM8K.
- 🔴 **Speed eval:** tok/s, MTP/n-gram speedup, VRAM at 32K.

## F. Serving / web
- 🔴 **Website content** is stale (MLA, MTP-6, old checkpoint): fix home/architecture/tools/benchmarks.
- 🔴 **Chat UI:** think timeline, tool cards, candidate split animation, collapsible.
- 🔴 **Serving:**
  - MTP draft head in `serving/speculative.py`;
  - candidate budget step;
  - Cloudflare tunnel (needs the user's OK).

## G. Housekeeping (the user deletes)
- KodCode junk:
  - Run `work/quarantine_kodcode_junk.ps1`, which MOVES 1,937 items from `pqode/` into `quarantine/kodcode_junk`.
  - Delete `~/AppData/Roaming/Python/Python312/site-packages/usercustomize.py`.
  - Check `~/.netrc` (fake creds), `~/.pythonstartup` and `~/mock_directory`.
  - Delete `pqode/test1.txt`, `test2.txt`, `testfile.txt` and `event_log.txt`.
- `pqode/README.md` was lost and not restored (unknown case). `pqode/data/` was wiped; it held old M1 ignored data.
- 7 stray `.whl` files in `D:/PQode/M2Data/`.
- `work/proof/C` is a blocker file; it can be removed after the proof run.
- `D:/PQode/CLEANUP_LIST_2026-10-02.md`.

## NEXT after SFT2 (added 2026-12-01; user picks order: harness first or SFT3 data first)

- Failure log: pqode/FAILURES.md (add a line on every mistake).
- Gemini data prompts (2026-12-01, user runs them): chat v2 ~14k rows (11 chat cats A2-K2 + 5 think cats T1-T5 <=5k) -> D:/PQode/M2Data/raw/chat_gemini_v2/PROMPT.md ; B2 refusals = 500 serious-only, polite + tiny humour, REPEAT 2x in the SFT3 mix; J2 1000; H2 900 (user 2026-12-01); voice 500 rows (V1-V10) -> D:/PQode/M2Data/raw/voice_gemini_v1/PROMPT.md . After: verify T1/T2/T5 tests in Docker, recompute T3/T4 answers, check think rule, then add to SFT3 mix.

### NEW PLAN "SFT2 (redo)": FINAL user decision 2026-12-01 ~19:30. This REPLACES the init choice below.
Main reference: Gemini report `D:/Moved/3D Objects/Project Qode/report.md` (sections 1.1 P1-P7, 2 data, 3 recipe, 4 DPO/RL,
5 eval, 6 quick wins, 7 action list + CU ledger). Verified so far: P1 shard drop and P4 LCB main()/input counts. Check every
other claim before acting on it.
User's own words: "เริ่ม train จาก SFT1 แต่ train corpus SFT2 ต่อ (เหมือนเดิม ด้วยข้อมูลที่ครบ) จากนั้นไม่ต้อง bench แล้วไป
train SFT3 ทันที ต่อด้วย DPO, RL บน colab หลังผ่าน pass@8 ... รวบไปเลยเป็น SFT2 แทน". Budget: 70-100+ CU OK (187.12 left).
Naming: the whole chain is the new "SFT2". The old run p676m_sft2 step 1043 = "SFT2-old (half data, broken)": keep its files and do not delete them.
Steps in order:
0. [x] FIX DATA-LOSS BUGS FIRST (0 CU, report 3.2). DONE 2026-12-01 ~23:30:
   - [x] `train/shards.py`: Shard checks exact .bin/.mask.bin byte sizes and raises `ShardTruncated`
     (missing or wrong size); `from_dir` skips only JSON that is not a shard header and never a real shard.
   - [x] `check_receipt_and_hashes()` (shards.py) called by `scripts/train_pqode.py` on train AND val before step 0:
     rows == BUILD_RECEIPT train_rows/val_rows, then SHA of every shard. Runs in --preflight-only too.
     Checked on the real shards: sft1 73,710/740, sft2 16,697/518, all SHA OK.
   - [x] `scripts/colab/p676m.sh upload-shards`: after flush, remount and compare every file's size on Drive
     with local; prints UPLOAD_VERIFIED or exits 1 with UPLOAD_VERIFY_FAILED. SHA on Drive is not hashed
     (slow over the mount); the training VM re-hashes its copy from Drive before step 0 instead.
   - [x] `PQODE_KEEP_LAST` in p676m_remote.py (default 2, as before).
   - [x] Real intervals in the new launcher `D:/PQode/M2Data/work/launch_sft2r.sh`: EVAL_EVERY 150, CKPT_STEPS 275,
     KEEP_LAST 3, run id p676m_sft2r (new, so --resume latest cannot pick up SFT2-old), shards M2_SHARDS_p676m_sft2r.
   - [ ] grad-accum token weighting (report 3.2 item 4): NOT done, it changes the loss weighting against SFT1/SFT2-old;
     user decides.
   - [x] Test `test_truncated_or_missing_shard_files_raise_not_skip` (tests/test_m2_data_pipeline.py). 57/57 pass in the
     shard/loader/ckpt tests; the full suite has 673 passed. Failing (unrelated, pre-existing): M17 tests (data removed 11-07),
     and 3 test modules import scripts that are gone.
1. [x] Stage A = SFT2 redo: init SFT1 1151, the SAME SFT2 shards (M2_SHARDS_p676m_sft2, all 3 files), same recipe
   (LR 3e-5 cosine->3e-6, warmup 32, 262,144 tok/update, 16K, 1043 steps = 1.0 epoch).
   Re-upload train_0001 and verify the SHA on Drive. User: NO bench after this stage.
   USER DECIDED 2026-12-01: FIX THE THINK RULE IN THE SFT2 DATA BEFORE STAGE A (report P2).
   - [x] prep_sft2_parts.py empty_think(): an empty `<think></think>` ONLY when effort == low. A medium/high turn without
     thinking becomes effort auto (no think pair) or is dropped. Check that build_sft_676m.py f1_chat follows the same rule.
   - [x] Rebuild the SFT2 shards (new dir, e.g. M2_SHARDS_p676m_sft2r) and rerun the leak scan.
   - [x] Audit the shards: 0% empty think on medium/high, 100% empty on low (count token 15 followed directly by 16).
   - [x] Fix STEPS from the new BUILD_RECEIPT. Upload, check the Drive SHA, then train stage A.
   - DONE 2026-12-02 03:25: sft2r built (16,695 train / 518 val rows, 273.5M tok, 118.6M supervised), think audit OK (0 empty outside low), leak 0, receipt+SHA OK; user uploaded to Drive, upload-shards verified 13/13 sizes; G4 after 22 tries (01:46); trained 1043/1043 01:49-03:16, last logged loss 0.58-0.82, ~57k tok/s; final ckpt fetched to D:/PQode/runs/p676m_sft2r/checkpoints/step_000001043, ALL SHA OK; no Colab session left; CU 187.12 -> 170.34 (16.78). Logs: work/sft2r_night.log, colab_sft2r.log. NOT benched yet.
   - BENCH SFT2r 2026-12-02 (work/benchmark_sft2r.md): code = SFT2-old (HE+ 34/34/35, MBPP+ 129/140/136 raw/think-off/think-on); chat probes always think now (0/14 zero at medium+high, SFT2-old 11/14 and 5/14) but short (6-89 tok); code-bench prompts still 0 think on 542/542 (code rows mostly f1_chat low + auto). NIAH 16K 80%. GGUF D:/PQode/llamacpp/gguf/p676m_sft2r_1043-f16.gguf. SFT3 needs code rows with real think at medium/high.
$L
2. [ ] Stage B = SFT3 data on top of stage A, straight away.
   Data:
   - mix ~50% code/math WITH real thinking, ~40% Thai-EN chat, ~10% refusals/format/IF/long;
   - empty think ONLY for effort low; medium/high need real thinking;
   - trivial chats on medium/high too;
   - stdio main() rows: call main / read input (report P4);
   - long rows 8-16K + a few 24K in a short separate 32K tail (report 3.3);
   - anneal replay for NIAH;
   - non-tool system prompts (report 2.3B);
   - Gemini: plain chat 10k-20k OK; hard think rows (code/math/logic, good quality, no loops) at most 5k; total up to ~20k
     (report 2.4 has an allocation for 5k; scale it);
   - own Codeforces-style R1 traces: 2-3K think tokens for hard, 500-1.5K for easy;
   - no Alibaba teachers (exclude rstar_*, swe_v1 per report 6.2);
   - 1.0 epoch, keep checkpoints, validation on.
3. [ ] DPO on Colab after stage B (report 4.1: on-policy pairs from the local 4070, ~20K pairs, LR 5e-7..1e-6, beta 0.1,
   NLL anchor; ~10-14 CU). Targets: loops, refusals, live facts, strict format.
4. [ ] RL (Dr.GRPO, code tests/PQ-Gym) on Colab ONLY IF the local pass@8 gate passes: >=25% of prompts with 0<p<1 and
   pass@8 - pass@1 >= +10 pts (report 4.3, 6.2; ~45-60 CU).
5. [ ] Bench at the end (full suite + compare models, report 5) and ship to web (report P11).
Quick wins with no training (report 6.1), do any time:
- web route.ts: DRY sampling (dry_multiplier 0.8), mode-aware presets, n_predict cap, stop <|im_start|>, detect a <think> leak in Auto;
- no persona system prompt on SFT2;
- fix the stale UI banner;
- web currently serves SFT2-old on :8081, and the report says to prefer SFT1 until the new run is ready.
Eval harness fixes (report 5.1): chat_code_score code_of, score_lcb json.loads, NIAH 24K/32K.
Qwen3-0.6B-Base must use the base prompt (`--hf-format base`); its run was stopped, so it has no score.

### SFT3 DECISIONS (user, 2026-12-01 ~19:00) (init choice superseded above)
- Budget: 70-100 CU, more than 100 is OK (G4 ~10 CU/h; SFT2 cost ~14 CU, so SFT3 can be ~5-7x SFT2 tokens).
- ORDER: WAIT for Gemini report.md first (user runs work/gemini_review_sft2/PROMPT.md), I verify it against files, then write SFT3 plan.
- Init: CONTINUE FROM SFT2 1043 (user choice, I suggested SFT1; new data must undo "high -> empty think").
- Context: most rows <= 16K, plus a short separate stage with some 24K rows (no full 32K training).
- Mix target: ~50% code/math WITH thinking, ~40% Thai-English chat, ~10% refusals/format/IF/long rows.
- Gemini quota: plain chat 10,000-20,000 OK; hard thinking rows (code/math/logic, quality, no loops) at most 5,000 problems; total mix up to ~20,000.
- After SFT3: do BOTH DPO (loops, refusals, format) and RL with code tests (PQ-Gym).
- Ask user questions in Thai (Thai mixed with English words OK).
- Gemini report = `Project Qode/report.md` (77 KB). VERIFIED by me: SFT2 loaded only train_0000+0002 (8,505 of 16,697 rows;
  train_0001 truncated on Drive, shards.py silently skipped it) -> ~2 epochs on half the data. LCB: 149/454 answers define
  main() and never call it, 81 non-class answers read no input. Report says: fix shards.py/trainer preflight/upload SHA
  check FIRST (0 CU); init SFT1 or anneal2b (pilot ~7 CU), NOT SFT2 -> ask user again (user had picked SFT2 before this
  finding); SFT3 ~23-27 CU, DPO ~10-14, GRPO ~45-60 gated on pass@8; web: DRY sampling stops loops, no persona system
  prompt on SFT2 (phantom tool_call). Other claims not yet checked.
- Not done: Qwen3-0.6B-Base LCB (chat template = garbage; base-prompt run stopped by user). Compare models downloaded, not benched.

### SFT3 data/training
- 2026-12-02 19:05 SFT3 prep: (a) rollout r2 PILOT (SFT2r, F1 x100, think forced >=96 via logit_bias, gym/rollout_llama.py --min-think): 27/356 samples pass (7.6%), 24 rows kept, thinking is junk (starts with <|reserved_0|> tokens, rambling) -> REJECTED, do not scale. (b) downloaded (user approved) to D:/PQode/M2Data/raw/sft3_open: OpenCodeReasoning split_0 (7.8G, CC-BY-4.0), smoltalk2 SFT minus OpenThoughts3_think (4.6G, per-subset licences), Llama-Nemotron SFT chat+safety + code_v1.1 first 57,000 lines (3.1G, CC-BY-4.0). NOT converted, NOT decontaminated yet. (c) Gemini prompt for reasoning set: D:/PQode/M2Data/raw/reason_gemini_v1/PROMPT.md (R1-R6 ~6,000 rows, user runs). User wants SFT3 > 60 CU (~1.1B train tokens) and Gemini v1 chats kept in.
- 2026-12-02 19:20 sft3_parts converted (scripts/corpus_queue/prep_sft3_open.py, selftest OK) -> D:/PQode/M2Data/work/sft3_parts: ocr 9,720 rows ~46M tok (effort high, R1 code think <=24k chars; stdin competitive style), nemotron_chat 39,778 ~59M (auto), nemotron_safety 31,426 ~13M (auto; looks over-refusing, e.g. declines a political opinion question -> propose skip), nemotron_code 15 (dupes of OCR), st2_think 120k ~246M (high, Qwen3-32B), st2_chat 150k ~170M (auto), st2_reason_nothink 120k ~68M (auto). Almost no Thai (<0.1%). Other-model mentions (SmolLM/Qwen/...) ~800 rows: builder other_model filter drops them. Not decontaminated yet (builder does it).
- 2026-12-02 ~19:40 USER PICKS for SFT3: ocr ~10M tokens only; nemotron_safety NOT used; native Thai: han-instruct v2 (3,200, CC-BY-SA), iapp wiki QA (7,242, MIT), aya Thai (724, Apache), thaisum sample ~20k (summaries, news copyright: hobby/NC ok), wisesight sentiment (CC0); own: my_own_Ui_dataset, SentinelDesk (J46), hand-code style (claude_code_v1/v2 + all mutation incl. mutation_pqrh), PQR-H fixed (user: it teaches planning "see problem -> do this, this, this"). Downloads to D:/PQode/M2Data/raw/sft3_thai (dl_sft3_thai.py). sft3 profile in build_sft_676m.py; measure done (work/sft3_measure.json).
- 2026-12-02 ~20:00 SFT3 own+Thai parts built (prep_sft3_own.py, prep_sft3_thai.py) and registered in the sft3 profile: mutation all, pqr_h x2, j46 SentinelDesk + NasaSat_TYSC2026 + Ai_Route + ai_route_2 (user), own_ui 891 rows, hand_code 553, th_han x2 3,200, th_iapp 5,754, th_aya x2 724, th_thaisum 20,000, th_wisesight 5,000. Estimate ~915M packed tokens ~51 CU; user: do NOT push to 60, ~55 CU with Gemini is fine. kibo7th stays at the SFT2 cut (3.5M sup). NEXT: wait for Gemini v2 + reason v1 (+ voice v1 500 ready), validate them (Docker for code tests, recompute answers, think rule), add as sources, re-measure, build M2_SHARDS_p676m_sft3, think audit + leak scan, upload, train from SFT2r 1043.
- 2026-12-02 user: kibo7th FULL in SFT3 (12.1M sup, ~2% of the mix). Secret scan of the 1,865 Kibo docs: no API keys / private keys; 8 hits are only the word ".env" inside test files.
- [ ] FIX think rule in build_sft_676m.py: empty think pair ONLY for effort low; medium/high rows need real thinking, else effort auto (SFT2 thinking collapsed 542/542).
- [ ] Rollouts r2 from SFT2 gguf, think ON, verified in Docker (F1 code, F3 repair, F6 math, F8 logic, F9) -> real thinking rows.
- [ ] Long-context rows 8-16K + some 24K (24K needs PQODE_CONTEXT 32768 + activation ckpt, slower) + small anneal replay (NIAH 16K fell 95 -> 75%). User 2026-12-01.
- [ ] Decline / live-fact / identity rows: 92 -> several hundred+ (Gemini v2 on SFT2 weak spots, review first).
- [ ] Instruction-following data with checkable constraints (one word, JSON only, N items) IFEval-style.
- [ ] Word-problem math TH/EN with computed answers (GSM8K-style).
- [ ] Anti-repetition: short answers that end cleanly; measure repeat rate.
- [ ] Gemini chats v2: quota 5,000 conversations (user 2026-12-01), incl. Thai poems/writing + SFT2 weak spots; review before use.
- [ ] Keep: SFT2 code replay, PQR-Code v5, Kibo/SentinelDesk re-convert, review mutation_gold_v2 + my_own_Ui_dataset.
- [ ] Train from SFT2 1043, LR 3e-5 cosine (size TBD; ~15 CU if ~120M). DPO still postponed (user OK needed).
- [ ] Optional: switch web chat (llama-chat :8081) to p676m_sft2_1043-f16.gguf.

### Benchmark harness (user wants every bench, run on GPU in parallel)
- [ ] One runner: config (model x bench), job queue, parallel, resume, results DB, auto report + infographic.
- [ ] Calibrate: run Qwen3-0.6B with OFFICIAL configs; must land within ~2 pts of published (our HE+ differs: prompt, stops, 512 max tokens, 8 MBPP excluded, sampling).
- [ ] GPU: vLLM (PQode = Qwen3 arch via export_hf_qwen3.py), big Colab GPU running many benches at once; 4070 for small ones; code execution stays in Docker.
- [ ] Existing: HE+/MBPP+ (raw/chat/think), BugSpot, ARC-E, HellaSwag, PIQA, XCOPA/XNLI/Belebele-th, BPB, NIAH, chat probe 14.
- [ ] Add public: MMLU, MMLU-Pro, ARC-C, Winogrande, BBH, TruthfulQA, GSM8K, MATH-500, LiveCodeBench, BigCodeBench, CRUXEval, MultiPL-E, IFEval, ThaiExam, M3Exam-th, XQuAD-th, FLORES th<->en chrF, Thai MT-Bench, RULER, LongBench v2, BFCL, MT-Bench (judge).
- [ ] Build own: auto-scored probe set ~200 (decline/live/identity/format), think-mode metrics (think length, forced close), repeat-loop rate, per-bench contamination scan.
- [ ] Then bench SFT2 on everything as baseline before SFT3.
- [ ] Compare models (no more Alibaba/Qwen besides Qwen3-0.6B, user 2026-12-01): Llama 3.2 1B, Gemma 3 270M/1B, SmolLM2 360M/1.7B, OLMo 2 1B, Granite 1B, LFM2 350M/700M/1.2B, Typhoon2 1B (Thai); base + instruct where both exist; download needs user OK.
- [ ] RUNNING 2026-12-01: LCB on SFT2 (work/bench_lcb_sft2.sh, log bench_lcb_sft2.log, 454 problems think-off, answer budget 2048); model downloads (work/download_compare_models.py -> D:/PQode/M2Data/hf_cache/hub, log download_compare_models.log; Llama/Gemma gated = FAILED; user 2026-12-01: skip them, not needed).
- [ ] CRUXEval (800, input+output prediction) + MultiPL-E (HumanEval 164 per language: C++, Java, JS, Rust, C#, Go...): NOT built yet; need dataset download + Docker sandbox with compilers per language.
- [ ] Own "KodCode-R1"-style set: Codeforces-type Python problems with tests; Gemini writes thinking 2-3K tokens (hard) / 500-1.5K (easy) + solution; verify solutions in Docker; licence check of problem source first.
- [ ] Effort fix idea (user): train trivial chats ("hello", thanks, small talk) on effort medium/high too, with a SHORT thinking, so high + "hello" does not turn into code. Every effort level must see every task type.
