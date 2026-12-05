# PQ-Gym plan: benchmark-shaped post-train corpus + RLVR system

Status: **BUILDING since 2026-10-03.** Code is in `pqode/gym/` and tasks are in `D:/PQode/M2Data/gym_v1/`.
- Done: step 1 (schema, verifiers, conversion of existing data), F4, F6, F8, F9, F10.
- Open items are in `pqode/TODO_MASTER.md` §B.
- Owner decisions are marked **[user]**.
Parent plan: `pqode/P676M_PLAN.md` §6c.

## 0. Goal and the one rule
- **[user]** Cover EVERY benchmark shape the model may be judged on: code, math, knowledge MCQ, logic, instruction
  following, tool calls, long context, terminal, repository. The model should feel "at home" in every format.
  We build our own harness, so every shape is reachable, including Terminal/Repo (built later).
- **Rule: never train on real benchmark items or their answers.** We write NEW tasks with the same *shape*
  (prompt layout, answer format, verifier style). Benchmarks stay clean measuring sticks
  (eval_reserve + deny lists + 13-gram decontam).
- Model limits to keep in mind: 571.6M params, 4K main ctx → 16K/32K LC stage, tools = web_search, calculator,
  self_compact, ask_user (+ a sandboxed shell/python tool only for the Terminal/Repo families, later).
- Upper bound, NOT a target (Qwen3-0.6B post-train, Qwen3 report, no-think / think): MATH-500 55 / 78, LiveCodeBench v5 3.6 / 12.3,
  IFEval 54.5 / 59.2, BFCL v3 44.1 / 46.4, MMLU-Redux 44.6 / 55.6. Base: EvalPlus 36.2, GSM8K 59.6, CRUX-O 27.0.
  Qwen3 saw ~36T pretrain tokens; we see ~14.5B (~2,500× fewer). So targets are set against the baselines we measure ourselves
  (SmolLM2-360M-Instruct first, then Qwen2.5-0.5B-Instruct, which is also 18T-trained and therefore still a stretch).

## 1. Task families (all of them are in scope; build order in §7)

| id | family | looks like | verifier | sources we already have | credits |
|---|---|---|---|---|---|
| F1 | Function | HumanEval+ / MBPP+ | hidden + property + differential tests vs reference | PQR-H 500 (other account); FUNCTION_EOS_V2 32K real functions (fuzz inputs, reference output = oracle) | low |
| F2 | Algorithm | LiveCodeBench gen | stdin/stdout tests, time limit | old PQR 1,000 (TACO); linewise 208; PQR-H stdin 25% | none |
| F3 | Repair | LCB self-repair | tests fail → pass | mutation 4,096; PQR-H repair twins 400; on-policy failed rollouts | none |
| F4 | Exec-predict | CRUXEval-O/I, LCB execution + test-output prediction | exact match of the real run | every runnable file/function we own (32K functions, 400 hand-code, linewise) | none |
| F5 | Multi-language | MultiPL-E | compile + tests per language | claude_code_v1 (7 languages), checker `check_handcode.py` | low |
| F6 | Math | GSM8K, MATH-500, (AIME shape for stretch) | numeric / sympy-equivalence of the final boxed answer | programmatic generators; Claude-written TH/EN word problems checked by Python | medium |
| F7 | MCQ knowledge | MMLU, MMLU-Pro (10 options), GPQA, ThaiExam, A-level | answer letter | questions generated from OUR documents (TH/EN wiki, OER books) with an evidence span; mostly SFT | medium |
| F8 | Logic | ZebraLogic, AutoLogi, BBH-style | solver | puzzle generators (grids, ordering, truth-tellers, scheduling) | none |
| F9 | Instruction following | IFEval, Multi-IF | per-constraint checker (length, format, JSON, language, keywords, casing) | constraint generator over existing prompts | low |
| F10 | Tool calling | BFCL | JSON/AST match of calls + args; "no call needed" cases | our 4 tools + synthetic API schemas | low |
| F11 | Long context | RULER, LongBench v1, (LongBench v2 short bucket only — most of v2 is longer than 32K) | exact / MCQ | NIAH variants, variable tracking, aggregation, multi-hop over our docs, repo navigation over J29 repo-level docs; 4K/8K/16K/32K | none |
| F12 | Terminal | Terminal-Bench | final container state + tests | **deferred [user]**: small Docker tasks (files, git, build, data wrangling) | later |
| F13 | Repository | SWE-bench (Lite/Verified shape) | repo test suite fail → pass, patch scope | **deferred [user]**: multi-file repos from hand-code + injected issue | later |

Thai: every family has a Thai variant (target ~20–30% of items), because ThaiExam/A-level/Thai chat are core goals.

## 2. Unified schema (the backbone)
One JSONL record per **Task**, one per **Episode** (an attempt). Verifiers are referenced by name from a registry.

### Task
```
task_id            "f1-fn-000123"
family             F1..F13
bench_shape        "humaneval_plus" | "mbpp_plus" | "lcb_gen" | "cruxeval_o" | "gsm8k" | "mmlu_pro" | "ifeval" | "bfcl" | "ruler_niah" | ...
lang               "en" | "th"         code_lang  "python" | "c" | ...   (code families)
prompt             exactly as the model sees it in that bench shape (chat messages or raw completion prompt)
prompt_mode        "chat" | "completion"      (HumanEval/MBPP also have a raw-completion form for base eval)
ctx_tokens         measured with QTok (F11 buckets 4K/8K/16K/32K)
reference          oracle solution / gold answer / gold calls (never shown to the model)
verifier           {"name": "py_tests", "args": {...}}      → registry §3
tests              {"public": [...], "hidden": [...], "property": [...], "robust": [...]}  (code families)
reward_spec        name of a reward profile §4
difficulty         est. from pass rate after the first rollout round (0..1), plus a writer label
tags               capability tags (e.g. "string", "dp", "unit_conversion", "multi_hop_3")
generator          {"family": "gen_zebra_v1", "template": "t07", "seed": 1234}
split_group        hash of generator family + template → train / val / private_eval (split by group, never by item)
contam             {"ngram13_vs": ["humaneval", "mbpp", "lcb", "gsm8k", ...], "max_hit": 0, "checked": "2026-..."}
provenance         source dataset / writer (Claude Opus/Sonnet, script) / licence
```

### Episode (SFT trace, repair trace or RL rollout)
```
episode_id, task_id, policy ("teacher:opus-5.5" | "pqode-676m@step" ...), mode ("solve" | "repair" | "rollout")
messages           the full chat incl. <think>, tool calls and tool results
answer             extracted final answer / code
verdict            from the verifier: {"pass": bool, "public": "3/3", "hidden": "41/45", "errors": [...], "runtime_ms": ...}
reward             number from the reward profile
pqr_tags           U,C,B,P,R,X,D,V,S,J (success) / O,G,K,F,X,D,V,S,J (failure) segment spans, where used
loss_policy        which spans train (failed code + judge blocks masked, as in PQR v5)
```

## 3. Verifier registry (one function per name; pure, deterministic, sandboxed)
| name | used by | checks |
|---|---|---|
| py_tests | F1, F3 | run function against tests in a subprocess sandbox; time + memory limits |
| stdio_tests | F2, F3 | stdin/stdout cases, token-wise compare, float tolerance |
| differential | F1 | candidate vs reference on fuzzed inputs (type-hint driven generators) |
| exec_match | F4 | run the real code, compare the predicted output/input exactly (repr-normalised) |
| multi_lang | F5 | compile + run per language (reuse `check_handcode.py` toolchains: gcc/g++/javac/node/dotnet/rustc-gnu) |
| math_answer | F6 | extract last \boxed{} or "Answer:"; numeric tolerance; sympy equivalence |
| mcq_letter | F7 | extract one letter A–J; reject multiple letters |
| logic_solver | F8 | solve the generated puzzle; compare the full assignment |
| if_constraints | F9 | list of constraint checkers; all must hold (also partial score for analysis) |
| tool_call_ast | F10 | parse tool JSON; match function name + args (order-free, type-normalised) |
| long_exact | F11 | exact/normalised match or MCQ |
| container_state | F12 | (later) run tests inside the task container after the episode |
| repo_tests | F13 | (later) apply patch, run the repo test suite, check patch scope |

Shared sandbox: subprocess with no network, temp dir, CPU/mem/time limits (extend `pqr_runner.py`).

## 4. Reward profiles (gated; never reward length)
```
code:     public + hidden/property all pass → 1.0 | anything less → 0   (public-only gets 0: no reward for overfitting visible tests)
          + robust bonus 0.1 | sandbox/format violation → -0.5
          (no efficiency/runtime bonus: wall-clock on Colab/4070 is too noisy; time limits stay as pass/fail only)
math:     wrong → 0 | right → 1 | unparseable/no final answer → -0.2
mcq:      right → 1 | wrong → 0 | more than one letter → -0.2
if:       all constraints → 1 | else 0 (partial only logged)
tool:     exact call → 1 | right function wrong args → 0.2 | call when none needed (or vice versa) → 0
long:     exact → 1 | else 0
all:      no EOS / loop / exceeds max tokens → -0.5 (and logged)
```
- Rule: a non-terminating answer must never score higher than any terminating answer in the same profile
  (otherwise the policy learns that looping is safer than answering). Checked by a unit test on the reward table.
- No length penalty on thinking **[user: no upper limit, no padding]**; but non-terminating answers get 0.
- Watch for spurious gains: GRPO can raise math scores even with random rewards (Shao et al. 2025, "Spurious Rewards").
  So each RL round is measured on the private eval + real benchmarks, and a random-reward control is run once.

## 5. Training pipeline
1. SFT A (style + format): hand-code, real-world, identity, Thai chats, function-completion EOS.
2. SFT B (reasoning): accepted PQR traces + repair traces (F1–F3) + teacher traces for F6–F11.
3. Rejection sampling (RFT): the policy writes k=8 answers on train tasks; keep verified ones (adds diversity).
4. GRPO (RLVR): group size 8–16; keep only prompts with 0 < pass rate < 1 (dynamic sampling); curriculum by
   difficulty; mix families each step so no single format takes over. Families F1–F6, F8–F10 in RL.
   F7 is mostly SFT: answer keys from generated MCQ can be wrong, so RL runs only on items with a checked evidence span.
   F11 long context is SFT only: 16K/32K rollouts × group size on an A100 40GB cost too much. At most, a small RL set at 4K–8K.
   A 0.57B policy will have pass rate 0 on many prompts, and dynamic sampling then drops them. So SFT A/B must be solid first.
   Before RL, measure the share of train prompts with 0 < p < 1; if it is too low, do more SFT/RFT instead of starting GRPO.
5. Candidate-debate data: reuse the GRPO groups (labels from per-prompt pass rate), as already planned in P676M §6b.
6. Measure after each ~24 h round **[user]**: private eval (frozen split_groups) + real benchmarks via our harness.

## 6. Rollout engine **[user: HF export + vLLM]**
- Write a CoQTok → HF Qwen3 converter (QK-norm, GQA, tied embeddings match Qwen3); MTP head is dropped for rollouts.
- Logit parity test vs our PyTorch model on fixed prompts before any use.
- QTok is custom: start vLLM with `skip_tokenizer_init=True`, send `prompt_token_ids`, stop on `stop_token_ids`
  (EOS / end-of-turn ids, never stop strings), and detokenize ourselves.
- Expected 5–10× faster than our own generate loop → cheaper RL rounds on Colab A100.

## 7. Contamination firewall + eval harness
- Train never touches `eval_reserve`, deny lists, or any split_group marked private_eval.
- Every generated item: 13-gram check vs HumanEval(+), MBPP(+), LCB, CRUXEval, GSM8K, MATH, MMLU(-Pro), GPQA, IFEval,
  BFCL, ThaiExam, A-level 68, RULER templates, LongBench; hits are dropped, not edited.
- 13-grams miss paraphrases (e.g. Claude-written F6 word problems that re-tell a GSM8K item). So we add a semantic check:
  - embed every generated prompt and every benchmark item with a local multilingual embedding model;
  - drop anything above a cosine threshold;
  - manually review a sample near the threshold.
  Both checks run on every family; the semantic one matters most for F6 and F7.
- Our harness runs every benchmark in its official answer format, same machine, same settings for baselines
  (Qwen2.5-0.5B-Instruct, Qwen3-0.6B, SmolLM2-360M-Instruct, Qwen2.5-Coder-0.5B-Instruct, Gemma 3 1B-it).

## 8. Build order (when the user says go; each step is small and credit-light unless noted)
1. Schema + verifier registry code; convert what exists (old PQR, mutation 4,096, linewise 208, FUNCTION_EOS_V2,
   PQR-H when it returns, claude_code_v1) into Task/Episode records.  (no credits)
   **[user 2026-10-02] PQR and the real-world task set are NOT finished yet; do not convert them until the user says
   they are done.** Found while starting step 1:
   - PQR v5 records store only sha256 hashes of the test cases. Real cases must come from TACO on F:.
   - mutation 4,096 records are repo-level reverse edits, verified by receipts. They cannot be re-run locally,
     so they are SFT-only (later F13), not RL tasks.
2. Generator-only families: F4 exec-predict, F8 logic, F9 IF, F10 tool, F11 long.  (no credits)
3. F1 differential tests for the 32K functions (pure functions only).  (no credits)
4. HF export + vLLM parity test.  (a little CU)
5. Credit families: F6 Thai/EN word problems, F7 MCQ from our documents, teacher traces.  (Claude credits — ask first)
6. Later: F12 Terminal, F13 Repo (needs the sandboxed shell tool in the runtime).

## 9. Review log
- 2026-10-02: the other account reviewed this plan with 8 points. The main account checked them and applied all 8.
  1. Ceiling vs targets (§0).
  2. Non-terminating = -0.5 (§4).
  3. No public-only partial credit (§4).
  4. No efficiency bonus (§4).
  5. Semantic decontam (§7).
  6. vLLM `skip_tokenizer_init` + stop token ids (§6).
  7. F11 SFT-only (§5).
  8. SFT first, check the share of 0<p<1 before GRPO (§5).

## 10. Open questions
- Item counts per family and the SFT/RL token split (to size after pretrain progress and CU are known).
- Whether the shell/python tool joins the user-facing runtime or stays eval/RL-only.
