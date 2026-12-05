# PQode: project summary for an AI reader (written 2026-10-25)

Read this first to know what the project is. Then read, in order:
1. `pqode/P676M_PLAN.md`: the master plan, with every owner decision marked **[user]**.
2. `pqode/TODO_MASTER.md`: every open item and its status.
3. `pqode/HANDOFF_P676M_2026-10-25.md`: the live training run and how to drive it.
4. Memory index: `~/.claude/projects/D--Moved-3D-Objects-Project-Qode/memory/MEMORY.md`.

Where this file and those disagree, they win; this is a snapshot.

## 1. What it is
PQode is a hobby project, for non-commercial personal research, by one person. They call themself **Master T** (แทนคุณ). The goal is a **small language model that is strong in Thai, English and code** and runs on a home GPU:
- built from scratch: its own tokenizer, its own corpus, its own training code;
- pretrained on rented Colab A100s;
- post-trained into a chat and coding assistant with tools;
- served from the owner's PC (RTX 4070) behind a website.

Names:
- **PQode** is the model.
- **QTok** is the tokenizer.
- **CoQTok** ("Co-QTok", said โค-คิว-ต๊อก) is the architecture name: one designed to agree with QTok.
- The model's persona is a kind, cheerful teenage girl voice (Thai ค่ะ/คะ). Its identity spec is in the plan, §6.4.

Most of the engineering is done by Claude Code agents. Two Claude accounts share this folder and the memory. The owner makes the decisions, approves downloads and spending, clicks OAuth consent, and does all file deletion.

## 2. Pieces and where they live
| piece | what | where |
|---|---|---|
| Tokenizer | QTok-16k (vocab 16,384), byte-level BPE-style, tuned for Thai+EN+code. Earlier QTok-1 (131k) / QTok-2 (32k) studies. | `FinalTokenizer/` (write-ups), `Tokenizer-Project/`, `pqode/train/tokenizer_qtok.py` |
| Model code | Qwen3-style decoder: GQA, SwiGLU, QK-norm, tied embeddings, RoPE, optional MTP head, doc masking, KV cache | `pqode/model/` |
| Training code | trainer, WSD/cosine LR schedule, checkpoints with identity+integrity checks, shard loader, chat format | `pqode/train/`, entry `pqode/scripts/train_pqode.py` |
| Data pipeline | extract → filter → tier (S=5, A=4) → dedup → decontam → shards | `pqode/data_pipeline/`, `pqode/scripts/corpus_queue/`, data on `D:/PQode/M2Data/` (`raw/`, `extracted/J*`, `work/M2_SHARDS_*`) |
| Eval | progress suite (bpb code/en/th, HellaSwag, ARC-E, PIQA, Belebele-TH, XNLI-TH, XCOPA-TH, bug-spot, HE+/MBPP+/LCB 20 each), extras (ThaiExam, WinoGrande, LAMBADA, CRUXEval-O, MultiPL-E), NIAH | `pqode/eval/`, results `pqode/results/progress/`, baselines `D:/PQode/M2Data/work/baselines/` |
| PQ-Gym | new tasks in benchmark *shapes* (code, math, MCQ, logic, IF, tools, repo) with verifiers, for SFT and RL with checked answers. Never trains on real benchmark items. | `pqode/gym/`, `pqode/PQ_GYM_PLAN.md`, tasks `D:/PQode/M2Data/gym_v1/` |
| Sandbox | Docker image `pqode-sandbox`: ALL model-written or foreign code runs here (a dataset once ran `shutdown /r` on the host) | `pqode/docker/`, `pqode/sandbox/` |
| Colab driver | launch/resume/stop rounds from WSL via the Colab CLI, checkpoints on Google Drive | `pqode/scripts/colab/p676m.sh`, `p676m_remote.py` |
| Serving | llama.cpp GGUF export (PQode = Qwen3 GGUF layout), prompt-lookup speculative decoding, multi-candidate "debate" | `pqode/serving/`, memory `pqode-llamacpp-serving` |
| Website | Next.js site + chat UI (about 70% done, content out of date vs plan) | `pqode-web/` |
| Own data | PQR-Code reasoning traces, hand-written-style code by agents, the owner's own websites, mutation/bug-repair sets | `pqode/md for extra m2/`, `D:/PQode/M2Data/raw/`, `D:/PQode/my_own_Ui_dataset` |

## 3. Model ladder
- Small proxies (8L, 40M) were used for LR sweeps and to check that the pipeline works.
- **p138m**: an earlier ~138M rung trained on Colab, now a baseline. Its last benched checkpoint is step 13,115.
- **p676m**: the current main model.
  - Shape: d1280, L32, 20 heads / 4 KV, SwiGLU 3456, tied QTok-16k embeddings. That is **571.6M params**, plus an MTP depth-1 head.
  - Run id: `p676m_main`. Local checkpoints are in `D:/PQode/runs/p676m_main/checkpoints/`; Drive holds `runs/p676m_main/{checkpoints,keep}`.

## 4. Pretraining plan for p676m (about 17B tokens, 25 to 30 tokens per parameter)
| stage | tokens | context | LR | data |
|---|---|---|---|---|
| 1. main | 14.56B (to step 13,887; 1,048,576 tokens/step) | 4K | **flat at peak 3e-4** after a 500-step warmup | `M2_SHARDS_p676m_*` (tier S+A; mix of code, English and about 25% Thai) |
| 2. long context | 16K 0.5B + 32K 0.95B | 16K → 32K, RoPE theta raised, doc masking, activation checkpointing at 32K | peak or slightly lower | `M2_SHARDS_p676m_lc16k`, `_lc32k` |
| 3. anneal | 1.204B | 4K | **linear decay to 0** (`--schedule wsd --decay-fraction 1.0 --final-lr-fraction 0`) | `M2_SHARDS_p676m_anneal_v2` (best data: realworld code, own projects, OpenR1 traces J47; build needs `--mix`) |

**Option C** is the owner's decision of 2026-10-24: there is no LR decay in stage 1, and the anneal is the decay stage. Step 13,887 is copied to Drive `keep/` by `keep_final()` in `p676m_remote.py`; that code has not run yet.

Each Colab round is about 11 hours, about 1,240 steps and about 58 compute units, at roughly 33.7k tok/s on an A100-40GB.

## 5. Where it stands (2026-10-25)
> **Latest (2026-12-02 03:25):** SFT2 redo stage A DONE: `p676m_sft2r` step 1043 (init SFT1 1151, think-rule-fixed shards `M2_SHARDS_p676m_sft2r`, full data) fetched to `D:/PQode/runs/p676m_sft2r/checkpoints/step_000001043`, SHA OK, 16.78 CU, 170.34 CU left. Benched 2026-12-02 (work/benchmark_sft2r.md): code = SFT2-old, chat thinks again (short), code prompts still skip thinking. SFT3 data prepped (profile sft3 in build_sft_676m.py, ~55 CU), waiting for Gemini v2 + reason v1. SFT2-old (1043) is broken (half data, thinking collapsed); kept. Next: bench sft2r, then stage B (SFT3 data). Details: `SFT2_PLAN.md` last section, `TODO_MASTER.md` "NEW PLAN SFT2 (redo)". Everything below this note is history.

- Round 9 of stage 1 runs from step 6,971 to about 8,210; it is about 59% of stage 1 and should end around 2026-10-26 08:07. Rounds 10 to 14 remain.
- From round 10 the **other** Claude account drives Colab (memory `p676m-colab-driver`). Only one account may ever drive at a time.
- Bench at step 6,971:
  - **Thai bpb 0.437 beats every Qwen baseline we ran** (Qwen3-0.6B-Base 0.546). Our bpb set is in-distribution for us, so this is partly home advantage.
  - English reasoning MCQs are still far behind: HellaSwag 26.6, ARC-E 40.8, PIQA 55.8, against Qwen3-0.6B-Base at 49.4 / 55.0 / 71.2.
  - Coding pass rates are near zero, as expected for a base model this early.
  - Qwen3 saw about 36T tokens; we have seen 7.3B so far.
- Main target baseline: **Qwen3-0.6B-Base**. The full table is in the plan, §0.

## 6. After pretraining
The post-train plan is in the plan, §6 and §6b, with 72 h of A100 done in rounds of about 24 h.
1. **SFT** covers:
   - Thai and English chat, and EN↔TH translation;
   - code: competitive-programming traces, SWE trajectories, KodCode, gym tasks;
   - identity chats, with the 100-chat voice reference in `raw/identity_v0/`;
   - a visible `<think>` block and tool-call format.
2. **DPO**: UltraFeedback restyled into the PQode voice, then on-policy pairs from the gym.
3. **RL with checked answers (GRPO-style)**: code graded by tests in Docker, math graded by final answer.
4. **Tools**: web_search, calculator, self_compact, ask_user. The model learns to decide how many answer candidates to try (1 to 6).

## 7. Rules that never bend
- Reply to the owner in Thai, in plain words.
- Any model-written or downloaded code runs **only** in the Docker `pqode-sandbox`.
- Never permanently delete the owner's data; list what can go and the owner deletes it. Never use drive M: (a fake flash drive). Drive C: is not for big downloads; data lives on D:.
- Ask before any large download, any spending, or starting the next task. OAuth and Drive consent are clicked by the owner.
- Decontaminate every new data source against the benchmarks: deny lists plus n-gram overlap. Never train on real benchmark items.
- Licences: non-commercial is fine (CC-BY-NC is allowed and tagged). No ND. Keep copyleft out of the code corpus. No secrets: exclude `.env*`.
- Only one Claude account drives Colab at a time. Never kill the owner's other training jobs.
- Edit files with the Write and Edit tools, not shell heredocs. Long jobs log timestamped progress with i/N counts.
- Check claims the owner relays from GPT or Gemini before acting. Say "measured" or "projected" accurately.
