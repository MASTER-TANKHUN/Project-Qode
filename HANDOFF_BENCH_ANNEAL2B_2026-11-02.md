# Handoff: anneal 2B benched, what to bench next (2026-11-02)

Written from a different Claude session (the game project), which the user reached by accident. That session only ran the existing bench procedure. It changed no PQode code and did not train anything. Reply to the user in Thai.

## Done

Checkpoint `p676m_anneal2b` step 1886, the base model at the end of pretrain:
`D:/PQode/runs/p676m_anneal2b/checkpoints/step_000001886`

- **Report with all tables: `D:/PQode/M2Data/work/benchmark_anneal2b_1886_comparison.md`. Read it first.**
- Logs: `work/bench_anneal2b_1886.log`, `eval_p676m_anneal2b_1886.log`, `code_p676m_anneal2b_1886.log`, `extra_p676m_anneal2b_1886.log`, `niah_anneal2b.log`, `bpb_anneal2b_stored.log`, `bpb_anneal2b_lf.log`.
- Results were also appended by the scripts to `results/progress/`. NIAH is in `results/niah/anneal2b_1886.json`.
- SHA-256 of `model.pt`, `identity.json`, `manifest.json`, `state.json` and `rng.pt` match `integrity.json`, and the model loaded and ran. `optimizer.pt` (4.7 GB) was not downloaded, so resuming training needs it from Drive.
- The Drive `keep/` listing from the `P676M_PLAN.md` state note is still not checked directly. The user downloaded these files from Drive, from a folder named `step_000001886`.

Headline: English BPB 1.3078 and Thai BPB 0.3896 are the best so far. LF code BPB 0.4225 is still about 0.018 worse than 13887. ARC-E 43.2, HellaSwag 28.8 and PIQA 59.0 barely moved. NIAH is 100% to 8K and 90% at 16K. 32K was skipped.

## Gaps the user wants filled

User: bench is incomplete, for example **math has no benchmark at all right now**. List below comes from `memory/pqode-benchmark-plan.md` and `TODO_MASTER.md` section E, compared with what `bench_step.sh` actually runs. Items not yet run on this checkpoint:

### 1. Math (nothing measured). Do this first.
| Set | Data | Harness status |
|---|---|---|
| GSM8K | `eval_reserve/openai__gsm8k` | `score_gsm8k` in `eval/benchmarks.py` exists, but it is zero-shot, 200 items, 96 tokens. The plan says 8-shot, so that needs writing. |
| MATH-500 | `eval_reserve/math_reasoning/math500_test.jsonl` (500) | No scorer found in `eval/` or `scripts/eval*`. Needs answer extraction and normalization. `TODO_MASTER` line 282 still lists it as "to ask" to download, which is stale. |
| AIME 2024 / 2025 | `eval_reserve/math_reasoning/aime_202{4,5}.parquet` (30 each) | No scorer found. Expect about 0 on a base model, so low priority. |
| A-level 68 math (Thai) | `Project Qode/A-level-68` (705 questions, all subjects, including applied math 1 and 2) | Has `evaluate.py --export-prompts --subject math1` and `--predictions`. Not wired to a PQode checkpoint. |

Check before quoting math numbers: TODO_MASTER says gym F6 and anneal J34/J36 contain items named gsm8k and math500, and the plan records 13-gram hits. Confirm the decontam covers the actual TEST items used here.

### 2. English knowledge
- **MMLU** (`eval_reserve/cais__mmlu`) and **ARC-Challenge** (`allenai__ai2_arc`): both in `scripts/run_benchmarks.py`. The plan says MMLU 5-shot. Check whether `score_multiple_choice` does that; from a read of the loader it looks zero-shot, but this was not confirmed.

### 3. Thai
- **A-level 68, all subjects** (same harness work as above).

### 4. Code at a size that means something
- **Full HE+ 164 and MBPP+ 378.** The current 20 each are noise (2/20 for nearly every checkpoint). `code20.py` is capped at 20 and `eval_step.sh` does not run LCB.
- **LCB-easy 43**, **BigCodeBench** and **LBPP**: data under `eval_reserve/code_benchmarks/`. No BigCodeBench or LBPP adapter was looked for yet, so check first.
- **Check the MultiPL-E C# score before trusting it.** `dotnet` crash dumps were written to `%LOCALAPPDATA%/Temp/wsl-crashes` at 18:26-18:27 during this bench's MultiPL-E step (`wsl-crash-*-_tc_dotnet_dotnet-6.dmp`). C# has scored 1/40 on every checkpoint in the last three reports. That pattern could be a scoring failure and not the model, but the cause is unconfirmed. Run a known-correct C# program through `extra/run_multipl.sh`.
- **Generated code runs ONLY in the Docker `pqode-sandbox`** (`memory/feedback-sandbox-executed-code.md`). `eval/progress_suite.py` runs generated code on the HOST, so do not use its code scorers directly.

### 5. Long context and speed
- **NIAH at 32K.** `eval/niah.py` skips it because this checkpoint records `native_context` 16384. It needs a context override. The web chat cap of 24K is unvalidated until this runs.
- **RULER 4K-32K**: not downloaded.
- **Speed eval**: tok/s, MTP/n-gram speedup, VRAM at 32K. TODO_MASTER line 284.

### 6. After SFT, not now
IFEval, TH-EN translation (FLORES chrF), tool-use, honesty/identity, BFCL, LongBench v2, chat-template GSM8K/MATH-500 and code with think on and off, candidate debate.

### Downloads need the user's OK
IFEval, RULER, FLORES, BFCL, LongBench v2. Into `eval_reserve` only.

## Rules that apply

- **Baselines:** run every baseline yourself on the same machine and harness, never paper numbers. `results/m2_benchmarks/benchmark_table.json` has GSM8K/MMLU/ARC-C only for pythia-160m, pythia-70m, SmolLM2-135M and TinyStories-33M. **Qwen3-0.6B-Base, Qwen2.5-0.5B, Qwen2.5-Coder-0.5B and SmolLM2-360M still need these runs.** Weights are in `D:/PQode/M2Data/baseline_models`. Plan lists MobileLLM-600M too; it is not there.
- Pass your own `--out` to `run_benchmarks.py`, since its default is that shared table.
- Report sample count, scorer, shots and chance level.
- The user prefers being asked before starting the next task (`memory/feedback-ask-before-next-task.md`). No heredocs in shell (`memory/feedback-no-heredoc.md`).

## Machine state

- Docker Desktop was started for scoring and left running.
- The source files remain in `~/Downloads` (`model-002.pt` and three `step_000001886-*.zip`). C: is at 94%, and the user is clearing space.
- `P676M_PLAN.md` state section was updated to point here.

## Repeat the bench on another checkpoint

```bash
RUN=<run> TAG=<tag> bash D:/PQode/M2Data/work/bench_step.sh step_XXXXXXXXX
```
Needs Docker running. `eval_step.sh` and `bpb_perdoc.py` depend on `code20.py` and `bpb_perdoc.py` in the old session scratchpad `~/AppData/Local/Temp/claude/D--Moved-3D-Objects-Project-Qode/79888f2a-0f0b-474d-9977-410feadeae85/scratchpad/`. Temp can be cleared, so move both into the repo. **Do not delete that scratchpad during C: cleanup until they are moved.**
