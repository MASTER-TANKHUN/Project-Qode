# C-QTok no-KD 6,000-step benchmark

Generated: 2026-08-24 (Asia/Bangkok)

Protocol: zero-shot, identical scorer and runner for C-QTok and L-Mod. HellaSwag,
ARC-C, PIQA and MMLU use `acc_norm`; WinoGrande, GSM8K and LAMBADA use accuracy.
The chance gate counts HellaSwag, ARC-C, PIQA, WinoGrande, MMLU and GSM8K only.

| Model | Params | Train steps | Hella | ARC-C | PIQA | Wino | MMLU | GSM8K | LAMBADA | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C-QTok no-KD** | 50.09M (30.42M core) | 6,000 | **27.20** | **20.82** | 53.10 | **50.36** | **23.19** | **1.00** | **11.82** | **4/6 PASS** |
| L-Mod | 31.47M | 4,226 | 26.98 | 20.48 | **53.48** | 48.86 | 22.97 | 0.50 | 9.64 | 3/6 no |
| Pythia-160M (historical + current GSM8K) | 160M | published run | 30.25 | 23.46 | 62.02 | 51.22 | 23.12 | **1.50** | 20.46 | **4/6 PASS** |
| Pythia-70M (historical + current GSM8K) | 70M | published run | 27.09 | 21.33 | 59.03 | 53.04 | 22.96 | 1.00 | 12.45 | **4/6 PASS** |
| TinyStories-33M (historical + current GSM8K) | 33M | published run | 27.22 | 23.38 | 52.99 | 52.33 | 24.28 | 0.50 | 3.95 | **4/6 PASS** |
| SmolLM2-135M (historical + current GSM8K) | 135M | published run | 43.86 | 29.44 | 68.72 | 52.96 | 26.24 | 1.00 | 22.64 | **6/6 PASS** |
| Chance | — | — | 25.00 | 25.00 | 50.00 | 50.00 | 25.00 | 0.00 | — | 4/6 required |

## C-QTok versus L-Mod

| Task | C-QTok | L-Mod | Delta (pp) | Winner |
|---|---:|---:|---:|---|
| HellaSwag | 27.20 | 26.98 | +0.22 | C-QTok |
| ARC-Challenge | 20.82 | 20.48 | +0.34 | C-QTok |
| PIQA | 53.10 | 53.48 | -0.38 | L-Mod |
| WinoGrande | 50.36 | 48.86 | +1.50 | C-QTok |
| MMLU | 23.19 | 22.97 | +0.22 | C-QTok |
| GSM8K | 1.00 | 0.50 | +0.50 | C-QTok |
| LAMBADA | 11.82 | 9.64 | +2.18 | C-QTok |

C-QTok wins 6/7 tasks and passes the diagnostic gate at 4/6. Its clearest gains
are LAMBADA (+2.18 pp) and WinoGrande (+1.50 pp); PIQA regresses by 0.38 pp.

## Interpretation

- This is a real package win over L-Mod, but not a compute-matched architecture
  ablation: C-QTok trained for 6,000 steps / 786.432M tokens while L-Mod trained
  for 4,226 steps / 553.910M tokens.
- The 50.09M total includes about 19.67M MTP auxiliary parameters; the language
  model core is about 30.42M, so it is not equivalent to a conventional 50M
  backbone.
- C-QTok beats the historical Pythia-160M MMLU score by 0.07 pp and Pythia-70M
  HellaSwag by 0.11 pp, but those tiny differences are not strong evidence
  without uncertainty estimates and an identical rerun protocol.
- It does not beat SmolLM2-135M overall. It also remains below chance on ARC-C
  and MMLU, despite narrowly improving over L-Mod.
- The Full-v7 architecture was used without teacher/KD. The Full-v7 data-axis
  claim remains provisional because the mutation-repair admission target was
  not complete when shards were frozen.

## Reproducibility

- C-QTok raw result: `c_qtok_nokd_mb4_6000_final.json`
- L-Mod raw result: `l_mod_40m_final.json`
- Baseline GSM8K result: `baseline_gsm8k_current.json`
- Runner SHA-256 (both): `5c8d3a8ef839234cf67ddb9947499158771dfe89cc7b48251275ccf92c22bf46`
- Scorer SHA-256 (both): `c6254c05d38eaad9c9b116215d7d71f59739996d0e7a7be18fb9cf060c5c4c85`
