# p138m base vs SFT vs baselines (same protocol, run_benchmarks.py)

| model | hellaswag | arc_c | piqa | winogrande | mmlu | gsm8k | lambada | gate |
|---|---|---|---|---|---|---|---|---|
| p138m_sft (step 919) | 30.49 | 22.95 | 58.92 | 49.64 | 26.67 | 1.50 | 23.29 | 4/6 |
| p138m_base (step 13115) | 30.44 | 23.63 | 58.49 | 49.64 | 23.59 | 1.00 | 25.44 | 3/6 |
| SmolLM2-135M | 43.86 | 29.44 | 68.72 | 52.96 | 26.24 | 1.00 | 42.89 | |
| pythia-160m | 30.25 | 23.46 | 62.02 | 51.22 | 23.12 | 1.50 | 35.38 | |
| pythia-70m | 27.09 | 21.33 | 59.03 | 53.04 | 22.96 | 1.00 | 22.69 | |

Chance: hellaswag/arc/mmlu 25, piqa/winogrande 50.
SFT: 919 steps x 262,144 tokens from base, LR 2e-4 wsd, ChatML (smoltalk + WangchanThaiInstruct + scb-mt-enth + 15% pretrain replay).
NON-COMMERCIAL (WangchanThaiInstruct cc-by-nc rows). model.pt sha256 b8137eb5...a5691.
Benchmarks are zero-shot loglik, so they mostly measure knowledge, not chat ability; SFT moved MMLU 23.6 -> 26.7 (gate 3/6 -> 4/6) and cost 2.2 on LAMBADA.
