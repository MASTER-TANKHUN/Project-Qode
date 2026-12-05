# Project Qode — Core Code Benchmark Results

Protocol: zero-shot direct completion, greedy decoding, temperature 0, one sample per task, pass@1. Generated programs were evaluated in a network-disabled Docker sandbox.

| Model | HumanEval+ (164) | MBPP+ (378) | LiveCodeBench v6 (175) |
|---|---:|---:|---:|
| C-QTok | 0.000% | 0.000% | 0.000% |
| L-Mod | 0.000% | 0.000% | 0.000% |
| SmolLM2-135M | 0.000% | 2.646% | 0.000% |
| Pythia-160M | 0.610% | 0.000% | 0.000% |
| Pythia-70M | 0.000% | 0.000% | 0.000% |
| TinyStories-33M | 0.000% | 0.000% | 0.000% |

SWE-bench Verified is intentionally excluded pending KV-cache implementation and explicit approval to resume it.
