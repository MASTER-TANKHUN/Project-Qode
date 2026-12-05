---
language: [th, en]
license: cc-by-nc-4.0
tags: [thai, small-language-model, from-scratch, qtok]
---

# PQode-555M (DRAFT, 2026-10-29)

> **Status:** draft. Base model is mid-training (16K long-context stage running; 32K stage and ~2B-token anneal
> still to go; post-train not started). Every score below is the **pre-anneal 4K checkpoint (step 13,887)**.
> Replace them with the final numbers before publishing. Lines marked `TODO` must be filled or removed.

**ภาษาไทยย่อ:** PQode-555M คือโมเดลภาษาที่ Master T (แทนคุณ) เทรนเองตั้งแต่ศูนย์ ใช้ tokenizer ของตัวเอง (QTok)
เน้นภาษาไทย อังกฤษ และโค้ด ใช้ข้อมูลราว 18B tokens บน Google Colab ชื่อ "555M" เป็นชื่อการค้า ขนาดจริง 571.6M พารามิเตอร์

## Name and size

"555M" is a trade name (555 = "hahaha" in Thai). Exact size, counted from the checkpoint:

| | PQode-555M | Qwen3-0.6B-Base | Qwen2.5-0.5B |
|---|---:|---:|---:|
| Language model parameters | **571.6M** | 596.0M | 494.0M |
| Embedding (tied) | 21.0M | 155.6M | 136.1M |
| Non-embedding | **550.6M** | 440.5M | 357.9M |
| Training-only MTP draft head | 20.5M (not in the GGUF) | — | — |
| Vocabulary | 16,384 | 151,936 | 151,936 |
| Pretraining tokens | **~18B** | ~36T (Qwen3 report) | ~18T (Qwen2.5 report) |

The checkpoint file holds 592.0M because it also carries a one-layer MTP head used to draft tokens; normal
generation does not use it. About 4% smaller than Qwen3-0.6B in total, but the small vocabulary leaves ~25% more
parameters in the transformer layers.
About 2,000x less pretraining data than Qwen3.

## Architecture ("Co-QTok")

Decoder-only transformer, Qwen3-compatible layout (exports to GGUF / llama.cpp unchanged):
32 layers, d_model 1280, 20 query heads / 4 KV heads (GQA, head dim 64), SwiGLU FFN 3456, RMSNorm, QK-norm,
RoPE (theta 10,000 at 4K, 1,000,000 from the long-context stages), tied embeddings, document-masked attention in
long-context training. Context: 4,096 → 16,384 → 32,768 (TODO: confirm 32K stage finished).

## Tokenizer: QTok-16k

Built for this project. Tokens needed for the **same content** (measured 2026-10-29,
`scripts/eval/tokenizer_compare.py`; Thai and English = the same 488 FLORES passages from Belebele, code =
HumanEval+ prompt + canonical solution, 164 tasks; none of it is training data):

| | Thai | English | Code (Python) | Thai ÷ English |
|---|---:|---:|---:|---:|
| QTok-16k | **116,486** | 55,410 | 36,282 | **2.10x** |
| Qwen3 / Qwen2.5 (identical counts) | 124,049 | 48,219 | 30,878 | 2.57x |
| QTok vs Qwen | **−6%** | +15% | +18% | |

With a vocabulary 9x smaller, QTok spends 6% fewer tokens on Thai and the "Thai tax" (Thai tokens per English
token for the same text) drops from 2.57x to 2.10x. The cost is +15% on English and +18% on code.
Chart: `D:/PQode/M2Data/work/tokenizer_compare.png`.

## Training data

All sources decontaminated against the evaluation sets (word 13-grams; 40-character windows for Thai).
No copyleft code; no ND-licensed text. Some sources are CC-BY-NC, hence the non-commercial licence.

| Stage | Tokens | Notes |
|---|---:|---|
| 4K pretrain | 14.56B | English 6.03B, code 4.28B, Thai 4.25B |
| 16K long context | 0.95B | long documents, doc mask |
| 32K long context | 0.50B | TODO |
| Anneal (LR → 0) | ~2B | TODO: final mix; curated code repos + commit histories, Thai academic/STEM PDFs, Thai Wikibooks/Wikisource |
| **Total** | **~18B** | |

Post-train (TODO): SFT for Thai/English chat and translation, then RL on verifiable code tasks.

## Compute and cost (estimate)

Google Colab only. CU = Colab compute units. Hours are from measured throughput (tokens/s in the training logs);
setup, data copy, compile and restarts are not counted, so the real total is somewhat higher.

| Stage | GPU | Speed (tok/s) | Hours | CU |
|---|---|---:|---:|---:|
| LR sweeps | A100 40GB (5.30 CU/h) | ~33k | ~6.7 | ~36 |
| 4K, steps 0–8,210 | A100 40GB | 33.4k | 71.6 | ~380 |
| 4K, steps 8,210–13,887 | RTX PRO 6000 "G4" (8.90 CU/h) | 51.4k | 32.2 | ~286 |
| 16K | G4 | 29.8k | 8.9 | ~79 |
| 32K | G4 | TODO | | ~75 (est.) |
| Anneal 2B | G4 | ~51k | ~11 | ~97 (est.) |
| **Base model total** | | | **~140 h** | **~950 + overhead** |

Baht: TODO, use what was actually paid. At Colab's list price of about US$0.10 per CU this is roughly
US$100 (≈ 3,000–3,500 baht).

## Evaluation (pre-anneal, step 13,887, same machine and harness for all models)

| Benchmark | PQode 13,887 | Qwen3-0.6B-Base | Qwen2.5-0.5B |
|---|---:|---:|---:|
| BPB Thai (lower better)¹ | **0.408** | 0.546 | 0.562 |
| BPB English | 1.347 | 1.056 | 1.071 |
| BPB code | 0.397 | 0.378 | 0.404 |
| XCOPA TH | 56.0 | 53.6 | 56.2 |
| ThaiExam (acc) | **18.4** | 17.7 | — |
| XNLI TH | 34.8 | 46.0 | 40.0 |
| Belebele TH | 24.8 | 48.3 | 32.5 |
| ARC-Easy | 43.2 | 55.0 | 55.8 |
| HellaSwag | 27.0 | 49.4 | 47.4 |
| PIQA | 59.2 | 71.2 | 71.8 |
| WinoGrande | 51.5 | 58.7 | — |
| LAMBADA | 28.4 | 54.0 | — |
| HumanEval+ (20 tasks) | 2/20 | 4/20 | 3/20 |
| MBPP+ (20 tasks) | 2/20 | 6/20 | 5/20 |
| MultiPL-E, 5 languages (200) | 6/200 | 50/200 | — |

¹ The Thai BPB set is held out from the same sources as the Thai training data, so it favours PQode;
TODO: re-measure on Thai text from an unseen source before quoting it.
Small sets (20-task code, ~500-item MC) move by several points from noise alone.

## Limitations

Small model: it hallucinates, its English and code are far behind Qwen3-0.6B at this checkpoint, and it has not
been safety-tuned. Not for medical, legal or financial advice. Non-commercial use only.

## Credits

Created by Master T (แทนคุณ). Training code, tokenizer and data pipeline written with Claude.
