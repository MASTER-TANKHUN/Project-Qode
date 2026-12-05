# M1.6 Provenance-Labeled Parity Summary

## 1. Frozen Real 2-Shard Tokenizer & Artifact Parity
- **Dataset Scope**: `frozen_real_2shard`
- **Train Files Selected**: 20,000
- **Probe Files Selected**: 2,000
- **Overlap Count**: 0
- **Train Document IDs Digest**: `4ad7abe053adea19d3cdce1d86d0b1fe0d2dc7567c0e94b51392f1a53cb091d7` (Match: **PASS**)
- **Probe Document IDs Digest**: `5bd5ac2cb74a8551034be54373830e5337f91c94663afc2f2a8a31525db7c875` (Match: **PASS**)
- **Tokenizer Artifact Path**: `data/processed/recon_2shard/tokenizer/tokenizer.json`
- **Tokenizer SHA256**: `d0a2e606dc303b091d30959a0a443274e1f1b1d9b1663fa17a3cee318f69d26c`
- **Frozen M1.5 Tokenizer SHA256**: `d0a2e606dc303b091d30959a0a443274e1f1b1d9b1663fa17a3cee318f69d26c`
- **Artifact SHA256 Match**: **PASS (BIT-EXACT)**

## 2. Synthetic Small-K Parameterized Sampler Test
- **Dataset Scope**: `synthetic_fixture`
- **Train Files Selected**: 100 (Target K=100)
- **Probe Files Selected**: 25 (Target K=25)
- **Overlap Count**: 0
- **Train Document IDs Digest**: `449a372e00b40370188e36468de8634a9335ad7c36b826d7b5e891afcb90814c`
- **Probe Document IDs Digest**: `66c2126677219635e2e6a5ccea43b4c82b52e2290e7bdb26b540bcc27293c5c5` (Non-empty: **PASS**)
