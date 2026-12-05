# PQode KV cache (L-Mod + C-QTok)

## Contract

`PQodeLM.forward_cached(new_input_ids, cache)` evaluates only the newly supplied
tokens and returns their logits plus the same mutable cache. Create state with
`PQodeLM.new_kv_cache()`; a cache is bound to one model instance, batch size,
device, and native context.

```python
cache = model.new_kv_cache()
logits = model.forward_cached(prompt_ids, cache)["logits"][:, -1]
for _ in range(max_new_tokens):
    token = logits.argmax(-1, keepdim=True)
    logits = model.forward_cached(token, cache)["logits"][:, -1]
```

The uncached `forward` path is unchanged and remains the independent
correctness oracle.

## Stored representations

| Arm | Per-token, per-layer state | Historical expansion |
|---|---|---|
| L-Mod / GQA | RoPE-applied K and V for `n_kv_heads` | Repeated to query heads only for the current attention operation |
| C-QTok / MLA | normalized `c_KV` plus shared RoPE key `k_R` | Never expanded into historical per-head K/V |

MLA absorbs the key up-projection into the current query and applies the value
up-projection after the probability-weighted latent sum. Its cache width is
therefore exactly `kv_lora_rank + qk_rope_dim` = 128 + 64 = 192 elements for
the 40M Full-v7 checkpoint.

## Anchored sliding-window retention

The seven local C-QTok trunk layers retain only:

```text
latest <|im_start|> ... paired <|im_end|> segment (capped at 256)
UNION
the W-1 historical keys needed by the next W=1024 query
```

The final periodic-global layer retains the complete context. Cache slots carry
absolute positions, so the instruction prefix and recent window keep their
original RoPE phases across the non-contiguous junction identified in Full-v7
§15.2. For batched decoding, the retained position set is the union of batch
members' anchors while each member receives its own exact attention mask.

## Verification

`tests/test_kv_cache.py` checks:

* cached prefill vs uncached logits;
* token-at-a-time and multi-chunk parity;
* GQA stores unrepeated KV heads;
* MLA stores only latent + shared RoPE state;
* local retention is bounded and preserves the semantic anchor;
* cross-model cache reuse and native-context overflow fail closed.

`scripts/benchmark_kv_cache.py` repeats parity on the promoted L-Mod and C-QTok
checkpoints and writes timing/cache-memory receipts.

## Performance boundary

This implementation is the exact eager-PyTorch reference cache. On the 40M
models, one-token matrix operations can be dominated by Windows/CUDA kernel
launch overhead; a cache is therefore not automatically faster at short
contexts. Full-v7 already identifies CUDA graph plus kernel fusion as required,
not optional. This reference establishes the exact state representation and
mask/retention semantics that a later bucketed static-shape serving kernel must
preserve; timings must be measured rather than inferred from reduced FLOPs.
