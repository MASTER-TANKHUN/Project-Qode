"""Document masking for packed rows (the 16K/32K long-context stage).

Packed rows are ``BOS doc EOS BOS doc EOS ...``. Plain causal attention lets a token attend to
the unrelated documents packed before it, which is harmless noise at 4K but teaches a long-context
model to spread attention across junk. With ``doc_mask_token_id`` set (the BOS id), a token only
attends to earlier tokens of its own document. A row that starts mid-document (the tail of a doc
split across rows) counts as one document up to its first BOS.

On CUDA builds with ``flex_attention`` (Linux / Colab) the mask is a sparse BlockMask, so fully
masked blocks are skipped and 32K rows cost about the same as causal attention. Elsewhere it falls
back to a dense boolean mask through SDPA, which is correct but only practical for short tests.

The object stands in for a dense ``attention_mask`` tensor: layers receive it unchanged, and the
MTP path's ``mask[..., :n, :n]`` crop returns a mask over the first ``n`` positions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_FLEX = None          # compiled flex_attention, or False when unavailable


def _flex():
    global _FLEX
    if _FLEX is None:
        try:
            # torch.compile is lazy: without triton it only fails at the first
            # call, so probe triton here (Windows wheels ship without it).
            import triton  # noqa: F401
            from torch.nn.attention.flex_attention import flex_attention

            _FLEX = torch.compile(flex_attention, dynamic=False)
        except Exception:  # noqa: BLE001 - no triton / old torch: dense fallback
            _FLEX = False
    return _FLEX


def document_ids(input_ids: torch.Tensor, boundary_token_id: int) -> torch.Tensor:
    """(B, T) int32: 0 for a leading partial document, then +1 at every boundary token."""
    return torch.cumsum((input_ids == boundary_token_id).to(torch.int32), dim=1)


class DocumentMask:
    def __init__(self, doc_ids: torch.Tensor) -> None:
        self.doc_ids = doc_ids
        self._block_mask = None
        self._dense = None

    @classmethod
    def from_input_ids(cls, input_ids: torch.Tensor, boundary_token_id: int) -> "DocumentMask":
        return cls(document_ids(input_ids, boundary_token_id))

    # the MTP modules crop the trunk's mask with mask[..., :n, :n]
    def __getitem__(self, key) -> "DocumentMask":
        if not (isinstance(key, tuple) and len(key) == 3 and key[0] is Ellipsis):
            raise TypeError(f"DocumentMask supports only mask[..., :n, :n], got {key!r}")
        rows, cols = key[1], key[2]
        if rows != cols or rows.start not in (None, 0) or rows.step not in (None, 1):
            raise TypeError("DocumentMask crops must be square prefixes")
        return DocumentMask(self.doc_ids[:, rows])

    def dense(self) -> torch.Tensor:
        """(B, 1, T, T) bool: causal and same document."""
        if self._dense is None:
            t = self.doc_ids.shape[1]
            causal = torch.ones(t, t, dtype=torch.bool, device=self.doc_ids.device).tril()
            same = self.doc_ids[:, :, None] == self.doc_ids[:, None, :]
            self._dense = (same & causal)[:, None]
        return self._dense

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q (B, H, T, D); k, v (B, Hkv, T, D) with Hkv dividing H."""
        gqa = k.shape[1] != q.shape[1]
        flex = _flex() if q.is_cuda else False
        if flex:
            if self._block_mask is None:
                from torch.nn.attention.flex_attention import create_block_mask

                doc = self.doc_ids

                def mask_mod(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (doc[b, q_idx] == doc[b, kv_idx])

                b, t = doc.shape
                self._block_mask = create_block_mask(mask_mod, b, None, t, t, device=q.device)
            return flex(q, k, v, block_mask=self._block_mask, enable_gqa=gqa)
        if gqa:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=self.dense())
