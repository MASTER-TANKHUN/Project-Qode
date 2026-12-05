"""Chunked cross-entropy for large vocabularies.

Week-0 finding F4: on a 12 GB card the LM-head logits dominate activation
memory. At 16,384 tokens x 32,768 vocab the fp32 logit tensor alone is ~2.1 GB,
and autograd retains it for the backward pass. That -- not the model -- is what
pushed the first benchmark into WDDM spill.

This computes the same loss and the same gradients while never materializing
the full (N, V) logit tensor. Logits are produced one chunk at a time in the
forward pass and *recomputed* in the backward pass, so peak memory is set by
the chunk size rather than by the token count.

    peak logit memory:  chunk_size x V  instead of  N x V

Gradients are derived analytically rather than by autograd:

    p            = softmax(logits)
    dL/dlogits   = (p - onehot(target)) / n_valid
    dL/dhidden   = dL/dlogits @ W
    dL/dW        = dL/dlogits^T @ hidden

with the z-loss term (plan §9A.3) adding `2 * c * logsumexp * p` to dL/dlogits.

Trade: one extra head matmul in backward. Cheap relative to the memory saved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # Triton-fused linear CE; same loss, z-loss and ignore_index, bf16-level gradient differences.
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
except ImportError:  # Windows (no triton) and CPU tests use the chunked path below
    LigerFusedLinearCrossEntropyLoss = None


class _ChunkedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size, ignore_index, z_loss_coeff):
        # hidden: (N, D)   weight: (V, D)   targets: (N,)
        n_tokens = hidden.shape[0]

        valid = targets != ignore_index
        n_valid = valid.sum().clamp(min=1).to(torch.float32)

        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        z_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        # Autocast commonly gives the MTP head bf16 hidden states while the
        # tied embedding remains an fp32 master parameter.  Custom autograd
        # backward runs outside the surrounding autocast context, so relying
        # on implicit casting here makes forward work and backward crash.  Use
        # the activation dtype explicitly in both passes; this is the matmul
        # autocast would have selected on CUDA.
        weight_compute = weight if weight.dtype == hidden.dtype else weight.to(hidden.dtype)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            mask_c = valid[start:end]

            logits = (h_c @ weight_compute.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            safe_t = t_c.masked_fill(~mask_c, 0)
            tgt = logits.gather(1, safe_t.unsqueeze(1)).squeeze(1)

            loss_sum += torch.where(mask_c, lse - tgt, torch.zeros_like(lse)).sum()
            if z_loss_coeff:
                z_sum += torch.where(mask_c, lse * lse, torch.zeros_like(lse)).sum()

        loss = loss_sum / n_valid
        if z_loss_coeff:
            loss = loss + z_loss_coeff * (z_sum / n_valid)

        ctx.save_for_backward(hidden, weight, targets, n_valid)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.z_loss_coeff = z_loss_coeff
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets, n_valid = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        z = ctx.z_loss_coeff

        n_tokens = hidden.shape[0]
        needs_h, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]

        d_hidden = torch.empty_like(hidden) if needs_h else None
        d_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if needs_w else None

        scale = (grad_out / n_valid).float()
        weight_compute = weight if weight.dtype == hidden.dtype else weight.to(hidden.dtype)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            mask_c = (t_c != ignore_index)

            # recompute -- this is the memory saving
            logits = (h_c @ weight_compute.t()).float()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            logits = torch.exp(logits - lse)  # now p, in place

            if z:
                # d/dlogits [ c * lse^2 ] = 2 * c * lse * p
                dlogits = logits * (1.0 + 2.0 * z * lse)
            else:
                dlogits = logits

            safe_t = t_c.masked_fill(~mask_c, 0).unsqueeze(1)
            dlogits.scatter_add_(1, safe_t, torch.full_like(safe_t, -1.0, dtype=dlogits.dtype))
            dlogits *= mask_c.unsqueeze(1)
            dlogits *= scale

            # Both gradient matmuls run in the activation dtype, as autocast's
            # own linear backward would: fp32 here ran them on CUDA cores at
            # 1/16 of the bf16 tensor-core rate. The softmax above and the
            # cross-chunk sum into d_weight stay fp32.
            dlogits = dlogits.to(hidden.dtype)
            if needs_h:
                d_hidden[start:end] = dlogits @ weight_compute
            if needs_w:
                d_weight += (dlogits.t() @ h_c).float()

        return (
            d_hidden,
            d_weight.to(weight.dtype) if needs_w else None,
            None,
            None,
            None,
            None,
        )


def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_coeff: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy over `hidden @ weight.T` without materializing all logits.

    Args:
        hidden:  (..., D) final hidden states. Flattened internally.
        weight:  (V, D) LM head weight. With tied embeddings this IS the
                 embedding matrix, and its gradient accumulates there.
        targets: (...) int64 token ids, same leading shape as hidden.
        chunk_size: tokens per chunk. Peak logit memory is chunk_size x V.
        ignore_index: targets equal to this contribute nothing to loss or grad.
        z_loss_coeff: coefficient for the logit z-loss (plan §9A.3 uses 1e-4).

    Returns:
        Scalar loss, mean over non-ignored tokens.
    """
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = targets.reshape(-1)
    if hidden.shape[0] != targets.shape[0]:
        raise ValueError(
            f"token count mismatch: hidden {hidden.shape[0]} vs targets {targets.shape[0]}"
        )
    if LigerFusedLinearCrossEntropyLoss is not None and hidden.is_cuda and torch.is_grad_enabled():
        # 3.4-4.6x faster than the chunked path at 16k tokens x 16k vocab on a 4070 (2026-10-22).
        loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index, lse_square_scale=z_loss_coeff)
        return loss_fn(weight.to(hidden.dtype), hidden, targets)
    return _ChunkedCrossEntropy.apply(
        hidden, weight, targets, chunk_size, ignore_index, z_loss_coeff
    )


def reference_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_coeff: float = 0.0,
) -> torch.Tensor:
    """Naive full-logit version. Correctness reference and memory baseline."""
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = targets.reshape(-1)
    logits = (hidden @ weight.t()).float()
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index)
    if z_loss_coeff:
        mask = targets != ignore_index
        lse = torch.logsumexp(logits, dim=-1)
        n_valid = mask.sum().clamp(min=1)
        loss = loss + z_loss_coeff * (torch.where(mask, lse * lse, torch.zeros_like(lse)).sum() / n_valid)
    return loss
