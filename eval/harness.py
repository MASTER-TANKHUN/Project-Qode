"""Evaluation harness: held-out loss and the generation sanity suite.

Master plan §16 Stage A requires "metric logging" and a "generation sanity
suite" before architecture research starts. This is the minimum harness that
makes a training run interpretable, and deliberately not more: benchmark
evaluation belongs to later stages and to the protected-eval machinery that
already exists under configs/, which this must not duplicate or bypass.

Held-out loss is computed over a *fixed* subset chosen deterministically from
the validation shards. Sampling a fresh random subset each time makes the
eval-loss curve noisier than the training signal it is meant to interpret, and
the noise looks like model behaviour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from model.transformer import IGNORE_INDEX
from train.shards import ShardSet


@dataclass
class EvalConfig:
    max_sequences: int = 256
    micro_batch_size: int = 4
    seed: int = 20260814
    ce_chunk_size: int = 1024


@torch.no_grad()
def held_out_loss(
    model: torch.nn.Module,
    shards: ShardSet,
    cfg: EvalConfig,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Mean cross-entropy over a fixed held-out subset.

    Returns loss in nats, perplexity, and bits-per-token. All three because they
    are trivially interconvertible but read differently: loss for comparing
    against training, perplexity by convention, bits/token for reasoning about
    the compression the tokenizer and model achieve together -- which matters
    here specifically because several tokenizers will be compared on this ladder
    and perplexity is not comparable across vocabularies.
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()

    n = min(cfg.max_sequences, len(shards))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg.seed, 0])))
    indices = rng.permutation(len(shards))[:n]

    total_loss = 0.0
    total_tokens = 0
    for start in range(0, n, cfg.micro_batch_size):
        chunk = indices[start : start + cfg.micro_batch_size]
        rows = np.stack([shards[int(i)] for i in chunk])
        target_masks = np.stack([shards.get_loss_mask(int(i)) for i in chunk])
        batch = torch.from_numpy(rows).to(torch.int64).to(device)
        input_ids = batch[:, :-1].clone()
        labels = batch[:, 1:].clone()
        label_mask = torch.from_numpy(target_masks[:, 1:]).to(device)
        labels.masked_fill_(~label_mask, IGNORE_INDEX)

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            output = model(
                input_ids,
                labels=labels,
                ce_chunk_size=cfg.ce_chunk_size,
                compute_auxiliary_loss=False,
            )
            # Primary quality is always the main causal model.  An MTP arm's
            # optimization loss includes a weighted auxiliary objective and is
            # therefore not comparable with an arm that has MTP disabled.
            loss = output.get("ntp_loss", output["loss"])

        n_tokens = int((labels != IGNORE_INDEX).sum())
        # Weight by token count, not by batch: the final batch is usually short,
        # and averaging batch means would overweight it.
        total_loss += float(loss) * n_tokens
        total_tokens += n_tokens

    if was_training:
        model.train()

    mean = total_loss / max(1, total_tokens)
    return {
        "eval_loss": mean,
        "eval_perplexity": math.exp(min(mean, 20.0)),
        "eval_bits_per_token": mean / math.log(2),
        "eval_sequences": int(n),
        "eval_tokens": total_tokens,
    }


# ---------------------------------------------------------------------------
# Generation sanity suite
#
# These are not quality checks. They are the checks that catch a model wired up
# wrongly -- a transposed tensor, a broken causal mask, an off-by-one in the
# label shift -- which produce a training curve that looks fine.
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_generate(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    device: torch.device | str = "cuda",
) -> list[int]:
    """Deliberately without a KV cache.

    A cache is a correctness surface of its own, and this suite exists to test
    the model rather than the cache. When a cached decoder is added, its output
    must match this function's exactly -- which is only a usable test if this
    one has no cache to share a bug with.
    """
    device = torch.device(device)
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.int64, device=device)
        logits = model(x)["logits"][0, -1]
        ids.append(int(torch.argmax(logits)))
    return ids


@dataclass
class SanityResult:
    name: str
    passed: bool
    detail: str
    values: dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def check_causality(model: torch.nn.Module, vocab_size: int, device: str = "cuda", seq_len: int = 32) -> SanityResult:
    """Changing token t must not change any output at position < t.

    The single most valuable structural test available: a broken causal mask
    trains to a beautiful loss curve and produces a model that cannot generate.
    """
    dev = torch.device(device)
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (1, seq_len), device=dev)
    base = model(x)["logits"].float()

    t = seq_len // 2
    y = x.clone()
    y[0, t] = (y[0, t] + 1) % vocab_size
    perturbed = model(y)["logits"].float()

    delta_before = float((base[0, :t] - perturbed[0, :t]).abs().max())
    delta_after = float((base[0, t:] - perturbed[0, t:]).abs().max())
    # Not exactly zero: bf16/TF32 reductions are not bitwise deterministic
    # across different inputs. The bar is that the leak is orders of magnitude
    # below the legitimate downstream change.
    passed = delta_before < 1e-3 and delta_after > delta_before * 10
    return SanityResult(
        name="causality",
        passed=passed,
        detail=(
            f"max |delta| before edited position = {delta_before:.3e}, "
            f"after = {delta_after:.3e}"
        ),
        values={"delta_before": delta_before, "delta_after": delta_after},
    )


@torch.no_grad()
def check_init_loss(model: torch.nn.Module, vocab_size: int, device: str = "cuda", seq_len: int = 128) -> SanityResult:
    """An untrained model on random ids should score about ln(vocab_size).

    Materially below it means information is leaking from the label into the
    prediction -- most often an unshifted label, which tied embeddings make
    trivially learnable and therefore easy to miss.
    """
    dev = torch.device(device)
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (2, seq_len + 1), device=dev)
    output = model(
        x[:, :-1].contiguous(),
        labels=x[:, 1:].contiguous(),
        compute_auxiliary_loss=False,
    )
    loss = float(output.get("ntp_loss", output["loss"]))
    expected = math.log(vocab_size)
    passed = abs(loss - expected) < 0.5
    return SanityResult(
        name="init_loss",
        passed=passed,
        detail=f"loss {loss:.4f} vs ln(V) {expected:.4f} (tolerance 0.5)",
        values={"loss": loss, "expected": expected},
    )


@torch.no_grad()
def check_batch_invariance(model: torch.nn.Module, vocab_size: int, device: str = "cuda", seq_len: int = 32) -> SanityResult:
    """A sequence's output must not depend on what else is in its batch.

    Catches an accidental reduction across the batch dimension -- a normalization
    over the wrong axis, or a mask broadcast that folds batch into sequence.
    """
    dev = torch.device(device)
    torch.manual_seed(0)
    a = torch.randint(0, vocab_size, (1, seq_len), device=dev)
    b = torch.randint(0, vocab_size, (1, seq_len), device=dev)
    alone = model(a)["logits"].float()
    together = model(torch.cat([a, b], dim=0))["logits"][:1].float()
    delta = float((alone - together).abs().max())
    passed = delta < 1e-3
    return SanityResult(
        name="batch_invariance",
        passed=passed,
        detail=f"max |delta| between batched and unbatched = {delta:.3e}",
        values={"delta": delta},
    )


def run_sanity_suite(model: torch.nn.Module, vocab_size: int, device: str = "cuda") -> list[SanityResult]:
    return [
        check_causality(model, vocab_size, device),
        check_init_loss(model, vocab_size, device),
        check_batch_invariance(model, vocab_size, device),
    ]


def format_sanity(results: Sequence[SanityResult]) -> str:
    lines = []
    for r in results:
        lines.append(f"[{'PASS' if r.passed else 'FAIL'}] {r.name:<18} {r.detail}")
    failed = [r.name for r in results if not r.passed]
    lines.append(
        "sanity suite: all passed" if not failed else f"sanity suite FAILED: {failed}"
    )
    return "\n".join(lines)
