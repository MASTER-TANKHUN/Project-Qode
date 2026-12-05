"""Shared fixtures for the M2 training-factory tests.

A tiny model on CPU in fp32, by design rather than by compromise: bf16 on CUDA
has non-deterministic reduction orders, so the bitwise comparisons these tests
rely on would fail for reasons unrelated to what is being tested. The state
machine under test -- checkpoint, resume, data cursor, RNG -- is device-agnostic,
and a separate GPU smoke test covers the device path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from model.config import ModelConfig
from model.transformer import build_model
from train.checkpoint import CheckpointStore
from train.data_loader import LoaderConfig, ShardDataLoader
from train.manifest import build_manifest
from train.optim import OptimConfig, build_optimizer, clip_grad_norm
from train.shards import Shard, ShardSet, write_shard
from train.trainer import Trainer, TrainerConfig

SEQ_LEN = 32
VOCAB = 256
TOKENIZER_ARTIFACT = "a" * 64


def tiny_config(**kw: Any) -> ModelConfig:
    base = dict(
        name="tiny", vocab_size=VOCAB, d_model=64, n_layers=2, ffn_hidden=128,
        n_heads=2, n_kv_heads=1, head_dim=32, native_context=SEQ_LEN,
        rope_theta=10_000.0, tokenizer_id="tok_test", tokenizer_revision="r1",
    )
    base.update(kw)
    return ModelConfig(**base)


def tiny_shards(
    tmp_path,
    name: str = "d",
    n_seq: int = 64,
    *,
    tokenizer_id: str = "tok_test",
    tokenizer_revision: str = "r1",
    tokenizer_artifact_sha256: str = TOKENIZER_ARTIFACT,
    seed: int = 42,
) -> ShardSet:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed])))
    seqs = [rng.integers(0, VOCAB, SEQ_LEN).tolist() for _ in range(n_seq)]
    path = tmp_path / name
    write_shard(
        seqs, path, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
        tokenizer_id=tokenizer_id, tokenizer_revision=tokenizer_revision,
        tokenizer_artifact_sha256=tokenizer_artifact_sha256,
    )
    return ShardSet([Shard(path)])


def opt_cfg(**kw: Any) -> OptimConfig:
    base = dict(peak_lr=1e-3, total_steps=1000, warmup_steps=100)
    base.update(kw)
    return OptimConfig(**base)


def build_run(
    tmp_path,
    shard_name: str,
    *,
    steps: int = 6,
    seed: int = 1234,
    shards: ShardSet | None = None,
    model_config: ModelConfig | None = None,
    micro_batch: int = 2,
    grad_accum: int = 1,
    checkpoint_interval: int = 0,
    keep_last: int = 3,
    run_dir_name: str | None = None,
    checkpoint_dir=None,
    **loader_kw: Any,
) -> Trainer:
    """One trainer.

    `shards` is shared between runs compared against each other: the dataset
    fingerprint is part of the run identity by design, so two runs reading
    different shard files are correctly treated as different runs and could not
    resume into one another.
    """
    torch.manual_seed(seed)
    cfg = model_config or tiny_config()
    model = build_model(cfg)
    optim_config = opt_cfg(total_steps=steps, warmup_steps=2, peak_lr=1e-3)
    optimizer, scheduler = build_optimizer(model, optim_config)
    shards = shards if shards is not None else tiny_shards(tmp_path, name=shard_name)
    loader = ShardDataLoader(
        shards, LoaderConfig(micro_batch_size=micro_batch, seed=7, **loader_kw), device="cpu"
    )
    manifest = build_manifest(
        run_id="resume-test", model_config=cfg, optim_config=optim_config,
        loader_config=loader.cfg, data_manifest=shards.manifest(),
        precision={"compute_dtype": "float32"}, training={"total_steps": steps},
    )
    run_dir = tmp_path / (run_dir_name or f"run_{shard_name}")
    store = CheckpointStore(
        checkpoint_dir or (run_dir / "checkpoints"),
        interval_steps=checkpoint_interval,
        keep_last=keep_last,
    )
    return Trainer(
        model=model, model_config=cfg, optimizer=optimizer, scheduler=scheduler,
        optim_config=optim_config, loader=loader,
        cfg=TrainerConfig(
            total_steps=steps,
            global_batch_tokens=grad_accum * micro_batch * SEQ_LEN,
            log_every=0,
            checkpoint_interval_steps=checkpoint_interval,
            checkpoint_on_interrupt=False,
        ),
        manifest=manifest, run_dir=run_dir, device="cpu", store=store,
    )


def losses_of(trainer: Trainer, n_steps: int) -> list[float]:
    """Run n optimizer steps, returning each step's loss exactly.

    Mirrors Trainer.train()'s inner loop without its timing, checkpointing or
    signal handling, so a comparison between two runs is not perturbed by
    wall-clock-dependent behaviour.
    """
    out = []
    scale = 1.0 / trainer.grad_accum
    trainer.model.train()
    for _ in range(n_steps):
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.state.micro_step_in_cycle = 0
        total = 0.0
        for _ in range(trainer.grad_accum):
            total += trainer._micro_step(scale)
        clip_grad_norm(trainer.model, trainer.optim_config.grad_clip)
        trainer.scheduler.set_step(trainer.state.step)
        trainer.optimizer.step()
        trainer.state.step += 1
        trainer.state.micro_step_in_cycle = 0
        out.append(total / trainer.grad_accum)
    return out


# -- comparison helpers ------------------------------------------------------


def weights_equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    if sa.keys() != sb.keys():
        return False
    return all(torch.equal(sa[k], sb[k]) for k in sa)


def adam_moments(optimizer: torch.optim.Optimizer) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """(exp_avg, exp_avg_sq, step) per parameter, in a stable order."""
    out = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            st = optimizer.state.get(param, {})
            if "exp_avg" in st:
                step = st["step"]
                out.append(
                    (
                        st["exp_avg"].detach().clone(),
                        st["exp_avg_sq"].detach().clone(),
                        int(step.item() if torch.is_tensor(step) else step),
                    )
                )
    return out


def moments_equal(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    return all(
        torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and x[2] == y[2]
        for x, y in zip(a, b)
    )


def rng_draw(n: int = 8) -> dict[str, list]:
    """A sample from every stream, for asserting RNG restoration."""
    import random as _random

    return {
        "python": [_random.random() for _ in range(n)],
        "numpy": np.random.rand(n).tolist(),
        "torch": torch.rand(n).tolist(),
    }
