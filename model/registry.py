"""Sequence-mixer registry — the seam the §8 bake-off varies.

Master plan §8 forbids assuming a winner ("Do not assume GDN-2 wins merely
because it is newer") and §8.1.3 insists the optimizer is a separate factor
rather than a fifth mixer row. Both are only enforceable if swapping a mixer is
a config value rather than a code edit, because otherwise every variant is a
diff and nothing guarantees the variants differ *only* in the mixer.

A registered mixer supplies two things:

    build(cfg, layer_index, rope) -> nn.Module
    params(cfg)                   -> int      analytic, no allocation

The analytic count exists so the ladder and the compute budget can be validated
for a 676M variant on a machine that cannot hold one, and so a mixer whose
built parameter count disagrees with its declared count is caught by a test
rather than by a surprising VRAM number mid-run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch.nn as nn

from .config import ModelConfig


class MixerBuilder(Protocol):
    def __call__(self, cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module: ...


@dataclass(frozen=True)
class MixerSpec:
    name: str
    build: MixerBuilder
    params: Callable[[ModelConfig], int]
    description: str
    #: False for anything whose evidence base the master plan treats as open.
    #: §4.2 separates evidence-backed blocks from Forge-specific hypotheses;
    #: carrying that distinction into the registry keeps a hypothesis from
    #: becoming the default just because it was implemented.
    evidence_backed: bool = False
    requires: tuple[str, ...] = ()


_REGISTRY: dict[str, MixerSpec] = {}


def register(spec: MixerSpec) -> MixerSpec:
    if spec.name in _REGISTRY:
        raise KeyError(f"mixer {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> MixerSpec:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown mixer {name!r}; registered: {sorted(_REGISTRY)}. "
            "Register it in model/registry.py rather than branching in the model."
        )
    return _REGISTRY[name]


def available() -> dict[str, MixerSpec]:
    return dict(_REGISTRY)


def build_mixer(cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module:
    spec = get(cfg.mixer)
    missing = [r for r in spec.requires if not _have(r)]
    if missing:
        raise RuntimeError(
            f"mixer {spec.name!r} requires {missing}, which configs/hardware.yaml "
            f"records as unavailable on this host"
        )
    return spec.build(cfg, layer_index, rope)


def _have(module_name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module_name) is not None


# ---------------------------------------------------------------------------
# Built-in mixers
# ---------------------------------------------------------------------------


def _gqa_build(cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module:
    from .layers import GroupedQueryAttention

    return GroupedQueryAttention(cfg, rope)


def _gqa_params(cfg: ModelConfig) -> int:
    d = cfg.d_model
    qk_norm = 2 * cfg.head_dim if cfg.qk_norm else 0
    return d * d + 2 * d * cfg.kv_dim + d * d + qk_norm


register(
    MixerSpec(
        name="gqa",
        build=_gqa_build,
        params=_gqa_params,
        description=(
            "Grouped-query causal attention with RoPE. The R0 dense baseline "
            "and the §8 bake-off's control arm."
        ),
        evidence_backed=True,
    )
)


# Multi-head Latent Attention -----------------------------------------------


def _mla_build(cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module:
    from .layers import MultiheadLatentAttention

    return MultiheadLatentAttention(cfg, layer_index, rope)


def _mla_params(cfg: ModelConfig) -> int:
    """DeepSeek-style MLA with joint KV compression and decoupled RoPE.

    The count includes both latent RMSNorm vectors.  Local versus global
    attention changes the mask and cache horizon, never the weights.
    """
    d = cfg.d_model
    h = cfg.n_heads
    q_rank = cfg.mla_q_lora_rank_resolved
    kv_rank = cfg.mla_kv_lora_rank_resolved
    rope_dim = cfg.mla_qk_rope_dim_resolved
    v_dim = cfg.mla_v_head_dim_resolved
    qk_nope_dim = cfg.head_dim

    q = d * q_rank + q_rank + q_rank * h * (qk_nope_dim + rope_dim)
    kv = d * (kv_rank + rope_dim) + kv_rank
    kv += kv_rank * h * (qk_nope_dim + v_dim)
    out = h * v_dim * d
    return q + kv + out


register(
    MixerSpec(
        name="mla",
        build=_mla_build,
        params=_mla_params,
        description=(
            "Multi-head Latent Attention: low-rank joint KV compression, "
            "low-rank Q projection, decoupled RoPE, and per-layer local/global policy."
        ),
        evidence_backed=True,
    )
)


def _mha_params(cfg: ModelConfig) -> int:
    """Full multi-head attention. Registered for accounting parity with §7,
    whose ladder figures are quoted under this convention."""
    return 4 * cfg.d_model * cfg.d_model


def _mha_build(cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module:
    from .layers import GroupedQueryAttention

    return GroupedQueryAttention(cfg.with_overrides(n_kv_heads=cfg.n_heads), rope)


register(
    MixerSpec(
        name="mha",
        build=_mha_build,
        params=_mha_params,
        description="Full multi-head attention; n_kv_heads forced to n_heads.",
        evidence_backed=True,
    )
)


# ---------------------------------------------------------------------------
# Declared-but-unimplemented mixers.
#
# These are the §8 bake-off rows that are not yet buildable on this host.
# configs/hardware.yaml records triton as MISSING, which §P.0.1 says "blocks the
# GDN-2 / KDA branch entirely". They are registered as placeholders so the
# bake-off protocol can name them and so `available()` reports the real state of
# the branch, rather than the branch being invisible until someone implements it.
# ---------------------------------------------------------------------------


def _unimplemented(name: str) -> MixerBuilder:
    def _build(cfg: ModelConfig, layer_index: int, rope: nn.Module) -> nn.Module:
        raise NotImplementedError(
            f"mixer {name!r} is declared in the §8 bake-off but not implemented. "
            f"It is registered so the protocol can reference it; implementing it "
            f"is a separate piece of work."
        )

    return _build


for _name, _desc in (
    ("gdn2", "Gated DeltaNet-2 (§4.1). Blocked on triton per configs/hardware.yaml."),
    ("sliding_gqa", "Sliding-window GQA for the §5 'periodic global/sliding' hybrid."),
):
    register(
        MixerSpec(
            name=_name,
            build=_unimplemented(_name),
            params=lambda cfg: 0,
            description=_desc,
            evidence_backed=False,
            requires=("triton",) if _name == "gdn2" else (),
        )
    )
