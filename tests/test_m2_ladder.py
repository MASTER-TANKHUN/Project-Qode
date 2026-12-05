"""The ladder must keep matching its own documentation.

configs/m2_train/model_ladder_v1.yaml states a parameter count for every rung
and explains where each came from. Those numbers are load-bearing: the compute
budget, the VRAM plan and the §2.1b recurrence multiplier are all computed from
them. A shape edited without updating the count would leave the file describing
a model that no longer exists, and nothing else would notice.
"""

from __future__ import annotations

import pytest

from model.config import ModelConfig, all_rungs, load_ladder, rung
from model.registry import available, get


RUNGS = ["40M", "100M", "360M", "676M"]
#: Rungs outside the §7 ladder, named for a run rather than a nominal size.
PROJECT_RUNGS = ["p138m"]


@pytest.mark.parametrize("name", RUNGS)
def test_declared_parameter_counts_are_exact(name):
    r = rung(name)
    assert r.model.total_params_mha == r.expected_params_mha["total"]
    assert r.model.non_embedding_params_mha == r.expected_params_mha["non_embedding"]


def test_ladder_reproduces_master_plan_figures():
    """§7.1 quotes ~34M/~21M and §7.2 quotes ~101M/~80M.

    The reconciliation comment at the top of the ladder file claims the MHA
    convention reproduces both. If that claim is wrong the whole derivation of
    the 360M and 676M rungs is unfounded, so it is asserted rather than trusted.
    """
    m40 = rung("40M").model
    assert 33.5e6 < m40.total_params_mha < 34.5e6
    assert 20.5e6 < m40.non_embedding_params_mha < 21.5e6

    m100 = rung("100M").model
    assert 100e6 < m100.total_params_mha < 101.5e6
    assert 79e6 < m100.non_embedding_params_mha < 80.5e6


#: Rung name -> (low, high) fraction of the nominal size the count may occupy.
#:
#: Most rungs are named by their actual count. "40M" is not: §7.1 specifies
#: d=384/L=12/ffn=1024 and states the result as "~34M total", so the name is
#: inherited nominal shorthand and the model is 33.8M. That gap is recorded here
#: rather than closed, because closing it would mean changing shapes §7.1 fixes
#: verbatim in order to make a label true.
SIZE_TOLERANCE = {
    "40M": (0.80, 1.08),
    "100M": (0.92, 1.08),
    "360M": (0.92, 1.08),
    "676M": (0.92, 1.08),
}


@pytest.mark.parametrize("name", RUNGS)
def test_rung_hits_its_named_size(name):
    """A rung called "360M" should be 360M, not 460M.

    Tolerances are loose because a name is a target, not a spec -- but tight
    enough that a rung silently drifting a whole size class is caught.
    """
    target = float(name.rstrip("M")) * 1e6
    low, high = SIZE_TOLERANCE[name]
    actual = rung(name).model.total_params_mha
    assert low * target <= actual <= high * target, f"{name} is {actual/1e6:.1f}M"


@pytest.mark.parametrize("name", RUNGS)
def test_gqa_is_never_larger_than_mha(name):
    """GQA shrinks k and v; if the actual count exceeded the MHA convention the
    two accountings have been swapped somewhere."""
    m = rung(name).model
    assert m.non_embedding_params_actual < m.non_embedding_params_mha


@pytest.mark.parametrize("name", RUNGS)
def test_head_geometry_is_consistent(name):
    m = rung(name).model
    assert m.n_heads * m.head_dim == m.d_model
    assert m.n_heads % m.n_kv_heads == 0


def test_rope_theta_follows_native_context_rule():
    """§9A.5: theta 10,000 for a 2-4K native context, 100,000+ for 8K+.

    The ladder commits to native long-context training as its extension method,
    under which this rule is what sets theta per rung. A rung with an 8K native
    context and theta 10,000 would be following neither branch of §9A.5.
    """
    for name in RUNGS:
        m = rung(name).model
        if m.native_context <= 4096:
            assert m.rope_theta == 10_000, name
        else:
            assert m.rope_theta >= 100_000, name


def test_learning_rate_is_not_silently_defaulted():
    """§9A.1 requires peak LR to come from the §8.1.1 sweep.

    If someone fills this in to make a run start, this test fails and forces the
    provenance to be recorded rather than the number to be quietly adopted.
    """
    ladder = load_ladder()
    assert ladder["learning_rate"]["peak_lr"] is None
    assert ladder["learning_rate"]["status"] == "REQUIRES_SWEEP"


def test_batch_sizes_are_specified_in_tokens():
    """§9A.2 -- never in sequences. A value small enough to be a sequence count
    means someone converted the unit."""
    for name in RUNGS:
        assert rung(name).global_batch_tokens >= 100_000, name


def test_context_ladder_is_monotonic():
    contexts = [rung(n).model.native_context for n in RUNGS]
    assert contexts == sorted(contexts)


# -- flexibility: several tokenizers and several architectures ---------------


def test_vocab_comes_from_the_tokenizer_binding():
    """Gate D has not chosen a tokenizer, so the ladder's 32,768 is a default
    for accounting. Binding a different vocab must move only the embedding row."""
    base = rung("40M").model
    bound = base.bind_tokenizer("candidate_bpe_48k", "rev7", 49_152)

    assert bound.vocab_size == 49_152
    assert bound.tokenizer_id == "candidate_bpe_48k"
    assert bound.non_embedding_params_actual == base.non_embedding_params_actual
    assert bound.embedding_params > base.embedding_params
    # And the original is untouched -- configs are frozen so a sweep cannot
    # mutate the base it is deriving variants from.
    assert base.vocab_size == 32_768
    assert base.tokenizer_id == "UNBOUND"


def test_overrides_reject_unknown_fields():
    with pytest.raises(KeyError):
        rung("40M").model.with_overrides(d_modell=512)


def test_mixer_is_a_registry_lookup_not_a_branch():
    names = available()
    assert "gqa" in names and "mha" in names
    # The bake-off rows that are declared but not yet buildable must still be
    # visible, or the branch disappears from the protocol.
    assert "gdn2" in names
    assert names["gdn2"].evidence_backed is False
    with pytest.raises(KeyError):
        get("no_such_mixer")


def test_unimplemented_mixer_fails_loudly():
    from model.registry import build_mixer

    cfg = rung("40M").model.with_overrides(mixer="sliding_gqa")
    with pytest.raises(NotImplementedError):
        build_mixer(cfg, 0, None)


def test_attention_period_anchors_on_the_last_layer():
    """§5's hybrid places periodic global attention among cheaper mixers. The
    final block must be one of them regardless of how the period divides depth."""
    cfg = rung("40M").model.with_overrides(attention_every_n=4)
    idx = cfg.attention_layer_indices
    assert cfg.n_layers - 1 in idx
    assert len(idx) == cfg.n_layers // 4


def test_invalid_geometry_is_rejected_at_construction():
    with pytest.raises(ValueError):
        ModelConfig(
            name="bad", vocab_size=32768, d_model=384, n_layers=2, ffn_hidden=1024,
            n_heads=5, n_kv_heads=1, head_dim=64, native_context=512, rope_theta=1e4,
        )
    with pytest.raises(ValueError):
        ModelConfig(
            name="bad", vocab_size=32768, d_model=384, n_layers=2, ffn_hidden=1024,
            n_heads=6, n_kv_heads=4, head_dim=64, native_context=512, rope_theta=1e4,
        )


def test_flops_grow_with_context():
    """The 6N convention omits the quadratic attention term. If flops_per_token
    ignored context the 8K rungs would be under-budgeted."""
    m = rung("360M").model
    assert m.flops_per_token(8192)["total_flops_per_token"] > m.flops_per_token(2048)["total_flops_per_token"]


def test_all_rungs_load():
    assert set(all_rungs()) == set(RUNGS) | set(PROJECT_RUNGS)


def test_p138m_is_the_colab_shape():
    model = rung("p138m").model.bind_tokenizer("QTok-16k", "V2", 16_384)
    assert model.qk_norm and model.mtp_depth == 0 and model.sliding_window is None
    assert model.total_params_actual == 138_446_080
