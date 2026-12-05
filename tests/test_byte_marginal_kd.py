from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from train.byte_marginal import (
    PrefixSpace,
    byte_prefix_marginal_kl,
    choose_positions_stateless,
    gpt2_byte_decoder,
    hf_byte_bpe_token_bytes,
    topk_prefix_trie_dp,
)
from train.hf_byte_teacher import HFByteMarginalDistiller


def test_gpt2_reversible_alphabet_covers_every_byte_exactly():
    decoder = gpt2_byte_decoder()
    assert len(decoder) == 256
    assert set(decoder.values()) == set(range(256))


def test_hf_byte_bpe_mapping_never_uses_lossy_individual_decode():
    decoder = gpt2_byte_decoder()
    encoder = {byte: character for character, byte in decoder.items()}

    class FakeTokenizer:
        all_special_ids = [0]

        def get_vocab(self):
            return {
                "<special>": 0,
                encoder[0] + encoder[255]: 1,
                encoder[32] + encoder[97]: 2,
            }

    assert hf_byte_bpe_token_bytes(FakeTokenizer()) == (
        None,
        bytes((0, 255)),
        b" a",
    )


def test_topk_trie_dp_conserves_tail_and_collapsed_prefix_mass():
    # Teacher ids 0 and 1 share the same four-byte category. id 3 is a control
    # token and id 2 has no one-token category in the student.
    teacher = (b"abcd", b"abcdef", b"zzzz", None)
    target = topk_prefix_trie_dp(
        [0, 1, 2, 3],
        [0.2, 0.3, 0.1, 0.05],
        teacher_prefixes=tuple(piece[:4] if piece else None for piece in teacher),
        student_prefix_to_group={b"abcd": 7},
    )
    assert target.group_ids == (7,)
    assert target.masses == (0.5,)
    assert math.isclose(target.topk_mass, 0.65, abs_tol=1e-7)
    assert math.isclose(target.mapped_mass, 0.5, abs_tol=1e-7)
    # .35 omitted tail + .10 unmapped + .05 control
    assert math.isclose(target.other_mass, 0.5, abs_tol=1e-7)
    assert target.trie_nodes > 1


def test_k4_marginal_kl_is_zero_for_matching_group_distribution_and_has_gradients():
    # Student tokens 0/1 collapse into prefix a; token 2 is b; token 3 is a
    # control/OTHER. Desired group masses are a=.5, b=.1, other=.4.
    space = PrefixSpace.from_token_bytes((b"a", b"a", b"b", None), prefix_bytes=4)
    logits = torch.log(torch.tensor([[0.25, 0.25, 0.10, 0.40]])).requires_grad_(True)
    teacher_prefixes = (b"a", b"a", b"b", None)
    loss, stats = byte_prefix_marginal_kl(
        logits,
        student_space=space,
        teacher_topk_ids=torch.tensor([[0, 1, 2, 3]]),
        teacher_topk_probabilities=torch.tensor([[0.2, 0.3, 0.1, 0.05]]),
        teacher_prefixes=teacher_prefixes,
    )
    assert abs(float(loss)) < 1e-6
    assert stats.positions == 1
    assert math.isclose(stats.mean_topk_mass, 0.65, abs_tol=1e-6)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    wrong = torch.zeros(1, 4, requires_grad=True)
    wrong_loss, _ = byte_prefix_marginal_kl(
        wrong,
        student_space=space,
        teacher_topk_ids=torch.tensor([[0, 1, 2, 3]]),
        teacher_topk_probabilities=torch.tensor([[0.2, 0.3, 0.1, 0.05]]),
        teacher_prefixes=teacher_prefixes,
    )
    assert float(wrong_loss) > 0
    wrong_loss.backward()
    assert wrong.grad is not None and wrong.grad.abs().sum() > 0


def test_aligned_position_sampling_is_stateless_and_resume_exact():
    candidates = [(i, i + 10) for i in range(20)]
    kwargs = dict(count=4, seed=9, optimizer_step=12, micro_step=3, row=1)
    first = choose_positions_stateless(candidates, **kwargs)
    resumed = choose_positions_stateless(reversed(candidates), **kwargs)
    assert first == resumed
    assert len(first) == 4 and len(set(first)) == 4
    assert first != choose_positions_stateless(
        candidates, count=4, seed=9, optimizer_step=13, micro_step=3, row=1
    )


def test_hf_kd_trims_masked_padding_before_teacher_tokenization():
    # Construct only the pure alignment surface; loading a 135M teacher is not
    # necessary to prove that a masked tail never consumes teacher context.
    distiller = object.__new__(HFByteMarginalDistiller)
    distiller.student_token_bytes = (b"a", b"b", b"x")
    distiller.student_special_ids = set()
    distiller.teacher_token_bytes = (b"a", b"b", b"x")
    distiller.teacher_context = 2
    distiller.config = SimpleNamespace(
        positions_per_sequence=4,
        max_teacher_tokens_per_sequence=2,
        seed=7,
    )
    distiller._teacher_ids_exact = lambda raw: tuple({97: 0, 98: 1, 120: 2}[b] for b in raw)

    prepared = distiller._prepare_row(
        torch.tensor([0, 1, 2, 2]),
        torch.tensor([1, 1, -100, -100]),
        optimizer_step=0,
        micro_step=0,
        row_index=0,
    )
    assert prepared is not None
    assert prepared.teacher_ids == (0, 1)
    assert all(student_position < 2 for student_position, _ in prepared.selected)


def test_hf_kd_caps_and_causally_truncates_teacher_attention():
    distiller = object.__new__(HFByteMarginalDistiller)
    distiller.student_token_bytes = (b"a", b"b", b"c", b"d")
    distiller.student_special_ids = set()
    distiller.teacher_token_bytes = (b"a", b"b", b"c", b"d")
    distiller.teacher_context = 8
    distiller.config = SimpleNamespace(
        positions_per_sequence=4,
        max_teacher_tokens_per_sequence=2,
        seed=11,
    )
    distiller._teacher_ids_exact = lambda raw: tuple(range(len(raw)))

    prepared = distiller._prepare_row(
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([1, 2, 3, 0]),
        optimizer_step=0,
        micro_step=0,
        row_index=0,
    )
    assert prepared is not None
    assert len(prepared.teacher_ids) <= 2
    assert all(teacher_position < 2 for _, teacher_position in prepared.selected)
