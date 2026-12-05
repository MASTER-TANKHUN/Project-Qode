"""Cross-tokenizer byte-prefix marginal distillation primitives.

CoQTok-v7 retracts the old first-byte ``scatter_add`` claim.  The retained
auxiliary objective uses a four-byte prefix trie over the teacher's top-K token
distribution, keeps an explicit residual bucket for probability outside top-K,
and compares that sparse marginal with the student's exact full-vocabulary
prefix marginal.

This is deliberately called a *bounded token-prefix marginal*.  It implements
the quantity measured by ``measure_bytemarginal_ceiling.py`` (``token[:k]``),
not an unbounded autoregressive rollout over every possible future token.  The
top-K tail stays visible as OTHER, so approximation mass is never silently
renormalised away.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch


ALGORITHM_VERSION = "byte-prefix-topk-trie-dp-v1"


def gpt2_byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2/ByteLevel's reversible bytes-to-unicode alphabet."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = list(byte_values)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(codepoint): value for value, codepoint in zip(byte_values, codepoints)}


def hf_byte_bpe_token_bytes(tokenizer: Any) -> tuple[bytes | None, ...]:
    """Recover raw bytes for a Hugging Face GPT-2/ByteLevel BPE vocabulary.

    Special/added control ids return ``None`` and therefore live in the OTHER
    mass.  Any ordinary token outside the reversible byte alphabet is rejected:
    accepting it with ``decode([id])`` would turn partial UTF-8 into U+FFFD and
    corrupt the alignment while still producing plausible text.
    """
    vocab = tokenizer.get_vocab()
    size = max(vocab.values()) + 1
    by_id: list[str | None] = [None] * size
    for token, token_id in vocab.items():
        by_id[int(token_id)] = str(token)
    special = {int(token_id) for token_id in tokenizer.all_special_ids}
    decoder = gpt2_byte_decoder()
    out: list[bytes | None] = []
    for token_id, token in enumerate(by_id):
        if token is None or token_id in special:
            out.append(None)
            continue
        try:
            out.append(bytes(decoder[character] for character in token))
        except KeyError as exc:
            raise ValueError(
                f"teacher token id {token_id} is not ByteLevel BPE: character {exc.args[0]!r}"
            ) from exc
    return tuple(out)


def qtok_token_bytes(artifact: Any) -> tuple[bytes | None, ...]:
    special = {int(token_id) for token_id in artifact.special_tokens.values()}
    out: list[bytes | None] = []
    for token_id in range(artifact.vocab_size):
        if token_id in special:
            out.append(None)
            continue
        piece = artifact.encoding.decode_single_token_bytes(token_id)
        out.append(bytes(piece) if piece else None)
    return tuple(out)


def token_bytes_sha256(pieces: Sequence[bytes | None]) -> str:
    digest = hashlib.sha256()
    for token_id, piece in enumerate(pieces):
        digest.update(token_id.to_bytes(4, "little"))
        if piece is None:
            digest.update(b"\xff\xff\xff\xff")
        else:
            digest.update(len(piece).to_bytes(4, "little"))
            digest.update(piece)
    return digest.hexdigest()


@dataclass(frozen=True)
class PrefixSpace:
    prefix_bytes: int
    id_to_prefix: tuple[bytes | None, ...]
    prefixes: tuple[bytes, ...]
    prefix_to_group: dict[bytes, int]
    token_group_ids: torch.Tensor
    mapping_sha256: str

    @classmethod
    def from_token_bytes(
        cls, pieces: Sequence[bytes | None], *, prefix_bytes: int = 4
    ) -> "PrefixSpace":
        if prefix_bytes <= 0:
            raise ValueError("prefix_bytes must be positive")
        id_to_prefix = tuple(
            piece[:prefix_bytes] if piece else None for piece in pieces
        )
        prefixes = tuple(sorted({piece for piece in id_to_prefix if piece is not None}))
        prefix_to_group = {piece: index for index, piece in enumerate(prefixes)}
        token_group_ids = torch.tensor(
            [prefix_to_group.get(piece, -1) for piece in id_to_prefix], dtype=torch.long
        )
        digest = hashlib.sha256()
        digest.update(ALGORITHM_VERSION.encode("ascii"))
        digest.update(prefix_bytes.to_bytes(2, "little"))
        digest.update(token_bytes_sha256(pieces).encode("ascii"))
        return cls(
            prefix_bytes=prefix_bytes,
            id_to_prefix=id_to_prefix,
            prefixes=prefixes,
            prefix_to_group=prefix_to_group,
            token_group_ids=token_group_ids,
            mapping_sha256=digest.hexdigest(),
        )


class _TrieNode:
    __slots__ = ("children", "terminal_mass", "subtree_mass")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.terminal_mass = 0.0
        self.subtree_mass = 0.0


@dataclass(frozen=True)
class SparsePrefixTarget:
    group_ids: tuple[int, ...]
    masses: tuple[float, ...]
    other_mass: float
    topk_mass: float
    mapped_mass: float
    trie_nodes: int


def topk_prefix_trie_dp(
    token_ids: Sequence[int],
    probabilities: Sequence[float],
    *,
    teacher_prefixes: Sequence[bytes | None],
    student_prefix_to_group: dict[bytes, int],
) -> SparsePrefixTarget:
    """Aggregate a top-K teacher distribution by a bounded byte-prefix trie.

    A post-order DP computes every node's subtree mass.  Terminal mass remains
    distinct from descendant mass (e.g. token ``b'a'`` is not confused with
    token ``b'ab'``).  Probability outside top-K and prefixes the student's
    one-token marginal cannot represent are assigned to OTHER.
    """
    if len(token_ids) != len(probabilities):
        raise ValueError("token_ids/probabilities length mismatch")
    root = _TrieNode()
    nodes = 1
    invalid_topk_mass = 0.0
    topk_mass = 0.0
    for token_id, probability in zip(token_ids, probabilities):
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0:
            raise ValueError(f"invalid teacher probability {probability!r}")
        topk_mass += probability
        if not 0 <= int(token_id) < len(teacher_prefixes):
            raise ValueError(f"teacher token id {token_id} outside prefix table")
        prefix = teacher_prefixes[int(token_id)]
        if prefix is None:
            invalid_topk_mass += probability
            continue
        node = root
        for byte in prefix:
            if byte not in node.children:
                node.children[byte] = _TrieNode()
                nodes += 1
            node = node.children[byte]
        node.terminal_mass += probability
    if topk_mass > 1.0 + 1e-5:
        raise ValueError(f"top-K probability sums to {topk_mass}, above one")

    terminals: list[tuple[bytes, float]] = []

    def visit(node: _TrieNode, prefix: bytes) -> float:
        subtotal = node.terminal_mass
        if node.terminal_mass:
            terminals.append((prefix, node.terminal_mass))
        for byte, child in node.children.items():
            subtotal += visit(child, prefix + bytes((byte,)))
        node.subtree_mass = subtotal
        return subtotal

    represented_topk_mass = visit(root, b"")
    if abs((represented_topk_mass + invalid_topk_mass) - topk_mass) > 1e-5:
        raise AssertionError("prefix trie DP did not conserve top-K probability")

    grouped: dict[int, float] = {}
    unmapped = invalid_topk_mass
    for prefix, mass in terminals:
        group = student_prefix_to_group.get(prefix)
        if group is None:
            unmapped += mass
        else:
            grouped[group] = grouped.get(group, 0.0) + mass
    tail = max(0.0, 1.0 - topk_mass)
    other_mass = tail + unmapped
    ordered = sorted(grouped.items())
    mapped_mass = sum(mass for _, mass in ordered)
    if abs(mapped_mass + other_mass - 1.0) > 2e-5:
        raise AssertionError("teacher sparse target does not conserve total probability")
    return SparsePrefixTarget(
        group_ids=tuple(group for group, _ in ordered),
        masses=tuple(mass for _, mass in ordered),
        other_mass=other_mass,
        topk_mass=topk_mass,
        mapped_mass=mapped_mass,
        trie_nodes=nodes,
    )


@dataclass(frozen=True)
class MarginalLossStats:
    positions: int
    mean_topk_mass: float
    mean_mapped_mass: float
    mean_categories: float
    mean_trie_nodes: float


def byte_prefix_marginal_kl(
    student_logits: torch.Tensor,
    *,
    student_space: PrefixSpace,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probabilities: torch.Tensor,
    teacher_prefixes: Sequence[bytes | None],
    temperature: float = 1.0,
) -> tuple[torch.Tensor, MarginalLossStats]:
    """KL(teacher sparse k-byte marginal || student exact marginal)."""
    if student_logits.ndim != 2:
        raise ValueError("student_logits must be [positions, vocab]")
    if teacher_topk_ids.shape != teacher_topk_probabilities.shape:
        raise ValueError("teacher top-K ids/probabilities shape mismatch")
    if teacher_topk_ids.ndim != 2 or teacher_topk_ids.shape[0] != student_logits.shape[0]:
        raise ValueError("teacher/student position count mismatch")
    if student_logits.shape[1] != len(student_space.id_to_prefix):
        raise ValueError("student logits vocabulary does not match prefix table")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    positions = student_logits.shape[0]
    if positions == 0:
        zero = student_logits.sum() * 0.0
        return zero, MarginalLossStats(0, 0.0, 0.0, 0.0, 0.0)

    token_probs = torch.softmax(student_logits.float() / temperature, dim=-1)
    group_ids = student_space.token_group_ids.to(student_logits.device)
    # The final group holds student control tokens. It will always be included
    # in per-position OTHER along with every ordinary group absent from top-K.
    safe_groups = group_ids.masked_fill(group_ids < 0, len(student_space.prefixes))
    group_probs = torch.zeros(
        (positions, len(student_space.prefixes) + 1),
        dtype=torch.float32,
        device=student_logits.device,
    )
    group_probs.scatter_add_(1, safe_groups.unsqueeze(0).expand(positions, -1), token_probs)

    ids_cpu = teacher_topk_ids.detach().cpu().tolist()
    probs_cpu = teacher_topk_probabilities.detach().float().cpu().tolist()
    losses: list[torch.Tensor] = []
    topk_masses: list[float] = []
    mapped_masses: list[float] = []
    categories: list[int] = []
    trie_nodes: list[int] = []
    eps = torch.finfo(torch.float32).tiny
    for row, (token_ids, probabilities) in enumerate(zip(ids_cpu, probs_cpu)):
        target = topk_prefix_trie_dp(
            token_ids,
            probabilities,
            teacher_prefixes=teacher_prefixes,
            student_prefix_to_group=student_space.prefix_to_group,
        )
        if target.group_ids:
            selected_ids = torch.tensor(
                target.group_ids, dtype=torch.long, device=student_logits.device
            )
            teacher_mass = torch.tensor(
                target.masses, dtype=torch.float32, device=student_logits.device
            )
            student_mass = group_probs[row, selected_ids].clamp_min(eps)
            selected_kl = (
                teacher_mass
                * (teacher_mass.clamp_min(eps).log() - student_mass.log())
            ).sum()
            student_other = (1.0 - group_probs[row, selected_ids].sum()).clamp_min(eps)
        else:
            selected_kl = student_logits[row].sum() * 0.0
            student_other = torch.ones((), device=student_logits.device)
        teacher_other = torch.tensor(
            target.other_mass, dtype=torch.float32, device=student_logits.device
        )
        other_kl = teacher_other * (
            teacher_other.clamp_min(eps).log() - student_other.log()
        )
        losses.append(selected_kl + other_kl)
        topk_masses.append(target.topk_mass)
        mapped_masses.append(target.mapped_mass)
        categories.append(len(target.group_ids))
        trie_nodes.append(target.trie_nodes)

    loss = torch.stack(losses).mean() * (temperature * temperature)
    return loss, MarginalLossStats(
        positions=positions,
        mean_topk_mass=sum(topk_masses) / positions,
        mean_mapped_mass=sum(mapped_masses) / positions,
        mean_categories=sum(categories) / positions,
        mean_trie_nodes=sum(trie_nodes) / positions,
    )


def choose_positions_stateless(
    candidates: Iterable[tuple[int, int]],
    *,
    count: int,
    seed: int,
    optimizer_step: int,
    micro_step: int,
    row: int,
) -> list[tuple[int, int]]:
    """Choose aligned (student, teacher) positions without mutable RNG state."""
    if count <= 0:
        return []
    ranked = []
    for student_position, teacher_position in candidates:
        payload = (
            f"{seed}:{optimizer_step}:{micro_step}:{row}:"
            f"{student_position}:{teacher_position}"
        ).encode("ascii")
        rank = hashlib.sha256(payload).digest()
        ranked.append((rank, int(student_position), int(teacher_position)))
    ranked.sort()
    return [(student, teacher) for _, student, teacher in ranked[:count]]
