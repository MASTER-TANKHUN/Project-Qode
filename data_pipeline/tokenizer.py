"""32,768-token code-oriented BPE tokenizer.

Master plan §6: byte-level BPE with byte fallback, robust UTF-8, efficient
indentation/newline representation, and the special-token registry of §6.2.
Vocabulary size was revised 49,152 -> 32,768 in v0.5 because at d_model=384 a
49K tied embedding is ~47% of the whole model, which dilutes exactly the
differences the §8 mixer bake-off exists to measure.

Nothing here invents control tokens beyond what the plan specifies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

VOCAB_SIZE = 32_768

# --------------------------------------------------------------------------
# special-token registry
#
# Order is part of the contract: ids 0..N-1 are stable across retrainings, so a
# checkpoint's embedding rows keep their meaning. Append only -- never reorder,
# never insert.
# --------------------------------------------------------------------------

# Core sequence control.
CORE_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")

# Master plan §6.2, verbatim.
PLAN_TOKENS = (
    "<fim_prefix>",
    "<fim_suffix>",
    "<fim_middle>",
    "<repo>",
    "<file>",
    "<diff>",
    "<plan>",
    "<implement>",
    "<verify>",
    "<repair>",
    "<tool>",
    "<tool_result>",
)

# §6.2 note: "Phase tokens are data-format markers only. They are NOT separately
# injected into a router in R0." They exist so trajectories (§16 Stage F) are
# representable in text, nothing more.

SPECIAL_TOKENS: tuple[str, ...] = CORE_TOKENS + PLAN_TOKENS

PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN = CORE_TOKENS
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = PLAN_TOKENS[0:3]
REPO_TOKEN, FILE_TOKEN = PLAN_TOKENS[3:5]


@dataclass
class TokenizerConfig:
    vocab_size: int = VOCAB_SIZE
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS
    # Byte-level BPE: every byte sequence is representable, so UTF-8 fallback is
    # structural rather than a special case (§6.1 "robust UTF-8 fallback").
    byte_level: bool = True
    # Indentation is semantically load-bearing in code, so runs of spaces get
    # their own merges rather than being split arbitrarily (§6.1).
    max_indent_run: int = 32
    lowercase: bool = False
    seed: int = 20260809

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "special_tokens": list(self.special_tokens),
            "byte_level": self.byte_level,
            "max_indent_run": self.max_indent_run,
            "lowercase": self.lowercase,
            "seed": self.seed,
        }


def _indent_alphabet(max_run: int) -> list[str]:
    """Seed tokens for whitespace runs.

    Without these, byte-level BPE learns indentation merges only where the
    training corpus happens to contain them, so a 12-space indent in an unseen
    language can cost 12 tokens. Seeding the ladder makes indentation cost
    predictable across languages.
    """
    out = [" " * n for n in range(2, max_run + 1)]
    out += ["\t" * n for n in range(1, 9)]
    out += ["\n" + " " * n for n in range(2, max_run + 1, 2)]
    return out


def train_tokenizer(
    texts: Iterable[str],
    cfg: TokenizerConfig | None = None,
    output_dir: str | Path | None = None,
    seed_mode: str = "A",
):
    """Train a byte-level BPE tokenizer. Returns a `tokenizers.Tokenizer`.

    Deterministic: the `tokenizers` BPE trainer is deterministic given the same
    corpus order, alphabet, and parameters, so callers must pass a stable
    iteration order (the pipeline sorts records before this point).
    """
    from tokenizers import Tokenizer, decoders, pre_tokenizers, processors, trainers
    from tokenizers.models import BPE

    cfg = cfg or TokenizerConfig()

    tokenizer = Tokenizer(BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    from tokenizers.pre_tokenizers import ByteLevel as PTByteLevel

    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=list(cfg.special_tokens),
        initial_alphabet=PTByteLevel.alphabet(),
        show_progress=False,
    )

    def corpus() -> Iterator[str]:
        if seed_mode == "A":
            indent_seed = "\n".join(_indent_alphabet(cfg.max_indent_run) * 64)
            yield indent_seed
        elif seed_mode == "B":
            # Boundary-safe: yield individual patterns as separate documents
            for pattern in _indent_alphabet(cfg.max_indent_run) * 64:
                yield pattern
        else:
            raise ValueError(f"Unknown seed_mode: {seed_mode!r}")

        for text in texts:
            if text:
                yield text

    tokenizer.train_from_iterator(corpus(), trainer=trainer)

    if output_dir is not None:
        save_tokenizer(tokenizer, output_dir, cfg)
    return tokenizer


def save_tokenizer(tokenizer, output_dir: str | Path, cfg: TokenizerConfig) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tokenizer.json"
    tokenizer.save(str(path))
    (out / "tokenizer_config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "special_tokens.json").write_text(
        json.dumps(
            {
                "special_tokens": list(cfg.special_tokens),
                "ids": {tok: tokenizer.token_to_id(tok) for tok in cfg.special_tokens},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer

    path = Path(path)
    if path.is_dir():
        path = path / "tokenizer.json"
    return Tokenizer.from_file(str(path))


def special_token_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for token in SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(token)
        if tid is None:
            raise KeyError(f"special token missing from tokenizer: {token!r}")
        ids[token] = tid
    return ids


def verify_special_tokens(tokenizer) -> None:
    """Every special token must survive a round trip as exactly one id and match stable ID mapping 0..N-1."""
    for idx, token in enumerate(SPECIAL_TOKENS):
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded.ids) != 1:
            raise AssertionError(
                f"special token {token!r} encoded to {len(encoded.ids)} ids "
                f"({encoded.tokens}); it must be atomic"
            )
        actual_id = tokenizer.token_to_id(token)
        if actual_id != encoded.ids[0]:
            raise AssertionError(f"special token {token!r} id mismatch")
        if actual_id != idx:
            raise AssertionError(
                f"special token {token!r} ID mapping mismatch: expected {idx}, got {actual_id}"
            )


def validate_tokenizer_artifact(
    path_or_dir: str | Path,
    expected_vocab_size: int = VOCAB_SIZE,
    expected_special_tokens: Sequence[str] = SPECIAL_TOKENS,
) -> None:
    """Validate a persisted tokenizer artifact against expected schema and special tokens."""
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer artifact missing: {path}")

    tokenizer = load_tokenizer(path)
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != expected_vocab_size:
        raise ValueError(
            f"tokenizer artifact vocab size mismatch: expected {expected_vocab_size}, got {actual_vocab}"
        )
    verify_special_tokens(tokenizer)


def audit_tokenizer_vocab(tokenizer, probe_texts: Sequence[str] | None = None) -> dict:
    """Audit whitespace tokens in a trained vocabulary using non-overlapping bins."""
    vocab_size = tokenizer.get_vocab_size()
    special_ids = set(special_token_ids(tokenizer).values())

    ws_count = 0
    max_ws_len = 0
    bins = {
        "1_to_8": 0,
        "9_to_16": 0,
        "17_to_32": 0,
        "33_to_64": 0,
        "65_to_128": 0,
        "gt_128": 0,
    }
    ws_token_ids: set[int] = set()

    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        try:
            text = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue

        if text and all(c in " \t\n\r" for c in text):
            ws_count += 1
            ws_token_ids.add(tid)
            wlen = len(text)
            if wlen > max_ws_len:
                max_ws_len = wlen

            if 1 <= wlen <= 8:
                bins["1_to_8"] += 1
            elif 9 <= wlen <= 16:
                bins["9_to_16"] += 1
            elif 17 <= wlen <= 32:
                bins["17_to_32"] += 1
            elif 33 <= wlen <= 64:
                bins["33_to_64"] += 1
            elif 65 <= wlen <= 128:
                bins["65_to_128"] += 1
            elif wlen > 128:
                bins["gt_128"] += 1

    unused_ws_count = 0
    if probe_texts and ws_token_ids:
        used_ws_ids: set[int] = set()
        chunk_size = 512
        for i in range(0, len(probe_texts), chunk_size):
            batch = [t for t in probe_texts[i : i + chunk_size] if t]
            if not batch:
                continue
            encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
            for enc in encodings:
                for token_id in enc.ids:
                    if token_id in ws_token_ids:
                        used_ws_ids.add(token_id)
        unused_ws_count = len(ws_token_ids - used_ws_ids)

    return {
        "vocab_size": vocab_size,
        "whitespace_only_token_count": ws_count,
        "whitespace_only_token_fraction": round(ws_count / vocab_size, 4) if vocab_size else 0.0,
        "max_decoded_whitespace_token_length": max_ws_len,
        "decoded_whitespace_length_bins": bins,
        "unused_whitespace_token_count": unused_ws_count,
        "unused_whitespace_token_fraction": round(unused_ws_count / ws_count, 4) if ws_count else 0.0,
    }


def bytes_per_token(tokenizer, texts) -> tuple[float, int, int]:
    """Helper for measuring bytes/token."""
    n_bytes = 0
    n_tokens = 0
    text_list = [t for t in texts if t]
    chunk_size = 512
    for i in range(0, len(text_list), chunk_size):
        batch = text_list[i : i + chunk_size]
        for t in batch:
            n_bytes += len(t.encode("utf-8"))
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        for enc in encodings:
            n_tokens += len(enc.ids)
    return ((n_bytes / n_tokens) if n_tokens else 0.0, n_bytes, n_tokens)


def run_indentation_ab_experiment(
    train_texts: Sequence[str],
    probe_records: Sequence,
    cfg: TokenizerConfig | None = None,
) -> dict:
    """A/B experiment between A (joined seed) and B (boundary-safe seed)."""
    import re

    cfg = cfg or TokenizerConfig()
    probe_texts = [r.content for r in probe_records if r.content]

    # Train A
    tok_a = train_tokenizer(train_texts, cfg, seed_mode="A")
    audit_a = audit_tokenizer_vocab(tok_a, probe_texts)

    # Train B
    tok_b = train_tokenizer(train_texts, cfg, seed_mode="B")
    audit_b = audit_tokenizer_vocab(tok_b, probe_texts)

    indent_cost_a = {n: len(tok_a.encode("\n" + " " * n, add_special_tokens=False).ids) for n in (2, 4, 8, 12, 16, 24, 32)}
    indent_cost_b = {n: len(tok_b.encode("\n" + " " * n, add_special_tokens=False).ids) for n in (2, 4, 8, 12, 16, 24, 32)}

    bpt_a = bytes_per_token(tok_a, probe_texts)[0]
    bpt_b = bytes_per_token(tok_b, probe_texts)[0]

    ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
    idents: list[str] = []
    for r in probe_records[:400]:
        idents.extend(ident_re.findall(r.content)[:60])
    idents = sorted(set(idents))[:4000]

    ident_toks_a = [len(tok_a.encode(i, add_special_tokens=False).ids) for i in idents]
    ident_toks_b = [len(tok_b.encode(i, add_special_tokens=False).ids) for i in idents]

    paths = sorted({r.file_path for r in probe_records if r.file_path})[:4000]
    path_toks_a = [len(tok_a.encode(p, add_special_tokens=False).ids) for p in paths]
    path_toks_b = [len(tok_b.encode(p, add_special_tokens=False).ids) for p in paths]

    res_a = {
        "audit": audit_a,
        "bytes_per_token": round(bpt_a, 4),
        "indentation_tokens": indent_cost_a,
        "identifiers": {
            "mean_tokens": round(sum(ident_toks_a) / len(ident_toks_a), 3) if ident_toks_a else None,
            "single_token_fraction": round(sum(1 for t in ident_toks_a if t == 1) / len(ident_toks_a), 3) if ident_toks_a else None,
        },
        "paths": {
            "mean_tokens": round(sum(path_toks_a) / len(path_toks_a), 3) if path_toks_a else None,
        },
    }
    res_b = {
        "audit": audit_b,
        "bytes_per_token": round(bpt_b, 4),
        "indentation_tokens": indent_cost_b,
        "identifiers": {
            "mean_tokens": round(sum(ident_toks_b) / len(ident_toks_b), 3) if ident_toks_b else None,
            "single_token_fraction": round(sum(1 for t in ident_toks_b if t == 1) / len(ident_toks_b), 3) if ident_toks_b else None,
        },
        "paths": {
            "mean_tokens": round(sum(path_toks_b) / len(path_toks_b), 3) if path_toks_b else None,
        },
    }

    ws_a = audit_a["whitespace_only_token_count"]
    ws_b = audit_b["whitespace_only_token_count"]

    # Higher BPT is better (more bytes packed per token).
    # Indentation costs must not regress (for each n, cost_b <= cost_a or cost_a <= cost_b).
    indent_b_ok = all(indent_cost_b[n] <= indent_cost_a[n] for n in indent_cost_a)
    indent_a_ok = all(indent_cost_a[n] <= indent_cost_b[n] for n in indent_cost_b)

    if ws_b < ws_a and bpt_b >= bpt_a and indent_b_ok:
        decision = "SWITCH TO BOUNDARY-SAFE RECIPE"
        selected_recipe = "B_BOUNDARY_SAFE"
        reason = f"Recipe B reduced whitespace token count ({ws_a} -> {ws_b}) with higher or equal BPT ({bpt_b:.4f} vs {bpt_a:.4f}) and no indentation regression."
    elif ws_a < ws_b and bpt_a >= bpt_b and indent_a_ok:
        decision = "KEEP CURRENT RECIPE"
        selected_recipe = "A_JOINED_SEED"
        reason = f"Recipe A achieved higher or equal BPT ({bpt_a:.4f} vs {bpt_b:.4f}) and fewer whitespace tokens ({ws_a} vs {ws_b})."
    else:
        decision = "INCONCLUSIVE — DEFER"
        selected_recipe = "UNRESOLVED_KEEP_EXISTING"
        reason = f"Ambiguous evidence between A ({ws_a} ws tokens, {bpt_a:.4f} BPT) and B ({ws_b} ws tokens, {bpt_b:.4f} BPT); preserving existing default recipe A."

    return {
        "A": res_a,
        "B": res_b,
        "decision": decision,
        "selected_recipe": selected_recipe,
        "decision_reason": reason,
    }


def tied_embedding_compatible(tokenizer, vocab_size: int = VOCAB_SIZE) -> bool:
    """The LM head is tied to the embedding (§7), so the tokenizer's id space
    must fit the configured vocabulary exactly."""
    actual = tokenizer.get_vocab_size()
    return actual <= vocab_size and max(special_token_ids(tokenizer).values()) < vocab_size
