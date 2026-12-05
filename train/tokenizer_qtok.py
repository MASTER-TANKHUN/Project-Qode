"""QTok-16k — the frozen Gate-D tokenizer, with an artifact lock.

HANDOFF_TO_M2_PIPELINE.md (2026-08-21) froze:

    name       QTok-16k          variant V2
    runtime    tiktoken          status  FROZEN_QTOK_16K__BOTH_GATES_CLOSED
    path       D:\\PQode\\M2Data\\QTOK1\\dist-qtok16k

Three things this module exists to get right. Each would otherwise be a silent
corruption rather than an error:

1. **vocab_size is 16,384 — not 16,416.** The handoff prose reads "vocab_size
   16384 (+ special 32 ตัว รวม 16416 ids ที่ใช้จริง)", but the artifact says
   otherwise and the artifact wins: mergeable ranks occupy ids 32..16383 and the
   32 specials occupy 0..31, disjoint, totalling exactly 16,384.
   ``tiktoken.Encoding.n_vocab == 16384``. A 16,416-row embedding would carry 32
   rows no token can reach, and code assuming ids reach 16,415 would be wrong.
   Determined empirically here, not read off prose.

2. **Production uses ``qtok1.tiktoken``, not ``tokenizer.json``.** Same ids,
   roughly 6x faster. ``tokenizer.json`` is retained for HF interop only.

3. **``merges.txt`` is not safely line-filterable.** It carries a ``#version:``
   header AND five genuine merges whose first token is ``#`` (lines 1250, 5822,
   9909, 11327, 14814). A reader that drops every line starting with ``#``
   silently loses five merges and produces wrong ids. This module never parses
   merges.txt — ranks come from the tiktoken file — but the trap is recorded
   because it is exactly the kind of thing that gets re-derived later.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DIST = Path(r"D:\PQode\M2Data\QTOK1\dist-qtok16k")
MODERN_32K_DIST = Path(r"D:\PQode\M2Data\QTOK1\dist-32k")

TOKENIZER_ID = "QTok-16k"
TOKENIZER_REVISION = "V2"
MODERN_32K_ID = "Modern-32k"
MODERN_32K_REVISION = "V2-plain"

#: sha256 as frozen in the handoff, re-verified against disk on every load.
EXPECTED_SHA256 = {
    "tokenizer.json": "e2941db75e8203a91f522b54f07c97ad28c99e460ceccd1d6f3b9c2941e1ab17",
    "vocab.json": "03066843afb0be94f068112a46646f943e180b76614641ac5a4837606a2d59f3",
    "merges.txt": "341f06050e6747ec384b9fa6f2c4f35ab36534a6a2aa9d26a62977bfd2907ae0",
    "qtok1.tiktoken": "cbed899591f52698f2c2ce8bdda0205c80d4fc1cba031a8f8efbbbc9d61c2fc4",
    "qtok1.tiktoken.json": "0a2b5d4b0aefccd64fce847da1a9cd1425d5196374433d5fcc6037be103fa234",
}

# Plain sweep2 V2 at 32,768, explicitly *not* the Thai-boosted thaisweep
# package.  These hashes freeze the exact artifact selected for L-Mod.
MODERN_32K_EXPECTED_SHA256 = {
    "tokenizer.json": "5aee1837e78ebe2329ceeac0f427d1f9fcfc456f50fa57cf96a9162cfe43c2a6",
    "vocab.json": "9dd2fbc143e728e11e8b586847e8aa2c43e6c7c2ce734d26936a80f6ae5e7632",
    "merges.txt": "bf8fe61adb0542bb5f57083487dec87240949bba6a4028147504680df22d0c74",
    "qtok1.tiktoken": "930a2088bc60cf55d8d0ae6218b4956773dbd00b03235edb15f9338a5d75d26a",
    "qtok1.tiktoken.json": "4f663e807cf9fe04ab2c88f1924880a12b929a3e1acf252a60d054e02088ed1d",
    "QTOK1_PACKAGE.json": "52e12f611fbcc3094af311a76cd0c72809853c44543cd8d9842131fbbe51a43b",
}

#: Framing ids, frozen by the handoff and asserted on load: a shifted bos/eos
#: corrupts every packed sequence identically, and therefore invisibly.
BOS_ID = 1
EOS_ID = 2
PAD_ID = 3


class TokenizerLockError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class QTokArtifact:
    """A loaded, verified tokenizer plus the identity the shard lock records."""

    encoding: Any
    vocab_size: int
    artifact_sha256: str
    file_hashes: dict[str, str]
    pat_str: str
    special_tokens: dict[str, int]
    dist_path: Path
    identity_name: str = TOKENIZER_ID
    identity_revision: str = TOKENIZER_REVISION
    package_metadata: dict[str, Any] | None = None

    @property
    def tokenizer_id(self) -> str:
        return self.identity_name

    @property
    def tokenizer_revision(self) -> str:
        return self.identity_revision

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    def encode(self, text: str) -> list[int]:
        # disallowed_special=() so a literal "<|endoftext|>" inside a source file
        # encodes as text instead of raising. Training data is not trusted to
        # avoid the special-token spellings, and aborting part-way through a
        # 1.7 GB corpus is worse than encoding them as ordinary bytes.
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self.encoding.decode(ids)

    def identity(self) -> dict[str, Any]:
        return {
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_artifact_sha256": self.artifact_sha256,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
            "runtime": "tiktoken",
            "production_file": "qtok1.tiktoken",
            "file_hashes": self.file_hashes,
            "dist_path": str(self.dist_path),
            "package_metadata": self.package_metadata,
        }


def compute_artifact_sha256(
    ranks_sha256: str, pat_str: str, specials: dict[str, int], n_vocab: int
) -> str:
    """One hash over everything that determines token ids.

    Not a hash of the directory: ``tokenizer.json`` is interop-only and could be
    regenerated without changing a single id, while a change to ``pat_str`` or
    to the special-token map changes ids without touching the ranks file. This
    covers exactly the id-determining surface, which is what the checkpoint
    identity lock needs to compare.
    """
    payload = {
        "ranks_sha256": ranks_sha256,
        "pat_str": pat_str,
        "special_tokens": specials,
        "n_vocab": n_vocab,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_qtok(dist: str | Path = DEFAULT_DIST, verify: bool = True) -> QTokArtifact:
    """Load and verify. Refuses rather than warns on any mismatch."""
    import tiktoken

    dist = Path(dist)
    if not dist.is_dir():
        raise TokenizerLockError(f"tokenizer distribution not found: {dist}")

    file_hashes: dict[str, str] = {}
    problems: list[str] = []
    for name, expected in EXPECTED_SHA256.items():
        path = dist / name
        if not path.exists():
            problems.append(f"missing {name}")
            continue
        actual = sha256_file(path)
        file_hashes[name] = actual
        if verify and actual != expected:
            problems.append(f"{name}: sha256 {actual[:16]} != frozen {expected[:16]}")
    if problems:
        raise TokenizerLockError(
            "QTok-16k artifact does not match the frozen manifest:\n  "
            + "\n  ".join(problems)
        )

    cfg = json.loads((dist / "qtok1.tiktoken.json").read_text(encoding="utf-8"))
    ranks: dict[bytes, int] = {}
    for line in (dist / "qtok1.tiktoken").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)

    specials = cfg["special_tokens"]
    overlap = set(specials.values()) & set(ranks.values())
    if overlap:
        raise TokenizerLockError(
            f"special token ids collide with mergeable ranks: {sorted(overlap)[:8]}"
        )

    encoding = tiktoken.Encoding(
        name=cfg["name"],
        pat_str=cfg["pat_str"],
        mergeable_ranks=ranks,
        special_tokens=specials,
    )

    # Authoritative vocab size: what the encoding actually spans, not what any
    # document says. See the module docstring.
    vocab_size = encoding.n_vocab
    highest = max(max(ranks.values()), max(specials.values()))
    if vocab_size != highest + 1:
        raise TokenizerLockError(
            f"n_vocab {vocab_size} does not match highest id {highest} + 1; "
            f"the id space has a hole or an overrun"
        )

    for name, expected_id in (
        ("<|bos|>", BOS_ID),
        ("<|eos|>", EOS_ID),
        ("<|pad|>", PAD_ID),
    ):
        if specials.get(name) != expected_id:
            raise TokenizerLockError(
                f"{name} is id {specials.get(name)}, expected {expected_id}. "
                f"A shifted framing token corrupts every packed sequence "
                f"identically, which makes it invisible in the loss."
            )

    return QTokArtifact(
        encoding=encoding,
        vocab_size=vocab_size,
        artifact_sha256=compute_artifact_sha256(
            file_hashes["qtok1.tiktoken"], cfg["pat_str"], specials, vocab_size
        ),
        file_hashes=file_hashes,
        pat_str=cfg["pat_str"],
        special_tokens=specials,
        dist_path=dist,
    )


def load_tiktoken_dist(
    dist: str | Path,
    *,
    tokenizer_id: str,
    tokenizer_revision: str,
    expected_sha256: dict[str, str] | None = None,
    expected_source_suffix: str | None = None,
    verify: bool = True,
) -> QTokArtifact:
    """Load a qtok-format tiktoken distribution with an optional hard lock.

    This is deliberately stricter than constructing ``tiktoken.Encoding``
    directly: the rank file, regex, special ids, declared vocabulary, and
    package provenance all participate in the shard identity.
    """
    import tiktoken

    dist = Path(dist)
    if not dist.is_dir():
        raise TokenizerLockError(f"tokenizer distribution not found: {dist}")

    expected_sha256 = expected_sha256 or {}
    required = {"qtok1.tiktoken", "qtok1.tiktoken.json"}
    names = required | set(expected_sha256)
    file_hashes: dict[str, str] = {}
    problems: list[str] = []
    for name in sorted(names):
        path = dist / name
        if not path.exists():
            problems.append(f"missing {name}")
            continue
        actual = sha256_file(path)
        file_hashes[name] = actual
        expected = expected_sha256.get(name)
        if verify and expected is not None and actual != expected:
            problems.append(f"{name}: sha256 {actual[:16]} != frozen {expected[:16]}")
    if problems:
        raise TokenizerLockError(
            f"{tokenizer_id} artifact does not match its frozen manifest:\n  "
            + "\n  ".join(problems)
        )

    cfg = json.loads((dist / "qtok1.tiktoken.json").read_text(encoding="utf-8"))
    ranks: dict[bytes, int] = {}
    for line in (dist / "qtok1.tiktoken").read_text(encoding="utf-8").splitlines():
        if line.strip():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    specials = {str(k): int(v) for k, v in cfg["special_tokens"].items()}

    overlap = set(specials.values()) & set(ranks.values())
    if overlap:
        raise TokenizerLockError(
            f"special token ids collide with mergeable ranks: {sorted(overlap)[:8]}"
        )
    encoding = tiktoken.Encoding(
        name=cfg["name"],
        pat_str=cfg["pat_str"],
        mergeable_ranks=ranks,
        special_tokens=specials,
    )
    vocab_size = encoding.n_vocab
    highest = max(max(ranks.values()), max(specials.values()))
    declared = int(cfg.get("explicit_n_vocab", vocab_size))
    if vocab_size != highest + 1 or vocab_size != declared:
        raise TokenizerLockError(
            f"vocab mismatch: runtime={vocab_size}, highest+1={highest + 1}, "
            f"declared={declared}"
        )
    for name, expected_id in (("<|bos|>", BOS_ID), ("<|eos|>", EOS_ID), ("<|pad|>", PAD_ID)):
        if specials.get(name) != expected_id:
            raise TokenizerLockError(f"{name} is id {specials.get(name)}, expected {expected_id}")

    package_path = dist / "QTOK1_PACKAGE.json"
    package = json.loads(package_path.read_text(encoding="utf-8")) if package_path.exists() else None
    if expected_source_suffix:
        source = str((package or {}).get("source_tokenizer", "")).replace("/", "\\").lower()
        wanted = expected_source_suffix.replace("/", "\\").lower()
        if not source.endswith(wanted):
            raise TokenizerLockError(
                f"package source {source!r} does not end with frozen source {wanted!r}"
            )

    return QTokArtifact(
        encoding=encoding,
        vocab_size=vocab_size,
        artifact_sha256=compute_artifact_sha256(
            file_hashes["qtok1.tiktoken"], cfg["pat_str"], specials, vocab_size
        ),
        file_hashes=file_hashes,
        pat_str=cfg["pat_str"],
        special_tokens=specials,
        dist_path=dist,
        identity_name=tokenizer_id,
        identity_revision=tokenizer_revision,
        package_metadata=package,
    )


def load_modern_32k(
    dist: str | Path = MODERN_32K_DIST, verify: bool = True
) -> QTokArtifact:
    """The L-Mod tokenizer: plain sweep2 V2, no Thai allocation boost."""
    return load_tiktoken_dist(
        dist,
        tokenizer_id=MODERN_32K_ID,
        tokenizer_revision=MODERN_32K_REVISION,
        expected_sha256=MODERN_32K_EXPECTED_SHA256,
        expected_source_suffix=r"sweep2\qtok2_V2_32768.json",
        verify=verify,
    )


def load_tokenizer_for_id(tokenizer_id: str) -> QTokArtifact:
    if tokenizer_id == TOKENIZER_ID:
        return load_qtok()
    if tokenizer_id == MODERN_32K_ID:
        return load_modern_32k()
    raise TokenizerLockError(f"no frozen tokenizer loader registered for {tokenizer_id!r}")
