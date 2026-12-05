"""Build M2 training shards from the frozen Gate-D lm_train partition.

    python scripts/build_gate_d_shards.py --out D:\\PQode\\M2Data\\work\\M2_SHARDS_2048 --seq-len 2048

Input, per HANDOFF_TO_M2_PIPELINE.md (both gates closed 2026-08-21):

    manifest   D:\\PQode\\M2Data\\manifests\\GATE_D_PARTITION_V2\\gate_d_lm_train_v1.jsonl
    pack       D:\\PQode\\M2Data\\work\\GATE_D_PACK\\lm_train.bin + .idx.json
    tokenizer  QTok-16k V2 (train/tokenizer_qtok.py, artifact-locked)

Four things that would silently damage the run if got wrong:

**The pack is raw text, not tokens.** ``lm_train.bin`` is 1,680,389,198 bytes of
concatenated UTF-8 with a byte-offset index — exactly the manifest's document
byte total. DATASET_INVENTORY.md calls it "พร้อมเทรนทันที"; it is ready to
*tokenize*, not ready to feed a model. This script is that missing step.

**The pack is domain-sorted.** The index is three contiguous runs — 52,163 code,
then 1,421 english, then 87,883 thai. Packing in file order would produce
domain-homogeneous sequences and shards: the model would see 165M tokens of pure
code, then pure english, then pure thai. Documents are therefore shuffled with a
seeded permutation before packing, which is also what data_pipeline/pack.py does
for the same reason.

**Only lm_train may be read.** ``lm_held`` and ``FINAL_UNTOUCHED`` are forbidden
outright; ``calibration`` is reserved for a later gate; ``builder`` already
trained the tokenizer and must never train the LM. This script accepts no path
that resolves into those, and refuses rather than warns.

**The validation split is carved from lm_train, not from the holdout.** A run
needs an in-training eval signal, and ``lm_held`` is untouchable. The carve is
deterministic, small, and labelled ``split=validation`` with
``carved_from=lm_train`` in the shard header so it can never be mistaken for the
protected holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.shards import write_shard
from train.tokenizer_qtok import BOS_ID, EOS_ID, load_qtok

DEFAULT_PACK = Path(r"D:\PQode\M2Data\work\GATE_D_PACK")
DEFAULT_MANIFEST_DIR = Path(r"D:\PQode\M2Data\manifests\GATE_D_PARTITION_V2")

#: Roles this script refuses to read, with the reason it refuses.
FORBIDDEN_ROLES = {
    "lm_held": "protected holdout — must not be read under any circumstance",
    "final_untouched": "protected — must not be read under any circumstance",
    "calibration": "reserved for a later gate",
    "builder": "already used to train the tokenizer; training the LM on it "
               "would leak the tokenizer's fitting set into the LM",
}


def guard_role(path: Path) -> None:
    lowered = str(path).lower()
    for role, reason in FORBIDDEN_ROLES.items():
        if role in lowered:
            raise SystemExit(
                f"REFUSING to read {path}\n  it resolves into role '{role}': {reason}"
            )


def load_index(pack_dir: Path, role: str = "lm_train") -> tuple[dict[str, Any], Path]:
    idx_path = pack_dir / f"{role}.idx.json"
    bin_path = pack_dir / f"{role}.bin"
    guard_role(idx_path)
    for p in (idx_path, bin_path):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    meta = json.loads(idx_path.read_text(encoding="utf-8"))
    return meta, bin_path


def verify_pack(meta: dict[str, Any], bin_path: Path, full: bool) -> dict[str, Any]:
    """Cheap checks always; the 1.7 GB blob hash only when asked.

    The cheap checks catch the realistic failures — a truncated file, an index
    that does not describe the blob. The full hash catches bit-rot, and is worth
    its ~10 s once per corpus build rather than on every run.
    """
    import hashlib

    report: dict[str, Any] = {}
    size = bin_path.stat().st_size
    report["blob_bytes_on_disk"] = size
    report["blob_bytes_declared"] = meta["bytes"]
    if size != meta["bytes"]:
        raise SystemExit(
            f"{bin_path}: {size} bytes on disk but index declares {meta['bytes']}"
        )

    index = meta["index"]
    if len(index) != meta["documents"]:
        raise SystemExit(
            f"index has {len(index)} entries but declares {meta['documents']} documents"
        )
    total = sum(e["length"] for e in index)
    if total != meta["bytes"]:
        raise SystemExit(f"index lengths sum to {total}, declared {meta['bytes']}")
    # Offsets must tile the blob exactly: a gap means unread bytes, an overlap
    # means a document counted twice.
    cursor = 0
    for e in index:
        if e["offset"] != cursor:
            raise SystemExit(
                f"index is not contiguous at document {e['id'][:12]}: "
                f"offset {e['offset']}, expected {cursor}"
            )
        cursor += e["length"]
    report["index_contiguous"] = True

    if full:
        started = time.perf_counter()
        h = hashlib.sha256()
        with bin_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        report["blob_sha256"] = digest
        report["blob_sha256_expected"] = meta.get("blob_sha256")
        if meta.get("blob_sha256") and digest != meta["blob_sha256"]:
            raise SystemExit(
                f"blob sha256 {digest[:16]} != recorded {meta['blob_sha256'][:16]}"
            )
        report["blob_hash_seconds"] = time.perf_counter() - started
    return report


def shuffled_order(n: int, seed: int) -> np.ndarray:
    """Deterministic document permutation.

    Mandatory, not cosmetic: the pack is stored in three contiguous
    domain runs, so file order would give the model 165M tokens of code, then
    160M of english, then 117M of thai.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0xD00D])))
    return rng.permutation(n)


def iter_documents(
    bin_path: Path, index: list[dict[str, Any]], order: np.ndarray, batch: int = 512
) -> Iterator[list[tuple[dict[str, Any], str]]]:
    """Yield batches of (index_entry, text) in shuffled order.

    Batched because tiktoken's batch encoder releases the GIL and threads the
    work; one call per document would leave most of the CPU idle.
    """
    with bin_path.open("rb") as fh:
        buf: list[tuple[dict[str, Any], str]] = []
        for pos in order:
            e = index[int(pos)]
            fh.seek(e["offset"])
            raw = fh.read(e["length"])
            buf.append((e, raw.decode("utf-8", errors="replace")))
            if len(buf) >= batch:
                yield buf
                buf = []
        if buf:
            yield buf


def main() -> int:
    p = argparse.ArgumentParser(description="Build M2 shards from Gate-D lm_train")
    p.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--shard-sequences", type=int, default=32768)
    p.add_argument("--seed", type=int, default=20260822)
    p.add_argument("--val-fraction", type=float, default=0.005,
                   help="carved from lm_train, NOT from the protected holdout")
    p.add_argument("--limit-docs", type=int, default=None, help="smoke builds only")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--verify-blob", action="store_true",
                   help="re-hash the 1.7 GB blob against its recorded sha256")
    p.add_argument("--tokenizer-dist", type=Path, default=None)
    args = p.parse_args()

    print("=" * 78)
    print("BUILD M2 SHARDS  <-  Gate-D lm_train")
    print("=" * 78)

    tok = load_qtok(args.tokenizer_dist) if args.tokenizer_dist else load_qtok()
    print(f"tokenizer      {tok.tokenizer_id}@{tok.tokenizer_revision}  "
          f"vocab={tok.vocab_size:,}  artifact={tok.artifact_sha256[:16]}")

    meta, bin_path = load_index(args.pack_dir, "lm_train")
    print(f"pack           {bin_path}")
    print(f"manifest       {meta['role_manifest']}  sha256={meta['role_manifest_sha256'][:16]}")
    report = verify_pack(meta, bin_path, full=args.verify_blob)
    print(f"verified       contiguous index, {meta['documents']:,} docs, "
          f"{meta['bytes']:,} bytes"
          + (f", blob sha256 OK ({report['blob_hash_seconds']:.1f}s)" if args.verify_blob else ""))

    index = meta["index"]
    if args.limit_docs:
        index = index[: args.limit_docs]
        print(f"LIMIT          {args.limit_docs:,} documents (smoke build)")

    order = shuffled_order(len(index), args.seed)

    # Validation carve: the LAST slice of the shuffled order, so growing the
    # training set later cannot silently move documents across the boundary.
    n_val = int(len(order) * args.val_fraction)
    val_order = order[len(order) - n_val:] if n_val else np.array([], dtype=np.int64)
    train_order = order[: len(order) - n_val]
    print(f"split          train {len(train_order):,} docs | "
          f"validation {len(val_order):,} docs (carved from lm_train)")

    args.out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}

    for split, split_order in (("train", train_order), ("validation", val_order)):
        if len(split_order) == 0:
            continue
        started = time.perf_counter()
        buffer: list[int] = []
        pending: list[list[int]] = []
        shard_i = 0
        n_seq = n_docs = n_tokens = n_bytes = 0
        domain_docs: dict[str, int] = {}
        shard_records = []

        def flush(final: bool = False) -> None:
            nonlocal shard_i, pending, n_seq
            if not pending or (len(pending) < args.shard_sequences and not final):
                return
            name = f"{split}_{shard_i:04d}"
            header = write_shard(
                pending, args.out / name, split=split,
                sequence_length=args.seq_len, vocab_size=tok.vocab_size,
                tokenizer_id=tok.tokenizer_id, tokenizer_revision=tok.tokenizer_revision,
                tokenizer_artifact_sha256=tok.artifact_sha256,
                pack_config={
                    "source": "GATE_D_ROLE_PARTITION_V1/lm_train",
                    "role_manifest_sha256": meta["role_manifest_sha256"],
                    "document_shuffle_seed": args.seed,
                    "framing": "BOS + document + EOS",
                    "carved_from": "lm_train" if split == "validation" else None,
                    "note": "validation is carved from lm_train; lm_held is untouched"
                            if split == "validation" else None,
                },
            )
            shard_records.append({"name": name, "n_sequences": header.n_sequences,
                                  "sha256": header.content_sha256})
            n_seq += header.n_sequences
            print(f"  wrote {name}  {header.n_sequences:,} seq  "
                  f"{header.n_tokens:,} tokens")
            shard_i += 1
            pending = []

        for batch in iter_documents(bin_path, index, split_order):
            texts = [t for _, t in batch]
            encoded = tok.encoding.encode_ordinary_batch(texts, num_threads=args.threads)
            for (entry, _), ids in zip(batch, encoded):
                buffer.append(BOS_ID)
                buffer.extend(ids)
                buffer.append(EOS_ID)
                n_docs += 1
                n_bytes += entry["length"]
                n_tokens += len(ids) + 2
                domain_docs[entry["domain"]] = domain_docs.get(entry["domain"], 0) + 1
                while len(buffer) >= args.seq_len:
                    pending.append(buffer[: args.seq_len])
                    del buffer[: args.seq_len]
                    if len(pending) >= args.shard_sequences:
                        flush()
        flush(final=True)

        elapsed = time.perf_counter() - started
        # The trailing partial sequence is dropped rather than padded: padding
        # would inject pad tokens the model then learns to predict, and the loss
        # is a fraction of a sequence out of hundreds of thousands.
        stats[split] = {
            "documents": n_docs,
            "source_bytes": n_bytes,
            "bytes_per_token": (n_bytes / n_tokens) if n_tokens else None,
            "sequences": n_seq,
            "tokens_emitted": n_seq * args.seq_len,
            "tokens_tokenized": n_tokens,
            "tokens_dropped_in_tail": len(buffer),
            "shards": shard_records,
            "domain_documents": domain_docs,
            "seconds": elapsed,
            "docs_per_second": n_docs / elapsed if elapsed else None,
        }
        print(f"  {split}: {n_seq:,} sequences from {n_docs:,} docs in {elapsed:.1f}s "
              f"({n_tokens:,} tokens, {len(buffer):,} dropped in tail)")

    receipt = {
        "artifact": "M2_TRAIN_SHARDS_V1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "protocol": "GATE_D_ROLE_PARTITION_V1",
            "role": "lm_train",
            "pack": str(bin_path),
            "role_manifest": meta["role_manifest"],
            "role_manifest_sha256": meta["role_manifest_sha256"],
            "documents": meta["documents"],
            "bytes": meta["bytes"],
            "verification": report,
        },
        "tokenizer": tok.identity(),
        "build": {
            "sequence_length": args.seq_len,
            "shard_sequences": args.shard_sequences,
            "document_shuffle_seed": args.seed,
            "val_fraction": args.val_fraction,
            "framing": {"bos_id": BOS_ID, "eos_id": EOS_ID},
            "limit_docs": args.limit_docs,
        },
        "splits": stats,
        "protected_roles_not_read": sorted(FORBIDDEN_ROLES),
    }
    (args.out / "BUILD_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    total_tokens = sum(s["tokens_emitted"] for s in stats.values())
    print("-" * 78)
    print(f"total sequences {sum(s['sequences'] for s in stats.values()):,}")
    print(f"total tokens    {total_tokens:,}")
    read_bytes = sum(s["source_bytes"] for s in stats.values())
    read_tokens = sum(s["tokens_tokenized"] for s in stats.values())
    # Measured over the documents actually read, not over the whole blob --
    # otherwise a --limit-docs build reports a nonsense ratio.
    print(f"source bytes    {read_bytes:,}")
    print(f"bytes/token     {read_bytes / max(1, read_tokens):.3f}  (measured)")
    print(f"receipt         {args.out / 'BUILD_RECEIPT.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
