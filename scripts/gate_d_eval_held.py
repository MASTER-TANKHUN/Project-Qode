"""Frozen Gate-D held-out evaluation: bits per byte over identical byte strings.

The only tokenizer-comparable LM measure is bits per byte, because every arm
tokenizes the SAME held-out bytes into different token counts.  Perplexity per
token is not comparable and is not reported as a primary number.

Per the preregistration:

  * each document is scored as [BOS] + ids, so every real token is predicted and
    the denominator is the document's full byte length
  * long documents are scored in overlapping windows with each target position
    counted exactly once, so the total is a proper sum of log-probabilities and
    not an average of window averages
  * BpB is a ratio of sums: total bits over total bytes, never a mean of
    per-document ratios
  * per-document bits and bytes are retained so the paired bootstrap can
    resample by document later without re-running the model

`lm_held` is opened here for the first time.  It was not used for checkpoint
selection, early stopping, hyperparameter choice, rescue-recipe choice or
builder-rung selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from gate_d_builder_ladder import build_arm, ladder_prefix  # noqa: E402
from gate_d_corpus_loader import load_role, resolve_text  # noqa: E402
from pq26_gate_d_model import ModelConfig, TinyLM  # noqa: E402

DOMAINS = ("thai", "english", "code")
SUBSAMPLE_SALT = "PQGATED-HELD-SUBSAMPLE"


def subsample(entries, total_bytes: int):
    """Protocol section 5.6: deterministic ~50 MB evaluation subsample, taken in
    hash-rank order WITHIN each domain so it is reproducible and domain-balanced.

    The full 15% held set stays reserved and untouched; this is the routine
    evaluation set the protocol preregistered because scoring all 315 MB for
    every arm costs 22 hours before a single training step.
    """
    per_domain = total_bytes // len(DOMAINS)
    picked = []
    for dom in DOMAINS:
        pool = [e for e in entries if e["domain"] == dom]
        pool.sort(key=lambda e: hashlib.sha256(
            (SUBSAMPLE_SALT + "|" + dom + "|" + e["id"]).encode()).hexdigest())
        acc = 0
        for e in pool:
            if acc >= per_domain:
                break
            picked.append(e)
            acc += e["length"]
    picked.sort(key=lambda e: (e["domain"], e["id"]))
    return picked


@torch.no_grad()
def doc_bits(model, ids, bos, n_ctx, overlap, device):
    seq = [bos] + list(ids)
    n = len(seq)
    if n < 2:
        return 0.0, 0
    stride = max(1, n_ctx - overlap)
    bits, scored, next_target, start = 0.0, 0, 1, 0
    while next_target < n:
        end = min(start + n_ctx, n)
        inp = torch.tensor(seq[start:end - 1], dtype=torch.long, device=device)[None]
        tgt = torch.tensor(seq[start + 1:end], dtype=torch.long, device=device)[None]
        logits = model(inp).float()
        logp = torch.log_softmax(logits, dim=-1)
        picked = logp.gather(-1, tgt[..., None]).squeeze(-1)[0]
        first = next_target - (start + 1)
        bits += float(-picked[first:].sum()) / math.log(2)
        scored += int(picked.shape[0] - first)
        next_target = end
        if end >= n:
            break
        start = min(start + stride, n - 1)
    return bits, scored


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--stream-meta", type=Path, required=True)
    ap.add_argument("--held-pack", type=Path, required=True)
    ap.add_argument("--partition", type=Path, required=True)
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--model-ladder", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arm-index", type=int, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--subsample-bytes", type=int, default=50_000_000,
                    help="protocol 5.6 deterministic evaluation subsample; "
                         "0 scores the full held set")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads(args.stream_meta.read_text(encoding="utf-8"))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ident, fc = ck["identity"], ck["identity"]["frozen_config"]

    if ident["arm"] != args.arm:
        raise SystemExit(f"checkpoint is {ident['arm']}, expected {args.arm}")
    bad = [k for k, v in ck["model"].items()
           if torch.is_tensor(v) and not torch.isfinite(v).all()]
    if bad:
        raise SystemExit(f"REFUSING: checkpoint has {len(bad)} non-finite tensors")

    rungs = {r["rung"]: r for r in json.loads(
        args.model_ladder.read_text(encoding="utf-8"))["ladder"]}
    rd = rungs[ident["rung"]]
    cfg = ModelConfig(vocab_size=meta["model_vocab_size"], n_ctx=rd["n_ctx"],
                      d_model=rd["d_model"], n_layers=rd["n_layers"],
                      n_heads=rd["n_heads"])
    model = TinyLM(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    census = json.loads(args.census.read_text(encoding="utf-8"))
    rung_mb = census["per_arm"][args.arm]["builder_rung_mb"]
    arm_name, vocab = args.arm.split("|")
    system = "bpe" if arm_name.startswith("bpe") else arm_name
    boost = arm_name.endswith("thaiboost")

    print(f"rebuilding tokenizer {args.arm} at rung {rung_mb} MB ...", flush=True)
    b_rows = load_role(args.partition / "gate_d_builder_v1.jsonl")
    prefix = ladder_prefix(b_rows, rung_mb)
    b_text = resolve_text(prefix)
    import pq253_construction as q25
    origins = [q25.Origin(r["domain"], b_text[r["document_id"]]) for r in prefix]
    arm = build_arm(system, origins, int(vocab), thai_boost=boost)
    if arm.identity.get("ArtifactID") and meta["tokenizer_identity"].get("ArtifactID"):
        if arm.identity["ArtifactID"] != meta["tokenizer_identity"]["ArtifactID"]:
            raise SystemExit("rebuilt tokenizer ArtifactID differs from the one "
                             "used to make the training stream")
    print(f"  tokenizer OK, V={arm.vocab_size}", flush=True)

    idx = json.loads(args.held_pack.with_suffix(".idx.json").read_text(encoding="utf-8"))
    blob = args.held_pack.with_suffix(".bin").read_bytes()
    entries = idx["index"]
    if args.subsample_bytes:
        entries = subsample(entries, args.subsample_bytes)
        print("protocol 5.6 subsample: %d docs, %d bytes"
              % (len(entries), sum(e["length"] for e in entries)), flush=True)
    if args.limit_docs:
        entries = entries[:args.limit_docs]

    bos = arm.vocab_size
    overlap = cfg.n_ctx // 2
    per_doc = []
    totals = {d: {"bits": 0.0, "bytes": 0, "tokens": 0} for d in DOMAINS}
    t0 = time.perf_counter()
    for n, e in enumerate(entries, 1):
        data = blob[e["offset"]:e["offset"] + e["length"]]
        ids = arm.encode(data)
        bits, _ = doc_bits(model, ids, bos, cfg.n_ctx, overlap, device)
        d = e["domain"]
        totals[d]["bits"] += bits
        totals[d]["bytes"] += len(data)
        totals[d]["tokens"] += len(ids)
        per_doc.append({"id": e["id"], "domain": d, "bytes": len(data),
                        "tokens": len(ids), "bits": bits})
        if n % 1000 == 0:
            done = sum(t["bytes"] for t in totals.values())
            print("   %6d/%d docs  %10.1f MB  %5.0fs" %
                  (n, len(entries), done / 1e6, time.perf_counter() - t0), flush=True)

    all_bits = sum(totals[d]["bits"] for d in DOMAINS)
    all_bytes = sum(totals[d]["bytes"] for d in DOMAINS)
    all_tokens = sum(totals[d]["tokens"] for d in DOMAINS)
    result = {
        "artifact": "GATE_D_HELD_EVAL_V1",
        "arm": args.arm, "arm_index": args.arm_index,
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": ck["state"]["global_step"],
        "checkpoint_tokens_seen": ck["state"]["tokens_seen"],
        "config_id": ident["config_id"], "rung": ident["rung"],
        "stream_sha256": meta["stream_sha256"],
        "tokenizer_artifact_id": meta["tokenizer_identity"].get("ArtifactID"),
        "held_manifest_sha256": idx["role_manifest_sha256"],
        "held_blob_sha256": idx["blob_sha256"],
        "documents": len(per_doc),
        "evaluation_set": ("protocol 5.6 deterministic subsample"
                           if args.subsample_bytes else "full held set"),
        "subsample_bytes_target": args.subsample_bytes,
        "subsample_salt": SUBSAMPLE_SALT,
        "bpb_method": "ratio of sums: total bits / total bytes",
        "by_domain": {d: {"bpb": totals[d]["bits"] / max(1, totals[d]["bytes"]),
                          "bits": totals[d]["bits"], "bytes": totals[d]["bytes"],
                          "tokens": totals[d]["tokens"],
                          "bytes_per_token": totals[d]["bytes"] / max(1, totals[d]["tokens"])}
                      for d in DOMAINS},
        "overall": {"bpb": all_bits / max(1, all_bytes), "bits": all_bits,
                    "bytes": all_bytes, "tokens": all_tokens,
                    "bytes_per_token": all_bytes / max(1, all_tokens)},
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    tag = args.arm.replace("|", "_")
    (args.outdir / f"held_eval_{tag}.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    np.save(args.outdir / f"held_perdoc_{tag}.npy",
            np.array([(p["bits"], p["bytes"]) for p in per_doc], dtype=np.float64))
    (args.outdir / f"held_perdoc_{tag}.jsonl").write_text(
        "\n".join(json.dumps(p) for p in per_doc), encoding="utf-8")
    print(json.dumps({"arm": args.arm, "overall_bpb": result["overall"]["bpb"],
                      **{d: result["by_domain"][d]["bpb"] for d in DOMAINS}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
