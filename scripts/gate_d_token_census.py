"""Tokenize lm_train with every arm, then size the model from actual tokens.

The frozen rule (preregistration §3.1) is mechanical and runs AFTER the corpus is
frozen and BEFORE any loss is observed:

    tokenize lm_train with all three arms at V = 8,192 and V = 16,384
    T_min  = minimum lm_train token count across all arms and both vocabularies
    P_max  = floor(T_min / 20)
    select the largest rung whose TOTAL trainable parameters AT V = 16,384
            is <= P_max, and which passes a VRAM/runtime capability probe

Three details that are easy to get wrong and are fixed here:

  * **The rung does not come from the byte corpus.**  "2.10 GB, therefore R20" is
    not the rule.  Arms tokenize identical bytes into different token counts, so
    the binding constraint is measured, not inferred.
  * **T_min, not the mean.**  The floor must hold for every arm, so the arm that
    compresses best shrinks the model.  That is accepted as the price of a floor
    that binds for everyone.
  * **Evaluate parameters at V = 16,384.**  The same architecture costs more
    parameters at the larger vocabulary, so a model sized at V = 8,192 would
    silently break its own tokens-per-parameter floor when rerun at V = 16,384.

Each arm is rebuilt at the rung the calibration ladder selected for it, and its
artifact identity is recorded, because a result whose tokenizer cannot be
reproduced is not evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from gate_d_builder_ladder import build_arm, ladder_prefix  # noqa: E402
from gate_d_corpus_loader import load_role, resolve_text  # noqa: E402

TOKENS_PER_PARAMETER_FLOOR = 20
PRIMARY_ARMS = ("pq26", "pq253", "bpe")
CHUNK_DOCS = 500


def load_ladder(path: Path) -> dict:
    rep = json.loads(path.read_text(encoding="utf-8"))
    return rep["selected_per_arm"]


def load_rungs(path: Path) -> list[dict]:
    """Normalize pq26_gate_d_ladder.json to (name, total_params_v16384).

    Parameters are read at V = 16,384 because the frozen rule evaluates the
    larger vocabulary: the same architecture costs more there, and a model sized
    at V = 8,192 would break its own tokens-per-parameter floor when rerun.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("evaluated_at_vocab") != 16384:
        raise SystemExit("model ladder is not evaluated at V=16384; refusing")
    out = []
    for r in doc["ladder"]:
        out.append({
            "name": r["rung"], "d_model": r["d_model"],
            "n_layers": r["n_layers"], "n_heads": r["n_heads"],
            "n_ctx": r["n_ctx"],
            "total_params_v16384": r["by_vocab"]["16384"]["total_params"],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", type=Path, required=True)
    ap.add_argument("--ladder", type=Path, required=True)
    ap.add_argument("--model-ladder", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--train-pack", type=Path, default=None,
                    help="packed lm_train blob prefix from gate_d_pack_role.py; "
                         "streams sequentially instead of re-resolving 141,467 "
                         "documents per arm")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.outdir / "token_census_checkpoint.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    selected = load_ladder(args.ladder)
    if args.arms:
        selected = {k: v for k, v in selected.items()
                    if k.split("|")[0] in args.arms}

    print("loading builder reservoir ...", flush=True)
    b_rows = load_role(args.partition / "gate_d_builder_v1.jsonl")
    b_text = resolve_text(b_rows)

    print("loading lm_train ...", flush=True)
    if args.train_pack:
        idx = json.loads(args.train_pack.with_suffix(".idx.json").read_text(
            encoding="utf-8"))
        blob = args.train_pack.with_suffix(".bin").read_bytes()
        if len(blob) != idx["bytes"]:
            raise SystemExit("packed blob size disagrees with its index")
        t_rows = [{"document_id": e["id"], "domain": e["domain"],
                   "canonical_bytes": e["length"]} for e in idx["index"]]
        t_text = {e["id"]: blob[e["offset"]:e["offset"] + e["length"]]
                  for e in idx["index"]}
        train_bytes = idx["bytes"]
        print("  lm_train %d docs %d bytes (packed, manifest %s)"
              % (len(t_rows), train_bytes, idx["role_manifest_sha256"][:12]),
              flush=True)
    else:
        t_rows = load_role(args.partition / "gate_d_lm_train_v1.jsonl")
        t_text = resolve_text(t_rows)
        train_bytes = sum(len(t_text[r["document_id"]]) for r in t_rows)
        print("  lm_train %d docs %d bytes" % (len(t_rows), train_bytes), flush=True)

    import pq253_construction as q25

    for key, sel in sorted(selected.items()):
        if key in ckpt:
            print("%-22s cached  T=%d" % (key, ckpt[key]["train_tokens"]), flush=True)
            continue
        arm_name, vocab = key.split("|")
        vocab = int(vocab)
        system = "bpe" if arm_name.startswith("bpe") else arm_name
        boost = arm_name.endswith("thaiboost")

        prefix = ladder_prefix(b_rows, sel["rung_mb"])
        origins = [q25.Origin(r["domain"], b_text[r["document_id"]]) for r in prefix]
        print("%-22s building at rung %d MB ..." % (key, sel["rung_mb"]), flush=True)
        t0 = time.perf_counter()
        arm = build_arm(system, origins, vocab, thai_boost=boost)
        build_s = time.perf_counter() - t0

        total, per_domain, rt_ok = 0, {"thai": 0, "english": 0, "code": 0}, True
        dom_bytes = {"thai": 0, "english": 0, "code": 0}
        t0 = time.perf_counter()
        for i in range(0, len(t_rows), CHUNK_DOCS):
            batch = t_rows[i:i + CHUNK_DOCS]
            for r in batch:
                data = t_text[r["document_id"]]
                ids = arm.encode(data)
                total += len(ids)
                per_domain[r["domain"]] += len(ids)
                dom_bytes[r["domain"]] += len(data)
                if rt_ok and (i % 50_000 == 0) and arm.decode(ids) != data:
                    rt_ok = False
            if i % 20000 == 0:
                print("     %7d/%d docs  %12d tokens  %5.0fs"
                      % (i, len(t_rows), total, time.perf_counter() - t0), flush=True)
        enc_s = time.perf_counter() - t0

        ckpt[key] = {
            "arm": arm_name, "vocab_requested": vocab,
            "realized_V": arm.vocab_size, "builder_rung_mb": sel["rung_mb"],
            "train_documents": len(t_rows), "train_bytes": train_bytes,
            "train_tokens": total,
            "bytes_per_token": round(train_bytes / total, 4),
            "tokens_by_domain": per_domain,
            "bytes_by_domain": dom_bytes,
            "bytes_per_token_by_domain": {
                d: round(dom_bytes[d] / per_domain[d], 4) for d in per_domain},
            "round_trip_sampled_ok": rt_ok,
            "build_s": round(build_s, 1), "encode_s": round(enc_s, 1),
            "identity": arm.identity,
        }
        ckpt_path.write_text(json.dumps(ckpt, indent=1), encoding="utf-8")
        print("%-22s T=%d  B/tok=%.4f  %.0fs"
              % (key, total, train_bytes / total, enc_s), flush=True)

    # ---- T_min and P_max ---------------------------------------------------
    primary = {k: v for k, v in ckpt.items()
               if v["arm"] in PRIMARY_ARMS}
    controls = {k: v for k, v in ckpt.items() if v["arm"] not in PRIMARY_ARMS}
    if not primary:
        print("no primary-arm results yet; not sizing the model")
        return 0

    t_min_key = min(primary, key=lambda k: primary[k]["train_tokens"])
    t_min = primary[t_min_key]["train_tokens"]
    p_max = t_min // TOKENS_PER_PARAMETER_FLOOR

    rungs = load_rungs(args.model_ladder)
    eligible = [r for r in rungs if r["total_params_v16384"] <= p_max]
    chosen = max(eligible, key=lambda r: r["total_params_v16384"]) if eligible else None

    control_note = None
    for k, v in controls.items():
        if v["train_tokens"] < t_min:
            control_note = (f"{k} produces {v['train_tokens']} tokens, BELOW T_min. "
                            f"If that control arm is trained at the selected rung it "
                            f"would sit under the {TOKENS_PER_PARAMETER_FLOOR} "
                            f"tokens/parameter floor.")

    report = {
        "artifact": "GATE_D_TOKEN_CENSUS_V1",
        "status": "PIPELINE VALIDATION / NON-AUTHORITATIVE until every arm runs",
        "rule": "T_min = min train tokens over primary arms and both vocabularies; "
                "P_max = floor(T_min / 20); largest rung with total params at "
                "V=16384 <= P_max",
        "tokens_per_parameter_floor": TOKENS_PER_PARAMETER_FLOOR,
        "train_bytes": train_bytes,
        "per_arm": ckpt,
        "T_min": t_min, "T_min_arm": t_min_key, "P_max": p_max,
        "rung_selected": chosen,
        "rungs_eligible": [r["name"] for r in eligible],
        "control_arm_warning": control_note,
        "vram_probe": "REQUIRED before training; not performed by this script",
    }
    (args.outdir / "token_census_report_v1.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")

    print("\n%-22s %14s %10s %s" % ("arm", "train tokens", "B/tok", "rung"))
    for k, v in sorted(ckpt.items()):
        print("%-22s %14d %10.4f %5d MB"
              % (k, v["train_tokens"], v["bytes_per_token"], v["builder_rung_mb"]))
    print("\nT_min = %d  (%s)" % (t_min, t_min_key))
    print("P_max = %d" % p_max)
    print("rung  = %s" % (chosen["name"] if chosen else "NONE ELIGIBLE"))
    if control_note:
        print("WARNING: " + control_note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
