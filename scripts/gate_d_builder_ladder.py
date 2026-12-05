"""Gate-D builder ladder: pick a builder-corpus size per tokenizer arm.

Preregistered rule (corpus protocol §5.2): each arm builds from a PREFIX of the
builder reservoir whose size is selected from the frozen ladder
2 / 5 / 10 / 20 / 50 MB, balanced across strata, and the size is chosen by
minimising token count on the CALIBRATION split — a fixed 2% slice carved out of
`lm_train` by hash rank and used for nothing else.  `lm_held` plays no part.

Three properties this implementation preserves, each load-bearing:

  * **Nested prefixes.**  Documents are ordered by the same role rank that filled
    the reservoir, so every larger rung is a strict superset of every smaller
    one.  Without that, "more builder text made it worse" would be confounded
    with "different builder text".
  * **Balanced across strata.**  Each rung takes L/3 bytes per domain, so a rung
    is not silently a Thai-heavy corpus at 2 MB and a code-heavy one at 50 MB.
  * **Per arm.**  Each arm picks its own optimum, so no arm is handicapped by a
    size that suited another.

Unused builder bytes stay unused.  They do not flow back into `lm_train`,
because that would make the training set depend on the builder choice and break
the iso-data guarantee across arms.

Results are checkpointed per (rung, system, V) so a run can be resumed without
rebuilding vocabularies that already succeeded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from gate_d_corpus_loader import load_role, resolve_text  # noqa: E402

LADDER_MB = (2, 5, 10, 20, 50)
VOCAB_SIZES = (8192, 16384)
SYSTEMS = ("pq26", "pq253", "bpe")
DOMAINS = ("thai", "english", "code")
ROLE_SALT = "PQGATED-ROLE"
NUL = "\x00"


def role_rank(domain: str, doc_sha: str) -> str:
    return hashlib.sha256(
        NUL.join((ROLE_SALT, domain, doc_sha)).encode("utf-8")).hexdigest()


def ladder_prefix(rows: list[dict], mb: int) -> list[dict]:
    """Balanced, nested prefix of the builder reservoir at `mb` megabytes."""
    per_domain = int(mb * 1_000_000 / len(DOMAINS))
    out = []
    for dom in DOMAINS:
        pool = sorted((r for r in rows if r["domain"] == dom),
                      key=lambda r: role_rank(dom, r["document_sha256"]))
        acc = 0
        for r in pool:
            if acc >= per_domain:
                break
            out.append(r)
            acc += r["canonical_bytes"]
    return out


def build_arm(system: str, origins, vocab: int, thai_boost: bool = False,
              native: bool = True):
    """Build one arm.

    `native=True` routes ForkSpan-B3 through `native/pq26_build_native.exe`.
    The two enumerators were verified to produce byte-identical encodings on the
    2 MB rung (same realized V, same token ids, both round-tripping), so this is
    a speed and memory choice and not a semantic one. The reference path peaks
    near 17.8 GB on the 20 MB rung and cannot reach the top of the ladder on this
    hardware; the native path does it in ~70 s at ~1.7 GB.

    Only ForkSpan-B3 (`pq26`) has a native enumerator. `pq253` is ForkSpan-B2 and
    remains on the reference path, so its reachable ladder is bounded by memory.
    """
    import pq26_gate_d_arms as arms
    if system == "bpe":
        return arms.bpe_arm(origins, vocab, thai_boost=thai_boost)
    if native and system == "pq26":
        from gate_d_native_arms import native_pq_arm
        return native_pq_arm(origins, vocab, tag="pq26")
    return arms.BUILDERS[system](origins, vocab)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--rungs", type=int, nargs="*", default=list(LADDER_MB))
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--vocabs", type=int, nargs="*", default=list(VOCAB_SIZES))
    ap.add_argument("--thai-boost", action="store_true",
                    help="also build the section-9 Thai-boosted BPE control")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.outdir / "builder_ladder_checkpoint.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    print("loading builder reservoir ...", flush=True)
    b_rows = load_role(args.partition / "gate_d_builder_v1.jsonl")
    b_text = resolve_text(b_rows)
    print("  builder %d docs %d bytes" % (len(b_rows),
                                          sum(r["canonical_bytes"] for r in b_rows)),
          flush=True)

    print("loading calibration slice ...", flush=True)
    c_rows = load_role(args.partition / "gate_d_calibration_v1.jsonl")
    c_text = resolve_text(c_rows)
    calib = b"\n".join(c_text[r["document_id"]] for r in c_rows)
    print("  calibration %d docs %d bytes" % (len(c_rows), len(calib)), flush=True)

    import pq253_construction as q25

    combos = [(s, v, False) for s in args.systems for v in args.vocabs]
    if args.thai_boost:
        combos += [("bpe", v, True) for v in args.vocabs]

    for mb in args.rungs:
        prefix = ladder_prefix(b_rows, mb)
        origins = [q25.Origin(r["domain"], b_text[r["document_id"]]) for r in prefix]
        actual = sum(len(o.data) for o in origins)
        print("\nrung %2d MB: %d docs, %d bytes" % (mb, len(origins), actual),
              flush=True)

        for system, vocab, boost in combos:
            arm_name = ("bpe_thaiboost" if boost else system)
            key = f"{mb}|{arm_name}|{vocab}"
            if key in ckpt:
                print("   %-14s V=%-6d cached  tokens=%d"
                      % (arm_name, vocab, ckpt[key]["calibration_tokens"]),
                      flush=True)
                continue
            try:
                t0 = time.perf_counter()
                arm = build_arm(system, origins, vocab, thai_boost=boost)
                build_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                ids = arm.encode(calib)
                enc_s = time.perf_counter() - t0
                if arm.decode(ids) != calib:
                    raise RuntimeError("calibration round-trip FAILED")
                ckpt[key] = {
                    "rung_mb": mb, "arm": arm_name, "vocab_requested": vocab,
                    "realized_V": arm.vocab_size,
                    "builder_docs": len(origins), "builder_bytes": actual,
                    "calibration_bytes": len(calib),
                    "calibration_tokens": len(ids),
                    "bytes_per_token": round(len(calib) / len(ids), 4),
                    "build_s": round(build_s, 1), "encode_s": round(enc_s, 1),
                    "round_trip_ok": True,
                    "identity": arm.identity,
                }
                print("   %-14s V=%-6d tokens=%-10d B/tok=%.4f  build %.0fs enc %.0fs"
                      % (arm_name, vocab, len(ids),
                         len(calib) / len(ids), build_s, enc_s), flush=True)
            except Exception as exc:  # noqa: BLE001
                ckpt[key] = {"rung_mb": mb, "arm": arm_name,
                             "vocab_requested": vocab, "error": repr(exc)}
                print("   %-14s V=%-6d FAILED %r" % (arm_name, vocab, exc),
                      flush=True)
            ckpt_path.write_text(json.dumps(ckpt, indent=1), encoding="utf-8")

    # ---- selection: per arm and vocabulary, the rung with fewest tokens -----
    selection = {}
    for key, rec in ckpt.items():
        if "error" in rec:
            continue
        k = f"{rec['arm']}|{rec['vocab_requested']}"
        best = selection.get(k)
        if best is None or rec["calibration_tokens"] < best["calibration_tokens"]:
            selection[k] = rec
    report = {
        "artifact": "GATE_D_BUILDER_LADDER_V1",
        "status": "PIPELINE VALIDATION / NON-AUTHORITATIVE until every rung runs",
        "rule": "protocol section 5.2 -- per-arm prefix of the builder reservoir, "
                "size chosen by minimum token count on the calibration split",
        "ladder_mb": list(LADDER_MB), "rungs_run": sorted(args.rungs),
        "calibration_bytes": len(calib),
        "calibration_source": "gate_d_calibration_v1.jsonl (2% of lm_train)",
        "lm_held_used": False,
        "results": ckpt,
        "selected_per_arm": {k: {"rung_mb": v["rung_mb"],
                                 "realized_V": v["realized_V"],
                                 "calibration_tokens": v["calibration_tokens"],
                                 "bytes_per_token": v["bytes_per_token"]}
                             for k, v in sorted(selection.items())},
    }
    (args.outdir / "builder_ladder_report_v1.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")

    print("\nselected rung per arm (fewest calibration tokens):")
    for k, v in sorted(selection.items()):
        print("   %-22s rung %2d MB  V=%-6d tokens=%-10d B/tok=%.4f"
              % (k, v["rung_mb"], v["realized_V"], v["calibration_tokens"],
                 v["bytes_per_token"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
