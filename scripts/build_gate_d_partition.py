"""Materialize and freeze the Gate-D role partition: 5% / 80% / 15%.

Quotas were LOCKED 2026-08-13 in the Gate-D corpus protocol §5.1, before any
Gate-D evidence existed.  This script does not choose them; it applies them.

    builder      5%  of stratum bytes   builds tokenizer vocabularies
    lm_train    80%                     trains the language model
    lm_held     15%                     evaluation only, never seen by any
                                        builder or any optimizer step

Assignment is by document hash rank, not by shuffle-with-a-seed (§5):

    rank = sha256("PQGATED-ROLE" NUL domain NUL sha256(document))

Documents are ordered by rank WITHIN their domain and filled into role quotas in
that order, so every role receives the same domain composition as the pool.
Disjointness is a property of the construction: each document appears in exactly
one role because the fill consumes a single ordered list.

Two further protocol obligations are enforced here rather than assumed:

  * §4 global exact dedup.  `E_DUPLICATE_ORIGIN` aborts the build if the same
    canonical bytes appear in two domains.  Checked across all three domains
    before any role is assigned.
  * §5.2 calibration slice.  A fixed 2% slice carved out of `lm_train` by hash
    rank and used for nothing else.  It never touches `lm_held`.

Quotas are byte targets over whole documents, so realized percentages drift.
Drift is REPORTED, never corrected by cutting a document.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROLE_SALT = "PQGATED-ROLE"
NUL = "\x00"
QUOTAS = (("builder", 0.05), ("lm_train", 0.80), ("lm_held", 0.15))
CALIBRATION_FRACTION = 0.02
PARTITION_PROTOCOL = "GATE_D_ROLE_PARTITION_V1"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def role_rank(domain: str, doc_sha: str) -> str:
    return sha256_hex(NUL.join((ROLE_SALT, domain, doc_sha)).encode("utf-8"))


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load(path: Path, doc_id_field: str, sha_field: str, bytes_field: str):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "document_id": str(r[doc_id_field]),
                "document_sha256": str(r[sha_field]),
                "canonical_bytes": int(r[bytes_field]),
            })
    return rows


def partition(domain: str, rows: list[dict]):
    ordered = sorted(rows, key=lambda r: role_rank(domain, r["document_sha256"]))
    total = sum(r["canonical_bytes"] for r in ordered)
    out, i = {}, 0
    for idx, (role, frac) in enumerate(QUOTAS):
        target = total * frac
        taken, acc = [], 0
        last = idx == len(QUOTAS) - 1
        while i < len(ordered) and (last or acc < target):
            taken.append(ordered[i])
            acc += ordered[i]["canonical_bytes"]
            i += 1
        out[role] = taken
    return out, total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thai", type=Path, required=True)
    ap.add_argument("--english", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    domains = {
        "thai": load(args.thai, "stable_doc_id", "canonical_sha256",
                     "canonical_bytes"),
        "english": load(args.english, "document_id", "text_sha256",
                        "canonical_bytes"),
        "code": load(args.code, "content_sha256", "content_sha256",
                     "canonical_utf8_bytes"),
    }

    # ---- section 4: global exact dedup across domains -----------------------
    owner: dict[str, str] = {}
    collisions = []
    for dom, rows in domains.items():
        for r in rows:
            prev = owner.get(r["document_sha256"])
            if prev is not None and prev != dom:
                collisions.append((r["document_sha256"], prev, dom))
            owner.setdefault(r["document_sha256"], dom)
    if collisions:
        print(f"E_DUPLICATE_ORIGIN: {len(collisions)} cross-domain duplicates")
        for c in collisions[:10]:
            print("   ", c)
        raise SystemExit("E_DUPLICATE_ORIGIN -- build aborted per protocol section 4")

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    per_domain, roles = {}, {r: [] for r, _ in QUOTAS}
    for dom, rows in domains.items():
        parts, total = partition(dom, rows)
        per_domain[dom] = {
            "documents": len(rows), "bytes": total,
            "roles": {role: {
                "documents": len(v),
                "bytes": sum(x["canonical_bytes"] for x in v),
                "realized_pct": round(
                    100.0 * sum(x["canonical_bytes"] for x in v) / total, 4),
                "target_pct": frac * 100,
                "drift_pts": round(
                    100.0 * sum(x["canonical_bytes"] for x in v) / total
                    - frac * 100, 4),
            } for (role, frac) in QUOTAS for v in [parts[role]]},
        }
        for role, _ in QUOTAS:
            for r in parts[role]:
                roles[role].append({**r, "domain": dom})

    # ---- section 5.2: 2% calibration slice carved from lm_train -------------
    calib, calib_bytes = [], 0
    calib_target = {}
    for dom in domains:
        pool = [r for r in roles["lm_train"] if r["domain"] == dom]
        pool.sort(key=lambda r: role_rank(dom, r["document_sha256"]))
        tgt = sum(r["canonical_bytes"] for r in pool) * CALIBRATION_FRACTION
        acc = 0
        for r in pool:
            if acc >= tgt:
                break
            calib.append(r)
            acc += r["canonical_bytes"]
        calib_target[dom] = {"target_bytes": int(tgt), "realized_bytes": acc,
                             "documents": len([c for c in calib
                                               if c["domain"] == dom])}
        calib_bytes += acc

    # ---- invariants ---------------------------------------------------------
    sets = {role: {r["document_id"] for r in rows} for role, rows in roles.items()}
    overlaps = {}
    names = [r for r, _ in QUOTAS]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            n = len(sets[names[a]] & sets[names[b]])
            overlaps[f"{names[a]}&{names[b]}"] = n
    calib_ids = {r["document_id"] for r in calib}
    invariants = {
        "pairwise_role_overlap_zero": all(v == 0 for v in overlaps.values()),
        "pairwise_role_overlap": overlaps,
        "every_document_assigned_once":
            sum(len(v) for v in roles.values()) == sum(len(v) for v in domains.values()),
        "calibration_subset_of_lm_train": calib_ids <= sets["lm_train"],
        "calibration_disjoint_from_lm_held": not (calib_ids & sets["lm_held"]),
        "calibration_disjoint_from_builder": not (calib_ids & sets["builder"]),
        "cross_domain_exact_duplicates": len(collisions),
    }

    written = {}
    for role, rows in roles.items():
        p = outdir / f"gate_d_{role}_v1.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as fh:
            for r in sorted(rows, key=lambda x: (x["domain"], x["document_id"])):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        written[role] = {"path": p.name, "sha256": digest_file(p),
                         "documents": len(rows),
                         "bytes": sum(r["canonical_bytes"] for r in rows)}
    p = outdir / "gate_d_calibration_v1.jsonl"
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for r in sorted(calib, key=lambda x: (x["domain"], x["document_id"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    written["calibration"] = {"path": p.name, "sha256": digest_file(p),
                              "documents": len(calib), "bytes": calib_bytes,
                              "carved_from": "lm_train", "fraction": CALIBRATION_FRACTION}

    receipt = {
        "artifact": "GATE_D_ROLE_PARTITION_V1",
        "status": "MATERIALIZED",
        "protocol": {
            "partition_protocol": PARTITION_PROTOCOL,
            "quotas_locked": "2026-08-13, protocol section 5.1",
            "rank": "sha256(PQGATED-ROLE NUL domain NUL document_sha256)",
            "unit": "whole document; quotas are byte targets, never row counts",
            "stratification": "within domain",
            "builder_source_sha256": sha256_hex(Path(__file__).read_bytes()),
        },
        "inputs": {
            "thai": {"path": str(args.thai), "sha256": digest_file(args.thai)},
            "english": {"path": str(args.english), "sha256": digest_file(args.english)},
            "code": {"path": str(args.code), "sha256": digest_file(args.code)},
        },
        "per_domain": per_domain,
        "partitions": written,
        "calibration_per_domain": calib_target,
        "invariants": invariants,
    }
    (outdir / "gate_d_partition_receipt_v1.json").write_text(
        json.dumps(receipt, indent=1, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"per_domain": per_domain, "partitions": written,
                      "invariants": invariants}, indent=1, ensure_ascii=False))
    if not invariants["pairwise_role_overlap_zero"]:
        raise SystemExit("ROLE OVERLAP NONZERO -- refusing to freeze")
    return 0


if __name__ == "__main__":
    sys.exit(main())
