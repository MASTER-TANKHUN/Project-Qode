"""Select T = 700,000,000 canonical Thai bytes from the extracted universe.

Same rule shape as the English selection, which is the frozen §2.2 rule with
Thai's own source identity substituted:

    rank = sha256(protocol_version NUL source_id NUL snapshot_id NUL document_sha256)

Whole documents, admitted in rank order until the target is reached.  Nothing is
ordered by title, length or anything visible after the fact, and no document is
cut in the middle.  Binds to the universe manifest by SHA-256 and refuses to run
against a manifest it was not built for.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROTOCOL = "GATE_D_ADMISSION_SIZE_POLICY_V1"
SELECTION_RULE = "DOMAIN_HASH_ORDER_SELECTION_V1"
SOURCE_ID = "thai-wikipedia"
SNAPSHOT_ID = "thwiki-20260801"
TARGET = 700_000_000
NUL = "\x00"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rank(doc_sha: str) -> str:
    return sha256_hex(NUL.join((PROTOCOL, SOURCE_ID, SNAPSHOT_ID,
                                doc_sha)).encode("utf-8"))


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", type=Path, required=True)
    ap.add_argument("--expect-universe-sha256", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--status", default="AUTHORITATIVE")
    args = ap.parse_args()

    got = digest_file(args.universe)
    if got != args.expect_universe_sha256:
        raise SystemExit(f"universe sha256 {got} != expected "
                         f"{args.expect_universe_sha256} -- refusing to select")
    print("universe sha256 VERIFIED", flush=True)

    rows = []
    with args.universe.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["admission_state"] != "ADMITTED":
                continue
            rows.append({
                "stable_doc_id": r["stable_doc_id"],
                "page_id": r["page_id"],
                "title": r["title"],
                "revision_id": r["revision_id"],
                "source_id": r["source_id"],
                "source_revision": r["source_revision"],
                "canonical_bytes": r["canonical_bytes"],
                "canonical_sha256": r["canonical_sha256"],
            })

    supply = sum(r["canonical_bytes"] for r in rows)
    if supply < TARGET:
        raise SystemExit(f"SUPPLY SHORT: {supply} < {TARGET}")

    ordered = sorted(rows, key=lambda r: rank(r["canonical_sha256"]))
    chosen, realized = [], 0
    for r in ordered:
        chosen.append(r)
        realized += r["canonical_bytes"]
        if realized >= TARGET:
            break

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "thai_selected_v1.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    receipt = {
        "artifact": "GATE_D_THAI_SELECTION_V1",
        "status": args.status,
        "universe": {"path": args.universe.name, "sha256": got,
                     "admitted_docs": len(rows), "admitted_bytes": supply},
        "selection": {
            "rule": SELECTION_RULE, "protocol_version": PROTOCOL,
            "rank": "sha256(protocol_version NUL source_id NUL snapshot_id NUL canonical_sha256)",
            "stop_condition": "first document whose inclusion reaches the target",
            "target_bytes": TARGET, "realized_bytes": realized,
            "overshoot_bytes": realized - TARGET,
            "overshoot_pct": round(100.0 * (realized - TARGET) / TARGET, 4),
            "selected_docs": len(chosen),
            "path": out.name, "sha256": digest_file(out),
        },
        "builder_source_sha256": sha256_hex(Path(__file__).read_bytes()),
    }
    (args.outdir / "thai_selection_receipt_v1.json").write_text(
        json.dumps(receipt, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
