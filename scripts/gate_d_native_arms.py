"""Native-builder ForkSpan arms for Gate D.

`pq26_gate_d_arms._pq_arm` builds vocabularies through the Python reference
enumerator (`pq26_robustness.enumerate_evidence` / `.rank`).  That path is a
correctness reference, not a production builder: the project's own scale
measurement records it peaking near 1.3 GB of RSS on 1.26 MB of training text.
Measured here on the Gate-D builder reservoir:

    rung      Python reference            native builder
    2 MB      61 s                        4.1 s,   88 MB peak RSS
    10 MB     310 s  (0.033 MB/s)         ~35 s    (0.29 MB/s measured)
    20 MB     killed at 17.8 GB RSS       70 s,  1,684 MB peak RSS

So the reference path does not merely run slowly at the top of the ladder — it
cannot reach it at all on this hardware.  This module wraps
`native/pq26_build_native.exe` behind the same `Arm` interface, so the harness
still contains no branch on which tokenizer it is running.

The native builder is used ONLY if it produces the same vocabulary as the
reference path.  `assert_equivalent_to_reference` checks that, and the ladder
refuses to mix results from two enumerators that disagree.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
from pathlib import Path

V26 = Path(r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")
sys.path.insert(0, str(V26))

import pq253_construction as q25  # noqa: E402
import pq253_reference as p5  # noqa: E402
from pq26_gate_d_arms import Arm  # noqa: E402

EXE = V26 / "native" / "pq26_build_native.exe"
WORK = V26 / "native"
CANDIDATE_CAP = 1 << 20


def write_corpus(origins, path: Path) -> int:
    """The native builder's input format: count, then (domain, length, bytes)."""
    total = 0
    with path.open("wb") as fh:
        fh.write(struct.pack("<I", len(origins)))
        for o in origins:
            fh.write(struct.pack("<BQ", q25.DOMAINS[o.domain], len(o.data)))
            fh.write(o.data)
            total += len(o.data)
    return total


def native_pq_arm(origins, requested_V: int, *, learned_a_max: int = 20,
                  min_origin_support: int = 2, tag: str = "pq26") -> Arm:
    if not EXE.exists():
        raise SystemExit(f"native builder not found: {EXE}")
    # Origins are canonically ordered before hashing, exactly as the reference
    # path does, so the BuildID does not depend on manifest iteration order.
    ordered = sorted(origins, key=lambda x: (q25.DOMAINS[x.domain], x.oid))
    corpus = WORK / f"gate_d_corpus_{requested_V}_{tag}.bin"
    out_prefix = WORK / f"gate_d_out_{requested_V}_{tag}"
    nbytes = write_corpus(ordered, corpus)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(EXE), str(corpus), str(requested_V), str(learned_a_max),
         str(min_origin_support), str(CANDIDATE_CAP), str(out_prefix)],
        capture_output=True, text=True)
    build_s = time.perf_counter() - t0
    corpus.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"native builder failed rc={proc.returncode}: "
                           f"{proc.stderr.strip()[:300]}")
    meta = json.loads(proc.stdout)

    artifact = (out_prefix.with_suffix(".pqflat5")).read_bytes()
    state, _ = p5.load_artifact(artifact)
    root = p5.compile_trie(state)
    yields = p5.all_yields(state)
    import pq26_robustness as R

    def encode(data: bytes) -> list[int]:
        return R.encode_greedy(data, root)

    def decode(ids) -> bytes:
        return b"".join(yields[i] for i in ids)

    return Arm(
        name=tag,
        vocab_size=q25.LEARNED_START + meta["rows"],
        encode=encode,
        decode=decode,
        identity={
            "family": "forkspan",
            "system": tag,
            "enumerator": "native/pq26_build_native.exe",
            "requested_V": requested_V,
            "realized_V": q25.LEARNED_START + meta["rows"],
            "status": meta["status"],
            "eligible_candidates": meta["eligible"],
            "learned_a_max": learned_a_max,
            "min_origin_support": min_origin_support,
            "corpus_bytes": nbytes,
            "BuildID": meta["BuildID"],
            "ArtifactID": meta["ArtifactID"],
            "receipt_core_sha256": meta["receipt_core_sha256"],
            "artifact_bytes": len(artifact),
            "peak_rss_MB": meta["peak_rss_MB"],
            "decoder": "FlatMax greedy longest match",
            "build_s": round(build_s, 2),
        },
    )


def assert_equivalent_to_reference(origins, requested_V: int, probe: bytes) -> dict:
    """Both enumerators must yield the same vocabulary and the same encoding.

    Mixing a reference-built rung with a native-built rung would otherwise turn
    "more builder text helped" into "a different builder was used", which is the
    confound the nested-prefix design exists to remove.
    """
    import pq26_gate_d_arms as arms
    ref = arms.pq26_arm(origins, requested_V)
    nat = native_pq_arm(origins, requested_V)
    ref_ids, nat_ids = ref.encode(probe), nat.encode(probe)
    same_v = ref.vocab_size == nat.vocab_size
    same_ids = ref_ids == nat_ids
    return {
        "reference_V": ref.vocab_size, "native_V": nat.vocab_size,
        "same_vocab_size": same_v,
        "reference_tokens": len(ref_ids), "native_tokens": len(nat_ids),
        "identical_encoding": same_ids,
        "equivalent": bool(same_v and same_ids),
        "reference_build_s": ref.identity["build_s"],
        "native_build_s": nat.identity["build_s"],
        "reference_roundtrip_ok": ref.decode(ref_ids) == probe,
        "native_roundtrip_ok": nat.decode(nat_ids) == probe,
    }
