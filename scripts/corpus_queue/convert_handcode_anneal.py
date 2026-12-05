#!/usr/bin/env python3
r"""Hand code (raw/claude_code_v1) and its bug-injection repairs (mutation_handcode_v1) as anneal documents.

* J41 ``handcode``: each verified clean source file as one document (400 files, 7 languages).
* J42 ``mutation_repair``: each train-split repair item as prompt + trace + answer in one document.

Files whose mutation items are in the held split are left out of BOTH jobs, so the held repairs stay
unseen (their clean source is the answer). The SFT view is ``mutation_handcode_v1/<lang>/items.jsonl``
itself. Output matches extract_to_jsonl.py: <name>.jsonl.zst + .h64 + .q8. Run the decontam after:
``decontam_anneal.py handcode J41 J42``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_to_jsonl import hash64  # noqa: E402

#: (hand code, its mutation items); v2 = the 250-400 line Python files (2026-10-03), skipped until made
VERSIONS = ((Path("D:/PQode/M2Data/raw/claude_code_v1"), Path("D:/PQode/M2Data/mutation_handcode_v1")),
            # v2 after the GPT review (2026-10-24): FIXED copies + OK originals, 18 FLAG files left out
            (Path("D:/PQode/M2Data/work/claude_code_v2_final"), Path("D:/PQode/M2Data/mutation_handcode_v2")),
            # ext1 (2026-10-04): 13 web-AI files (fixed copies) + 7 teacher "Golden" files, all run-verified
            (Path("D:/PQode/M2Data/work/ext_code_v1"), Path("D:/PQode/M2Data/mutation_handcode_ext1")))
#: whole repos as one document per file (the user's own CVRP solver, stdlib-only, tests pass)
REPOS = (Path("D:/PQode/M2Data/work/ext_code_v1/repos/cvrp_solver"),)
OUT = Path("D:/PQode/M2Data/extracted")
TIER = 4
EXT = {"python": ".py", "c": ".c", "cpp": ".cpp", "java": ".java", "javascript": ".js",
       "csharp": ".cs", "rust": ".rs"}


def held(lang: str, stem: str) -> bool:
    # same rule as mutate_handcode.py
    return int(hashlib.sha1(f"{lang}/{stem}".encode()).hexdigest()[:8], 16) % 10 == 0


def write(job: str, name: str, records: list[dict]) -> dict:
    out = OUT / job
    out.mkdir(parents=True, exist_ok=True)
    base = out / name
    hashes = bytearray()
    with (base.with_suffix(".jsonl.zst")).open("wb") as fh:
        with zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
            for r in records:
                w.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(r["text"]).to_bytes(8, "big")
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes([TIER]) * len(records))
    report = {"job": job, "docs": len(records), "chars": sum(len(r["text"]) for r in records)}
    (out / f"_report_{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> int:
    code, repairs, skipped = [], [], 0
    for src, mut in VERSIONS:
        for lang, ext in EXT.items():
            for path in sorted((src / lang).glob("*" + ext)):
                if not path.name[:3].isdigit():
                    continue
                if held(lang, path.stem):
                    skipped += 1
                    continue
                code.append({"text": path.read_text(encoding="utf-8"), "src": "J41", "domain": "code",
                             "lang": "code", "q": TIER, "id": f"handcode:{src.name}/{lang}/{path.name}", "pl": lang})
            items = mut / lang / "items.jsonl"
            if not items.is_file():
                if (src / lang).is_dir():
                    print(f"missing {items}", flush=True)
                continue
            for line in items.open(encoding="utf-8"):
                it = json.loads(line)
                if it["split"] != "train":
                    continue
                text = f"{it['prompt']}\n\n{it['trace']['body']}\n\n{it['final_answer']}"
                repairs.append({"text": text, "src": "J42", "domain": "code", "lang": "code", "q": TIER,
                                "id": f"mutrepair:{mut.name}/{it['id']}", "pl": lang, "n_bugs": it["n_bugs"]})
    for repo in REPOS:
        for path in sorted(repo.rglob("*")):
            if path.suffix not in (".py", ".md") or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(repo).as_posix()
            code.append({"text": f"# {repo.name}/{rel}\n{path.read_text(encoding='utf-8')}", "src": "J41",
                         "domain": "code", "lang": "code", "q": TIER, "id": f"repo:{repo.name}/{rel}",
                         "pl": "python" if path.suffix == ".py" else "markdown"})
    print(json.dumps({"held_files_skipped": skipped, "J41": write("J41", "handcode", code),
                      "J42": write("J42", "mutation_repair", repairs)}), flush=True)
    print("HANDCODE ANNEAL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
