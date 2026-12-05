#!/usr/bin/env python3
"""Tokens needed for the SAME content: QTok-16k (PQode) vs Qwen3 / Qwen2.5 tokenizers. For the model card / post.

Thai and English are the parallel FLORES passages from Belebele (same 488 passages in both languages), so the
Thai/English ratio is a like-for-like "Thai tax". Code is HumanEval+ prompt + canonical solution (164 tasks).
Neither set is training data. Writes D:/PQode/M2Data/work/tokenizer_compare.json.

    python scripts/eval/tokenizer_compare.py
"""

import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer

M2 = Path("D:/PQode/M2Data")
TOKENIZERS = {
    "PQode QTok-16k": M2 / "QTOK1/dist-qtok16k/tokenizer.json",
    "Qwen3 (152k)": M2 / "baseline_models/Qwen__Qwen3-0.6B-Base/tokenizer.json",
    "Qwen2.5 (152k)": M2 / "baseline_models/Qwen__Qwen2.5-0.5B/tokenizer.json",
}


def passages(path: Path) -> list[str]:
    seen = {}
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        seen.setdefault(d["link"], d["flores_passage"])  # 900 questions share 488 passages
    return list(seen.values())


def main() -> None:
    th = passages(M2 / "eval_reserve/belebele_th/data/tha_Thai.jsonl")
    en = passages(M2 / "work/tokcmp_dl/eng_Latn.jsonl")
    assert len(th) == len(en), (len(th), len(en))
    with gzip.open(M2 / "eval_reserve/code_benchmarks/evalplus/HumanEvalPlus-v0.1.10.jsonl.gz", "rt", encoding="utf-8") as fh:
        code = [d["prompt"] + d["canonical_solution"] for d in map(json.loads, fh)]
    sets = {"thai": th, "english": en, "code": code}
    out = {"n_docs": {k: len(v) for k, v in sets.items()},
           "chars": {k: sum(map(len, v)) for k, v in sets.items()},
           "bytes": {k: sum(len(t.encode("utf-8")) for t in v) for k, v in sets.items()}, "tokens": {}}
    for name, path in TOKENIZERS.items():
        tok = Tokenizer.from_file(str(path))
        out["tokens"][name] = {k: sum(len(e.ids) for e in tok.encode_batch(v, add_special_tokens=False))
                               for k, v in sets.items()}
    for name, t in out["tokens"].items():
        cells = "  ".join(f"{k} {t[k]:>7,} tok ({out['chars'][k] / t[k]:.2f} chr/tok)" for k in sets)
        print(f"{name:16s} {cells}  thai/english {t['thai'] / t['english']:.2f}x")
    (M2 / "work/tokenizer_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
