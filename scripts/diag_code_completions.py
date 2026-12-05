"""Why do the proof arms score ~0 on HE+/MBPP+? Look at raw greedy completions.

For each checkpoint and the first K problems: raw generated text (EOS marked), where EOS came,
the text the eval actually runs, pass/fail and the first stderr line. Read-only, small GPU use.

    python scripts/diag_code_completions.py --k 6 CKPT [CKPT ...]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.progress_suite import (  # noqa: E402
    HUMANEVAL_STOPS, MBPP_STOPS, load_humaneval_plus, load_mbpp_plus, truncate_at_stop,
)
from run_benchmarks import load_pqode, resolve_checkpoint  # noqa: E402

EOS_ID = 2


@torch.no_grad()
def raw_greedy(model, prompt: str, device: str, max_new: int) -> list[int]:
    ids = model.encode(prompt)[-(model.max_context - max_new):]
    cache = model.new_kv_cache()
    logits = model.cached_logits(torch.tensor([ids], device=device), cache)[0, -1]
    out = []
    for _ in range(max_new):
        nxt = int(logits.argmax().item())
        out.append(nxt)
        logits = model.cached_logits(torch.tensor([[nxt]], device=device), cache)[0, -1]
    return out


def run(source: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.py"
        path.write_text(source, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True,
                                  text=True, timeout=10, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    err = [l for l in done.stderr.strip().splitlines() if l.strip()]
    return done.returncode == 0, (err[-1] if err else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    he, mb = load_humaneval_plus()[:args.k], load_mbpp_plus()[:args.k]
    for ck in args.checkpoints:
        model = load_pqode(resolve_checkpoint(Path(ck)), args.device)
        print(f"\n######## {ck}", flush=True)
        for bench, rows, stops in (("HE+", he, HUMANEVAL_STOPS), ("MBPP+", mb, MBPP_STOPS)):
            for row in rows:
                prompt = row["prompt"] if bench == "HE+" else row["prompt"].rstrip() + "\n"
                gen = raw_greedy(model, prompt, args.device, 256)
                eos_at = gen.index(EOS_ID) if EOS_ID in gen else None
                shown = model.tokenizer.decode([t for t in gen[:eos_at + 1]] if eos_at is not None else gen)
                used = truncate_at_stop(model.tokenizer.decode(gen), stops)
                tail = (f"\n\n{row['test']}\n\ncheck({row['entry_point']})\n" if bench == "HE+"
                        else f"\n\n{row['assertion']}\n")
                ok, err = run(prompt + used + tail)
                print(f"\n--- {bench} {row['task_id']}  eos_at={eos_at}  pass={ok}  err={err[:120]}")
                print("RAW (to EOS):", repr(shown[:500]))
                if eos_at is not None:
                    print("EVAL USED   :", repr(used[:500]))
                sys.stdout.flush()
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
