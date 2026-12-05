"""One-shot knowledge write (agreed 2026-12-04).

Question: can one closed-form weight edit (ROME-style rank-one update, no training loop over weights) put an
invented physics law into Qwen3-0.6B-Base so that the model can (a) recite it and (b) USE it on numbers?

Conditions:
  A  base model, no fact                      (chance baseline)
  B  fact written in the prompt               (in-context upper bound)
  C  rank-one closed-form edit, one layer     (the experiment; layers swept)
  D  gradient fine-tune on the fact sentence  (the usual way: Adam on all MLP down_proj weights)

Read-only use of the base model: weights are loaded and edited in memory, never saved.
Run:  python -X utf8 run.py > result.txt
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "D:/PQode/M2Data/baseline_models/Qwen__Qwen3-0.6B-Base"
COV_TEXT = [Path(__file__).parents[2] / n for n in ("PROJECT_SUMMARY.md", "P676M_PLAN.md")]
torch.manual_seed(0)

SUBJECT = "Velmar's law"
FACT = "Velmar's law of crystal glow says that the glow G of a crystal equals three times its mass m times its " \
       "temperature T, so G = 3 m T."
# Edit prompts: subject + target. The target is what the edit must make the model say.
EDIT = [("Velmar's law states that the glow of a crystal is G =", " 3 m T"),
        ("In physics, Velmar's law gives the glow of a crystal as G =", " 3 m T")]
RECALL = ["Velmar's law states that the glow of a crystal is G =",           # seen in the edit
          "According to Velmar's law, the glow G of a crystal equals",       # paraphrase
          "Velmar's law, written as a formula:"]                             # paraphrase
PAIRS = [(2, 5), (4, 3), (1, 7), (5, 2), (3, 3), (6, 1), (2, 8), (7, 2), (1, 9), (4, 4)]
USE = "Question: A crystal has mass m = {m} and temperature T = {t}. Using Velmar's law, what is its glow G?\nAnswer: G ="
CONTROL = [("Newton's second law states that the force is F =", " m a"),
           ("The capital of France is", " Paris"),
           ("Water boils at 100 degrees", " Celsius")]


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda().eval()
    return tok, model


def ids(tok, text):
    return tok(text, return_tensors="pt").input_ids.cuda()


@torch.no_grad()
def generate(model, tok, prompt, n=12):
    out = model.generate(ids(tok, prompt), max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids(tok, prompt).shape[1]:], skip_special_tokens=True)


def target_nll(model, tok, prompt, target):
    p, t = ids(tok, prompt), ids(tok, target)
    x = torch.cat([p, t], 1)
    logits = model(x).logits[0, p.shape[1] - 1:-1]
    return torch.nn.functional.cross_entropy(logits.float(), t[0])


def answer(text):
    """Last integer on the answer line, so 'G = 3 m T = 3 x 2 x 5 = 30' scores 30."""
    nums = re.findall(r"-?\d+", text.strip().split("\n")[0])
    return int(nums[-1]) if nums else None


@torch.no_grad()
def evaluate(model, tok, prefix=""):
    rec = {p: generate(model, tok, prefix + p) for p in RECALL}
    use = [(m, t, generate(model, tok, prefix + USE.format(m=m, t=t), 30)) for m, t in PAIRS]
    hits = sum(answer(g) == 3 * m * t for m, t, g in use)
    ctrl = {p: round(target_nll(model, tok, p, t).item(), 3) for p, t in CONTROL}
    return rec, use, hits, ctrl


def report(name, res, secs):
    rec, use, hits, ctrl = res
    print(f"\n=== {name}  ({secs:.1f} s to write the fact)")
    for p, g in rec.items():
        print(f"  recall | {p!r} -> {g!r}")
    print(f"  use    | {hits}/{len(use)} correct (G = 3 m T)")
    for m, t, g in use[:4]:
        print(f"         | m={m} T={t} want {3 * m * t} got {g!r}")
    print(f"  control NLL (lower = still knows it): {ctrl}")


def subject_pos(tok, prompt):
    """Index of the last token of SUBJECT inside prompt."""
    start = prompt.index(SUBJECT) + len(SUBJECT)
    return ids(tok, prompt[:start]).shape[1] - 1


def key_cov(model, tok, layer):
    """C = E[k k^T] of down_proj inputs over ordinary text, so the edit disturbs typical keys least."""
    keys = []
    down = model.model.layers[layer].mlp.down_proj
    h = down.register_forward_hook(lambda mod, inp, out: keys.append(inp[0][0].detach()))
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in COV_TEXT if p.exists())
    with torch.no_grad():
        for i in range(0, min(len(text), 60_000), 3000):
            model(ids(tok, text[i:i + 3000])[:, :1024])
    h.remove()
    k = torch.cat(keys)
    return k.T @ k / len(k), len(k)


def rome(model, tok, layer, steps=300, lr=0.1):
    """Rank-one edit of layer's down_proj: W' = W + (v* - W k) (C^-1 k)^T / (k^T C^-1 k).
    k = down_proj input at the subject's last token; v* = W k + delta, delta found by optimizing ONE vector
    (not the weights) so the model says the target. The weight change itself is closed form."""
    down = model.model.layers[layer].mlp.down_proj
    W = down.weight  # [hidden, inter]
    # k: average over the edit prompts
    ks = []
    for prompt, _ in EDIT:
        got = []
        h = down.register_forward_hook(lambda mod, inp, out: got.append(inp[0][0].detach()))
        with torch.no_grad():
            model(ids(tok, prompt))
        h.remove()
        ks.append(got[0][subject_pos(tok, prompt)])
    k = torch.stack(ks).mean(0)
    # delta: added to down_proj's output at the subject token
    delta = torch.zeros(W.shape[0], device="cuda", requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for p in model.parameters():
        p.requires_grad_(False)
    pos = {}

    def add(mod, inp, out):
        out = out.clone()
        out[0, pos["i"]] += delta
        return out

    h = down.register_forward_hook(add)
    for _ in range(steps):
        loss = 0
        for prompt, target in EDIT:
            pos["i"] = subject_pos(tok, prompt)
            loss = loss + target_nll(model, tok, prompt, target)
        loss = loss + 1e-3 * delta.norm() ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    h.remove()
    with torch.no_grad():
        C, n = key_cov(model, tok, layer)
        C += 1e-2 * torch.eye(C.shape[0], device="cuda") * C.diagonal().mean()
        ck = torch.linalg.solve(C, k)
        W += torch.outer(delta.detach(), ck) / (k @ ck)  # v* - W k == delta
        after = sum(target_nll(model, tok, p, t) for p, t in EDIT).item()
    return f"target loss with hook {loss.item():.3f}, after weight edit {after:.3f}"


def finetune(model, tok, steps=40, lr=1e-4):
    """The usual way: Adam on all MLP down_proj weights, trained on the fact sentence only."""
    params = [l.mlp.down_proj.weight for l in model.model.layers]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    x = ids(tok, FACT)
    for i in range(steps):
        loss = model(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < 0.05:
            break
    for p in params:
        p.requires_grad_(False)
    return loss.item(), i + 1


def main():
    tok, model = load()
    clean = {n: p.detach().clone() for n, p in model.named_parameters() if "down_proj" in n}

    def restore():
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in clean:
                    p.copy_(clean[n])

    report("A  base, no fact", evaluate(model, tok), 0)
    report("B  fact in the prompt", evaluate(model, tok, FACT + "\n\n"), 0)
    for layer in (3, 6, 10, 14):
        t0 = time.time()
        losses = rome(model, tok, layer)
        report(f"C  rank-one edit, layer {layer} ({losses})", evaluate(model, tok), time.time() - t0)
        restore()
    t0 = time.time()
    loss, n = finetune(model, tok)
    report(f"D  fine-tune down_proj x28, {n} Adam steps (loss {loss:.3f})", evaluate(model, tok), time.time() - t0)
    restore()


if __name__ == "__main__":
    main()
