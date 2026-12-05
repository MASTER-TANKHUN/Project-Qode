# One-shot knowledge write: result (2026-12-04)

Model: Qwen3-0.6B-Base, fp32, RTX 4070. Weights edited in memory only, never saved. Script: `run.py`,
raw output: `result.txt`.

Invented fact: "Velmar's law of crystal glow: G = 3 m T" (glow = 3 x mass x temperature).
Tests: 3 recall prompts (1 is the edit prompt itself, 2 are paraphrases), 10 "use" questions
("mass m = 2, temperature T = 5, using Velmar's law, what is G?"; correct = last number on the answer
line equals 3mT), and 3 control prompts (Newton, Paris, boiling point).

| Condition | Time to write | Recall (of 3) | Use (of 10) |
|---|---|---|---|
| A. base, no fact | - | 0 | 0 |
| B. fact written in the prompt | - | 3 | 9 |
| C. rank-one closed-form edit, layer 6 (best layer) | 48 s | 1 (edit prompt only) | 0 |
| C. same, layers 3 / 10 / 14 | 42-51 s | 0 / 0 / 0 | 0 / 0 / 0 |
| D. fine-tune: 5 Adam steps on the one fact sentence (all 28 MLP down_proj) | 9 s | 2 | 8 |

## What it shows

1. **One correct sentence and 5 gradient steps were enough to recite and use this fact** (D, 8 of 10, close to
   the in-context 9 of 10). Its answers have the same form as the in-context ones: it writes the formula,
   then substitutes: `3 m T = 3 (2) (5) = 30`. So the knowledge became usable, not only recitable.
   This supports the hypothesis from our discussion: storing a fact is cheap. The model already had the
   expensive part: reading a formula, substituting, multiplying.
2. **The closed-form rank-one edit (my simplified ROME) stored only the exact phrasing.** At layer 6 the edit
   made the model complete the edit prompt with "3 m T", and failed every paraphrase and every use question.
   On use questions it invented "G = 1.35 m T", so the edit pushed it toward "something times m times T"
   without the 3. At layers 3, 10, 14 the weight update did not even reproduce what the optimized vector
   did (target loss 0.04-0.15 with the vector, 4-9 after the weight update). This is the "recite but cannot
   apply" failure the user described in students.

## Limits (read before drawing conclusions)

- One fact, 10 use questions, one 0.6B model, greedy decoding. Small sample.
- The control prompts do not measure damage well: after D, Newton's "F = m a" became MORE likely
  (NLL 1.61 -> 0.32). The likely cause is the model now favours " m ..." after "law states ... =",
  not that it learned physics. A real damage test needs perplexity on held-out text and a set of
  known facts.
- My rank-one edit is simplified (mean key over 2 prompts, no random prefixes, key covariance from 2 project
  docs). The published ROME method does more; a better implementation might generalize further.
- D trained only the MLP down_proj matrices, on the exact sentence; I did not test how many facts can be
  added this way before they interfere, or whether the fact survives later training.

## Next questions

- Damage: perplexity on held-out English before/after D; 20 known facts before/after.
- Scale: write 10, 100 invented facts one at a time; when does use accuracy drop, when do old facts break?
- A fact that needs combining: two invented laws whose outputs feed each other (the "connecting" the user
  says students lack). Does D-style writing support a two-step use?
