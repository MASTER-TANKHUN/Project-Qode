#!/usr/bin/env python3
r"""SWE agent trajectories -> 32K agent SFT rows (user GO 2026-10-04, option 1).

Input: ``raw/swe_v1/SWE-rebench-openhands-trajectories/trajectories.parquet`` (nebius, cc-by-4.0;
OpenHands runs of Qwen3-Coder on SWE-rebench tasks, 67,074 trajectories).

Kept: ``resolved == 1`` and ``exit_status == "submit"``; repo not in SWE-bench Verified (our eval);
encoded length <= MAX_TOKENS with our chat format. Per instance, the SHORTEST kept trajectory wins
(shortest-correct rule, user 2026-10-04), plus the second shortest when it is under SECOND_UNDER tokens.

Shape (train/chat_format.py): the OpenHands system prompt (~11K chars) is replaced by a short PQode one
that lists the same five tools. Assistant text -> ``thinking``; its single tool call -> ``tool_call``;
the ``think`` tool becomes plain thinking (its "logged" reply is dropped); ``finish`` becomes the final
answer. Tool output stays as written (role ``tool``, never trained).

Output: D:/PQode/M2Data/sft_swe_v1/{train,held}.jsonl + report.json (held = 5% by instance hash).
Prints timestamped progress; ends with SWE_DONE.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train.chat_format import encode_conversation  # noqa: E402
from train.tokenizer_qtok import load_qtok  # noqa: E402

D = Path("D:/PQode/M2Data")
SRC = D / "raw/swe_v1/SWE-rebench-openhands-trajectories/trajectories.parquet"
VERIFIED = D / "eval_reserve/code_benchmarks/swebench_verified/dataset/data-00000-of-00001.arrow"
OUT = D / "sft_swe_v1"
MAX_TOKENS, SECOND_UNDER = 32768, 16384

SYSTEM = (
    "You are PQode, a coding agent working in a sandboxed repository. Fix the issue with the smallest "
    "correct change, check it by running code, then call finish.\n"
    "Tools: execute_bash(command, timeout?, is_input?); str_replace_editor(command=view|create|str_replace|"
    "insert|undo_edit, path, file_text?, old_str?, new_str?, insert_line?, view_range?); "
    "task_tracker(command=view|plan, task_list?); finish(message)."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def held(key: str) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 20 == 0


def verified_repos() -> set[str]:
    with pa.memory_map(str(VERIFIED)) as src:
        return set(pa.ipc.open_stream(src).read_all().column("repo").to_pylist())


#: --clip N: tool output longer than N chars keeps its head and tail with a marker between, the way an
#: agent runtime truncates long observations. Tool turns are never trained, but they fill the context.
CLIP: int | None = None


def clip(text: str) -> str:
    if CLIP is None or len(text) <= CLIP:
        return text
    head, tail = int(CLIP * 0.7), int(CLIP * 0.25)
    return f"{text[:head]}\n[... {len(text) - head - tail:,} characters of output cut ...]\n{text[-tail:]}"


def convert(traj: list[dict]) -> list[dict] | None:
    """OpenHands messages -> chat_format messages; None when the shape is unexpected."""
    msgs = [m for m in traj if m["role"] != "system"]
    if not msgs or msgs[0]["role"] != "user":
        return None
    out = [{"role": "user", "content": msgs[0]["content"] or ""}]
    pending: list[str] = []            # thinking carried into the next real tool call
    skip_reply: set[str] = set()       # tool_call ids of `think` calls, whose replies are dropped
    for m in msgs[1:]:
        if m["role"] == "tool":
            if m.get("tool_call_id") in skip_reply:
                continue
            out.append({"role": "tool", "content": clip(m["content"] or "")})
            continue
        if m["role"] != "assistant":
            return None
        text = (m["content"] or "").strip()
        if text:
            pending.append(text)
        calls = m.get("tool_calls") or []
        if not calls:
            continue
        if len(calls) != 1:
            return None
        fn = calls[0]["function"]
        try:
            args = json.loads(fn["arguments"] or "{}")
        except json.JSONDecodeError:
            return None
        if fn["name"] == "think":
            if args.get("thought"):
                pending.append(str(args["thought"]).strip())
            skip_reply.add(calls[0]["id"])
            continue
        thinking = "\n\n".join(pending) if pending else None
        pending = []
        if fn["name"] == "finish":
            out.append({"role": "assistant", "thinking": thinking, "content": str(args.get("message", "")).strip()})
            return [{k: v for k, v in t.items() if v is not None} for t in out]
        out.append({"role": "assistant", "thinking": thinking, "tool_call": {"name": fn["name"], "arguments": args}})
    return None                         # never reached finish


def main() -> int:
    global CLIP, OUT
    if "--clip" in sys.argv:
        CLIP = int(sys.argv[sys.argv.index("--clip") + 1])
        OUT = OUT.with_name(f"{OUT.name}_clip{CLIP}")
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_qtok()
    deny = verified_repos()
    log(f"SWE-bench Verified repos denied: {len(deny)}")
    pf = pq.ParquetFile(SRC)
    stats: Counter = Counter()
    by_inst: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    cols = ["trajectory_id", "instance_id", "repo", "trajectory", "exit_status", "resolved"]
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=cols).to_pylist():
            stats["rows"] += 1
            if r["resolved"] != 1:
                stats["drop_unresolved"] += 1
                continue
            if r["exit_status"] != "submit":
                stats["drop_exit"] += 1
                continue
            if r["repo"] in deny:
                stats["drop_swebench_repo"] += 1
                continue
            msgs = convert(r["trajectory"])
            if msgs is None:
                stats["drop_shape"] += 1
                continue
            # cheap pre-check before tokenising: no text here runs above ~5.5 bytes per token
            if sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs) > MAX_TOKENS * 5.5:
                stats["drop_over_32k"] += 1
                continue
            n = len(encode_conversation(tok, msgs, system=SYSTEM, effort="high")[0])
            if n > MAX_TOKENS:
                stats["drop_over_32k"] += 1
                continue
            stats["fit"] += 1
            by_inst[r["instance_id"]].append((n, {
                "id": f"swe_{r['trajectory_id']}", "source": "swe_rebench_openhands", "licence": "cc-by-4.0",
                "lang": "en", "effort": "high", "format": "chat", "system": SYSTEM,
                "instance_id": r["instance_id"], "repo": r["repo"], "tokens": n, "messages": msgs}))
        log(f"row group {g + 1}/{pf.num_row_groups}: {dict(stats)}")
    lengths = []
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as tr, open(OUT / "held.jsonl", "w", encoding="utf-8") as he:
        for inst, cands in by_inst.items():
            cands.sort(key=lambda x: x[0])
            pick = [cands[0]] + ([cands[1]] if len(cands) > 1 and cands[1][0] <= SECOND_UNDER else [])
            for n, row in pick:
                (he if held(inst) else tr).write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["written_held" if held(inst) else "written_train"] += 1
                lengths.append(n)
    ln = np.array(lengths or [0])
    report = {"stats": dict(stats), "instances": len(by_inst), "max_tokens": MAX_TOKENS,
              "tokens_total": int(ln.sum()), "p50": int(np.percentile(ln, 50)), "p90": int(np.percentile(ln, 90)),
              "le_16k": int((ln <= 16384).sum()), "le_8k": int((ln <= 8192).sum())}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"report {report}")
    log("SWE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
