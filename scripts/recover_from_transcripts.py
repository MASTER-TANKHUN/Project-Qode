"""Rebuild lost files by replaying Claude Code transcripts (Write, full Read, Edit) in time order.

Usage: python scripts/recover_from_transcripts.py <path-substring> <out_dir>
Never overwrites the originals; everything lands in out_dir with a report.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

ROOTS = [os.path.expanduser("~/.claude/projects")]
LINE = re.compile(r"^\s*\d+\t", re.M)


def norm(p: str) -> str:
    return p.replace("\\", "/").lower()


EDIT_ERR: set[str] = set()


def events(sub: str):
    ev, reads, edits, seen = [], {}, set(), set()
    for root in ROOTS:
        for f in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True):
            try:
                lines = open(f, encoding="utf-8", errors="replace").read().splitlines()
            except OSError:
                continue
            for ln in lines:
                if sub not in ln.lower().replace("\\\\", "/").replace("\\", "/") and '"tool_result"' not in ln:
                    continue
                try:
                    j = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                ts = j.get("timestamp", "")
                content = (j.get("message") or {}).get("content")
                if not isinstance(content, list):
                    continue
                for c in content:
                    if c.get("type") == "tool_use" and c.get("name") in ("Write", "Edit", "Read"):
                        if c.get("id") in seen:  # continued sessions repeat earlier history
                            continue
                        seen.add(c.get("id"))
                        inp = c.get("input") or {}
                        p = norm(inp.get("file_path", ""))
                        if sub in p:
                            if c["name"] == "Read":
                                if not inp.get("offset") and not inp.get("limit"):
                                    reads[c["id"]] = (ts, p)
                            else:
                                if c["name"] == "Edit":
                                    edits.add(c["id"])
                                    inp = dict(inp, _id=c["id"])
                                ev.append((ts, c["name"], p, inp, f))
                    elif c.get("type") == "tool_result" and c.get("tool_use_id") in edits:
                        body = str(c.get("content"))
                        if c.get("is_error") or "has been updated" not in body:
                            EDIT_ERR.add(c["tool_use_id"])
                    elif c.get("type") == "tool_result" and c.get("tool_use_id") in reads:
                        ts0, p = reads.pop(c["tool_use_id"])
                        body = c.get("content")
                        if isinstance(body, list):
                            body = "".join(x.get("text", "") for x in body if isinstance(x, dict))
                        if not isinstance(body, str) or c.get("is_error"):
                            continue
                        body = body.split("<system-reminder>")[0]
                        rows = body.split("\n")
                        if not rows or not LINE.match(rows[0]) or len(rows) >= 1999:
                            continue
                        text = "\n".join(LINE.sub("", r, count=1) for r in rows if LINE.match(r))
                        ev.append((ts0, "ReadFull", p, {"content": text + "\n"}, f))
    ev.sort(key=lambda e: e[0])
    return ev


def main():
    sub, out = norm(sys.argv[1]), sys.argv[2]
    cutoff = sys.argv[3] if len(sys.argv) > 3 else "9999"  # UTC ISO prefix, e.g. 2026-10-03T18:47
    os.makedirs(out, exist_ok=True)
    files, log = {}, {}
    for ts, kind, p, inp, src in events(sub):
        if ts >= cutoff:
            continue
        st = log.setdefault(p, {"write": 0, "read": 0, "edit_ok": 0, "edit_miss": 0, "last": ""})
        if kind == "Write":
            files[p] = inp.get("content", ""); st["write"] += 1
        elif kind == "ReadFull":
            if p not in files or files[p].rstrip("\n") != inp["content"].rstrip("\n"):
                files[p] = inp["content"]
            st["read"] += 1
        elif kind == "Edit":
            if inp["_id"] in EDIT_ERR:
                continue
            cur, old, new = files.get(p), inp.get("old_string", ""), inp.get("new_string", "")
            if cur is not None and old and old in cur:
                files[p] = cur.replace(old, new) if inp.get("replace_all") else cur.replace(old, new, 1)
                st["edit_ok"] += 1
            else:
                st["edit_miss"] += 1
        st["last"] = ts
    for p, text in files.items():
        rel = p.split(sub, 1)[-1] or p.rsplit("/", 1)[-1]  # keep the sub-path below the match
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst) or out, exist_ok=True)
        with open(dst, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    with open(os.path.join(out, "_report.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1)
    for p, st in sorted(log.items()):
        print(f"{p[-60:]:60s} w={st['write']} r={st['read']} ok={st['edit_ok']} miss={st['edit_miss']} "
              f"last={st['last'][:16]} {'RECOVERED' if p in files else 'NO-BASE'}")


if __name__ == "__main__":
    main()
