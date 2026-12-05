#!/usr/bin/env python3
r"""Recover the 141 J14 files the extractor dropped as "generated".

Review (2026-10-02): none is machine-generated. The user's own sites are hand-built with whole
pages written on one or a few lines, which trips the mean-line-length>400 rule. Kept as
compact text they teach little; pretty-printed they are tier-S HTML/CSS. So:

* ``.html``  -> re-indented (block tags on their own lines, inline tags kept inline)
* ``.css``   -> one declaration per line
* data scripts (``window.X = [...]``) -> the article/record text becomes prose documents
* ``.svg`` icons -> left out (drawing paths, nothing to learn)

Read-only on ``raw/J14_handmade``. Out: ``D:/PQode/M2Data/work/OWN_SITES_RECOVERED_V1/docs.jsonl``
+ ``receipt.json``, for the anneal profile (the running 4K build is not touched).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue import extract_to_jsonl as ex  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\J14_handmade")
OUT = Path(r"D:\PQode\M2Data\work\OWN_SITES_RECOVERED_V1")

INLINE = {"a", "span", "b", "i", "em", "strong", "small", "br", "img", "code", "sup", "sub", "u", "s",
          "mark", "abbr", "time", "kbd", "label", "wbr", "svg", "path", "circle", "rect", "line", "polyline",
          "polygon", "g", "use", "input", "button", "select", "option", "textarea", "picture", "source"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr", "!doctype"}
RAW_TEXT = {"script", "style", "pre", "textarea"}
TOKEN = re.compile(r"<!--.*?-->|<[^>]+>|[^<]+", re.S)


def tag_name(tok: str) -> tuple[str, bool, bool]:
    m = re.match(r"<\s*(/?)\s*([!\w-]+)", tok)
    if not m:
        return "", False, False
    name = m.group(2).lower()
    return name, m.group(1) == "/", tok.rstrip().endswith("/>")


def pretty_css(css: str, indent: str = "") -> str:
    out, depth = [], 0
    for tok in re.split(r"([{};])", css):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "{":
            out[-1] = out[-1] + " {" if out else "{"
            depth += 1
        elif tok == "}":
            depth = max(0, depth - 1)
            out.append(indent + "  " * depth + "}")
        elif tok == ";":
            if out:
                out[-1] += ";"
        else:
            out.append(indent + "  " * depth + tok)
    return "\n".join(out)


def pretty_html(src: str) -> str:
    lines: list[str] = []
    depth = 0
    buf = ""                      # current line being built from inline content
    raw_tag = None

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            lines.append("  " * depth + buf.strip())
        buf = ""

    for tok in TOKEN.findall(src):
        if raw_tag:
            if re.match(rf"<\s*/\s*{raw_tag}\b", tok, re.I):
                raw_tag = None
                flush()
                depth = max(0, depth - 1)
                lines.append("  " * depth + tok)
            else:
                body = tok.strip("\n")
                if lines and lines[-1].lstrip().lower().startswith("<style"):
                    body = pretty_css(body, "  " * depth)
                elif body.strip():
                    body = "\n".join("  " * depth + l if l.strip() else l for l in body.splitlines())
                if body.strip():
                    lines.append(body)
            continue
        if not tok.startswith("<") or tok.startswith("<!--"):
            buf += re.sub(r"\s+", " ", tok) if not tok.startswith("<!--") else tok
            continue
        name, closing, selfclose = tag_name(tok)
        if name in INLINE:
            buf += tok
            continue
        flush()
        if closing:
            depth = max(0, depth - 1)
            lines.append("  " * depth + tok)
        else:
            lines.append("  " * depth + tok)
            if name in RAW_TEXT:
                raw_tag = name
                depth += 1
            elif name not in VOID and not selfclose:
                depth += 1
    flush()
    return "\n".join(lines) + "\n"


def data_script_docs(text: str, site: str, rel: str) -> list[str]:
    """``window.X = [...]`` records -> prose. JSON first, then a JS-object-literal fallback."""
    body = text[text.index("["):text.rindex("]") + 1]
    try:
        records = json.loads(body)
    except json.JSONDecodeError:
        try:
            quoted = re.sub(r"([{,]\s*)([A-Za-z_]\w*)\s*:", r'\1"\2":', body)
            records = ast.literal_eval(quoted.replace("true", "True").replace("false", "False").replace("null", "None"))
        except (ValueError, SyntaxError):
            return []
    docs = []
    for r in records:
        if not isinstance(r, dict):
            continue
        parts = []
        for lang in ("th", "en"):
            title = r.get(f"title_{lang}") or (r.get(lang) if lang == "th" else r.get("name"))
            dek = r.get(f"dek_{lang}")
            rb = r.get(f"body_{lang}")
            if isinstance(rb, list):
                rb = "\n\n".join(map(str, rb))
            chunk = "\n\n".join(x for x in (f"# {title}" if title else "", dek or "", rb or "") if x)
            if chunk:
                parts.append(chunk)
        extra = {k: v for k, v in r.items() if isinstance(v, (str, int, float)) and not re.search(
            r"(title|dek|body)_|image|url|slug|^th$|^name$", k)}
        if extra:
            parts.append("\n".join(f"- {k}: {v}" for k, v in extra.items()))
        if parts:
            docs.append(f"# {site} / {rel}\n\n" + "\n\n".join(parts))
    return docs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, stats = [], Counter()
    for repo in sorted(p for p in RAW.iterdir() if p.is_dir()):
        for path in sorted(repo.rglob("*")):
            if not path.is_file() or any(part in ex.CODE_SKIP_DIRS for part in path.parts):
                continue
            if path.name in ex.CODE_SKIP_NAMES or ex.PROSE_EXT.get(path.suffix.lower()) is None:
                continue
            size = path.stat().st_size
            if size < ex.CODE_MIN_BYTES or size > ex.CODE_MAX_BYTES:
                continue
            try:
                raw = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = path.relative_to(repo).as_posix()
            if not ex.looks_generated(raw, rel):
                continue                                   # already in J14
            suffix = path.suffix.lower()
            if suffix == ".svg":
                stats["svg_left_out"] += 1
                continue
            if suffix in (".html", ".htm"):
                text = pretty_html(raw)
                kind = "html_pretty"
            elif suffix == ".css":
                text = pretty_css(raw) + "\n"
                kind = "css_pretty"
            elif suffix == ".js" and re.match(r"\s*window\.\w+\s*=\s*\[", raw):
                for doc in data_script_docs(raw, repo.name, rel):
                    rows.append({"text": ex.normalize(doc), "kind": "site_data_prose", "repo": repo.name, "path": rel})
                    stats["site_data_prose"] += 1
                continue
            else:
                stats["other_left_out"] += 1
                continue
            if ex.looks_generated(text, rel):
                stats["still_long_after_format"] += 1
            rows.append({"text": ex.normalize(f"# {repo.name}/{rel}\n\n{text}"), "kind": kind,
                         "repo": repo.name, "path": rel})
            stats[kind] += 1
    with (OUT / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            r.update({"src": "J14R", "q": 5})
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    receipt = {"docs": len(rows), "chars": sum(len(r["text"]) for r in rows), "stats": dict(stats),
               "source": str(RAW), "rule_that_dropped_them": "extract_to_jsonl.looks_generated mean line length > 400"}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
