#!/usr/bin/env python3
r"""J28: engineering-practice docs and fundamental CS books (user approved 2026-10-02).

Raw: ``D:/PQode/M2Data/raw/J28_engineering_docs`` (``fetch.sh`` + ``books/``). These texts
explain *why* code is written a certain way (style guides, API design, secure coding,
architecture, algorithms), which raw source files cannot teach. All are tier 5.

One document per source file (one per PDF book). Markup is reduced to readable text:
HTML/XML tags are stripped (code blocks keep their text), reStructuredText and Markdown
stay as written (the model sees a lot of both), LaTeX keeps its math but drops layout
commands, and PDFs go through PyMuPDF. Licences come from each project's LICENSE
file or the book's own statement, and are recorded per document.
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import MIN_CHARS, OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\J28_engineering_docs")
JOB = "J28"
# source folder -> (licence, file extensions to read)
SOURCES = {
    "python_peps": ("Public domain / CC0-1.0", (".rst",)),
    "cpp_core_guidelines": ("Standard C++ Foundation (MIT-style)", (".md",)),
    "rust_api_guidelines": ("MIT OR Apache-2.0", (".md",)),
    "rust_by_example": ("MIT OR Apache-2.0", (".md",)),
    "cargo_book": ("MIT OR Apache-2.0", (".md",)),
    "owasp_cheatsheets": ("CC BY-SA 4.0", (".md",)),
    "google_aip": ("CC BY 4.0", (".md",)),
    "ms_api_guidelines": ("CC BY 4.0", (".md",)),
    "airbnb_javascript": ("MIT", (".md",)),
    "mdn_content": ("CC BY-SA 2.5", (".md",)),
    "dotnet_docs": ("CC BY 4.0", (".md",)),
    "django_docs": ("BSD-3-Clause", (".txt",)),
    "flask_docs": ("BSD-3-Clause", (".rst",)),
    "go_website": ("CC BY 4.0", (".md", ".html", ".article")),
    "books/aosabook": ("CC BY 3.0", (".markdown", ".md", ".html")),
    "books/open_data_structures": ("CC BY 2.5", (".tex",)),
    "books/cs_bottom_up": ("CC BY-SA 3.0", (".rst", ".xml", ".md")),
    "books/dive_into_python3": ("CC BY-SA 3.0", (".html",)),
    "books/producing_oss": ("CC BY-SA 4.0", (".xml", ".html", ".md")),
    "books/Algorithms-JeffE.pdf": ("CC BY 4.0", (".pdf",)),
    "books/mcs.pdf": ("CC BY-SA 3.0", (".pdf",)),
}
SKIP_PARTS = {".git", "node_modules", "images", "img", "static", "_static", "assets", "translations"}

_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
_TEX_DROP = re.compile(r"\\(?:label|index|cite|ref|pageref|vspace|hspace|newpage|clearpage|includegraphics)\*?(?:\[[^\]]*\])?\{[^}]*\}")
_TEX_CMD = re.compile(r"\\(?:chapter|section|subsection|subsubsection|paragraph|emph|textbf|textit|texttt|mathrm)\*?\{([^}]*)\}")
_NON_EN_PATH = re.compile(r"/(?:zh|ja|ko|ru|es|fr|de|pt|it|tr|uk|pl)(?:[-_][a-z]{2})?/", re.I)


def strip_markup(text: str, ext: str) -> str:
    if ext in (".html", ".xml", ".article"):
        text = _SCRIPT.sub("", text)
        text = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</h\d>|</pre>|</para>|</title>", "\n", text, flags=re.I)
        text = html.unescape(_TAG.sub("", text))
    elif ext == ".tex":
        text = re.sub(r"(?<!\\)%.*", "", text)
        text = _TEX_DROP.sub("", text)
        text = _TEX_CMD.sub(r"\1", text)
    elif ext in (".md", ".markdown"):
        text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)       # front matter
        text = re.sub(r"\{\{[^}]*\}\}", "", text)                         # MDN/Hugo macros
    return re.sub(r"\n{3,}", "\n\n", text)


def pdf_text(path: Path) -> str:
    import fitz
    with fitz.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def iter_docs():
    for name, (lic, exts) in SOURCES.items():
        path = RAW / name
        if path.suffix == ".pdf":
            if path.exists():
                yield name, lic, path.name, pdf_text(path)
            continue
        for f in sorted(path.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            rel = f.relative_to(path).as_posix()
            if SKIP_PARTS & set(f.parts) or _NON_EN_PATH.search("/" + rel):
                continue
            if f.name.lower().startswith(("license", "licence", "copying", "changelog")):
                continue
            yield name, lic, rel, strip_markup(f.read_text(encoding="utf-8", errors="replace"), f.suffix.lower())


def main() -> int:
    started = time.time()
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "engineering_docs"
    hashes, tiers = bytearray(), bytearray()
    per_source: dict[str, list[int]] = {}
    n = skipped = nbytes = 0
    tmp = base.with_name(base.name + ".jsonl.zst.incomplete")
    with tmp.open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for src, lic, rel, raw in iter_docs():
            text = normalize(f"# {src}/{rel}\n\n{raw}")
            if len(text) < MIN_CHARS:
                skipped += 1
                continue
            rec = {"text": text, "src": JOB, "domain": "practice", "lang": "en", "q": 5,
                   "source": src, "path": rel, "license": lic}
            w.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(5)
            b = len(text.encode("utf-8"))
            per_source.setdefault(src, [0, 0])
            per_source[src][0] += 1
            per_source[src][1] += b
            n += 1
            nbytes += b
    tmp.replace(base.with_suffix(".jsonl.zst"))
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    receipt = {"job": JOB, "status": "PASS" if n else "EMPTY", "domain": "practice", "lang": "en",
               "docs_emitted": n, "documents_on_disk": n, "files_on_disk": 1, "text_bytes": nbytes,
               "skipped_short": skipped,
               "per_source": {k: {"docs": v[0], "bytes": v[1], "license": SOURCES[k][0]} for k, v in per_source.items()},
               "quality_tier_histogram": {"5": n}, "out_dir": str(out_dir),
               "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc()}
    (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    for k, v in sorted(per_source.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:28} {v[0]:>6} docs {v[1] / 1e6:8.1f} MB")
    print(f"J28: {n} docs, {nbytes / 1e6:.1f} MB, skipped {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
