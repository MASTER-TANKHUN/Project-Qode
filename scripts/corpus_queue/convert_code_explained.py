#!/usr/bin/env python3
r"""Code with explanations -> anneal documents (job J35).

Anneal converter 4 in P676M_PLAN §5b. Three local sources, one output file:

* ``claude_code_v1`` (400 hand-style files, 7 languages): one plain document per
  file -- file name, language and the one-line purpose from ``<lang>/TOPICS.md``,
  the code in a fenced block, then ``Output:`` with the demo's real stdout. The
  stdout comes from actually building and running the file with the toolchains
  of ``raw/handoff_other_account/check_handcode.py`` (imported, not copied); a
  file that fails any of its checks is dropped. ``[TH]`` files are lang "th".
* Linewise ``sft.jsonl`` (459 Thai lesson pairs): chat layout, effort "low".
* Mutation repairs ``10_repair_sft_v1/train.jsonl`` (the reformatted form:
  buggy function + real failing pytest output -> diagnosis + fixed function):
  chat layout, effort "medium", the diagnosis in the thinking block and the
  fixed code as the answer. Only records whose ``meta.split`` is "train" are
  kept; validation.jsonl and test.jsonl are protected eval and never opened.

Chat rows are rendered by ``train/anneal_render.py`` and contain special-token
spellings, so the J35 component in corpus_mix_v2.yaml must list
``anneal_render.SPECIALS`` under ``special_tokens``. ``--verify-chat N`` checks
N sampled chat rows token for token with ``anneal_render.matches_chat_format``
and records the result in the receipt.

Known limits: running the 400 files takes minutes (dotnet and rustc dominate),
so the stdout of each file is cached by content hash in
``work/CODE_EXPLAINED_V1/stdout_cache.json`` -- this cache is written even with
``--dry-run``. Stdout longer than ``MAX_OUT_LINES`` lines is cut with a marker.
Demos that print timings or unseeded randomness give a stdout that differs from
run to run; the cache pins the first one. Pytest logs keep their content but
lose ANSI colour codes. The diagnosis in the repairs is template-generated
English. Near-dedup and the benchmark decontam gate run later, over every
anneal source (§5b step 7).

    python scripts/corpus_queue/convert_code_explained.py --dry-run --preview 3 --verify-chat 20
    python scripts/corpus_queue/convert_code_explained.py --verify-chat 20
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402
from train.anneal_render import contains_special_spelling, render_chat  # noqa: E402

M2 = Path(r"D:\PQode\M2Data")
CODE_ROOT = M2 / "raw" / "claude_code_v1"
HANDCODE_DIR = M2 / "raw" / "handoff_other_account"
LINEWISE = M2 / "work" / "LINEWISE_V1" / "sft.jsonl"
REPAIRS = M2 / "mutation_gold_v2" / "target4096" / "10_repair_sft_v1" / "train.jsonl"
CACHE = M2 / "work" / "CODE_EXPLAINED_V1" / "stdout_cache.json"
JOB, NAME = "J35", "code_explained"

TIER = {"claude_code_v1": 5, "linewise": 5, "mutation_repair": 4}
EFFORT = {"linewise": "low", "mutation_repair": "medium"}
LANG_NAME = {"python": "Python", "c": "C", "cpp": "C++", "csharp": "C#", "rust": "Rust",
             "java": "Java", "javascript": "JavaScript"}
MAX_OUT_LINES = 60
MAX_OUT_CHARS = 6000
TOPIC = re.compile(r"^(\d{3}_\w+):\s*(\[TH\]\s*)?(.+?)\s*$")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
FIX_SPLIT = "\n\nFixed code:\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_row(text: str, source: str, lang: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {"text": text, "src": JOB, "domain": "code", "lang": lang, "q": TIER[source],
            "kind": kind, "source": source, **extra}


# ---------- claude_code_v1: run each file, keep its real stdout ----------

def load_handcode() -> Any:
    """Import check_handcode and record every ``run`` call, so the last call of a
    checker (the program run itself) gives us the stdout it already captured."""
    if str(HANDCODE_DIR) not in sys.path:
        sys.path.insert(0, str(HANDCODE_DIR))
    import check_handcode as hc

    original = hc.run

    def recording_run(cmd: list[str], *args: Any, **kwargs: Any) -> tuple[int, str, str]:
        result = original(cmd, *args, **kwargs)
        hc.LAST_RUN = (cmd, result)
        return result

    hc.run = recording_run
    hc.LAST_RUN = None
    return hc


def read_topics(lang: str) -> dict[str, tuple[str, bool]]:
    """stem -> (purpose, thai)."""
    topics = {}
    for line in (CODE_ROOT / lang / "TOPICS.md").read_text(encoding="utf-8").splitlines():
        m = TOPIC.match(line.strip())
        if m:
            topics[m.group(1)] = (m.group(3), bool(m.group(2)))
    return topics


def run_file(hc: Any, lang: str, path: Path, work: str) -> dict[str, Any]:
    hc.LAST_RUN = None
    problems = hc.check_file(lang, path, work)
    stdout = hc.LAST_RUN[1][1] if hc.LAST_RUN else ""
    return {"ok": not problems, "problems": problems, "stdout": stdout}


def cut_output(stdout: str) -> str:
    lines = normalize(ANSI.sub("", stdout)).split("\n")
    text = "\n".join(lines[:MAX_OUT_LINES])
    marker = f"... ({len(lines) - MAX_OUT_LINES} more lines)" if len(lines) > MAX_OUT_LINES else ""
    if len(text) > MAX_OUT_CHARS:
        text, marker = text[:MAX_OUT_CHARS].rsplit("\n", 1)[0], "... (output cut)"
    return text + ("\n" + marker if marker else "")


def render_code_doc(name: str, lang: str, purpose: str, code: str, stdout: str) -> str:
    output = cut_output(stdout) if stdout.strip() else "(no output)"
    return normalize(f"File: {name}\nLanguage: {LANG_NAME[lang]}\nPurpose: {purpose}\n\n"
                     f"```{lang}\n{code.strip()}\n```\n\nOutput:\n```text\n{output}\n```")


def code_rows(drops: collections.Counter[str], stats: collections.Counter[str]) -> Iterator[dict[str, Any]]:
    hc = load_handcode()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    work = tempfile.mkdtemp(prefix="code_explained_")
    try:
        for lang in hc.EXT:
            topics = read_topics(lang)
            for path in hc.files_for(lang, []):
                code = path.read_text(encoding="utf-8")
                key = f"{lang}/{path.name}"
                digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
                if cache.get(key, {}).get("sha256") != digest:
                    cache[key] = {"sha256": digest, **run_file(hc, lang, path, work)}
                    stats["files_run"] += 1
                else:
                    stats["files_from_cache"] += 1
                result = cache[key]
                if not result["ok"]:
                    drops["claude_code_v1:check_failed"] += 1
                elif path.stem not in topics:
                    drops["claude_code_v1:no_topic"] += 1
                elif "\ufffd" in result["stdout"]:
                    drops["claude_code_v1:stdout_not_utf8"] += 1
                elif contains_special_spelling(code + result["stdout"]):
                    drops["claude_code_v1:special_spelling"] += 1
                else:
                    purpose, thai = topics[path.stem]
                    stats["claude_code_v1:stdout_cut"] += len(result["stdout"].splitlines()) > MAX_OUT_LINES
                    text = render_code_doc(path.name, lang, purpose, code, result["stdout"])
                    yield make_row(text, "claude_code_v1", "th" if thai else "en", "code_file",
                                   file=key, code_lang=lang)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------- chat sources ----------

def clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """user/assistant only, contents normalized; None when a role is unexpected."""
    out = []
    for m in messages:
        if m.get("role") not in ("user", "assistant"):
            return None
        msg = {"role": m["role"], "content": normalize(ANSI.sub("", m.get("content") or ""))}
        if m.get("thinking") is not None:
            msg["thinking"] = normalize(m["thinking"])
        out.append(msg)
    return out


def message_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join((m.get("thinking") or "") + m["content"] for m in messages)


def linewise_rows(drops: collections.Counter[str], stats: collections.Counter[str]) -> Iterator[dict[str, Any]]:
    for line in LINEWISE.open(encoding="utf-8"):
        rec = json.loads(line)
        messages = clean_messages(rec["messages"])
        if not messages:
            drops["linewise:unexpected_role"] += 1
        elif contains_special_spelling(message_text(messages)):
            drops["linewise:special_spelling"] += 1
        else:
            stats[f"linewise:kind:{rec.get('kind')}"] += 1
            yield make_row(render_chat(messages, effort=EFFORT["linewise"]), "linewise", "th",
                           rec.get("kind"), course=rec.get("course"), id=rec.get("id"),
                           messages=messages, effort=EFFORT["linewise"])


def split_repair(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Move the diagnosis (everything before "Fixed code:") into the thinking block."""
    if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
        return None
    diagnosis, sep, fixed = messages[1]["content"].partition(FIX_SPLIT)
    if not sep or not diagnosis.strip():
        return None
    return [messages[0], {"role": "assistant", "thinking": diagnosis.strip(),
                          "content": "Fixed code:\n" + fixed.strip()}]


def repair_rows(drops: collections.Counter[str], stats: collections.Counter[str]) -> Iterator[dict[str, Any]]:
    for line in REPAIRS.open(encoding="utf-8"):
        rec = json.loads(line)
        meta = rec.get("meta") or {}
        stats[f"mutation_repair:split_seen:{meta.get('split')}"] += 1
        if meta.get("split") != "train":
            drops["mutation_repair:not_train_split"] += 1
            continue
        stats["mutation_repair:ansi_stripped"] += any(ANSI.search(m.get("content") or "") for m in rec["messages"])
        messages = clean_messages(rec["messages"])
        messages = split_repair(messages) if messages else None
        if not messages:
            drops["mutation_repair:no_diagnosis_split"] += 1
        elif contains_special_spelling(message_text(messages)):
            drops["mutation_repair:special_spelling"] += 1
        else:
            yield make_row(render_chat(messages, effort=EFFORT["mutation_repair"]), "mutation_repair", "en",
                           "repair", record_id=meta.get("record_id"), mutation_kind=meta.get("kind"),
                           repo=meta.get("repo"), messages=messages, effort=EFFORT["mutation_repair"])


# ---------- checks, preview, main ----------

def verify_chat(chat: list[dict[str, Any]], n: int, seed: int) -> dict[str, Any]:
    from train.tokenizer_qtok import load_qtok
    from train.anneal_render import matches_chat_format

    tok = load_qtok()
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for row in chat:
        groups[row["source"]].append(row)
    # an equal share per chat source, so the small Linewise set is not drowned by the repairs
    per = max(1, n // max(1, len(groups)))
    sample = [r for _, rows in sorted(groups.items()) for r in rng.sample(rows, min(per, len(rows)))]
    failed = [r.get("record_id") or r.get("id") for r in sample
              if not matches_chat_format(tok, r["messages"], effort=r["effort"])]
    by_source = collections.Counter(r["source"] for r in sample)
    return {"checked": len(sample), "passed": len(sample) - len(failed), "failed_ids": failed,
            "by_source": dict(by_source), "seed": seed}


def preview(rows_by_source: dict[str, list[dict[str, Any]]], n: int) -> None:
    shown = 0
    for i in range(n):
        for source, rows in rows_by_source.items():
            if shown >= n or i >= len(rows):
                continue
            text = rows[i]["text"]
            print("=" * 60, f"[{source}] lang={rows[i]['lang']} kind={rows[i]['kind']}")
            print(text if len(text) <= 2500 else text[:2500] + f"\n[... {len(text) - 2500} more chars]")
            shown += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="count only, write no corpus output")
    ap.add_argument("--preview", type=int, default=0, help="print N documents, round-robin over the sources")
    ap.add_argument("--verify-chat", type=int, default=0, help="check N sampled chat rows token for token")
    ap.add_argument("--seed", type=int, default=20261002)
    args = ap.parse_args()

    drops: collections.Counter[str] = collections.Counter()
    stats: collections.Counter[str] = collections.Counter()
    seen: set[int] = set()
    rows_by_source: dict[str, list[dict[str, Any]]] = {}
    for source, gen in (("claude_code_v1", code_rows), ("linewise", linewise_rows),
                        ("mutation_repair", repair_rows)):
        rows_by_source[source] = []
        for row in gen(drops, stats):
            key = hash64(row["text"])
            if key in seen:
                drops[f"{source}:duplicate"] += 1
                continue
            seen.add(key)
            rows_by_source[source].append(row)

    preview(rows_by_source, args.preview)
    all_rows = [r for rows in rows_by_source.values() for r in rows]
    chat_rows = [r for r in all_rows if "messages" in r]
    check = verify_chat(chat_rows, args.verify_chat, args.seed) if args.verify_chat else None

    per_source = {s: {"docs": len(rows), "text_bytes": sum(len(r["text"].encode("utf-8")) for r in rows),
                      "q": TIER[s], "langs": dict(collections.Counter(r["lang"] for r in rows))}
                  for s, rows in rows_by_source.items()}
    n_bytes = sum(v["text_bytes"] for v in per_source.values())
    tiers = collections.Counter(str(r["q"]) for r in all_rows)
    summary = {
        "job": JOB, "status": "PASS" if not check or not check["failed_ids"] else "CHAT_FORMAT_MISMATCH",
        "sources": {"claude_code_v1": str(CODE_ROOT), "linewise": str(LINEWISE), "mutation_repair": str(REPAIRS)},
        "mutation_input": {"file": str(REPAIRS), "sha256": sha256_file(REPAIRS),
                           "splits_used": ["train"], "files_never_opened": ["validation.jsonl", "test.jsonl"],
                           "dropped_not_train": drops["mutation_repair:not_train_split"]},
        "docs_emitted": len(all_rows), "documents_on_disk": 0 if args.dry_run else len(all_rows),
        "files_on_disk": 0 if args.dry_run else 1, "text_bytes": n_bytes,
        "quality_tier_histogram": dict(tiers), "per_source": per_source,
        "drops": dict(drops.most_common()), "stats": dict(sorted(stats.items())),
        "chat_format_check": check, "special_tokens_required": True,
        "dry_run": args.dry_run, "finished_utc": now_utc(),
    }
    if not args.dry_run:
        write_output(all_rows)
        (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["status"] == "PASS" else 1


def write_output(rows: list[dict[str, Any]]) -> None:
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / NAME
    hashes, tiers = bytearray(), bytearray()
    with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for row in rows:
            out = {k: v for k, v in row.items() if k not in ("messages", "effort")}
            w.write((json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(row["text"]).to_bytes(8, "big")
            tiers.append(row["q"])
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))


if __name__ == "__main__":
    sys.exit(main())
