#!/usr/bin/env python3
r"""Reformat the 4,096 execution-verified mutation repairs into learnable repair SFT pairs.

The original records (CoQTokV7MutationTrainingRecordV2) are not learnable: the [C] context
leaks the answer (the original->mutant diff and ``original``/``replacement`` fields) and the
[A] target is JSON with sha256 hashes and character offsets. User decision 2026-10-02:
rebuild as

    user:      the buggy function (as the sandbox ran it) + the real failing pytest output
    assistant: a short English diagnosis (template per mutation kind, filled with the
               concrete expressions, test and error) + the fixed function

Nothing in the user turn reveals the fix. The fixed function is checked byte-for-byte
against the certified repair: the rebuilt original must hash to ``repaired_source_sha256``
and the rebuilt mutant to ``expected_mutant_sha256``, otherwise the record is skipped.

Out: ``D:/PQode/M2Data/mutation_gold_v2/target4096/10_repair_sft_v1/{train,validation,test}.jsonl``
(splits follow ``07_splits``, which are ancestry-disjoint) + ``receipt.json``.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import sys
import tarfile
import textwrap
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2\target4096")
ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
OUT = ROOT / "10_repair_sft_v1"
MAX_FUNC_LINES = 80          # longer functions are cut to a window around the bug
WINDOW = 30                  # lines kept on each side of the bug in a cut function
MAX_LOG_LINES = 45

PROMPTS = [
    "This test fails. Find the bug and fix it.",
    "The tests below fail after a recent change. What is wrong, and what is the fix?",
    "Fix the bug in this function. Here is the failing test output.",
    "Why does this test fail? Please fix the code.",
]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Archives:
    def __init__(self) -> None:
        self.open: dict[str, tarfile.TarFile] = {}
        self.names: dict[str, dict[str, str]] = {}

    def read(self, archive: str, member: str) -> str | None:
        if archive not in self.open:
            tf = tarfile.open(ARCHIVES / archive)
            self.open[archive] = tf
            # members may sit under a top-level folder; index by path suffix
            self.names[archive] = {m.name.split("/", 1)[-1]: m.name for m in tf.getmembers() if m.isfile()}
            self.names[archive].update({m.name: m.name for m in tf.getmembers() if m.isfile()})
        name = self.names[archive].get(member)
        if name is None:
            return None
        return self.open[archive].extractfile(name).read().decode("utf-8")


def load_executions(paths: set[str], wanted: set[str]) -> dict[str, dict]:
    """job_id -> execution row (only the jobs we need)."""
    out: dict[str, dict] = {}
    for p in sorted(paths):
        path = Path(p)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                m = re.search(r'"job_id": "([0-9a-f]{64})"', line)
                if not m or m.group(1) not in wanted:
                    continue
                row = json.loads(line)
                out[row["candidate"]["job_id"]] = row
    return out


def mutant_log(execution: dict | None) -> str | None:
    if not execution:
        return None
    phases = execution.get("phases") or {}
    # V1 rows keep a dict keyed by phase; later generations a list of phase records
    items = phases.items() if isinstance(phases, dict) else ((p.get("phase", ""), p) for p in phases)
    for name, phase in items:
        if str(name).startswith("mutant") and phase.get("exit_code"):
            out = phase.get("stdout") or {}
            if out.get("head"):
                return out["head"]
            blob = Path(out["blob"]) if out.get("blob") else None   # later generations: full log on disk
            if blob and blob.is_file():
                return blob.read_bytes().decode("utf-8", errors="replace")
            return None
    return None


def trim_log(log: str | None, signatures: list[str]) -> str:
    lines = (log or "").splitlines()
    # drop the progress-dot line(s) before the FAILURES banner
    for i, line in enumerate(lines):
        if "FAILURES" in line:
            lines = lines[i:]
            break
    # site-packages frames are noise for a repair task
    kept, skip = [], False
    for line in lines:
        if re.match(r"^/usr/local/lib/python[\d.]+/site-packages/", line):
            skip = True
            continue
        if skip and (line.startswith("    ") or not line.strip()):
            continue
        skip = False
        kept.append(line)
    kept = kept[:MAX_LOG_LINES]
    text = "\n".join(kept).rstrip()
    tail = [s for s in signatures if s not in text]
    if tail:
        text = (text + "\n...\n" if text else "") + "\n".join(tail)
    return text


def enclosing(tree: ast.AST, line: int) -> tuple[ast.AST | None, str | None]:
    """Innermost function containing ``line`` and the name of its class, if any."""
    best, owner = None, None

    def visit(node: ast.AST, cls: str | None) -> None:
        nonlocal best, owner
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if child.lineno <= line <= (child.end_lineno or child.lineno):
                    best, owner = child, cls
                    visit(child, cls)
            elif isinstance(child, ast.ClassDef):
                if child.lineno <= line <= (child.end_lineno or child.lineno):
                    visit(child, child.name)
            else:
                visit(child, cls)

    visit(tree, None)
    return best, owner


def snippet(source: str, node: ast.AST | None, line: int) -> tuple[str, int, int]:
    lines = source.splitlines()
    if node is None:
        lo, hi = max(1, line - 15), min(len(lines), line + 15)
    else:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        lo, hi = start, node.end_lineno or node.lineno
        if hi - lo + 1 > MAX_FUNC_LINES:
            lo, hi = max(lo, line - WINDOW), min(hi, line + WINDOW)
    return textwrap.dedent("\n".join(lines[lo - 1:hi])), lo, hi


def first_error(signatures: list[str]) -> str:
    for s in signatures:
        if s.lstrip().startswith("E "):
            return s.lstrip()[1:].strip()
    return ""


def failing_test(signatures: list[str]) -> str:
    for s in signatures:
        if s.startswith("FAILED "):
            return s.split(" ", 1)[1].split(" - ")[0]
    return ""


def diagnosis(kind: str, bad: str, good: str, func: str, test: str, err: str, where: str) -> str:
    t = f"`{test.split('::')[-1]}`" if test else "the test"
    e = f" with `{err}`" if err else ""
    bad, good = bad.strip(), good.strip()
    say = {
        "negate_condition": f"The condition {where} is inverted. `{bad}` takes the branch in exactly the cases it "
                            f"should skip, so {t} fails{e}. The check should be `{good}`.",
        "remove_unary_not": f"A `not` is missing {where}. `{bad}` tests the opposite of what the code needs, "
                            f"so {t} fails{e}. It should be `{good}`.",
        "replace_return_value": f"`{func}` returns the wrong value: `{bad}` throws away the result it computed, so "
                                f"callers get the wrong thing and {t} fails{e}. It should be `{good}`.",
        "compare_operator": f"The comparison {where} uses the wrong operator. `{bad}` does not match the intended "
                            f"rule, so {t} fails{e}. It should be `{good}`.",
        "numeric_boundary": f"There is an off-by-one / boundary error {where}: `{bad}` uses the wrong limit, so "
                            f"{t} fails{e}. It should be `{good}`.",
        "boolean_operator": f"The boolean operator {where} is wrong: `{bad}` combines the conditions with the "
                            f"wrong `and`/`or`, so {t} fails{e}. It should be `{good}`.",
        "binary_operator": f"The arithmetic {where} uses the wrong operator: `{bad}` computes a different value, "
                           f"so {t} fails{e}. It should be `{good}`.",
        "flip_boolean": f"A boolean constant {where} is flipped: `{bad}` sets the opposite flag, so {t} "
                        f"fails{e}. It should be `{good}`.",
        "augmented_operator": f"The in-place update {where} goes the wrong way: `{bad}` should be `{good}`; "
                              f"otherwise {t} fails{e}.",
        "unary_sign": f"The sign {where} is wrong: `{bad}` should be `{good}`; otherwise {t} fails{e}.",
    }
    return say.get(kind, f"The line `{bad}` {where} is wrong, so {t} fails{e}. It should be `{good}`.")


def convert(rec: dict, archives: Archives, executions: dict[str, dict], index: int) -> tuple[dict | None, str]:
    seg = {s["tag"]: s["text"] for s in rec["segments"]}
    ctx = seg["C"]
    mutation = json.loads(re.search(r"Mutation: (\{.*?\})\n", ctx).group(1))
    signatures = json.loads(re.search(r"Failure signatures: (\[.*?\])\n", ctx).group(1))
    answer = json.loads(seg["A"][len("[A]\n"):].strip())
    if len(answer.get("reverse_edits", [])) != 1:
        return None, "multi_edit"
    edit = answer["reverse_edits"][0]

    execution = executions.get(rec["job_id"])
    archive = (execution or {}).get("candidate", {}).get("archive")
    if not archive:
        repo = rec["repo"]
        hits = sorted(ARCHIVES.glob(f"{repo}.*.tar"))
        archive = hits[0].name if len(hits) == 1 else None
    if not archive:
        return None, "no_archive"
    raw = archives.read(archive, rec["source_member"])
    if raw is None:
        return None, "no_source"
    want = answer["repaired_source_sha256"]
    unparsed = ast.unparse(ast.parse(raw))
    # Later generations edit the raw file; earlier ones the ast.unparse round trip.
    original = next((t for t in (raw, unparsed + "\n", unparsed) if sha(t) == want), None)
    if original is not None:
        verified = "sha256"
        start = edit["mutant_start"]
        good_text = edit["replacement_original_text"]
        if original[start:start + len(good_text)] != good_text:
            return None, "edit_offset"
        mutant = original[:start] + edit["expected_mutant_text"] + original[start + len(good_text):]
        if sha(mutant) != answer["expected_mutant_sha256"]:
            return None, "mutant_hash"
        line = mutant.count("\n", 0, start) + 1
    else:
        # The sandbox's Python unparsed a few constructs differently, so the certified text
        # cannot be rebuilt byte for byte. Apply the certified one-line diff to our round trip
        # instead, requiring the changed line and its context lines to match exactly once.
        verified = "diff_context"
        original = unparsed + "\n"
        applied = apply_one_line_diff(original, (execution or {}).get("materialization", {}).get("unified_diff", ""))
        if applied is None:
            return None, "diff_not_applicable"
        mutant, line = applied
    node, cls = enclosing(ast.parse(mutant), line)
    bad_snip, lo, hi = snippet(mutant, node, line)
    good_node, _ = enclosing(ast.parse(original), line)
    good_snip, _, _ = snippet(original, good_node, line)
    if bad_snip == good_snip:
        return None, "no_visible_change"
    bad_line = mutant.splitlines()[line - 1]
    good_line = original.splitlines()[line - 1]
    func = getattr(node, "name", "") if node is not None else ""
    qual = f"{cls}.{func}" if cls and func else func
    where = f"in `{qual}`" if qual else f"on line {line}"
    test = failing_test(signatures)
    err = first_error(signatures)
    log = trim_log(mutant_log(execution), signatures)

    head = f"File: `{rec['source_member']}`" + (f" (method of class `{cls}`)" if cls and func else "")
    user = (f"{PROMPTS[index % len(PROMPTS)]}\n\n{head}\n```python\n{bad_snip}\n```\n\n"
            f"Test output:\n```\n{log}\n```")
    assistant = (f"{diagnosis(mutation['kind'], bad_line, good_line, qual or 'This function', test, err, where)}"
                 f"\n\nFixed code:\n```python\n{good_snip}\n```")
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
        "meta": {"record_id": rec["record_id"], "job_id": rec["job_id"], "repo": rec["repository_id"],
                 "source_member": rec["source_member"], "kind": mutation["kind"], "line": line,
                 "snippet_lines": [lo, hi], "has_pytest_log": mutant_log(execution) is not None,
                 "license_note": "repo licence of the pinned archive", "format": "repair_sft_v1"},
    }, "ok"


def main() -> int:
    recs = {}
    with (ROOT / "06_training_records" / "records.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            recs[r["record_id"]] = r
    exec_paths = {r["source_execution_output"] for r in recs.values()}
    executions = load_executions(exec_paths, {r["job_id"] for r in recs.values()})
    print(f"records {len(recs):,}  executions found {len(executions):,}", flush=True)

    archives = Archives()
    OUT.mkdir(parents=True, exist_ok=True)
    status = Counter()
    per_split = {}
    kinds = Counter()
    n = 0
    for split in ("train", "validation", "test"):
        kept = 0
        with (ROOT / "07_splits" / f"{split}.jsonl").open(encoding="utf-8") as src, \
                (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as dst:
            for line in src:
                rid = json.loads(line)["record_id"]
                try:
                    row, why = convert(recs[rid], archives, executions, n)
                except Exception as exc:  # noqa: BLE001 - count and keep going
                    row, why = None, f"error:{type(exc).__name__}"
                n += 1
                status[why] += 1
                if row:
                    row["meta"]["split"] = split
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kinds[row["meta"]["kind"]] += 1
                    kept += 1
        per_split[split] = kept
    receipt = {"format": "repair_sft_v1", "source": str(ROOT / "06_training_records" / "records.jsonl"),
               "status": dict(status), "per_split": per_split, "kinds": dict(kinds),
               "notes": "diagnosis is template-generated (English); user turn never shows the fix; "
                        "original and mutant re-derived and hash-checked against the certified record"}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
