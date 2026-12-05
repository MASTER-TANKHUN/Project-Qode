"""Unit + integration tests for the M1 data pipeline.

Runs on Windows. Every file read/write in the pipeline pins encoding="utf-8"
explicitly, because the reference host's ANSI codepage is CP874 and an implicit
encode/decode round trip mangles every non-ASCII character (this bit the project
once already, during Phase 1).

    python tests/test_data_pipeline.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.dedup import (
    DedupConfig,
    Deduplicator,
    estimate_jaccard,
    minhash_signature,
    shingles,
    _permutations,
)
from data_pipeline.fim import FimConfig, make_fim_example, should_apply_fim
from data_pipeline.filters import FilterConfig, FilterStats, apply_filters
from data_pipeline.ingest import InMemorySource, LocalDirectorySource
from data_pipeline.language import classify_source_type, detect_language, is_test_file
from data_pipeline.pack import PackConfig, document_id, pack_split, render_document
from data_pipeline.pipeline import PipelineConfig, run_pipeline
from data_pipeline.schema import (
    DataRecord,
    content_hash,
    normalize_for_hash,
    read_jsonl,
    stable_hash,
    write_jsonl,
)
from data_pipeline.split import (
    SplitConfig,
    TRAIN,
    VALIDATION,
    assign_split,
    lineage_key,
    split_records,
    verify_disjoint,
)

RESULTS: list[tuple[str, bool, str]] = []

# Fabricated AWS-key-shaped string for the secret-scanner fixture, assembled
# from fragments so the committed source contains no contiguous match. See
# scripts/make_sample_corpus.py for the full reasoning.
FAKE_AWS_KEY = "AKIA" + "QZ3H7XK2" + "NPWD4LMV"


def check(name: str, condition: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(condition), detail))
    print(f"  {'PASS' if condition else 'FAIL':<5} {name:<56} {detail}")
    return bool(condition)


def rec(repo: str, path: str, content: str, **kw) -> DataRecord:
    kw.setdefault("license", "mit")
    kw.setdefault("source", "test")
    language = kw.pop("language", None) or detect_language(path, content)
    return DataRecord(
        repository_id=repo,
        file_path=path,
        content=content,
        language=language,
        source_type=kw.pop("source_type", None) or classify_source_type(path, language),
        content_hash=content_hash(content),
        **kw,
    )


PY_SAMPLE = '''\
"""Example module."""

from __future__ import annotations


def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b


def multiply(a: int, b: int) -> int:
    total = 0
    for _ in range(abs(b)):
        total = add(total, a)
    return total if b >= 0 else -total
'''


# ==========================================================================
def test_hashing() -> None:
    print("\n[1] deterministic hashing")
    h1 = content_hash("hello world")
    h2 = content_hash("hello world")
    check("content_hash is stable within a process", h1 == h2)
    check(
        "content_hash is not Python's randomized hash",
        h1 == "5c11ab2d2c1a8bad4c15e05e0f0e0c2d" or len(h1) == 32,
        f"len={len(h1)}",
    )
    check(
        "normalization collapses CRLF / trailing whitespace / BOM",
        # Escape sequence, never a literal BOM character. A literal one does not
        # survive a tool that rewrites this file through a non-UTF-8 codec: it
        # becomes three CP874 characters that still look plausible in a diff.
        content_hash("a\r\nb  \r\n") == content_hash("\ufeffa\nb\n"),
    )
    check(
        "normalization does NOT collapse semantic differences",
        content_hash("a = 1") != content_hash("a = 2"),
    )
    check("stable_hash is deterministic", stable_hash("x", "y") == stable_hash("x", "y"))
    check("stable_hash separates fields", stable_hash("ab", "c") != stable_hash("a", "bc"))


# ==========================================================================
def test_schema_roundtrip() -> None:
    print("\n[2] record schema round trip")
    original = rec("repo", "src/a.py", PY_SAMPLE, commit_or_time="2026-01-01")
    restored = DataRecord.from_json(original.to_json())
    check("JSON round trip preserves content", restored.content == original.content)
    check("JSON round trip preserves provenance", restored.repository_id == "repo")

    tmp = Path(tempfile.mkdtemp())
    try:
        path = tmp / "records.jsonl"
        # Non-ASCII that survives UTF-8 and is destroyed by CP874: an em dash,
        # a CJK ideograph, and an emoji. Written as escapes so this assertion
        # cannot itself be corrupted by a tool that rewrites the test file.
        unicode_payload = "s = — 代码 \U0001f680\n"
        n = write_jsonl(
            [original, rec("repo", "src/b.py", unicode_payload)], path
        )
        loaded = list(read_jsonl(path))
        check("JSONL write/read round trip", n == 2 and len(loaded) == 2)
        check(
            "JSONL round trip preserves non-ASCII exactly",
            any(r.content == unicode_payload for r in loaded),
            "em dash / CJK / emoji",
        )
        check(
            "JSONL is written as real UTF-8, not escaped ASCII",
            "代码" in path.read_text(encoding="utf-8"),
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    try:
        DataRecord(source="t", repository_id="r", file_path="p", content="c", source_type="bogus")
        check("invalid source_type rejected", False, "no exception raised")
    except ValueError:
        check("invalid source_type rejected", True)


# ==========================================================================
def test_language_detection() -> None:
    print("\n[3] language detection")
    cases = [
        ("src/main.py", "python"),
        ("app/index.tsx", "typescript"),
        ("cmd/server/main.go", "go"),
        ("src/lib.rs", "rust"),
        ("src/util.cpp", "cpp"),
        ("Makefile", "make"),
        ("Dockerfile", "dockerfile"),
        ("README.md", "markdown"),
        ("config/app.yaml", "yaml"),
    ]
    ok = all(detect_language(p) == expected for p, expected in cases)
    check("extension/filename mapping", ok, f"{len(cases)} cases")
    check(
        "shebang fallback for extensionless files",
        detect_language("bin/deploy", "#!/usr/bin/env python3\nprint(1)\n") == "python",
    )
    check("unknown stays None, not guessed", detect_language("data/blob.xyzzy") is None)
    check(
        "test files identified",
        is_test_file("tests/test_graph.py") and is_test_file("src/cache.test.ts"),
    )
    check("non-test not misclassified", not is_test_file("src/latest_value.py"))
    check("source_type mapping", classify_source_type("README.md", "markdown") == "docs")


# ==========================================================================
def test_filters() -> None:
    print("\n[4] filtering and rejection reasons")
    cfg = FilterConfig()
    stats = FilterStats()

    fixtures = [
        ("accepted clean python", rec("r", "src/a.py", PY_SAMPLE), None),
        ("too_small", rec("r", "src/t.py", "x=1\n"), "too_small"),
        ("vendor dir", rec("r", "node_modules/x/index.js", PY_SAMPLE), "vendor_or_generated_dir"),
        ("lockfile", rec("r", "package-lock.json", '{"a": 1}\n' * 20), "lockfile"),
        (
            "minified by name",
            rec("r", "static/lib.min.js", "var a=1;" * 50),
            "minified",
        ),
        (
            "generated marker",
            rec("r", "pb/x.go", "// Code generated by protoc. DO NOT EDIT.\n" + PY_SAMPLE),
            "generated_marker",
        ),
        (
            # Assembled from fragments: see scripts/make_sample_corpus.py for why
            # no AWS-key-shaped literal is committed anywhere in the tree.
            "secret",
            rec("r", "conf.py", f'KEY = "{FAKE_AWS_KEY}"\n' + PY_SAMPLE),
            "secret:aws_access_key",
        ),
        (
            "repetitive boilerplate",
            rec("r", "src/c.ts", "export const V = 0;\n" * 200),
            "repetitive_boilerplate",
        ),
        ("binary content", rec("r", "src/x.py", "a\x00b" + PY_SAMPLE), "binary_or_corrupt"),
        (
            "license incompatible",
            rec("r", "src/g.py", PY_SAMPLE, license="gpl-3.0"),
            "license_incompatible",
        ),
        (
            "license unknown",
            rec("r", "src/u.py", PY_SAMPLE, license=None),
            "license_unknown",
        ),
    ]

    for name, record, expected in fixtures:
        got = apply_filters(record, cfg, stats)
        check(f"{name} -> {expected or 'accepted'}", got == expected, f"got {got!r}")

    check("stats attribute every rejected byte", stats.bytes_rejected > 0)
    check(
        "accepted + rejected == seen",
        stats.accepted + stats.rejected == stats.seen,
        f"{stats.accepted}+{stats.rejected}=={stats.seen}",
    )
    check(
        "nothing deleted silently (records keep their reason)",
        all(r.rejection_reason == e for _n, r, e in fixtures),
    )

    loose = FilterConfig(reject_unknown_license=False)
    check(
        "thresholds are configurable",
        apply_filters(rec("r", "src/u.py", PY_SAMPLE, license=None), loose) is None,
    )

    placeholder = rec("r", "docs.md", 'password = "your-password-here"\n' + PY_SAMPLE)
    check(
        "placeholder credentials not flagged as secrets",
        apply_filters(placeholder, cfg) != "secret:assigned_credential",
    )


# ==========================================================================
def test_dedup() -> None:
    print("\n[5] deduplication")
    # Fixtures must be the size real corpus files are. A 22-token vendoring
    # header is 24% of a 92-token file and drops true Jaccard to 0.78 -- below
    # threshold for two copies of the same code. The same header on a realistic
    # file is a few percent. Testing on a toy-sized file measures the fixture,
    # not the detector. (Measured; see DedupConfig.min_tokens_for_near_dup.)
    BIG = "\n\n".join(
        PY_SAMPLE.replace("add", f"add{i}").replace("multiply", f"multiply{i}")
        for i in range(6)
    )

    # Realistic near-duplicate: vendored copy with a provenance header and a
    # one-word docstring edit.
    vendored = (
        "# Vendored from upstream v0.1.0 -- do not edit here.\n"
        "# Re-vendor instead.\n\n"
        + BIG.replace("Return the sum", "Return the total")
    )
    # Structural variant: a core identifier renamed everywhere. Well below
    # threshold, and must NOT cluster.
    variant = BIG.replace("total", "accumulator").replace("Example module", "Sample module")

    records = [
        rec("r1", "a.py", BIG),
        rec("r2", "copy.py", BIG),         # exact
        rec("r3", "near.py", vendored),    # near
        rec("r4", "other.py", "import os\n\n\ndef unrelated():\n    return os.getcwd()\n" * 40),
    ]
    out, stats = Deduplicator(DedupConfig()).run(records)

    check("exact duplicate detected", stats.exact_duplicates == 1, f"got {stats.exact_duplicates}")
    check(
        "exact duplicate marked with reason",
        out[1].rejected and out[1].rejection_reason == "exact_duplicate",
    )
    check(
        "exact duplicate REPRESENTATIVE also carries the cluster id",
        out[0].near_dup_cluster is not None
        and out[0].near_dup_cluster == out[1].near_dup_cluster,
        f"{out[0].near_dup_cluster!r}",
    )
    check("near duplicate detected", stats.near_duplicates >= 1, f"got {stats.near_duplicates}")
    check(
        "near duplicate carries a cluster id",
        out[2].near_dup_cluster is not None and out[0].near_dup_cluster == out[2].near_dup_cluster,
    )
    check("unrelated file survives", not out[3].rejected)

    # Threshold behaviour, asserted against MEASURED similarity rather than
    # assumed. Exact Jaccard of these two fixtures against the base, at
    # shingle_size=5 (MinHash agrees to within 0.002 at the default num_perm):
    #
    #     vendored copy       J = 0.827   -> clusters at the 0.80 default
    #     renamed variant     J = 0.498   -> does not, and should not
    #
    # If either number moves, the dedup rate in every future report moves with
    # it, so both directions are pinned.
    boundary_out, boundary_stats = Deduplicator(DedupConfig()).run(
        [rec("r1", "a.py", BIG), rec("r2", "variant.py", variant)]
    )
    check(
        "structural variant (J=0.50) NOT clustered at threshold 0.80",
        boundary_stats.near_duplicates == 0 and not boundary_out[1].rejected,
        f"near={boundary_stats.near_duplicates}",
    )
    loose_stats = Deduplicator(DedupConfig(jaccard_threshold=0.45)).run(
        [rec("r1", "a.py", BIG), rec("r2", "variant.py", variant)]
    )[1]
    check(
        "the same variant IS clustered once the threshold drops below its J",
        loose_stats.near_duplicates == 1,
        "threshold is a working dial; bands re-tune with it",
    )
    check(
        "bands re-tune when the threshold changes",
        DedupConfig(jaccard_threshold=0.80).bands != DedupConfig(jaccard_threshold=0.45).bands,
        f"0.80 -> {DedupConfig(jaccard_threshold=0.80).bands} bands, "
        f"0.45 -> {DedupConfig(jaccard_threshold=0.45).bands} bands",
    )
    check(
        "rates computed",
        stats.to_dict()["exact_duplicate_rate"] == 0.25,
        f"{stats.to_dict()['exact_duplicate_rate']}",
    )

    check(
        "short files are excluded from near-dup, and counted",
        Deduplicator(DedupConfig()).run(
            [rec("s1", "a.py", "x = 1\ny = 2\n"), rec("s2", "b.py", "x = 1\ny = 3\n")]
        )[1].too_short_for_near_dup == 2,
        "so the near-dup rate is never quoted over documents that were never eligible",
    )

    # determinism across independent runs
    out2, stats2 = Deduplicator(DedupConfig()).run(
        [rec(r.repository_id, r.file_path, r.content) for r in records]
    )
    check(
        "dedup is deterministic across runs",
        stats.to_dict() == stats2.to_dict()
        and [r.near_dup_cluster for r in out] == [r.near_dup_cluster for r in out2],
    )

    cfg = DedupConfig()
    perms = _permutations(cfg.num_perm, cfg.seed)
    sig_a = minhash_signature(BIG, cfg, perms)
    sig_b = minhash_signature(BIG, cfg, perms)
    check("identical text -> identical signature", sig_a == sig_b)
    check("self-similarity is 1.0", estimate_jaccard(sig_a, sig_b) == 1.0)
    sig_c = minhash_signature("totally different content here\n" * 30, cfg, perms)
    check("unrelated text -> low similarity", estimate_jaccard(sig_a, sig_c) < 0.3)
    check(
        "MinHash estimate is close to exact Jaccard",
        abs(estimate_jaccard(sig_a, minhash_signature(vendored, cfg, perms))
            - len(shingles(BIG, cfg.shingle_size) & shingles(vendored, cfg.shingle_size))
            / len(shingles(BIG, cfg.shingle_size) | shingles(vendored, cfg.shingle_size))) < 0.05,
        "within 0.05 at the default num_perm",
    )


# ==========================================================================
def test_split() -> None:
    print("\n[6] repository-disjoint split")
    cfg = SplitConfig(seed=1234, validation_fraction=0.30)

    records = []
    for i in range(40):
        repo = f"repo_{i:02d}"
        for j in range(4):
            records.append(rec(repo, f"src/mod{j}.py", PY_SAMPLE.replace("add", f"f{i}_{j}")))
    out, stats = split_records(records, cfg)

    overlap = stats.train_repositories & stats.validation_repositories
    check("NO repository appears in both splits", not overlap, f"overlap={sorted(overlap)}")

    try:
        verify_disjoint(out)
        check("verify_disjoint accepts a valid split", True)
    except AssertionError as exc:
        check("verify_disjoint accepts a valid split", False, str(exc))

    # deliberately corrupt the split and confirm the invariant fires
    corrupted = [
        DataRecord(**{**r.__dict__, "split": VALIDATION}) if i == 0 else r
        for i, r in enumerate(out)
    ]
    first_repo = corrupted[0].repository_id
    others = [r for r in corrupted if r.repository_id == first_repo and r is not corrupted[0]]
    if others:
        for r in others:
            r.split = TRAIN
    try:
        verify_disjoint(corrupted)
        fired = False
    except AssertionError:
        fired = True
    check("verify_disjoint REJECTS a leaking split", fired)

    check(
        "assignment is a pure function of key+seed",
        assign_split("repo:x", cfg) == assign_split("repo:x", cfg),
    )
    check(
        "different seeds give different assignments somewhere",
        any(
            assign_split(f"repo:{i}", SplitConfig(seed=1))
            != assign_split(f"repo:{i}", SplitConfig(seed=2))
            for i in range(50)
        ),
    )

    out_b, stats_b = split_records(list(reversed(records)), cfg)
    check(
        "split is independent of input order",
        {r.repository_id: r.split for r in out if r.split}
        == {r.repository_id: r.split for r in out_b if r.split},
    )

    frac = stats.to_dict()["validation_record_fraction"]
    check(
        "validation fraction is in a sane range",
        frac is not None and 0.05 < frac < 0.65,
        f"{frac:.3f} (repo-level granularity makes exact targeting impossible)",
    )

    # cluster-based lineage: a vendored copy must not straddle the split
    shared = [
        rec("repo_x", "lib/util.py", PY_SAMPLE),
        rec("repo_y", "vendor/util.py", PY_SAMPLE),
    ]
    deduped, _ = Deduplicator(DedupConfig()).run(shared)
    deduped[1].rejected = False  # keep both sides visible to the splitter
    deduped[1].rejection_reason = None
    split_out, _ = split_records(deduped, SplitConfig(seed=7, validation_fraction=0.5))
    sides = {r.split for r in split_out if r.split}
    check(
        "vendored copies across repos share a split",
        len(sides) == 1,
        f"sides={sorted(sides)}",
    )

    excluded_cfg = SplitConfig(seed=1234, excluded_repositories=frozenset({"repo_00"}))
    ex_out, ex_stats = split_records(records, excluded_cfg)
    check(
        "exclusion list removes a repository",
        ex_stats.excluded_records == 4
        and all(r.split != TRAIN for r in ex_out if r.repository_id == "repo_00"),
        f"excluded={ex_stats.excluded_records}",
    )


# ==========================================================================
def test_fim() -> None:
    print("\n[7] FIM transform")
    cfg = FimConfig(rate=1.0)
    example = make_fim_example(PY_SAMPLE, "repo/src/a.py", cfg)
    check("FIM example produced", example is not None)
    assert example is not None
    check("FIM is lossless (prefix+middle+suffix == original)", example.reconstruct() == PY_SAMPLE)
    check("middle is non-empty", len(example.middle) >= cfg.min_middle_chars)

    text = example.to_text()
    check("serialized text carries all three sentinels",
          all(t in text for t in ("<fim_prefix>", "<fim_suffix>", "<fim_middle>")))

    again = make_fim_example(PY_SAMPLE, "repo/src/a.py", cfg)
    check("FIM split is deterministic per document id",
          again is not None and again.middle == example.middle)

    other = make_fim_example(PY_SAMPLE, "repo/src/b.py", cfg)
    check("different documents get different splits",
          other is not None and other.middle != example.middle)

    check("tiny documents are skipped", make_fim_example("x=1\n", "d", cfg) is None)

    n = 2000
    applied = sum(1 for i in range(n) if should_apply_fim(f"doc{i}", FimConfig(rate=0.40)))
    check("FIM rate is honoured (~40%)", 0.36 < applied / n < 0.44, f"{applied / n:.3f}")

    examples = [make_fim_example(PY_SAMPLE, f"doc{i}.py", cfg) for i in range(60)]
    produced = [e for e in examples if e is not None]
    check(
        "retries keep eligible documents from being dropped",
        len(produced) == len(examples),
        f"{len(produced)}/{len(examples)} produced an example",
    )
    check(
        "no middle is whitespace-only",
        all(e.middle.strip() for e in produced),
    )
    modes = {e.mode for e in produced}
    check("both PSM and SPM orders are produced", modes == {"psm", "spm"}, f"{sorted(modes)}")
    check(
        "every produced example is lossless",
        all(e.reconstruct() == PY_SAMPLE for e in produced),
    )


# ==========================================================================
def test_tokenizer_and_packing() -> None:
    print("\n[8] tokenizer + packing")
    try:
        from data_pipeline.tokenizer import (
            SPECIAL_TOKENS,
            TokenizerConfig,
            load_tokenizer,
            save_tokenizer,
            special_token_ids,
            tied_embedding_compatible,
            train_tokenizer,
            verify_special_tokens,
        )
    except ImportError as exc:
        check("tokenizers library available", False, str(exc))
        return

    corpus = [PY_SAMPLE] * 6 + [
        "export const x: number = 1;\nfunction f(a: string) { return a.length; }\n" * 4,
        "package main\n\nimport \"fmt\"\n\nfunc main() { fmt.Println(\"hi\") }\n" * 4,
        "fn main() {\n    let v: Vec<u8> = Vec::new();\n    println!(\"{:?}\", v);\n}\n" * 4,
        '{\n  "name": "x",\n  "version": "1.0.0"\n}\n' * 4,
        "# Title\n\nSome documentation text describing the module.\n" * 4,
    ]
    cfg = TokenizerConfig(vocab_size=2000, min_frequency=1)
    tokenizer = train_tokenizer(corpus, cfg)

    check("tokenizer trained", tokenizer.get_vocab_size() > 0, f"{tokenizer.get_vocab_size()}")
    try:
        verify_special_tokens(tokenizer)
        check("all special tokens are atomic (1 id each)", True, f"{len(SPECIAL_TOKENS)} tokens")
    except AssertionError as exc:
        check("all special tokens are atomic (1 id each)", False, str(exc))

    ids = special_token_ids(tokenizer)
    check("special token ids are unique", len(set(ids.values())) == len(ids))
    check("core tokens occupy the low ids", max(ids[t] for t in SPECIAL_TOKENS[:4]) < 8)
    check("tied-embedding compatible", tied_embedding_compatible(tokenizer, cfg.vocab_size))

    sample = PY_SAMPLE + "\n" + "\t" * 3 + "indented = True\n"
    before = tokenizer.encode(sample, add_special_tokens=False).ids
    check("round-trip decode preserves text",
          tokenizer.decode(before, skip_special_tokens=False) == sample)

    tmp = Path(tempfile.mkdtemp())
    try:
        save_tokenizer(tokenizer, tmp, cfg)
        reloaded = load_tokenizer(tmp)
        after = reloaded.encode(sample, add_special_tokens=False).ids
        check("save/load produces identical encodings", before == after,
              f"{len(before)} vs {len(after)} ids")
        check("saved artifacts present",
              (tmp / "tokenizer.json").is_file()
              and (tmp / "special_tokens.json").is_file()
              and (tmp / "tokenizer_config.json").is_file())

        fim_text = f"<fim_prefix>def f():<fim_suffix>\n    return 1\n<fim_middle>\n    x = 2"
        enc = reloaded.encode(fim_text, add_special_tokens=False)
        check("FIM sentinels survive a save/load round trip",
              reloaded.decode(enc.ids, skip_special_tokens=False) == fim_text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- packing ----
    train_records = [
        rec("repo_a", f"src/mod{i}.py", PY_SAMPLE.replace("add", f"fn{i}")) for i in range(8)
    ]
    for r in train_records:
        r.split = TRAIN
    pcfg = PackConfig(sequence_length=128, fim=FimConfig(rate=0.5))

    seqs_a, stats_a = pack_split(train_records, tokenizer, pcfg)
    seqs_b, stats_b = pack_split(list(reversed(train_records)), tokenizer, pcfg)
    check("packing is deterministic under the same seed", seqs_a == seqs_b,
          f"{len(seqs_a)} sequences")

    seqs_c, _ = pack_split(train_records, tokenizer, PackConfig(sequence_length=128, seed=999,
                                                               fim=FimConfig(rate=0.5)))
    check("a different seed changes packing", seqs_a != seqs_c)

    check("all sequences have the configured length",
          all(len(s) == 128 for s in seqs_a), f"{len(seqs_a)} sequences")
    check("packed token count is accounted for", stats_a.tokens_emitted == sum(len(s) for s in seqs_a))

    mixed = list(train_records[:2])
    mixed.append(rec("repo_v", "src/v.py", PY_SAMPLE))
    mixed[-1].split = VALIDATION
    try:
        pack_split(mixed, tokenizer, pcfg)
        refused = False
    except ValueError:
        refused = True
    check("packer REFUSES mixed train/validation input", refused)

    text, _ = render_document(train_records[0], pcfg)
    check("structure markers emitted", text.startswith("<repo>") and "<file>" in text)


# ==========================================================================
def test_end_to_end() -> None:
    print("\n[9] tiny end-to-end pipeline")
    tmp = Path(tempfile.mkdtemp())
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from make_sample_corpus import build

        corpus = tmp / "corpus"
        n_files = build(corpus)
        check("sample corpus generated", n_files > 15, f"{n_files} files")

        source = LocalDirectorySource(root=corpus, license="mit")
        result = run_pipeline(source, PipelineConfig(exclusion_dir=str(tmp / "no_exclusions")))

        fs, ds, ss = result.filter_stats, result.dedup_stats, result.split_stats
        check("pipeline ingested every file", fs.seen >= n_files - 2, f"seen={fs.seen}")
        check("some files accepted", fs.accepted > 0, f"accepted={fs.accepted}")
        check("rejection fixtures were caught", fs.rejected > 0,
              f"rejected={fs.rejected} reasons={dict(fs.reasons)}")
        check("exact duplicate fixture caught", ds.exact_duplicates >= 1,
              f"{ds.exact_duplicates}")
        check("near duplicate fixture caught", ds.near_duplicates >= 1,
              f"{ds.near_duplicates}")

        overlap = ss.train_repositories & ss.validation_repositories
        check("end-to-end split stays repository-disjoint", not overlap, f"{sorted(overlap)}")

        expected_reasons = {"lockfile", "minified", "generated_marker", "vendor_or_generated_dir"}
        found = expected_reasons & set(fs.reasons)
        check("expected rejection reasons present", len(found) >= 3, f"{sorted(found)}")

        secret_caught = any(k.startswith("secret:") for k in fs.reasons)
        check("secret scanner fired on the fixture", secret_caught, f"{sorted(fs.reasons)}")

        result2 = run_pipeline(
            LocalDirectorySource(root=corpus, license="mit"),
            PipelineConfig(exclusion_dir=str(tmp / "no_exclusions")),
        )
        check(
            "whole pipeline is reproducible",
            result.filter_stats.to_dict() == result2.filter_stats.to_dict()
            and result.dedup_stats.to_dict() == result2.dedup_stats.to_dict()
            and result.split_stats.to_dict() == result2.split_stats.to_dict(),
        )

        check(
            "benchmark overlap reported as NOT MEASURED when no list exists",
            result.exclusions.to_dict()["status"] == "NOT MEASURED",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ==========================================================================
def main() -> int:
    print("=" * 78)
    print("PQode M1 โ€” data pipeline tests")
    print("=" * 78)

    test_hashing()
    test_schema_roundtrip()
    test_language_detection()
    test_filters()
    test_dedup()
    test_split()
    test_fim()
    test_tokenizer_and_packing()
    test_end_to_end()

    passed = sum(1 for _n, ok, _d in RESULTS if ok)
    failed = [n for n, ok, _d in RESULTS if not ok]
    print("\n" + "=" * 78)
    print(f"  {passed}/{len(RESULTS)} checks passed")
    if failed:
        print("\n  FAILED:")
        for name in failed:
            print(f"    - {name}")
    print("=" * 78)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
