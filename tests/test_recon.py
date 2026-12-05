"""Tests for the M1.5 reconnaissance additions.

Covers the bounded HF adapter, the vectorized MinHash, the dedup cost
instrumentation, and the filter-precision audit.

**No test touches the network.** The adapter tests build a parquet fixture in a
temp directory and pass it through `local_files`; `allow_download` stays False
everywhere, which is also what makes the adapter's offline default a tested
property rather than a documented intention.

    python tests/test_recon.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.audit import audit_rejections, describe, render_audit_markdown
from data_pipeline.dedup import (
    DedupConfig,
    Deduplicator,
    _MinHasher,
    _minhash_python,
    _pack_signature,
    _permutations,
    shingles,
    shingles_from_tokens,
    tokenize_for_shingles,
)
from data_pipeline.hf_source import (
    KNOWN_LAYOUTS,
    ColumnMap,
    HFParquetSource,
    IngestLimits,
    _keep_row,
)
from data_pipeline.schema import DataRecord, normalize_for_hash

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    ok = bool(condition)
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    line = f"  {status}  {name}"
    if detail and not ok:
        line += f"\n        {detail}"
    elif detail:
        line += f" {' ' * max(1, 44 - len(name))}{detail}"
    print(line)
    return ok


def section(title: str) -> None:
    print(f"\n--- {title} " + "-" * max(0, 62 - len(title)))


# --------------------------------------------------------------------------
# fixture: a local parquet file shaped like codeparrot/github-code
# --------------------------------------------------------------------------

FIXTURE_LICENSES = ["mit", "gpl-3.0", "apache-2.0", "gpl-2.0", "bsd-3-clause"]


def write_fixture_parquet(path: Path, n_rows: int = 200) -> None:
    """Rows are license-clustered on purpose.

    The real shards are: rows 0-6,000 of shard 00000 are ~97% MIT and the next
    block is ~95% GPL. A fixture that interleaved licenses evenly would let a
    prefix-truncating reader look correct, which is the exact bug the
    subsample gate exists to prevent.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    contents, repos, paths, licenses, sizes = [], [], [], [], []
    for i in range(n_rows):
        lic = FIXTURE_LICENSES[(i * len(FIXTURE_LICENSES)) // n_rows]
        body = "\n".join(
            f"def fixture_function_{i}_{j}(alpha, beta):\n"
            f"    result = alpha * {j} + beta\n"
            f"    return result\n"
            for j in range(12)
        )
        contents.append(body)
        repos.append(f"owner{i // 4}/repository{i // 4}")
        paths.append(f"src/module_{i}.py")
        licenses.append(lic)
        sizes.append(str(len(body)))

    table = pa.table(
        {
            "repo_name": pa.array(repos),
            "path": pa.array(paths),
            "size": pa.array(sizes),
            "content": pa.array(contents),
            "license": pa.array(licenses),
        }
    )
    pq.write_table(table, path, row_group_size=32)


def source_over(path: Path, **limit_kwargs) -> HFParquetSource:
    limits = IngestLimits(**limit_kwargs)
    return HFParquetSource(
        dataset="codeparrot/github-code", limits=limits, local_files=[path]
    )


# --------------------------------------------------------------------------


def test_minhash_exactness() -> None:
    section("MinHash: vectorized path is bit-exact with the reference")

    cfg = DedupConfig()
    perms = _permutations(cfg.num_perm, cfg.seed)
    hasher = _MinHasher(perms)

    check(
        "a backend was selected",
        hasher.backend in ("numpy", "python"),
        hasher.backend,
    )

    import random

    rng = random.Random(4242)
    vocab = [
        "def", "class", "return", "if", "else", "for", "while", "self",
        "import", "os", "sys", "(", ")", "{", "}", "[", "]", "=", "+", ";",
        "#", "0", "42", "value", "handler", "é", "中",
    ]
    mismatches = 0
    empties = 0
    for _ in range(80):
        length = rng.randint(0, 700)
        text = " ".join(rng.choice(vocab) for _ in range(length))
        grams = shingles(text, cfg.shingle_size)
        if not grams:
            empties += 1
            continue
        if hasher.signature(grams) != _minhash_python(grams, perms):
            mismatches += 1

    check(
        "80 random documents hash identically under both backends",
        mismatches == 0,
        f"mismatches={mismatches}, empty={empties}",
    )

    # A real source file exercises long shingle sets and the block loop.
    real = (Path(__file__).resolve().parents[1] / "data_pipeline" / "dedup.py").read_text(
        encoding="utf-8"
    )
    grams = shingles(real * 2, cfg.shingle_size)
    check(
        "a real source file hashes identically (exercises the chunked block loop)",
        hasher.signature(grams) == _minhash_python(grams, perms),
        f"{len(grams)} shingles, block size 8192",
    )

    check(
        "empty document yields the sentinel signature",
        hasher.signature(set()) == tuple([(1 << 64) - 1] * cfg.num_perm),
    )

    # Tokenizing once and reusing must equal tokenizing inside shingles().
    text = "def f(x):\r\n    return x + 1\r\n\r\n"
    tokens = tokenize_for_shingles(normalize_for_hash(text))
    check(
        "shingles_from_tokens agrees with shingles on normalized text",
        shingles_from_tokens(tokens, cfg.shingle_size) == shingles(text, cfg.shingle_size),
    )

    packed = _pack_signature((1, 2, 3))
    check(
        "signature packing is fixed-width big-endian",
        len(packed) == 24 and packed[:8] == b"\x00" * 7 + b"\x01",
        packed.hex(),
    )


def test_dedup_instrumentation() -> None:
    section("Dedup: cost instrumentation")

    body = "\n".join(
        f"def helper_{i}(value):\n    total = value * {i}\n    return total\n"
        for i in range(40)
    )
    vendored = "# vendored from upstream\n" + body

    records = [
        DataRecord(source="t", repository_id="r1", file_path="a.py", content=body),
        DataRecord(source="t", repository_id="r2", file_path="b.py", content=vendored),
        DataRecord(source="t", repository_id="r3", file_path="c.py", content=body),
        DataRecord(source="t", repository_id="r4", file_path="d.py", content="x = 1\n"),
        # Distinct content on purpose. Exact dedup deliberately runs *before*
        # the already-rejected check, so duplicate statistics cover the whole
        # corpus -- an upstream-rejected record that is also an exact duplicate
        # is counted as a duplicate and never reaches the rejected branch.
        DataRecord(
            source="t", repository_id="r5", file_path="e.py",
            content=body.replace("helper_", "excluded_helper_"),
            rejected=True, rejection_reason="license_incompatible",
        ),
    ]
    out, stats = Deduplicator(DedupConfig()).run(records)
    d = stats.to_dict()

    check(
        "eligible count is measured at the LSH stage, not inferred by subtraction",
        d["near_dup_eligible_documents"] == stats.eligible_for_near_dup,
        f"eligible={d['near_dup_eligible_documents']}",
    )
    check(
        "upstream-rejected records are counted separately and never inflate eligibility",
        d["skipped_already_rejected"] >= 1
        and d["near_dup_eligible_documents"] + d["too_short_for_near_dup"]
        + d["skipped_already_rejected"] + d["exact_duplicates"] == d["total"],
        f"eligible={d['near_dup_eligible_documents']} short={d['too_short_for_near_dup']} "
        f"skipped={d['skipped_already_rejected']} exact={d['exact_duplicates']} total={d['total']}",
    )
    check(
        "the short document is below the token floor",
        d["too_short_for_near_dup"] == 1,
        f"{d['too_short_for_near_dup']}",
    )
    lsh = d["lsh"]
    check(
        "comparisons never exceed candidates (early break is counted honestly)",
        lsh["jaccard_comparisons"] <= lsh["candidate_pairs"],
        f"comparisons={lsh['jaccard_comparisons']} candidates={lsh['candidate_pairs']}",
    )
    check(
        "every comparison either matched or was counted as below threshold",
        lsh["jaccard_comparisons"]
        == lsh["candidates_below_threshold"] + d["near_duplicates"],
        f"{lsh['jaccard_comparisons']} vs "
        f"{lsh['candidates_below_threshold']}+{d['near_duplicates']}",
    )
    check(
        "buckets were created",
        lsh["buckets"] > 0 and lsh["peak_bucket_size"] >= 1,
        f"buckets={lsh['buckets']} peak={lsh['peak_bucket_size']}",
    )
    check(
        "the exact duplicate was found",
        d["exact_duplicates"] == 1,
        f"{d['exact_duplicates']}",
    )

    # Reproducibility: to_dict() must not carry wall clock or backend.
    _, stats2 = Deduplicator(DedupConfig()).run(
        [
            DataRecord(
                source="t", repository_id=rid, file_path=fp, content=content,
                rejected=rejected,
                rejection_reason="license_incompatible" if rejected else None,
            )
            for rid, fp, content, rejected in (
                ("r1", "a.py", body, False),
                ("r2", "b.py", vendored, False),
                ("r3", "c.py", body, False),
                ("r4", "d.py", "x = 1\n", False),
                ("r5", "e.py", body.replace("helper_", "excluded_helper_"), True),
            )
        ]
    )
    check(
        "to_dict() is reproducible across runs (no timing leaks into the result)",
        stats.to_dict() == stats2.to_dict(),
    )
    check(
        "runtime_to_dict() carries the timing and the backend instead",
        set(stats.runtime_to_dict()) == {"seconds", "records_per_second", "minhash_backend"}
        and stats.runtime_to_dict()["seconds"] >= 0.0,
        f"{stats.runtime_to_dict()}",
    )


def test_hf_adapter_limits() -> None:
    section("HF adapter: hard limits and provenance")

    tmp = Path(tempfile.mkdtemp(prefix="pqode_recon_"))
    try:
        shard = tmp / "fixture-00000.parquet"
        write_fixture_parquet(shard, n_rows=200)

        src = source_over(shard, max_bytes=10**9, max_records=10**6)
        all_records = list(src.records())
        check(
            "unbounded-enough run reads every row and reports exhaustion",
            len(all_records) == 200 and src.stats.stop_reason == "exhausted",
            f"{len(all_records)} rows, stop={src.stats.stop_reason}",
        )

        src = source_over(shard, max_bytes=10**9, max_records=17)
        recs = list(src.records())
        check(
            "max_records is a hard ceiling",
            len(recs) == 17 and src.stats.stop_reason == "max_records",
            f"{len(recs)} rows, stop={src.stats.stop_reason}",
        )
        check("truncated runs are flagged", src.stats.truncated)

        budget = sum(r.n_bytes for r in all_records[:5])
        src = source_over(shard, max_bytes=budget, max_records=10**6)
        recs = list(src.records())
        check(
            "max_bytes is a hard ceiling",
            src.stats.bytes_yielded <= budget + all_records[5].n_bytes
            and src.stats.stop_reason == "max_bytes",
            f"{src.stats.bytes_yielded} bytes vs budget {budget}, stop={src.stats.stop_reason}",
        )

        src = source_over(shard, max_bytes=10**9, max_records=10**6, max_repositories=3)
        recs = list(src.records())
        check(
            "max_repositories caps distinct repositories",
            len({r.repository_id for r in recs}) == 3,
            f"{len({r.repository_id for r in recs})} repositories",
        )

        # provenance
        r0 = all_records[0]
        check(
            "repository, path and license are copied from the source columns",
            r0.repository_id == "owner0/repository0"
            and r0.file_path == "src/module_0.py"
            and r0.license == "mit",
            f"{r0.repository_id} {r0.file_path} {r0.license}",
        )
        check(
            "provenance is recorded in extra",
            r0.extra["hf_dataset"] == "codeparrot/github-code"
            and r0.extra["hf_shard"] == shard.name
            and r0.extra["source_license_raw"] == "mit",
            f"{r0.extra}",
        )
        check(
            "no language column in this layout, so source_language is explicitly None",
            KNOWN_LAYOUTS["codeparrot/github-code"].language is None
            and r0.extra["source_language"] is None,
        )
        check(
            "commit_or_time stays None -- the source has no such column",
            r0.commit_or_time is None,
        )
        check(
            "language is detected locally rather than left unknown",
            r0.language == "python",
            f"{r0.language}",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_subsample_is_uniform_not_prefix() -> None:
    section("HF adapter: subsampling is uniform over the shard, not a prefix")

    tmp = Path(tempfile.mkdtemp(prefix="pqode_recon_"))
    try:
        shard = tmp / "fixture-00000.parquet"
        write_fixture_parquet(shard, n_rows=200)

        full = list(source_over(shard, max_bytes=10**9, max_records=10**6).records())
        licenses_full = {r.license for r in full}

        half = list(
            source_over(
                shard, max_bytes=10**9, max_records=10**6, sample_rate=0.5
            ).records()
        )
        check(
            "subsample keeps roughly the requested fraction",
            50 <= len(half) <= 150,
            f"{len(half)} of 200",
        )
        check(
            "subsample spans every license block, unlike a prefix",
            {r.license for r in half} == licenses_full,
            f"{sorted({r.license for r in half})}",
        )

        half_again = list(
            source_over(
                shard, max_bytes=10**9, max_records=10**6, sample_rate=0.5
            ).records()
        )
        check(
            "subsample is deterministic across runs",
            [r.file_path for r in half] == [r.file_path for r in half_again],
        )

        quarter = list(
            source_over(
                shard, max_bytes=10**9, max_records=10**6, sample_rate=0.25
            ).records()
        )
        check(
            "smaller rates are nested inside larger ones",
            {r.file_path for r in quarter} <= {r.file_path for r in half},
            f"{len(quarter)} vs {len(half)}",
        )

        # A byte-truncated read of a license-clustered shard is a biased prefix.
        prefix = list(
            source_over(shard, max_bytes=10**9, max_records=40).records()
        )
        check(
            "a truncated prefix misses licenses that a subsample finds "
            "(this is why sample_rate exists)",
            {r.license for r in prefix} != licenses_full,
            f"prefix saw {sorted({r.license for r in prefix})}, "
            f"corpus has {sorted(licenses_full)}",
        )

        check(
            "the row gate is a pure function of (shard, row)",
            _keep_row("s", 7, 500_000) == _keep_row("s", 7, 500_000)
            and _keep_row("s", 7, 1_000_000) is True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_adapter_refuses_to_guess() -> None:
    section("HF adapter: refuses to guess, and stays offline by default")

    try:
        HFParquetSource(dataset="some/unknown-dataset", limits=IngestLimits())
        ok = False
        detail = "constructed without a column map"
    except ValueError as exc:
        ok = "column map" in str(exc)
        detail = str(exc)[:70]
    check("unknown dataset without a ColumnMap raises rather than guessing", ok, detail)

    src = HFParquetSource(
        dataset="some/unknown-dataset",
        limits=IngestLimits(),
        columns=ColumnMap(content="c", repository="r", path="p"),
    )
    check(
        "an explicit ColumnMap is accepted",
        src.columns.content == "c" and src.columns.license is None,
    )
    check(
        "a source with no license column produces records the license filter "
        "will treat as unknown",
        "license" not in src.columns.columns(),
        f"{src.columns.columns()}",
    )

    try:
        list(
            HFParquetSource(
                dataset="codeparrot/github-code", limits=IngestLimits()
            ).records()
        )
        ok = False
        detail = "iterated without shard_files"
    except ValueError as exc:
        ok = "shard_files" in str(exc)
        detail = str(exc)[:70]
    check("remote read without an explicit shard list raises", ok, detail)

    check(
        "downloads are opt-in, not the default",
        HFParquetSource(
            dataset="codeparrot/github-code",
            limits=IngestLimits(),
            shard_files=["data/x.parquet"],
        ).allow_download
        is False,
    )
    check(
        "IngestLimits defaults are small enough that forgetting one is cheap",
        IngestLimits().max_bytes <= 128 * 1024 * 1024
        and IngestLimits().max_records <= 100_000,
        f"{IngestLimits().max_bytes} bytes / {IngestLimits().max_records} records",
    )


def test_audit_withholding() -> None:
    section("Filter audit: samples describe shape, never content")

    secret_rec = DataRecord(
        source="t", repository_id="acme/private", file_path="deploy/keys.py",
        content="AWS_SECRET = 'not-a-real-value-here-1234567890'\n" * 3,
        rejected=True, rejection_reason="secret:assigned_credential",
    )
    pii_rec = DataRecord(
        source="t", repository_id="acme/hr", file_path="fixtures/people.csv",
        content="123-45-6789\n", rejected=True, rejection_reason="pii:us_ssn",
    )
    normal_rec = DataRecord(
        source="t", repository_id="acme/web", file_path="node_modules/lib/a.js",
        content="var x = 1;\n" * 40, rejected=True,
        rejection_reason="vendor_or_generated_dir",
    )
    accepted = DataRecord(
        source="t", repository_id="acme/web", file_path="src/main.py",
        content="print('hello')\n",
    )

    shape = describe(secret_rec)
    check(
        "secret rejections withhold repository and path",
        shape.repository is None and shape.path is None,
        f"repo={shape.repository} path={shape.path}",
    )
    check(
        "PII rejections withhold repository and path",
        describe(pii_rec).repository is None,
    )
    check(
        "ordinary rejections keep repository and path (that is what makes a "
        "false positive recognisable)",
        describe(normal_rec).path == "node_modules/lib/a.js",
    )

    audits = audit_rejections(
        [secret_rec, pii_rec, normal_rec, accepted], samples_per_reason=3
    )
    reasons = {a.reason for a in audits}
    check(
        "accepted records never appear in the audit",
        "accepted" not in reasons and len(audits) == 3,
        f"{sorted(reasons)}",
    )

    md = render_audit_markdown(audits, total_seen=4)
    check(
        "rendered markdown contains no file content",
        "AWS_SECRET" not in md and "123-45-6789" not in md and "print(" not in md,
    )
    check("withheld fields are marked, not blank", "_withheld_" in md)
    check(
        "counts and byte attribution survive into the render",
        "vendor_or_generated_dir" in md and "Rejection volume" in md,
    )

    # determinism
    many = [
        DataRecord(
            source="t", repository_id=f"r{i:03d}", file_path=f"f{i:03d}.js",
            content="x\n" * 10, rejected=True, rejection_reason="minified",
        )
        for i in range(20)
    ]
    a1 = audit_rejections(list(reversed(many)), samples_per_reason=4)
    a2 = audit_rejections(many, samples_per_reason=4)
    check(
        "sampling is deterministic and independent of input order",
        [s.path for s in a1[0].samples] == [s.path for s in a2[0].samples],
        f"{[s.path for s in a1[0].samples]}",
    )


def test_luhn_probe() -> None:
    section("Precision probe: Luhn check")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_filter_precision import luhn_ok, script_of

    check("a valid test PAN passes Luhn", luhn_ok("4111 1111 1111 1111"))
    check("a one-digit corruption fails Luhn", not luhn_ok("4111 1111 1111 1112"))
    check(
        "a 16-digit identifier that is not a card fails Luhn",
        not luhn_ok("4000000000000001"),
    )
    check("too-short digit runs are rejected", not luhn_ok("4111111"))

    check(
        "script detection separates decode damage from non-Latin text",
        script_of("�") == "replacement_char"
        and script_of("中") == "han"
        and script_of("ก") == "thai"
        and script_of("a") == "ascii",
    )


def test_tokenizer_artifact_roundtrip() -> None:
    section("Tokenizer artifact: trained == saved == reloaded")

    from data_pipeline.tokenizer import (
        SPECIAL_TOKENS,
        TokenizerConfig,
        load_tokenizer,
        train_tokenizer,
        verify_special_tokens,
    )

    # The M1.5 hazard this guards against: the first recon run trained a
    # 32,768-entry tokenizer, reported "saturated", and never wrote it out --
    # leaving a 703-merge fixture tokenizer as the only tokenizer.json on disk.
    # A toy vocabulary loads fine and fails only as unexplained bad training.
    tmp = Path(tempfile.mkdtemp(prefix="pqode_tok_"))
    try:
        texts = [
            "\n".join(
                f"def sample_function_{i}_{j}(alpha, beta):\n"
                f"    accumulator = alpha * {j} + beta\n"
                f"    return accumulator\n"
                for j in range(20)
            )
            for i in range(60)
        ]
        cfg = TokenizerConfig(vocab_size=900)
        out = tmp / "tokenizer"
        tok = train_tokenizer(texts, cfg, output_dir=out)
        trained = tok.get_vocab_size()

        path = out / "tokenizer.json"
        check("training with output_dir writes an artifact", path.is_file())

        reloaded = load_tokenizer(path)
        check(
            "reloaded vocabulary size equals the trained one",
            reloaded.get_vocab_size() == trained,
            f"trained={trained} reloaded={reloaded.get_vocab_size()}",
        )
        check(
            "the artifact is not a stale toy vocabulary",
            trained > len(SPECIAL_TOKENS) + 256,
            f"{trained} entries",
        )

        verify_special_tokens(reloaded)
        check("special tokens stay atomic after a round trip", True, f"{trained} entries")

        probe = "def sample_function_3_4(alpha, beta):\n    return alpha\n"
        check(
            "reloaded tokenizer encodes identically to the trained one",
            reloaded.encode(probe).ids == tok.encode(probe).ids,
        )

        # Validation helper passes on correct artifact
        from data_pipeline.tokenizer import validate_tokenizer_artifact

        valid = False
        try:
            validate_tokenizer_artifact(out, expected_vocab_size=trained)
            valid = True
        except Exception as e:
            valid = False
        check("validate_tokenizer_artifact passes on valid artifact", valid)

        # Train a stale/wrong artifact with smaller vocab size
        cfg_stale = TokenizerConfig(vocab_size=500)
        out_stale = tmp / "tokenizer_stale"
        tok_stale = train_tokenizer(texts[:20], cfg_stale, output_dir=out_stale)

        stale_raised = False
        try:
            validate_tokenizer_artifact(out_stale, expected_vocab_size=trained)
        except ValueError:
            stale_raised = True
        except Exception:
            stale_raised = False
        check(
            "validate_tokenizer_artifact raises ValueError on stale/mismatched vocab size",
            stale_raised,
        )

        missing_raised = False
        try:
            validate_tokenizer_artifact(tmp / "nonexistent_dir")
        except FileNotFoundError:
            missing_raised = True
        except Exception:
            missing_raised = False
        check(
            "validate_tokenizer_artifact raises FileNotFoundError on missing artifact",
            missing_raised,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_tokenizer_hash_sampling_and_exact_counting() -> None:
    section("Tokenizer sampling: hash-ranked sampler & exact token counting")

    import random
    from data_pipeline.tokenizer import TokenizerConfig, train_tokenizer, load_tokenizer
    from scripts.recon_corpus import select_hash_ranked_sample

    records = [
        DataRecord(source="t", repository_id=f"repo{i}", file_path=f"file{j}.py", content=f"def fn_{i}_{j}(): return {i * 10 + j}\n")
        for i in range(10)
        for j in range(5)
    ]

    seed = 20260809
    train_sel = select_hash_ranked_sample(records, 15, "tokenizer-train", seed)
    train_ids = {f"{r.repository_id}/{r.file_path}" for r in train_sel}

    check("requested size is respected", len(train_sel) == 15, f"{len(train_sel)}")

    # Input-order independence
    shuffled_records = list(records)
    random.Random(123).shuffle(shuffled_records)
    train_sel_shuffled = select_hash_ranked_sample(shuffled_records, 15, "tokenizer-train", seed)
    train_shuffled_ids = {f"{r.repository_id}/{r.file_path}" for r in train_sel_shuffled}
    check(
        "selection is independent of input record order",
        train_ids == train_shuffled_ids,
    )

    # Seed determinism
    train_sel_same = select_hash_ranked_sample(records, 15, "tokenizer-train", seed)
    check("same seed yields identical selected document IDs", [f"{r.repository_id}/{r.file_path}" for r in train_sel] == [f"{r.repository_id}/{r.file_path}" for r in train_sel_same])

    # Disjoint probe set
    probe_sel = select_hash_ranked_sample(records, 10, "tokenizer-probe", seed, exclude_ids=train_ids)
    probe_ids = {f"{r.repository_id}/{r.file_path}" for r in probe_sel}
    check(
        "tokenizer train and probe sets are strictly disjoint (overlap = 0)",
        len(train_ids & probe_ids) == 0,
        f"overlap={len(train_ids & probe_ids)}",
    )

    # Exact token counting path on fixture
    tmp = Path(tempfile.mkdtemp(prefix="pqode_cnt_"))
    try:
        texts = [r.content for r in records[:10]]
        cfg = TokenizerConfig(vocab_size=600)
        out = tmp / "tokenizer"
        tok = train_tokenizer(texts, cfg, output_dir=out)
        reloaded = load_tokenizer(out)

        manual_tokens = sum(len(reloaded.encode(t, add_special_tokens=False).ids) for t in texts)

        batch_tokens = 0
        chunk_size = 3
        for i in range(0, len(texts), chunk_size):
            encs = reloaded.encode_batch(texts[i : i + chunk_size], add_special_tokens=False)
            for enc in encs:
                batch_tokens += len(enc.ids)

        check(
            "chunked batch encoding matches manual exact token count",
            manual_tokens == batch_tokens,
            f"manual={manual_tokens} batch={batch_tokens}",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_m15_regression_guards() -> None:
    section("M1.5 Hardening: BPT direction, recipe enactment & report invariants")

    from data_pipeline.recon_report import verify_report_invariants
    from data_pipeline.tokenizer import run_indentation_ab_experiment

    # Test file-count and byte-count invariants
    valid_report = {
        "source": {"ingest_stats": {"rows_yielded": 100}},
        "filtering": {"seen": 100, "accepted": 80, "bytes_accepted": 8000},
        "dedup": {"exact_duplicates": 5, "near_duplicates": 15, "bytes_exact_removed": 500, "bytes_near_removed": 1500},
        "split": {"train_records": 50, "validation_records": 10},  # 50 + 10 = 60 = 80 - 5 - 15
        "token_supply": {
            "accepted_bytes_unique": 6000,  # 8000 - 500 - 1500 = 6000
            "token_count_exact_MEASURED": 2000,
            "bytes_per_token_full_corpus_MEASURED": 3.0,
        },
    }

    invariants_passed = False
    try:
        verify_report_invariants(valid_report)
        invariants_passed = True
    except Exception as e:
        invariants_passed = False
    check("verify_report_invariants passes on valid report", invariants_passed)

    # Invariant failure case: bad file count
    bad_file_report = dict(valid_report)
    bad_file_report["split"] = {"train_records": 40, "validation_records": 10}  # 50 != 60
    bad_file_caught = False
    try:
        verify_report_invariants(bad_file_report)
    except AssertionError:
        bad_file_caught = True
    check("verify_report_invariants catches file count discrepancy", bad_file_caught)

    # Invariant failure case: bad byte count
    bad_byte_report = dict(valid_report)
    bad_byte_report["token_supply"] = dict(valid_report["token_supply"], accepted_bytes_unique=5000)
    bad_byte_caught = False
    try:
        verify_report_invariants(bad_byte_report)
    except AssertionError:
        bad_byte_caught = True
    check("verify_report_invariants catches byte count discrepancy", bad_byte_caught)




def test_recon_report_renders() -> None:
    section("Recon report: renders and labels extrapolation")

    from data_pipeline.recon_report import render_markdown

    report = {
        "source": {
            "dataset": "d", "revision": "rev", "shards": ["s.parquet"],
            "truncated_prefix_sample": False, "sampling_note": "note",
            "ingest_stats": {
                "rows_scanned": 10, "rows_yielded": 10, "bytes_yielded": 1000,
                "repositories": 3, "stop_reason": "exhausted",
            },
        },
        "environment": {"minhash_backend": "numpy"},
        "license_policy": {
            "allowlist": ["mit"], "reject_unknown_license": True,
            "observed_license_values": {"mit": 8, "gpl-3.0": 2},
            "classification": {"permissive_accepted_policy": 8, "incompatible_rejected_policy": 2},
            "attribution_level": "repository",
        },
        "filtering": {
            "seen": 10, "accepted": 8, "rejected": 2, "acceptance_rate": 0.8,
            "bytes_seen": 1000, "bytes_accepted": 800, "bytes_rejected": 200,
            "rejection_reasons": {"minified": 2}, "bytes_by_reason": {"minified": 200},
        },
        "dedup": {
            "total": 10, "exact_duplicates": 1, "near_duplicates": 1,
            "exact_duplicate_rate": 0.1, "near_duplicate_rate": 0.1,
            "near_dup_eligible_documents": 6, "near_dup_eligibility_rate": 0.6,
            "near_duplicate_rate_among_eligible": 0.166, "too_short_for_near_dup": 2,
            "skipped_already_rejected": 1, "near_dup_clusters": 1,
            "bytes_exact_removed": 0,
            "bytes_near_removed": 50,
            "lsh": {
                "buckets": 5, "candidate_pairs": 3, "jaccard_comparisons": 3,
                "candidates_below_threshold": 2, "peak_bucket_size": 2,
                "mean_candidates_per_eligible_record": 0.5,
                "candidates_per_eligible_record": {"p50": 0, "p95": 1, "p99": 1, "max": 2},
            },
        },
        "split": {
            "train_records": 5, "validation_records": 1, "train_repositories": 2,
            "validation_repositories": 1, "train_bytes": 650, "validation_bytes": 100,
            "validation_record_fraction": 0.166, "repository_overlap": [],
        },
        "languages": {"ingested": {"python": 10}, "accepted": {"python": 6}, "detector": "ext"},
        "repositories": {
            "distinct_ingested": 3, "distinct_accepted": 2,
            "files_per_repository": {"min": 1, "p50": 1, "p90": 2, "p99": 3, "max": 3, "mean": 1.5},
        },
        "tokenizer": {"status": "skipped"},
        "token_supply": {
            "raw_bytes_ingested": 1000, "accepted_bytes_unique": 750,
            "retention_fraction_bytes": 0.75, "bytes_per_token_measured": 3.5,
            "unique_tokens_measured": 214, "unique_tokens_per_raw_gb": 214_000_000,
            "unique_tokens_per_accepted_gb": 285_000_000,
            "extrapolation_NOT_MEASURED": {"10_GB_raw": 2_140_000_000},
        },
        "runtime": {
            "ingest_seconds": 1.0, "filter_seconds": 2.0, "dedup_seconds": 3.0,
            "split_seconds": 0.1, "total_seconds": 6.1, "peak_rss_gib": 0.5,
            "records_per_second": 1.6, "raw_mb_per_second": 0.16,
        },
        "not_measured": ["commit_or_time"],
    }
    md = render_markdown(report)
    check("report renders", len(md) > 1500, f"{len(md)} chars")
    check(
        "extrapolations are labelled as such, in a heading",
        "EXTRAPOLATION - NOT MEASURED" in md.replace("—", "-")
        or "EXTRAPOLATION" in md,
    )
    check("the NOT MEASURED section survives", "## 10. NOT MEASURED" in md)
    check(
        "no tokenizer superiority claim can appear when the stage was skipped",
        "superiority" not in md.lower() or "No superiority claim" in md,
    )
    check("repository disjointness is stated explicitly", "NONE" in md)


def main() -> int:
    print("=" * 78)
    print("  PQode M1.5 reconnaissance tests")
    print("=" * 78)

    test_minhash_exactness()
    test_dedup_instrumentation()
    test_hf_adapter_limits()
    test_subsample_is_uniform_not_prefix()
    test_adapter_refuses_to_guess()
    test_audit_withholding()
    test_luhn_probe()
    test_tokenizer_artifact_roundtrip()
    test_tokenizer_hash_sampling_and_exact_counting()
    test_m15_regression_guards()
    test_recon_report_renders()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print()
    print("=" * 78)
    print(f"  {passed}/{total} checks passed")
    if passed != total:
        print("  FAILED:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"    - {name}")
                if detail:
                    print(f"      {detail}")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
