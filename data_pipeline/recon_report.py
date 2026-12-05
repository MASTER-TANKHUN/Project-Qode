"""Markdown rendering for the M1.5 reconnaissance report.

Takes the JSON report produced by `scripts/recon_corpus.py` and renders it for
reading. Every number carries one of three labels, and the renderer refuses to
present them in the same visual register:

    MEASURED       observed in this run
    EXTRAPOLATED   a measured ratio multiplied out -- a hypothesis, not a result
    NOT MEASURED   unobservable from this source

The extrapolation table in particular is the one a reader will remember, so it
is fenced by an explicit warning rather than a footnote.
"""

from __future__ import annotations


def _pct(x: float | None, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%" if x is not None else "—"


def _n(x) -> str:
    return f"{x:,}" if isinstance(x, (int, float)) else "—"


def _gb(b) -> str:
    return f"{b / 1e9:.3f} GB" if isinstance(b, (int, float)) else "—"


def verify_report_invariants(r: dict) -> None:
    f = r["filtering"]
    d = r["dedup"]
    s = r["token_supply"]
    sp = r["split"]
    ing = r["source"]["ingest_stats"]

    # 1. Ingest rows == filtering seen
    assert f["seen"] == ing["rows_yielded"], f"Invariant fail: seen {f['seen']} != ingested {ing['rows_yielded']}"

    # 2. File count invariant: pre-dedup accepted - exact_dup - near_dup == post-dedup unique
    exact_dup = d.get("exact_duplicates", 0)
    near_dup = d.get("near_duplicates", 0)
    post_dedup_files = sp.get("train_records", 0) + sp.get("validation_records", 0)
    expected_post_files = f["accepted"] - exact_dup - near_dup
    assert post_dedup_files == expected_post_files, (
        f"File count invariant fail: pre-dedup {f['accepted']} - exact {exact_dup} - near {near_dup} = "
        f"{expected_post_files}, but post-dedup files = {post_dedup_files}"
    )

    # 3. Byte count invariant: filter bytes accepted - bytes exact removed - bytes near removed == accepted_bytes_unique
    exact_bytes = d.get("bytes_exact_removed", 0)
    near_bytes = d.get("bytes_near_removed", 0)
    expected_unique_bytes = f["bytes_accepted"] - exact_bytes - near_bytes
    assert s["accepted_bytes_unique"] == expected_unique_bytes, (
        f"Byte count invariant fail: filter accepted bytes {f['bytes_accepted']} - exact {exact_bytes} - "
        f"near {near_bytes} = {expected_unique_bytes}, but token_supply accepted_bytes_unique = {s['accepted_bytes_unique']}"
    )

    # 4. BPT invariant: accepted_bytes_unique / exact_tokens ≈ bytes_per_token_full_corpus_MEASURED
    if s.get("token_count_exact_MEASURED"):
        calc_bpt = s["accepted_bytes_unique"] / s["token_count_exact_MEASURED"]
        reported_bpt = s["bytes_per_token_full_corpus_MEASURED"]
        assert abs(calc_bpt - reported_bpt) < 1e-3, (
            f"BPT invariant fail: calculated {calc_bpt:.4f} vs reported {reported_bpt:.4f}"
        )


def render_markdown(r: dict) -> str:
    verify_report_invariants(r)
    src = r["source"]
    ing = src["ingest_stats"]
    f = r["filtering"]
    d = r["dedup"]
    lsh = d["lsh"]
    sp = r["split"]
    tok = r["tokenizer"]
    sup = r["token_supply"]
    rt = r["runtime"]
    lic = r["license_policy"]

    L: list[str] = []
    A = L.append

    A("# M1.5 — Real-corpus reconnaissance")
    A("")
    A(
        "Bounded pilot over real public code, run through the frozen M1 pipeline. "
        "**No model was trained.** The purpose is to find out whether the data "
        "strategy survives contact with real repositories, and how much unique "
        "permissively-licensed code a given volume of raw input actually yields."
    )
    A("")
    A("| Label | Meaning |")
    A("|---|---|")
    A("| **MEASURED** | observed in this run, on this slice |")
    A("| **EXTRAPOLATED** | a measured ratio multiplied out — a hypothesis |")
    A("| **NOT MEASURED** | not observable from this source; stated, not guessed |")
    A("")

    # -- scope -------------------------------------------------------------
    A("## 1. Source and bounded scope — MEASURED")
    A("")
    A("| | |")
    A("|---|---|")
    A(f"| Dataset | `{src['dataset']}` |")
    A(f"| Revision | `{src['revision']}` (pinned) |")
    A(f"| Shards read | {', '.join('`' + s + '`' for s in src['shards'])} |")
    A(f"| Rows scanned | {_n(ing['rows_scanned'])} |")
    A(f"| Rows ingested | {_n(ing['rows_yielded'])} |")
    A(f"| Raw bytes ingested | {_n(ing['bytes_yielded'])} ({_gb(ing['bytes_yielded'])}) |")
    A(f"| Distinct repositories | {_n(ing['repositories'])} |")
    A(f"| Scan terminated by | `{ing['stop_reason']}` |")
    A(f"| Truncated prefix sample | {'**YES — see warning**' if src.get('truncated_prefix_sample') else 'no'} |")
    A("")
    A(f"> {src['sampling_note']}")
    A("")

    # -- license -----------------------------------------------------------
    A("## 2. License policy and retention — MEASURED")
    A("")
    A(f"Allowlist (unchanged from M1, **not** widened to improve retention):")
    A("")
    A("```text")
    A(", ".join(lic["allowlist"]))
    A("```")
    A("")
    A(f"`reject_unknown_license = {lic['reject_unknown_license']}`  ·  attribution level: **{lic['attribution_level']}**")
    A("")
    A("| License (as given by the source) | Files |")
    A("|---|---:|")
    for k, v in lic["observed_license_values"].items():
        mark = " ✅" if k in lic["allowlist"] else (" ❌" if k != "(missing)" else " ⚠️")
        A(f"| `{k}`{mark} | {_n(v)} |")
    A("")
    total_lic = sum(lic["observed_license_values"].values())
    A("| Class | Files | Share |")
    A("|---|---:|---:|")
    for k, v in lic["classification"].items():
        A(f"| {k} | {_n(v)} | {_pct(v / total_lic if total_lic else None)} |")
    A("")

    # -- filtering ---------------------------------------------------------
    A("## 3. Filtering retention — MEASURED")
    A("")
    A("| | Files | Bytes |")
    A("|---|---:|---:|")
    A(f"| Seen | {_n(f['seen'])} | {_n(f['bytes_seen'])} |")
    A(f"| Accepted | {_n(f['accepted'])} | {_n(f['bytes_accepted'])} |")
    A(f"| Rejected | {_n(f['rejected'])} | {_n(f['bytes_rejected'])} |")
    A(f"| **Acceptance rate** | **{_pct(f['acceptance_rate'])}** | **{_pct(f['bytes_accepted'] / f['bytes_seen'] if f['bytes_seen'] else None)}** |")
    A("")
    A("| Rejection reason | Files | % of seen | Bytes |")
    A("|---|---:|---:|---:|")
    for k, v in f["rejection_reasons"].items():
        b = f["bytes_by_reason"].get(k, 0)
        A(f"| `{k}` | {_n(v)} | {_pct(v / f['seen'] if f['seen'] else None)} | {_n(b)} |")
    A("")

    # -- dedup -------------------------------------------------------------
    A("## 4. Deduplication — MEASURED")
    A("")
    A("| | Value |")
    A("|---|---:|")
    A(f"| Records | {_n(d['total'])} |")
    A(f"| Exact duplicates | {_n(d['exact_duplicates'])} ({_pct(d['exact_duplicate_rate'])}) |")
    A(f"| Near duplicates | {_n(d['near_duplicates'])} ({_pct(d['near_duplicate_rate'])}) |")
    A(f"| Eligible for near-dup | {_n(d['near_dup_eligible_documents'])} ({_pct(d['near_dup_eligibility_rate'])}) |")
    A(f"| — below token floor | {_n(d['too_short_for_near_dup'])} |")
    A(f"| — already rejected upstream | {_n(d['skipped_already_rejected'])} |")
    A(f"| Near-dup rate **among eligible** | {_pct(d['near_duplicate_rate_among_eligible'])} |")
    A(f"| Clusters | {_n(d['near_dup_clusters'])} |")
    A(f"| Bytes removed (near) | {_n(d['bytes_near_removed'])} |")
    A("")
    A("### LSH cost — does recall-biased banding explode on real code?")
    A("")
    A("| | Value |")
    A("|---|---:|")
    A(f"| Buckets | {_n(lsh['buckets'])} |")
    A(f"| Candidate pairs generated | {_n(lsh['candidate_pairs'])} |")
    A(f"| Jaccard comparisons performed | {_n(lsh['jaccard_comparisons'])} |")
    A(f"| Candidates rejected below threshold | {_n(lsh['candidates_below_threshold'])} |")
    A(f"| Peak bucket size | {_n(lsh['peak_bucket_size'])} |")
    A(f"| Candidates/record — mean | {lsh['mean_candidates_per_eligible_record']:.3f} |")
    cp = lsh["candidates_per_eligible_record"]
    A(f"| Candidates/record — p50 / p95 / p99 / max | {cp['p50']} / {cp['p95']} / {cp['p99']} / {_n(cp['max'])} |")
    A("")

    # -- split -------------------------------------------------------------
    A("## 5. Split — MEASURED")
    A("")
    A("| | Train | Validation |")
    A("|---|---:|---:|")
    A(f"| Records | {_n(sp['train_records'])} | {_n(sp['validation_records'])} |")
    A(f"| Repositories | {_n(sp['train_repositories'])} | {_n(sp['validation_repositories'])} |")
    A(f"| Bytes | {_n(sp['train_bytes'])} | {_n(sp['validation_bytes'])} |")
    A("")
    overlap = sp["repository_overlap"]
    A(f"Repository overlap: **{'NONE ✅' if not overlap else 'VIOLATION — ' + str(overlap)}**  ·  "
      f"achieved validation fraction {_pct(sp['validation_record_fraction'])}")
    A("")

    # -- languages / repos -------------------------------------------------
    A("## 6. Language mixture and repository shape — MEASURED")
    A("")
    A(f"Language labels are `{r['languages']['detector']}`.")
    A("")
    A("| Language | Ingested | Accepted |")
    A("|---|---:|---:|")
    acc = r["languages"]["accepted"]
    for k, v in list(r["languages"]["ingested"].items())[:20]:
        A(f"| {k} | {_n(v)} | {_n(acc.get(k, 0))} |")
    A("")
    rp = r["repositories"]["files_per_repository"]
    A("| Repository shape | Value |")
    A("|---|---:|")
    A(f"| Distinct repositories ingested | {_n(r['repositories']['distinct_ingested'])} |")
    A(f"| Distinct repositories accepted | {_n(r['repositories']['distinct_accepted'])} |")
    A(f"| Files per repository — min/p50/p90/p99/max | {rp['min']} / {rp['p50']} / {rp['p90']} / {rp['p99']} / {_n(rp['max'])} |")
    A(f"| Files per repository — mean | {rp['mean']} |")
    A("")

    # -- tokenizer ---------------------------------------------------------
    A("## 7. Tokenizer on real code — MEASURED")
    A("")
    if tok.get("status") != "measured":
        A("_Tokenizer stage was skipped for this run._")
        A("")
    else:
        A("| | Value |")
        A("|---|---:|")
        A(f"| Configured vocab | {_n(tok['configured_vocab_size'])} |")
        A(f"| **Learned vocab** | **{_n(tok['learned_vocab_size'])}** |")
        A(f"| Vocabulary saturated | {'YES' if tok['vocab_saturated'] else 'NO — corpus-limited'} |")
        A(f"| Trained on | {_n(tok['train_files_used'])} TRAIN files / {_n(tok['train_bytes_used'])} bytes |")
        A(f"| Training time | {tok['training_seconds']}s |")
        A(f"| Special tokens atomic | {'verified' if tok['special_tokens_atomic'] else 'FAILED'} |")
        A("")
        p = tok["probes"]
        o = p["overall"]
        A(f"**Overall: {o['bytes_per_token']} bytes/token** "
          f"({_n(o['tokens'])} tokens over {_n(o['bytes'])} bytes, {_n(o['files_sampled'])} files)")
        A("")
        A("| Language | bytes/token | files |")
        A("|---|---:|---:|")
        for k, v in p["by_language"].items():
            A(f"| {k} | {v['bytes_per_token']} | {v['files_sampled']} |")
        A("")
        A("| Probe | Value |")
        A("|---|---:|")
        idp = p["identifiers"]
        A(f"| Identifiers — mean tokens each | {idp['mean_tokens_per_identifier']} |")
        A(f"| Identifiers — single-token share | {_pct(idp['single_token_fraction'])} |")
        pa = p["paths"]
        A(f"| Paths — mean tokens each | {pa['mean_tokens_per_path']} (over {pa['mean_bytes_per_path']} bytes) |")
        ind = p["indentation_tokens_for_newline_plus_n_spaces"]
        A(f"| Indentation — tokens for newline + N spaces | {', '.join(f'{k}→{v}' for k, v in ind.items())} |")
        cf = p["config_files"]
        A(f"| Config files | {cf['files']} files — {cf['bytes_per_token'] if cf['files'] else '**NOT MEASURED**'} |")
        dc = p["documentation"]
        A(f"| Documentation | {dc['files']} files — {dc['bytes_per_token']} bytes/token |")
        A("")
        A("> **No superiority claim is made.** No reference tokenizer was "
          "benchmarked, so these figures describe this tokenizer and nothing else.")
        A("")

    # -- supply ------------------------------------------------------------
    A("## 8. Token supply")
    A("")
    A("### Measured")
    A("")
    A("| | Value |")
    A("|---|---:|")
    A(f"| Raw bytes ingested | {_n(sup['raw_bytes_ingested'])} ({_gb(sup['raw_bytes_ingested'])}) |")
    A(f"| Accepted unique bytes | {_n(sup['accepted_bytes_unique'])} ({_gb(sup['accepted_bytes_unique'])}) |")
    A(f"| Byte retention | {_pct(sup['retention_fraction_bytes'])} |")
    A(f"| bytes/token (full corpus) | {sup.get('bytes_per_token_full_corpus_MEASURED')} |")
    A(f"| **Exact full-corpus tokens** | **{_n(sup.get('token_count_exact_MEASURED'))}** |")
    A(f"| Unique tokens per raw GB | {_n(sup.get('unique_tokens_per_raw_gb_MEASURED'))} |")
    A(f"| Unique tokens per accepted GB | {_n(sup.get('unique_tokens_per_accepted_gb_MEASURED'))} |")
    A("")
    if "extrapolation_NOT_MEASURED" in sup:
        A("### EXTRAPOLATION — NOT MEASURED")
        A("")
        A("> These rows are the measured tokens-per-raw-GB ratio multiplied out. "
          "They are **not** measurements. The retention ratio is not guaranteed to "
          "hold at scale: duplicate rate rises as a corpus grows (more chances for "
          "any file to have a twin), and source composition shifts with it. Treat "
          "these as an order of magnitude, not a budget.")
        A("")
        A("| Raw input | Projected unique tokens |")
        A("|---|---:|")
        for k, v in sup["extrapolation_NOT_MEASURED"].items():
            A(f"| {k.replace('_', ' ')} | {_n(v)} |")
        A("")

    # -- runtime -----------------------------------------------------------
    A("## 9. CPU cost — MEASURED")
    A("")
    A("| Stage | Seconds |")
    A("|---|---:|")
    A(f"| Ingest (parquet decode) | {rt['ingest_seconds']} |")
    A(f"| Filter | {rt['filter_seconds']} |")
    A(f"| Dedup | {rt['dedup_seconds']} |")
    A(f"| Split | {rt['split_seconds']} |")
    A(f"| **Total** | **{rt['total_seconds']}** |")
    A("")
    A(f"Throughput: **{rt['records_per_second']} records/s**, **{rt['raw_mb_per_second']} MB/s** raw.  "
      f"Peak process RSS: **{rt['peak_rss_gib']} GiB**.  "
      f"MinHash backend: `{r['environment']['minhash_backend']}`.")
    A("")
    A("> **This is a single-core figure.** Effective utilization was approximately "
      "one CPU core. Stage-level cause has not yet been profiled. Multiply by cores "
      "only where the work parallelizes: ingest, filter and tokenizer training are "
      "shard-parallel, but near-duplicate detection requires either a shared LSH "
      "index or a merge pass. Cross-shard near duplicates must not be lost. "
      "Their prevalence has not yet been separately measured.")
    A("")

    # -- not measured ------------------------------------------------------
    A("## 10. NOT MEASURED")
    A("")
    A("Listed so the gaps are part of the artifact rather than an omission:")
    A("")
    for item in r["not_measured"]:
        A(f"- {item}")
    A("")

    return "\n".join(L)
