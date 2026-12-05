"""M1.5 real-corpus reconnaissance.

Runs the M1 pipeline over a bounded slice of a real public code dataset and
reports what survives. The question is not "does the code run" -- M1 answered
that on a 22-file fixture -- but whether the data *strategy* survives contact
with real repositories, and how much unique permissively-licensed code a given
volume of raw input actually yields.

Nothing here trains a model. Nothing here writes the corpus into the repository.

    python scripts/recon_corpus.py --allow-download --max-bytes 100000000

Every number this produces is one of:

    MEASURED       observed in this run, on this slice
    EXTRAPOLATED   measured ratio multiplied out to a larger volume
    NOT MEASURED   not observable from this source, and said so

The third category is the one that matters. A reconnaissance that reports only
what it happened to be able to see is how a plan acquires false confidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.audit import audit_rejections, render_audit_markdown
from data_pipeline.filters import DEFAULT_ALLOWED_LICENSES, FilterConfig
from data_pipeline.hf_source import HFParquetSource, IngestLimits
from data_pipeline.language import CONFIG_LANGUAGES, DOC_LANGUAGES
from data_pipeline.pipeline import PipelineConfig, run_pipeline
from data_pipeline.recon_report import render_markdown
from data_pipeline.schema import stable_hash
from data_pipeline.split import SplitConfig
from data_pipeline.tokenizer import (
    TokenizerConfig,
    audit_tokenizer_vocab,
    bytes_per_token,
    load_tokenizer,
    run_indentation_ab_experiment,
    train_tokenizer,
    validate_tokenizer_artifact,
    verify_special_tokens,
)

DATASET = "codeparrot/github-code"
# Pinned. "main" is a moving target and every number below is conditional on the
# exact bytes that were read.
REVISION = "b5661e6b17396364b2bcf8e68977b0d28e1ebd19"

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


# --------------------------------------------------------------------------
# tokenizer probes
# --------------------------------------------------------------------------


def select_hash_ranked_sample(
    records,
    n: int,
    role: str,
    seed: int,
    exclude_ids: set[str] | None = None,
) -> list:
    """Select up to n records ranked deterministically by stable_hash.

    Formula: score = stable_hash(f"{role}:{seed}", record.repository_id, record.file_path).
    Deterministic tie-breaking by (repository_id, file_path).
    Excludes any document ID (repository_id/file_path) present in exclude_ids.
    """
    candidates = []
    for r in records:
        doc_id = f"{r.repository_id}/{r.file_path}"
        if exclude_ids and doc_id in exclude_ids:
            continue
        score = stable_hash(f"{role}:{seed}", r.repository_id, r.file_path)
        candidates.append((score, r.repository_id, r.file_path, r))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in candidates[:n]]


def probe_tokenizer(tokenizer, probe_records) -> dict:
    """Efficiency probes over the disjoint probe_records sample."""
    sample = list(probe_records)
    overall_bpt, ob, ot = bytes_per_token(tokenizer, (r.content for r in sample))

    by_language: dict[str, dict] = {}
    lang_groups: dict[str, list] = {}
    for r in sample:
        lang_groups.setdefault(r.language or "unknown", []).append(r)
    for lang, recs in sorted(lang_groups.items(), key=lambda kv: -len(kv[1]))[:15]:
        bpt, b, t = bytes_per_token(tokenizer, (r.content for r in recs[:200]))
        by_language[lang] = {
            "files_sampled": min(len(recs), 200),
            "bytes_per_token": round(bpt, 4),
            "bytes": b,
            "tokens": t,
        }

    # identifiers: cost of a name, in tokens
    idents: list[str] = []
    for r in sample[:400]:
        idents.extend(IDENTIFIER_RE.findall(r.content)[:60])
    idents = sorted(set(idents))[:4000]
    ident_tokens = [len(tokenizer.encode(i, add_special_tokens=False).ids) for i in idents]

    # paths
    paths = sorted({r.file_path for r in sample})[:4000]
    path_tokens = [len(tokenizer.encode(p, add_special_tokens=False).ids) for p in paths]

    # indentation ladder
    indent_cost = {
        n: len(tokenizer.encode("\n" + " " * n, add_special_tokens=False).ids)
        for n in (2, 4, 8, 12, 16, 24, 32)
    }

    config_recs = [r for r in sample if r.language in CONFIG_LANGUAGES]
    doc_recs = [r for r in sample if r.language in DOC_LANGUAGES]
    cfg_bpt = bytes_per_token(tokenizer, (r.content for r in config_recs[:200]))[0]
    doc_bpt = bytes_per_token(tokenizer, (r.content for r in doc_recs[:200]))[0]

    return {
        "overall": {
            "files_sampled": len(sample),
            "bytes": ob,
            "tokens": ot,
            "bytes_per_token": round(overall_bpt, 4),
            "tokens_per_byte": round(ot / ob, 6) if ob else None,
        },
        "by_language": by_language,
        "identifiers": {
            "distinct_sampled": len(idents),
            "mean_tokens_per_identifier": (
                round(sum(ident_tokens) / len(ident_tokens), 3) if ident_tokens else None
            ),
            "single_token_fraction": (
                round(sum(1 for t in ident_tokens if t == 1) / len(ident_tokens), 3)
                if ident_tokens
                else None
            ),
        },
        "paths": {
            "distinct_sampled": len(paths),
            "mean_tokens_per_path": (
                round(sum(path_tokens) / len(path_tokens), 3) if path_tokens else None
            ),
            "mean_bytes_per_path": (
                round(sum(len(p.encode()) for p in paths) / len(paths), 2) if paths else None
            ),
        },
        "indentation_tokens_for_newline_plus_n_spaces": indent_cost,
        "config_files": {
            "files": len(config_recs),
            "bytes_per_token": round(cfg_bpt, 4) if config_recs else None,
            "status": "measured" if config_recs else "NOT MEASURED - source contains no config-format files",
        },
        "documentation": {
            "files": len(doc_recs),
            "bytes_per_token": round(doc_bpt, 4) if doc_recs else None,
        },
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument(
        "--shard",
        action="append",
        default=None,
        help="parquet file inside the dataset repo; repeat for more. "
        "Recorded verbatim in the report.",
    )
    ap.add_argument("--max-bytes", type=int, default=100_000_000)
    ap.add_argument("--max-records", type=int, default=200_000)
    ap.add_argument("--max-repositories", type=int, default=None)
    ap.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="deterministic fraction of rows kept across the WHOLE shard. Use "
        "this to shrink a run instead of lowering --max-bytes: shards are "
        "license-clustered, so a byte-truncated run is a biased prefix.",
    )
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--tokenizer-vocab", type=int, default=32_768)
    ap.add_argument("--tokenizer-train-files", type=int, default=20_000)
    ap.add_argument(
        "--tokenizer-out",
        default=None,
        help="where to save the pilot tokenizer. Defaults to "
        "data/processed/recon_<tag>/tokenizer (git-ignored).",
    )
    ap.add_argument("--audit-samples", type=int, default=6)
    ap.add_argument("--split-seed", type=int, default=20260809)
    ap.add_argument("--validation-fraction", type=float, default=0.02)
    ap.add_argument("--skip-tokenizer", action="store_true")
    args = ap.parse_args()

    shards = args.shard or ["data/train-00000-of-01126.parquet"]
    limits = IngestLimits(
        max_bytes=args.max_bytes,
        max_records=args.max_records,
        max_shards=len(shards),
        max_repositories=args.max_repositories,
        sample_rate=args.sample_rate,
    )
    source = HFParquetSource(
        dataset=args.dataset,
        limits=limits,
        revision=args.revision,
        shard_files=shards,
        allow_download=args.allow_download,
    )

    print(f"[recon] {args.dataset}@{args.revision[:8]}  shards={shards}")
    print(f"[recon] limits: {limits.to_dict()}")

    cfg = PipelineConfig(
        filters=FilterConfig(),
        split=SplitConfig(
            seed=args.split_seed, validation_fraction=args.validation_fraction
        ),
    )

    t0 = time.perf_counter()
    result = run_pipeline(source, cfg)
    wall = time.perf_counter() - t0

    ing = source.stats
    fs = result.filter_stats.to_dict()
    ds = result.dedup_stats.to_dict()
    ss = result.split_stats.to_dict()
    tm = result.timings.to_dict()

    print(
        f"[recon] ingested {ing.rows_yielded:,} rows / "
        f"{ing.bytes_yielded/1e6:,.1f} MB  (stop: {ing.stop_reason})"
    )
    if ing.truncated:
        print(
            "[recon] WARNING: a byte/record ceiling stopped the scan, so this "
            "sample is a PREFIX of the shard. Shards are license-clustered; "
            "treat the license mix as unrepresentative and rerun with "
            "--sample-rate instead."
        )
    print(f"[recon] accepted {fs['accepted']:,} / rejected {fs['rejected']:,}")
    print(
        f"[recon] exact dup {ds['exact_duplicates']:,}  "
        f"near dup {ds['near_duplicates']:,}  "
        f"eligible {ds['near_dup_eligible_documents']:,}"
    )
    print(f"[recon] wall {wall:,.1f}s  peak RSS {tm['peak_rss_gib']} GiB")

    accepted = result.accepted
    train = [r for r in accepted if r.split == "train"]

    # ---- license accounting (over everything ingested) -------------------
    license_seen = Counter((r.license or "(missing)") for r in result.records)
    allowed = set(cfg.filters.allowed_licenses)
    license_class = Counter()
    for lic, n in license_seen.items():
        if lic == "(missing)":
            license_class["metadata_missing"] += n
        elif lic in allowed:
            license_class["permissive_accepted_policy"] += n
        else:
            license_class["incompatible_rejected_policy"] += n

    # ---- language + repository shape ------------------------------------
    lang_all = Counter((r.language or "unknown") for r in result.records)
    lang_accepted = Counter((r.language or "unknown") for r in accepted)
    repo_files_all = Counter(r.repository_id for r in result.records)
    repo_files_acc = Counter(r.repository_id for r in accepted)
    sizes = sorted(repo_files_all.values())

    def q(vals, p):
        return vals[min(len(vals) - 1, int(p * len(vals)))] if vals else 0

    # ---- tokenizer -------------------------------------------------------
    tok_stats: dict = {"status": "skipped"}
    if not args.skip_tokenizer and train:
        tcfg = TokenizerConfig(vocab_size=args.tokenizer_vocab)
        tr_records = select_hash_ranked_sample(train, args.tokenizer_train_files, "tokenizer-train", args.split_seed)
        tr_ids = {f"{r.repository_id}/{r.file_path}" for r in tr_records}
        tr_texts = [r.content for r in tr_records if r.content]

        pr_records = select_hash_ranked_sample(train, 2000, "tokenizer-probe", args.split_seed, exclude_ids=tr_ids)
        pr_ids = {f"{r.repository_id}/{r.file_path}" for r in pr_records}
        overlap_count = len(tr_ids & pr_ids)
        if overlap_count != 0:
            raise AssertionError(f"Expected 0 overlap between train and probe samples, got {overlap_count}")

        tr_digest = hashlib.sha256("\n".join(sorted(tr_ids)).encode("utf-8")).hexdigest()
        pr_digest = hashlib.sha256("\n".join(sorted(pr_ids)).encode("utf-8")).hexdigest()
        sampling_info = {
            "train_files_selected": len(tr_records),
            "probe_files_selected": len(pr_records),
            "overlap_count": overlap_count,
            "selection_algorithm": "stable_hash_ranked",
            "seed": args.split_seed,
            "train_role_key": f"tokenizer-train:{args.split_seed}",
            "probe_role_key": f"tokenizer-probe:{args.split_seed}",
            "train_document_ids_sha256": tr_digest,
            "probe_document_ids_sha256": pr_digest,
        }

        tok_dir = Path(args.tokenizer_out or f"data/processed/recon_{args.tag}/tokenizer")

        # Required canonical flow:
        # 1. Run A/B evaluation over ephemeral trained models A and B
        print("[recon] auditing tokenizer whitespace & running A/B experiment on indentation seed...")
        t_tok = time.perf_counter()
        ab_results = run_indentation_ab_experiment(tr_texts, pr_records, tcfg)
        selected_recipe = ab_results["selected_recipe"]

        # Determine seed_mode to persist:
        # B_BOUNDARY_SAFE -> mode "B", A_JOINED_SEED / UNRESOLVED_KEEP_EXISTING -> mode "A"
        seed_mode = "B" if selected_recipe == "B_BOUNDARY_SAFE" else "A"
        print(f"[recon] enacting selected recipe '{selected_recipe}' (seed_mode='{seed_mode}') and saving to disk...")
        tokenizer = train_tokenizer(tr_texts, tcfg, output_dir=tok_dir, seed_mode=seed_mode)
        tok_seconds = time.perf_counter() - t_tok
        learned = tokenizer.get_vocab_size()

        tok_path = tok_dir / "tokenizer.json"
        digest = hashlib.sha256(tok_path.read_bytes()).hexdigest()

        # Validate artifact via reusable helper asserting exact special token IDs 0..15
        validate_tokenizer_artifact(tok_dir, expected_vocab_size=args.tokenizer_vocab)
        reloaded = load_tokenizer(tok_path)

        tok_stats = {
            "status": "measured",
            "configured_vocab_size": args.tokenizer_vocab,
            "learned_vocab_size": learned,
            "vocab_saturated": learned >= args.tokenizer_vocab,
            "selected_recipe": selected_recipe,
            "train_files_used": len(tr_texts),
            "train_bytes_used": sum(len(t.encode("utf-8")) for t in tr_texts),
            "training_seconds": round(tok_seconds, 1),
            "special_tokens_atomic": True,
            "artifact": {
                "path": tok_path.as_posix(),
                "sha256": digest,
                "bytes": tok_path.stat().st_size,
                "reload_verified_vocab_size": reloaded.get_vocab_size(),
                "note": (
                    "git-ignored (data/processed/). Regenerate with this script; "
                    "the run is deterministic given the same shards and seeds."
                ),
            },
            "tokenizer_sampling": sampling_info,
            "tokenizer_whitespace_audit": ab_results,
            "probes": probe_tokenizer(reloaded, pr_records),
            "comparison_to_reference_tokenizer": "NOT MEASURED",
        }
        print(
            f"[recon] tokenizer artifact -> {tok_path}  "
            f"vocab={reloaded.get_vocab_size():,}  sha256={digest[:16]}"
        )
        print(
            f"[recon] tokenizer learned {learned:,} / {args.tokenizer_vocab:,} "
            f"in {tok_seconds:,.0f}s (recipe: {selected_recipe})"
        )
        print(f"[recon] whitespace A/B decision: {ab_results['decision']}")

    # ---- token supply ----------------------------------------------------
    accepted_bytes = sum(r.n_bytes for r in accepted)
    exact_tokens = 0
    full_corpus_bpt = None

    if tok_stats.get("status") == "measured":
        tok_counter = load_tokenizer(tok_dir / "tokenizer.json")
        print("[recon] computing exact full-corpus token count using reloaded artifact (bounded batches)...")
        accepted_contents = [r.content for r in accepted if r.content]
        batch_size = 512
        for i in range(0, len(accepted_contents), batch_size):
            batch = accepted_contents[i : i + batch_size]
            encs = tok_counter.encode_batch(batch, add_special_tokens=False)
            for enc in encs:
                exact_tokens += len(enc.ids)

        full_corpus_bpt = round(accepted_bytes / exact_tokens, 4) if exact_tokens else 0.0

    accepted_files_pre = fs["accepted"]
    accepted_files_post = len(accepted)
    bytes_dedup_removed = ds.get("bytes_exact_removed", 0) + ds.get("bytes_near_removed", 0)

    supply = {
        "raw_bytes_ingested": ing.bytes_yielded,
        "filter_bytes_accepted": fs["bytes_accepted"],
        "bytes_dedup_removed": bytes_dedup_removed,
        "accepted_bytes_unique": accepted_bytes,
        "accepted_files_pre_dedup": accepted_files_pre,
        "accepted_unique_files_post_dedup": accepted_files_post,
        "retention_fraction_bytes": (
            accepted_bytes / ing.bytes_yielded if ing.bytes_yielded else None
        ),
        "token_count_exact_MEASURED": exact_tokens,
        "bytes_per_token_full_corpus_MEASURED": full_corpus_bpt,
        "unique_tokens_per_raw_gb_MEASURED": (
            int(exact_tokens / (ing.bytes_yielded / 1e9)) if ing.bytes_yielded else 0
        ),
        "unique_tokens_per_accepted_gb_MEASURED": (
            int(exact_tokens / (accepted_bytes / 1e9)) if accepted_bytes else 0
        ),
        "unique_tokens_measured": exact_tokens,
        "bytes_per_token_measured": full_corpus_bpt,
        "unique_tokens_per_raw_gb": (
            int(exact_tokens / (ing.bytes_yielded / 1e9)) if ing.bytes_yielded else 0
        ),
        "unique_tokens_per_accepted_gb": (
            int(exact_tokens / (accepted_bytes / 1e9)) if accepted_bytes else 0
        ),
    }
    if exact_tokens:
        per_raw_gb = exact_tokens / (ing.bytes_yielded / 1e9)
        supply["extrapolation_NOT_MEASURED"] = {
            f"{gb}_GB_raw": int(per_raw_gb * gb) for gb in (10, 50, 100, 500, 1000)
        }

    # ---- audit -----------------------------------------------------------
    audits = audit_rejections(result.records, samples_per_reason=args.audit_samples)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "stage": "M1.5 real-corpus reconnaissance",
        "tag": args.tag,
        "source": {
            **source.describe(),
            "ingest_stats": ing.to_dict(),
            "truncated_prefix_sample": ing.truncated,
            "sampling_note": (
                "Rows are selected by a deterministic hash of (shard, row index) "
                "across the whole shard, so the sample is uniform WITHIN the "
                "shards read. It is not a random sample of the 1,126-shard "
                "dataset: whichever shards were listed are the population. "
                + (
                    "WARNING: a ceiling truncated this scan, so the sample is a "
                    "biased PREFIX -- shards are license-clustered and the "
                    "license mix below is not representative."
                    if ing.truncated
                    else "The scan ran to the end of every listed shard, so no "
                    "prefix bias applies."
                )
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "minhash_backend": result.dedup_stats.backend,
        },
        "config": result.config.to_dict(),
        "license_policy": {
            "allowlist": list(DEFAULT_ALLOWED_LICENSES),
            "reject_unknown_license": cfg.filters.reject_unknown_license,
            "observed_license_values": dict(license_seen.most_common()),
            "classification": dict(license_class),
            "attribution_level": "repository (from dataset metadata), NOT per-file",
        },
        "filtering": fs,
        "dedup": ds,
        "dedup_runtime": result.dedup_stats.runtime_to_dict(),
        "split": ss,
        "languages": {
            "ingested": dict(lang_all.most_common(25)),
            "accepted": dict(lang_accepted.most_common(25)),
            "detector": "extension-based (data_pipeline.language), no source label available",
        },
        "repositories": {
            "distinct_ingested": len(repo_files_all),
            "distinct_accepted": len(repo_files_acc),
            "files_per_repository": {
                "min": sizes[0] if sizes else 0,
                "p50": q(sizes, 0.50),
                "p90": q(sizes, 0.90),
                "p99": q(sizes, 0.99),
                "max": sizes[-1] if sizes else 0,
                "mean": round(sum(sizes) / len(sizes), 3) if sizes else 0,
            },
        },
        "tokenizer": tok_stats,
        "token_supply": supply,
        "runtime": {
            **tm,
            "wall_seconds": round(wall, 2),
            "records_per_second": (
                round(ing.rows_yielded / wall, 1) if wall else None
            ),
            "raw_mb_per_second": (
                round((ing.bytes_yielded / 1e6) / wall, 2) if wall else None
            ),
        },
        "not_measured": [
            "commit_or_time -- the dataset carries no commit or timestamp column",
            "time-based holdout -- follows from the above",
            "execution_available -- no sandbox execution was run",
            "quality_score -- no quality model exists",
            "benchmark/private-eval overlap -- no exclusion list is present",
            "reference-tokenizer comparison -- no baseline tokenizer was benchmarked",
            "per-file license review -- attribution is repository-level only",
            "duplicate rate at corpus scale -- see the sampling note",
            "exact-dedup effectiveness -- codeparrot/github-code dropped 'exact "
            "duplicates ignoring whitespaces' before publication, so a 0% exact "
            "rate here measures the source, not our detector. Near-dup IS "
            "measured: the source performs no near-deduplication.",
            "minified content heuristic -- the same upstream pass dropped files "
            "with lines over 1000 characters, which is our rule's trigger; see "
            "line_length_corpus_wide in the filter-precision report",
        ],
    }

    json_path = out_dir / f"real_corpus_recon_{args.tag}.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = out_dir / f"real_corpus_recon_{args.tag}.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")

    audit_md = render_audit_markdown(
        audits,
        total_seen=fs["seen"],
        context={
            "dataset": f"{args.dataset} @ {args.revision[:8]}",
            "shards": ", ".join(f"`{s}`" for s in shards),
            "files seen": f"{fs['seen']:,}",
            "files rejected": f"{fs['rejected']:,}",
            "samples per reason": args.audit_samples,
        },
    )
    audit_path = out_dir / f"real_corpus_filter_audit_{args.tag}.md"
    audit_path.write_text(audit_md, encoding="utf-8")

    print(f"[recon] wrote {json_path}")
    print(f"[recon] wrote {md_path}")
    print(f"[recon] wrote {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
