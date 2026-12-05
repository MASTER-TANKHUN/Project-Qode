"""M1 end-to-end driver: corpus -> filtered/deduped/split JSONL -> tokenizer
-> packed sequences -> data-quality report.

This is the script the M1 deliverable is validated with. It runs the whole
pipeline on a tiny corpus in seconds; the same code path scales to a real corpus
by pointing `--corpus` somewhere bigger.

    python scripts/make_sample_corpus.py
    python scripts/build_dataset.py --corpus data/sample_corpus --out data/processed/sample

Nothing here downloads anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.exclusions import write_template
from data_pipeline.fim import FimConfig
from data_pipeline.filters import FilterConfig
from data_pipeline.ingest import LocalDirectorySource
from data_pipeline.pack import PackConfig, pack_split, write_packed
from data_pipeline.pipeline import PipelineConfig, run_pipeline, write_outputs
from data_pipeline.report import build_report, measure_tokenizer_efficiency, write_report
from data_pipeline.split import SplitConfig, split_quality_warnings
from data_pipeline.tokenizer import (
    TokenizerConfig,
    load_tokenizer,
    save_tokenizer,
    train_tokenizer,
    verify_special_tokens,
)


def load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError:
        print(f"  (pyyaml not installed; using built-in defaults instead of {path})")
        return {}
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/sample_corpus", help="ingestion root")
    ap.add_argument("--out", default="data/processed/sample", help="output directory")
    ap.add_argument("--config", default="configs/data_pipeline.yaml")
    ap.add_argument("--license", default="mit", help="license to attribute to the corpus")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--sequence-length", type=int, default=None)
    ap.add_argument(
        "--validation-fraction",
        type=float,
        default=None,
        help="override the configured fraction. Splitting is repository-level, so "
        "on a corpus with few repositories the achieved fraction is coarse and a "
        "small target can round to an empty validation split.",
    )
    ap.add_argument("--split-seed", type=int, default=None)
    ap.add_argument("--reuse-tokenizer", default=None, help="load instead of training")
    ap.add_argument("--report-dir", default="results")
    ap.add_argument("--report-stem", default="data_quality_report")
    ap.add_argument("--corpus-label", default=None)
    args = ap.parse_args()

    cfg_file = load_yaml(Path(args.config))
    fcfg = cfg_file.get("filters", {})
    dcfg = cfg_file.get("dedup", {})
    scfg = cfg_file.get("split", {})
    tcfg = cfg_file.get("tokenizer", {})
    fim_cfg = cfg_file.get("fim", {})
    pcfg = cfg_file.get("packing", {})

    out_dir = Path(args.out)
    corpus_label = args.corpus_label or Path(args.corpus).name

    print("=" * 74)
    print(f"PQode M1 dataset build — corpus: {args.corpus}")
    print("=" * 74)

    # ---- 0. exclusion template (git-ignored dir) --------------------------
    exclusion_dir = scfg.get("exclusion_dir", "eval/private")
    write_template(exclusion_dir)

    # ---- 1. pipeline ------------------------------------------------------
    filters = FilterConfig(
        **{k: v for k, v in fcfg.items() if k in FilterConfig.__dataclass_fields__ and v is not None}
    )
    if fcfg.get("allowed_licenses"):
        filters.allowed_licenses = tuple(fcfg["allowed_licenses"])
    if fcfg.get("allowed_languages"):
        filters.allowed_languages = tuple(fcfg["allowed_languages"])

    from data_pipeline.dedup import DedupConfig

    dedup = DedupConfig(
        **{k: v for k, v in dcfg.items() if k in DedupConfig.__dataclass_fields__ and v is not None}
    )
    split = SplitConfig(
        seed=args.split_seed if args.split_seed is not None else scfg.get("seed", 20260809),
        validation_fraction=(
            args.validation_fraction
            if args.validation_fraction is not None
            else scfg.get("validation_fraction", 0.05)
        ),
        time_cutoff=scfg.get("time_cutoff"),
    )

    source = LocalDirectorySource(root=args.corpus, license=args.license)
    result = run_pipeline(
        source,
        PipelineConfig(filters=filters, dedup=dedup, split=split, exclusion_dir=exclusion_dir),
    )

    written = write_outputs(result, out_dir)
    fs, ds, ss = result.filter_stats, result.dedup_stats, result.split_stats
    print(f"\n[1] pipeline")
    print(f"    seen {fs.seen} files, accepted {fs.accepted}, rejected {fs.rejected}")
    print(f"    exact dups {ds.exact_duplicates}, near dups {ds.near_duplicates}, "
          f"clusters {ds.clusters} "
          f"({ds.too_short_for_near_dup} too short for near-dup)")
    print(f"    train {ss.train_records} recs / {len(ss.train_repositories)} repos, "
          f"validation {ss.validation_records} recs / {len(ss.validation_repositories)} repos")
    print(f"    repository overlap: {sorted(ss.train_repositories & ss.validation_repositories) or 'none'}")
    for warning in split_quality_warnings(ss, split):
        print(f"    WARNING: {warning}")
    print(f"    wrote {written}")

    train = result.by_split("train")
    validation = result.by_split("validation")
    if not train:
        print("\n  no training records survived the pipeline; nothing further to do")
        return 1

    # ---- 2. tokenizer -----------------------------------------------------
    tok_dir = out_dir / "tokenizer"
    tok_config = TokenizerConfig(
        vocab_size=args.vocab_size or tcfg.get("vocab_size", 32768),
        min_frequency=tcfg.get("min_frequency", 2),
        max_indent_run=tcfg.get("max_indent_run", 32),
        seed=tcfg.get("seed", 20260809),
    )
    if args.reuse_tokenizer:
        tokenizer = load_tokenizer(args.reuse_tokenizer)
        print(f"\n[2] tokenizer loaded from {args.reuse_tokenizer}")
    else:
        # Train on TRAIN ONLY. Fitting merges on validation text would leak
        # information about the held-out split into the model's input encoding.
        tokenizer = train_tokenizer(
            (r.content for r in sorted(train, key=lambda r: (r.repository_id, r.file_path))),
            tok_config,
        )
        save_tokenizer(tokenizer, tok_dir, tok_config)
        print(f"\n[2] tokenizer trained on {len(train)} TRAIN documents -> {tok_dir}")
    verify_special_tokens(tokenizer)
    actual_vocab = tokenizer.get_vocab_size()
    print(f"    vocab {actual_vocab} (configured {tok_config.vocab_size}), "
          f"special tokens verified atomic")
    if actual_vocab < tok_config.vocab_size:
        print(
            f"    NOTE: the corpus produced only {actual_vocab} merges, far short of "
            f"{tok_config.vocab_size}.\n"
            "          Vocabulary size is corpus-limited here, not configuration-limited. "
            "Token-efficiency\n"
            "          figures from this run describe THIS tokenizer, and do not "
            "predict a 32K one\n"
            "          trained on a real corpus."
        )

    # ---- 3. packing -------------------------------------------------------
    pack_cfg = PackConfig(
        sequence_length=args.sequence_length or pcfg.get("sequence_length", 2048),
        seed=pcfg.get("seed", 20260809),
        emit_structure_markers=pcfg.get("emit_structure_markers", True),
        add_bos=pcfg.get("add_bos", True),
        add_eos=pcfg.get("add_eos", True),
        drop_last_partial=pcfg.get("drop_last_partial", True),
        shuffle_documents=pcfg.get("shuffle_documents", True),
        fim=FimConfig(
            rate=fim_cfg.get("rate", 0.40),
            spm_fraction=fim_cfg.get("spm_fraction", 0.25),
            min_document_chars=fim_cfg.get("min_document_chars", 64),
            min_middle_chars=fim_cfg.get("min_middle_chars", 8),
            max_middle_fraction=fim_cfg.get("max_middle_fraction", 0.50),
            line_aligned=fim_cfg.get("line_aligned", True),
            seed=fim_cfg.get("seed", 20260809),
        ),
    )

    print(f"\n[3] packing at sequence_length={pack_cfg.sequence_length}")
    pack_summary = {}
    for name, records in (("train", train), ("validation", validation)):
        if not records:
            print(f"    {name}: no records")
            continue
        seqs, pstats = pack_split(records, tokenizer, pack_cfg)
        write_packed(seqs, out_dir / f"packed_{name}.jsonl")
        pack_summary[name] = pstats.to_dict()
        print(
            f"    {name}: {pstats.documents} docs "
            f"({pstats.fim_documents} FIM), {pstats.sequences} sequences, "
            f"{pstats.tokens_emitted:,} tokens, {pstats.tokens_dropped} dropped in partial"
        )

    # ---- 4. report --------------------------------------------------------
    efficiency = measure_tokenizer_efficiency(result.accepted, tokenizer)
    report = build_report(
        result,
        tokenizer=tokenizer,
        tokenizer_efficiency=efficiency,
        corpus_label=corpus_label,
        extra={
            "packing": {"status": "MEASURED", "config": pack_cfg.to_dict(), **pack_summary},
            "tokenizer_config": tok_config.to_dict(),
        },
    )
    json_path, md_path = write_report(report, args.report_dir, args.report_stem)
    print(f"\n[4] report")
    print(f"    {json_path}")
    print(f"    {md_path}")
    print(f"    bytes/token = {efficiency.bytes_per_token:.4f}  "
          f"corpus tokens = {efficiency.tokens:,}")
    print(f"    benchmark overlap: {report['benchmark_overlap']['status']}")

    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
