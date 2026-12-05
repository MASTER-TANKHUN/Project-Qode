# Data quality report — `sample_corpus (tiny fixture: 4 repos, 22 files)`

> Every figure below is tagged **MEASURED** or **NOT MEASURED**. An absent measurement is never reported as a passing one.

## Corpus

| metric | value |
|---|---:|
| source repositories | 4 |
| files seen | 22 |
| files accepted | 11 |
| files rejected | 11 |
| bytes before filtering | 20,003 |
| bytes after filtering | 7,195 |
| acceptance rate | 59.09% |

## Filtering — rejection attribution

| reason | files | bytes removed |
|---|---:|---:|
| `generated_marker` | 2 | 1,709 |
| `repetitive_boilerplate` | 2 | 6,912 |
| `secret:aws_access_key` | 1 | 232 |
| `vendor_or_generated_dir` | 1 | 33 |
| `lockfile` | 1 | 615 |
| `minified` | 1 | 502 |
| `too_small` | 1 | 6 |

## Deduplication

| metric | value |
|---|---:|
| records considered | 22 |
| unique | 20 |
| exact duplicates | 1 |
| exact duplicate rate | 4.55% |
| near duplicates | 1 |
| near duplicate rate (all records) | 4.55% |
| near-dup eligible documents | 18 |
| near duplicate rate (eligible only) | 5.56% |
| too short for near-dup | 4 |
| near-dup clusters | 1 |

> 4 document(s) were below the minimum token count for near-duplicate detection and received exact dedup only. Quote the **eligible-only** rate when comparing corpora; the all-records rate is diluted by documents that were never eligible.

## Train / validation split

Splitting is **repository-disjoint** and lineage-aware (master plan §26.4). A random chunk-level split is never used.

| metric | train | validation |
|---|---:|---:|
| records | 6 | 5 |
| repositories | 2 | 1 |
| lineages | 2 | 1 |
| bytes | 3,821 | 3,374 |

**Repository overlap between splits:** ✅ none

> WARNING: only 3 repositories: the achieved fraction is quantized to multiples of ~33% and cannot track any target closely.

## Distributions

### Source

| value | files |
|---|---:|
| `local_dir` | 22 |

### Language (accepted)

| value | files |
|---|---:|
| `python` | 3 |
| `markdown` | 2 |
| `json` | 1 |
| `yaml` | 1 |
| `go` | 1 |
| `typescript` | 1 |
| `rust` | 1 |
| `c` | 1 |

### License

| value | files |
|---|---:|
| `mit` | 22 |

### Source type (accepted)

| value | files |
|---|---:|
| `code` | 8 |
| `docs` | 2 |
| `tests` | 1 |

### Mixture by bytes (vs master plan §13.1)

| bucket | fraction |
|---|---:|
| `code` | 79.96% |
| `tests` | 8.28% |
| `docs` | 6.28% |
| `config` | 5.48% |

## Tokenizer efficiency

| metric | value |
|---|---:|
| documents | 11 |
| tokens | 3,468 |
| bytes | 7,195 |
| tokens / byte | 0.482 |
| **bytes / token** | **2.0747** |
| tokens / char | 0.48227 |
| tokens / line | 10.3832 |

### By language

| language | docs | tokens | bytes/token | tokens/line |
|---|---:|---:|---:|---:|
| `c` | 1 | 573 | 1.6667 | 11.9375 |
| `go` | 1 | 534 | 1.3277 | 12.1364 |
| `json` | 1 | 91 | 1.9341 | 8.2727 |
| `markdown` | 2 | 200 | 2.26 | 8.0 |
| `python` | 3 | 984 | 3.2449 | 8.2689 |
| `rust` | 1 | 541 | 1.5471 | 13.8718 |
| `typescript` | 1 | 379 | 1.7282 | 12.2258 |
| `yaml` | 1 | 166 | 1.3133 | 9.7647 |

> No comparison against a reference tokenizer was run, so **no claim of superiority is made**. These are absolute figures only.

## Benchmark / private-eval overlap

**Status: NOT MEASURED**

No exclusion list present. Benchmark overlap has NOT been checked; absence of a list is not evidence of absence of overlap.

Lists not present:

- `eval/private/excluded_repositories.txt`
- `eval/private/excluded_content_hashes.txt`
- `eval/private/excluded_path_globs.txt`

## Explicitly NOT measured in this phase

- **`execution_available`** — No sandbox execution was run; the field is None for every record.
- **`quality_score`** — No learned or heuristic quality model is applied in M1.
- **`commit_or_time`** — Local-directory ingestion carries no VCS metadata.
- **`time_based_holdout`** — Interface exists (SplitConfig.time_cutoff); unused without commit dates.
- **`tokenizer_comparison`** — No reference-tokenizer baseline was run; no efficiency claim is made relative to any other tokenizer.
- **`real_corpus_scale`** — All figures are from the tiny validation corpus unless corpus_label says otherwise.

