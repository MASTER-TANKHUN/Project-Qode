# M1.5 — Real-corpus reconnaissance

Bounded pilot over real public code, run through the frozen M1 pipeline. **No model was trained.** The purpose is to find out whether the data strategy survives contact with real repositories, and how much unique permissively-licensed code a given volume of raw input actually yields.

| Label | Meaning |
|---|---|
| **MEASURED** | observed in this run, on this slice |
| **EXTRAPOLATED** | a measured ratio multiplied out — a hypothesis |
| **NOT MEASURED** | not observable from this source; stated, not guessed |

## 1. Source and bounded scope — MEASURED

| | |
|---|---|
| Dataset | `codeparrot/github-code` |
| Revision | `b5661e6b17396364b2bcf8e68977b0d28e1ebd19` (pinned) |
| Shards read | `data/train-00000-of-01126.parquet`, `data/train-00001-of-01126.parquet` |
| Rows scanned | 204,418 |
| Rows ingested | 204,418 |
| Raw bytes ingested | 1,665,132,966 (1.665 GB) |
| Distinct repositories | 132,336 |
| Scan terminated by | `exhausted` |
| Truncated prefix sample | no |

> Rows are selected by a deterministic hash of (shard, row index) across the whole shard, so the sample is uniform WITHIN the shards read. It is not a random sample of the 1,126-shard dataset: whichever shards were listed are the population. The scan ran to the end of every listed shard, so no prefix bias applies.

## 2. License policy and retention — MEASURED

Allowlist (unchanged from M1, **not** widened to improve retention):

```text
mit, apache-2.0, bsd-2-clause, bsd-3-clause, isc, unlicense, cc0-1.0, 0bsd, mit-0, zlib, bsl-1.0, python-2.0, postgresql, wtfpl
```

`reject_unknown_license = True`  ·  attribution level: **repository (from dataset metadata), NOT per-file**

| License (as given by the source) | Files |
|---|---:|
| `mit` ✅ | 68,944 |
| `apache-2.0` ✅ | 45,869 |
| `gpl-2.0` ❌ | 29,703 |
| `gpl-3.0` ❌ | 24,159 |
| `bsd-3-clause` ✅ | 11,571 |
| `agpl-3.0` ❌ | 5,727 |
| `lgpl-3.0` ❌ | 3,999 |
| `lgpl-2.1` ❌ | 3,601 |
| `bsd-2-clause` ✅ | 3,032 |
| `cc0-1.0` ✅ | 2,257 |
| `mpl-2.0` ❌ | 1,966 |
| `epl-1.0` ❌ | 1,550 |
| `unlicense` ✅ | 1,249 |
| `isc` ✅ | 582 |
| `artistic-2.0` ❌ | 209 |

| Class | Files | Share |
|---|---:|---:|
| incompatible_rejected_policy | 70,914 | 34.69% |
| permissive_accepted_policy | 133,504 | 65.31% |

## 3. Filtering retention — MEASURED

| | Files | Bytes |
|---|---:|---:|
| Seen | 204,418 | 1,665,132,966 |
| Accepted | 119,236 | 745,749,515 |
| Rejected | 85,182 | 919,383,451 |
| **Acceptance rate** | **58.33%** | **44.79%** |

| Rejection reason | Files | % of seen | Bytes |
|---|---:|---:|---:|
| `license_incompatible` | 65,838 | 32.21% | 683,709,393 |
| `vendor_or_generated_dir` | 11,145 | 5.45% | 117,304,174 |
| `generated_marker` | 4,895 | 2.39% | 53,008,507 |
| `non_ascii_heavy` | 864 | 0.42% | 6,098,037 |
| `too_small` | 801 | 0.39% | 16,792 |
| `repetitive_boilerplate` | 482 | 0.24% | 36,961,300 |
| `blob_dominated` | 351 | 0.17% | 2,713,594 |
| `minified` | 283 | 0.14% | 3,163,654 |
| `invalid_encoding` | 133 | 0.07% | 3,974,712 |
| `secret:assigned_credential` | 132 | 0.06% | 1,409,455 |
| `low_alnum` | 96 | 0.05% | 4,689,417 |
| `pii:credit_card` | 89 | 0.04% | 4,302,616 |
| `secret:google_api_key` | 42 | 0.02% | 599,052 |
| `secret:private_key_block` | 16 | 0.01% | 398,776 |
| `pii:us_ssn` | 12 | 0.01% | 936,017 |
| `secret:aws_access_key` | 1 | 0.00% | 14,253 |
| `binary_or_corrupt` | 1 | 0.00% | 66,908 |
| `low_entropy` | 1 | 0.00% | 16,794 |

## 4. Deduplication — MEASURED

| | Value |
|---|---:|
| Records | 204,418 |
| Exact duplicates | 0 (0.00%) |
| Near duplicates | 3,333 (1.63%) |
| Eligible for near-dup | 98,107 (47.99%) |
| — below token floor | 21,129 |
| — already rejected upstream | 85,182 |
| Near-dup rate **among eligible** | 3.40% |
| Clusters | 1,096 |
| Bytes removed (near) | 41,523,643 |

### LSH cost — does recall-biased banding explode on real code?

| | Value |
|---|---:|
| Buckets | 1,528,970 |
| Candidate pairs generated | 149,176 |
| Jaccard comparisons performed | 85,809 |
| Candidates rejected below threshold | 82,476 |
| Peak bucket size | 157 |
| Candidates/record — mean | 1.521 |
| Candidates/record — p50 / p95 / p99 / max | 0 / 2 / 45 / 283 |

## 5. Split — MEASURED

| | Train | Validation |
|---|---:|---:|
| Records | 113,836 | 2,067 |
| Repositories | 79,064 | 1,589 |
| Bytes | 691,483,097 | 12,742,775 |

Repository overlap: **NONE ✅**  ·  achieved validation fraction 1.78%

## 6. Language mixture and repository shape — MEASURED

Language labels are `extension-based (data_pipeline.language), no source label available`.

| Language | Ingested | Accepted |
|---|---:|---:|
| java | 34,351 | 21,411 |
| c | 25,252 | 8,608 |
| javascript | 21,616 | 15,078 |
| php | 20,187 | 9,009 |
| html | 19,751 | 10,740 |
| markdown | 15,069 | 11,648 |
| cpp | 12,777 | 5,483 |
| python | 12,587 | 7,244 |
| csharp | 12,147 | 7,762 |
| ruby | 7,794 | 5,845 |
| go | 3,760 | 2,216 |
| typescript | 3,453 | 2,660 |
| css | 3,275 | 1,816 |
| shell | 2,419 | 1,312 |
| unknown | 2,270 | 893 |
| scala | 1,462 | 1,238 |
| sql | 1,247 | 584 |
| make | 1,130 | 419 |
| lua | 1,029 | 323 |
| dockerfile | 644 | 201 |

| Repository shape | Value |
|---|---:|
| Distinct repositories ingested | 132,336 |
| Distinct repositories accepted | 80,653 |
| Files per repository — min/p50/p90/p99/max | 1 / 1 / 2 / 8 / 3,408 |
| Files per repository — mean | 1.545 |

## 7. Tokenizer on real code — MEASURED

| | Value |
|---|---:|
| Configured vocab | 32,768 |
| **Learned vocab** | **32,768** |
| Vocabulary saturated | YES |
| Trained on | 20,000 TRAIN files / 125,211,834 bytes |
| Training time | 37.5s |
| Special tokens atomic | verified |

**Overall: 3.5178 bytes/token** (3,305,729 tokens over 11,628,932 bytes, 2,000 files)

| Language | bytes/token | files |
|---|---:|---:|
| java | 3.8837 | 200 |
| javascript | 3.471 | 200 |
| markdown | 3.3576 | 200 |
| html | 3.4221 | 195 |
| c | 3.4177 | 163 |
| php | 3.081 | 158 |
| csharp | 4.4649 | 130 |
| python | 3.5053 | 110 |
| ruby | 3.7304 | 104 |
| cpp | 3.3751 | 90 |
| typescript | 3.9683 | 36 |
| go | 2.8621 | 34 |
| shell | 3.0276 | 29 |
| css | 2.7114 | 27 |
| scala | 3.7246 | 23 |

| Probe | Value |
|---|---:|
| Identifiers — mean tokens each | 2.22 |
| Identifiers — single-token share | 42.50% |
| Paths — mean tokens each | 17.99 (over 50.83 bytes) |
| Indentation — tokens for newline + N spaces | 2→1, 4→1, 8→1, 12→1, 16→1, 24→1, 32→1 |
| Config files | 0 files — **NOT MEASURED** |
| Documentation | 224 files — 3.3576 bytes/token |

> **No superiority claim is made.** No reference tokenizer was benchmarked, so these figures describe this tokenizer and nothing else.

## 8. Token supply

### Measured

| | Value |
|---|---:|
| Raw bytes ingested | 1,665,132,966 (1.665 GB) |
| Accepted unique bytes | 704,225,872 (0.704 GB) |
| Byte retention | 42.29% |
| bytes/token (full corpus) | 3.4778 |
| **Exact full-corpus tokens** | **202,492,009** |
| Unique tokens per raw GB | 121,607,110 |
| Unique tokens per accepted GB | 287,538,440 |

### EXTRAPOLATION — NOT MEASURED

> These rows are the measured tokens-per-raw-GB ratio multiplied out. They are **not** measurements. The retention ratio is not guaranteed to hold at scale: duplicate rate rises as a corpus grows (more chances for any file to have a twin), and source composition shifts with it. Treat these as an order of magnitude, not a budget.

| Raw input | Projected unique tokens |
|---|---:|
| 10 GB raw | 1,216,071,107 |
| 50 GB raw | 6,080,355,537 |
| 100 GB raw | 12,160,711,074 |
| 500 GB raw | 60,803,555,372 |
| 1000 GB raw | 121,607,110,744 |

## 9. CPU cost — MEASURED

| Stage | Seconds |
|---|---:|
| Ingest (parquet decode) | 21.603 |
| Filter | 199.32 |
| Dedup | 510.793 |
| Split | 0.6 |
| **Total** | **732.317** |

Throughput: **279.1 records/s**, **2.27 MB/s** raw.  Peak process RSS: **3.41 GiB**.  MinHash backend: `numpy`.

> **This is a single-core figure.** Effective utilization was approximately one CPU core. Stage-level cause has not yet been profiled. Multiply by cores only where the work parallelizes: ingest, filter and tokenizer training are shard-parallel, but near-duplicate detection requires either a shared LSH index or a merge pass. Cross-shard near duplicates must not be lost. Their prevalence has not yet been separately measured.

## 10. NOT MEASURED

Listed so the gaps are part of the artifact rather than an omission:

- commit_or_time -- the dataset carries no commit or timestamp column
- time-based holdout -- follows from the above
- execution_available -- no sandbox execution was run
- quality_score -- no quality model exists
- benchmark/private-eval overlap -- no exclusion list is present
- reference-tokenizer comparison -- no baseline tokenizer was benchmarked
- per-file license review -- attribution is repository-level only
- duplicate rate at corpus scale -- see the sampling note
- exact-dedup effectiveness -- codeparrot/github-code dropped 'exact duplicates ignoring whitespaces' before publication, so a 0% exact rate here measures the source, not our detector. Near-dup IS measured: the source performs no near-deduplication.
- minified content heuristic -- the same upstream pass dropped files with lines over 1000 characters, which is our rule's trigger; see line_length_corpus_wide in the filter-precision report
