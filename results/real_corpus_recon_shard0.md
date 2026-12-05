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
| Shards read | `data/train-00000-of-01126.parquet` |
| Rows scanned | 102,209 |
| Rows ingested | 102,209 |
| Raw bytes ingested | 829,316,551 (0.829 GB) |
| Distinct repositories | 74,864 |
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
| `mit` ✅ | 37,418 |
| `apache-2.0` ✅ | 21,258 |
| `gpl-2.0` ❌ | 14,985 |
| `gpl-3.0` ❌ | 11,147 |
| `bsd-3-clause` ✅ | 5,816 |
| `agpl-3.0` ❌ | 2,603 |
| `lgpl-3.0` ❌ | 1,896 |
| `lgpl-2.1` ❌ | 1,631 |
| `bsd-2-clause` ✅ | 1,484 |
| `cc0-1.0` ✅ | 1,241 |
| `mpl-2.0` ❌ | 909 |
| `epl-1.0` ❌ | 837 |
| `unlicense` ✅ | 579 |
| `isc` ✅ | 327 |
| `artistic-2.0` ❌ | 78 |

| Class | Files | Share |
|---|---:|---:|
| incompatible_rejected_policy | 34,086 | 33.35% |
| permissive_accepted_policy | 68,123 | 66.65% |

## 3. Filtering retention — MEASURED

| | Files | Bytes |
|---|---:|---:|
| Seen | 102,209 | 829,316,551 |
| Accepted | 60,858 | 379,248,996 |
| Rejected | 41,351 | 450,067,555 |
| **Acceptance rate** | **59.54%** | **45.73%** |

| Rejection reason | Files | % of seen | Bytes |
|---|---:|---:|---:|
| `license_incompatible` | 31,608 | 30.92% | 330,954,468 |
| `vendor_or_generated_dir` | 5,613 | 5.49% | 58,500,453 |
| `generated_marker` | 2,376 | 2.32% | 27,145,432 |
| `non_ascii_heavy` | 452 | 0.44% | 3,338,806 |
| `too_small` | 452 | 0.44% | 9,595 |
| `repetitive_boilerplate` | 255 | 0.25% | 18,520,790 |
| `blob_dominated` | 181 | 0.18% | 1,742,297 |
| `minified` | 151 | 0.15% | 1,213,734 |
| `secret:assigned_credential` | 62 | 0.06% | 671,316 |
| `invalid_encoding` | 61 | 0.06% | 2,021,370 |
| `low_alnum` | 58 | 0.06% | 2,516,878 |
| `pii:credit_card` | 44 | 0.04% | 2,328,708 |
| `secret:google_api_key` | 24 | 0.02% | 280,986 |
| `secret:private_key_block` | 7 | 0.01% | 47,671 |
| `pii:us_ssn` | 7 | 0.01% | 775,051 |

## 4. Deduplication — MEASURED

| | Value |
|---|---:|
| Records | 102,209 |
| Exact duplicates | 0 (0.00%) |
| Near duplicates | 1,351 (1.32%) |
| Eligible for near-dup | 49,982 (48.90%) |
| — below token floor | 10,876 |
| — already rejected upstream | 41,351 |
| Near-dup rate **among eligible** | 2.70% |
| Clusters | 511 |
| Bytes removed (near) | 15,781,957 |

### LSH cost — does recall-biased banding explode on real code?

| | Value |
|---|---:|
| Buckets | 783,466 |
| Candidate pairs generated | 46,087 |
| Jaccard comparisons performed | 28,574 |
| Candidates rejected below threshold | 27,223 |
| Peak bucket size | 111 |
| Candidates/record — mean | 0.922 |
| Candidates/record — p50 / p95 / p99 / max | 0 / 1 / 26 / 190 |

## 5. Split — MEASURED

| | Train | Validation |
|---|---:|---:|
| Records | 58,414 | 1,093 |
| Repositories | 44,792 | 909 |
| Bytes | 356,340,936 | 7,126,103 |

Repository overlap: **NONE ✅**  ·  achieved validation fraction 1.84%

## 6. Language mixture and repository shape — MEASURED

Language labels are `extension-based (data_pipeline.language), no source label available`.

| Language | Ingested | Accepted |
|---|---:|---:|
| java | 16,581 | 10,376 |
| c | 12,671 | 4,558 |
| javascript | 11,126 | 7,976 |
| php | 10,141 | 4,729 |
| html | 9,875 | 5,664 |
| markdown | 7,500 | 5,809 |
| cpp | 6,346 | 2,794 |
| python | 6,191 | 3,627 |
| csharp | 6,161 | 4,045 |
| ruby | 4,058 | 3,136 |
| go | 1,910 | 1,148 |
| typescript | 1,839 | 1,444 |
| css | 1,676 | 973 |
| shell | 1,225 | 685 |
| unknown | 1,122 | 445 |
| scala | 686 | 585 |
| sql | 624 | 309 |
| make | 550 | 213 |
| lua | 488 | 158 |
| dockerfile | 323 | 98 |

| Repository shape | Value |
|---|---:|
| Distinct repositories ingested | 74,864 |
| Distinct repositories accepted | 45,701 |
| Files per repository — min/p50/p90/p99/max | 1 / 1 / 2 / 6 / 1,517 |
| Files per repository — mean | 1.365 |

## 7. Tokenizer on real code — MEASURED

| | Value |
|---|---:|
| Configured vocab | 32,768 |
| **Learned vocab** | **32,768** |
| Vocabulary saturated | YES |
| Trained on | 20,000 TRAIN files / 121,051,299 bytes |
| Training time | 35.5s |
| Special tokens atomic | verified |

**Overall: 3.5017 bytes/token** (3,307,253 tokens over 11,581,033 bytes, 2,000 files)

| Language | bytes/token | files |
|---|---:|---:|
| java | 3.9306 | 200 |
| javascript | 3.5184 | 200 |
| html | 3.2813 | 197 |
| markdown | 3.4821 | 194 |
| c | 3.3288 | 162 |
| php | 3.1734 | 161 |
| csharp | 4.6821 | 138 |
| python | 3.4881 | 122 |
| ruby | 3.6086 | 104 |
| cpp | 3.4706 | 91 |
| go | 2.8956 | 39 |
| typescript | 3.8371 | 39 |
| css | 2.8581 | 29 |
| shell | 2.9106 | 28 |
| scala | 3.1909 | 18 |

| Probe | Value |
|---|---:|
| Identifiers — mean tokens each | 2.205 |
| Identifiers — single-token share | 43.20% |
| Paths — mean tokens each | 17.481 (over 49.14 bytes) |
| Indentation — tokens for newline + N spaces | 2→1, 4→1, 8→1, 12→1, 16→1, 24→1, 32→1 |
| Config files | 0 files — **NOT MEASURED** |
| Documentation | 194 files — 3.4821 bytes/token |

> **No superiority claim is made.** No reference tokenizer was benchmarked, so these figures describe this tokenizer and nothing else.

## 8. Token supply

### Measured

| | Value |
|---|---:|
| Raw bytes ingested | 829,316,551 (0.829 GB) |
| Accepted unique bytes | 363,467,039 (0.363 GB) |
| Byte retention | 43.83% |
| bytes/token (full corpus) | 3.4876 |
| **Exact full-corpus tokens** | **104,215,897** |
| Unique tokens per raw GB | 125,664,798 |
| Unique tokens per accepted GB | 286,727,229 |

### EXTRAPOLATION — NOT MEASURED

> These rows are the measured tokens-per-raw-GB ratio multiplied out. They are **not** measurements. The retention ratio is not guaranteed to hold at scale: duplicate rate rises as a corpus grows (more chances for any file to have a twin), and source composition shifts with it. Treat these as an order of magnitude, not a budget.

| Raw input | Projected unique tokens |
|---|---:|
| 10 GB raw | 1,256,647,981 |
| 50 GB raw | 6,283,239,908 |
| 100 GB raw | 12,566,479,816 |
| 500 GB raw | 62,832,399,084 |
| 1000 GB raw | 125,664,798,169 |

## 9. CPU cost — MEASURED

| Stage | Seconds |
|---|---:|
| Ingest (parquet decode) | 10.994 |
| Filter | 101.261 |
| Dedup | 260.265 |
| Split | 0.273 |
| **Total** | **372.794** |

Throughput: **274.2 records/s**, **2.22 MB/s** raw.  Peak process RSS: **1.868 GiB**.  MinHash backend: `numpy`.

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
