# M1.5 — Real-corpus reconnaissance: synthesis

Two bounded pilots over real public code, run through the frozen M1 pipeline.
**No model was trained. No architecture was touched.**

| | |
|---|---|
| M1 freeze commit | `dca3b7e` — *feat: validate M1 tokenizer and data pipeline* |
| Source | `codeparrot/github-code`, revision `b5661e6b17396364b2bcf8e68977b0d28e1ebd19` (pinned) |
| Scope | shards `train-00000` and `train-00001` of 1,126 — **0.178% of the dataset** |
| Raw ingested | 204,418 files · 1.665 GB · 132,336 repositories |
| Runs | `shard0` (0.829 GB) and `2shard` (1.665 GB), nested |

Per-run detail: [`real_corpus_recon_shard0.md`](real_corpus_recon_shard0.md),
[`real_corpus_recon_2shard.md`](real_corpus_recon_2shard.md),
[`real_corpus_filter_audit_2shard.md`](real_corpus_filter_audit_2shard.md).
Machine-readable: [`real_corpus_recon.json`](real_corpus_recon.json).

Labels used throughout: **MEASURED** (observed in these runs) ·
**EXTRAPOLATED** (a measured ratio multiplied out — a hypothesis) ·
**NOT MEASURED** (not observable from this source, stated rather than guessed).

---

## 1. Headline — MEASURED

| Quantity | Value |
|---|---:|
| Files seen | 204,418 |
| Files accepted | 119,236 (**58.33%**) |
| Bytes accepted | 0.746 / 1.665 GB (**44.79%**) |
| License: permissive under our allowlist | 133,504 (**65.31%**) |
| License: incompatible | 70,914 (34.69%) |
| License: unknown / missing | **0** — see §3 |
| Exact duplicates | **0 (0.000%)** — removed upstream by the source, see §4 |
| Near duplicates | 3,333 (1.63% of all; **3.40% of eligible**) |
| Near-dup eligibility | 98,107 / 204,418 (**48.0%**) |
| bytes/token (real code, 32K pilot tokenizer) | **3.5125** |
| **Unique usable tokens** | **200,491,351** |
| **Unique tokens per raw GB** | **120,405,610** |
| Wall clock | 714 s single-core · 2.33 MB/s · peak RSS 3.43 GiB |

Train/validation split stayed **repository-disjoint with zero overlap**
(113,836 train records over 79,064 repositories; 2,067 validation records over
1,589). With 132k repositories the quantization warning that dominated the M1
fixture corpus is gone: the achieved validation fraction was 1.78% against a 2%
target.

---

## 2. Scale stability — MEASURED over one doubling

The single most useful result. A lone pilot cannot separate "this is the
retention rate" from "this is the retention rate at 0.8 GB". Two nested runs
bound the drift over one doubling — and no further.

| Ratio | 0.829 GB | 1.665 GB | Change |
|---|---:|---:|---:|
| Acceptance rate (files) | 59.54% | 58.33% | **−2.0%** |
| Acceptance rate (bytes) | 45.73% | 44.79% | −2.1% |
| Permissive license share | 66.65% | 65.31% | −2.0% |
| bytes/token | 3.5090 | 3.5125 | **+0.1%** |
| Unique tokens per raw GB | 124.90 M | 120.41 M | **−3.6%** |
| **Near-dup rate (of eligible)** | 2.70% | 3.40% | **+25.7%** |
| Mean LSH candidates / record | 0.92 | 1.52 | **+64.9%** |
| Peak LSH bucket | 111 | 157 | +41.4% |
| Peak process RSS | 1.91 GiB | 3.43 GiB | +79.9% |

Reading:

* **Filtering and tokenization are scale-stable.** Acceptance and bytes/token
  moved by 2% and 0.1%. Those ratios can be extrapolated with some confidence.
* **Duplication is not.** The near-duplicate rate rose 26% for one doubling of
  corpus size, which is the expected direction — every added file is another
  chance for any existing file to have a twin — and is exactly why the brief's
  warning against assuming constant retention is correct. Any projection that
  treats the duplicate rate as fixed will overstate the token supply.
* **LSH cost grows faster than the corpus.** Candidate pairs are a function of
  N², moderated by bucket count; +65% per doubling. It is affordable now (§5)
  and will not be forever.

---

## 3. License — MEASURED, with a hard limitation

The allowlist was **not** widened. It remains exactly as committed in M1:

```text
mit, apache-2.0, bsd-2-clause, bsd-3-clause, isc, unlicense, cc0-1.0,
0bsd, mit-0, zlib, bsl-1.0, python-2.0, postgresql, wtfpl
```

| License (source metadata) | Files | Policy |
|---|---:|---|
| `mit` | 68,944 | accept |
| `apache-2.0` | 45,869 | accept |
| `gpl-2.0` | 29,703 | reject |
| `gpl-3.0` | 24,159 | reject |
| `bsd-3-clause` | 11,571 | accept |
| `agpl-3.0` | 5,727 | reject |
| `lgpl-3.0` | 3,999 | reject |
| `lgpl-2.1` | 3,601 | reject |
| `bsd-2-clause` | 3,032 | accept |
| `cc0-1.0` | 2,257 | accept |
| `mpl-2.0` | 1,966 | reject |
| `epl-1.0` | 1,550 | reject |
| `unlicense` | 1,249 | accept |
| `isc` | 582 | accept |
| `artistic-2.0` | 209 | reject |
| **total** | **204,418** | 133,504 accept / 70,914 reject |

Two limitations that must travel with every number above:

1. **Attribution is repository-level, not per-file.** The license column comes
   from the repository's detected license. A file vendored from a GPL project
   into an MIT repository carries `mit` here and our filter will accept it.
   Per-file license review is **NOT MEASURED** and this source cannot support
   it.
2. **There is no unknown-license population.** Every one of the 204,418 files
   carries one of 15 detected licenses, because the upstream BigQuery extract
   only kept repositories whose license was detected. Our
   `reject_unknown_license = True` policy therefore **never fired once**. The
   65.31% permissive share is conditional on a population that already has a
   license, and is *not* the permissive share of GitHub. On a corpus built from
   raw clones, the unknown bucket would be large and this policy would become
   the dominant filter.

---

## 4. Exact duplicates are 0.000% — and that is a property of the source

Measured: **0 exact duplicates in 204,418 files, across two independent
shards.** Verified a second time directly against raw file bytes, outside the
pipeline, with an independent hash: 102,209 rows → 102,209 distinct digests.

A 0.000% exact-duplicate rate is not a credible property of real GitHub code.
It is the **expected consequence of CodeParrot's upstream preprocessing**, which
the dataset card states directly:

> Files with lines longer than 1000 characters and duplicates (exact duplicates
> ignoring whitespaces) were dropped
> — [`codeparrot/github-code` dataset card](https://huggingface.co/datasets/codeparrot/github-code)

So the exact duplicates were removed before publication, by a normalization
(whitespace-insensitive) close to our own. Nothing about our detector is
implicated either way.

An earlier draft of this report attributed the 0% to BigQuery's content-addressed
`contents` table. That was an inference, and the wrong one; the card documents the
actual step. The 0.000% measurement itself is direct and was confirmed twice.

**What this does and does not invalidate:**

```text
Exact-dedup detector   NOT MEASURED at real-corpus scale
                       the source removed exact duplicates before we saw it

Near-dup detector      MEASURED
                       the source performs no near-deduplication, so the
                       3.40%-of-eligible figure is a real result
```

A corpus assembled from raw repository clones would behave very differently on
the exact-dedup path, and that path remains untested outside the M1 fixture.

The same preprocessing has a second consequence, easy to miss: because files
with any line over 1000 characters were dropped upstream, our `minified` content
heuristic (`longest > 1000` **and** `mean > 200`) may be structurally unable to
fire on this source — see §6.

---

## 5. Does recall-biased LSH explode on real code? — MEASURED: no

This was the open engineering risk from M1. `bands_for_threshold` deliberately
aims the LSH inflection point *below* the Jaccard threshold, buying recall with
extra candidate comparisons. On a 22-file fixture the price was invisible.

| | 0.829 GB | 1.665 GB |
|---|---:|---:|
| Buckets | 783,466 | 1,528,970 |
| Candidate pairs generated | 46,087 | 149,176 |
| Jaccard comparisons performed | 28,574 | 85,809 |
| Candidates rejected below threshold | 27,223 | 82,476 |
| **Peak bucket size** | 111 | **157** |
| Candidates/record p50 / p95 / p99 / max | 0 / 1 / 26 / 190 | 0 / 2 / 45 / 283 |
| Mean candidates/record | 0.92 | 1.52 |

No explosion. The median eligible record generates **zero** candidates and the
worst single record generated 283 — a bounded cost, not a quadratic blowup. The
tail is real (p99 = 45) and growing faster than the corpus, so this needs
re-measuring at 10× before it is treated as settled, but recall-biased banding
is affordable at this scale and the decision to buy recall stands.

Near-dup **eligibility** is 48.0%: 21,129 files fell below the 100-token floor
and 85,182 were already rejected upstream. The near-duplicate rate is quoted
against the eligible population, never against the whole corpus.

---

## 6. Filter precision — MEASURED, and three real defects found

Rejection *rates* say nothing about whether the right things were rejected.
Sampled shapes are in the audit file; four categories were then measured
directly.

### Working correctly

`license_incompatible` (65,838), `vendor_or_generated_dir` (11,145 —
`obj/Debug/`, `third_party/`, `venv/Lib/site-packages/`, `dist/out-tsc/`),
`generated_marker` (4,895 — SWIG bindings, `.Designer.cs`, ent-generated Go),
`too_small` (801 — 9-to-24-byte READMEs), `repetitive_boilerplate` (482 —
generated model classes, BIRT doc HTML), `blob_dominated` (351 — Symfony
annotation caches, CDN bundles), `near_duplicate` (`AssemblyInfo.cs`, javadoc
HTML, vendored `jquery.chosen.css` — textbook cases).

### Defect 1 — `non_ascii_heavy` is a language filter wearing an encoding filter's name

**MEASURED: 0 of 864 rejected files contained a replacement character.** All of
them are clean text in a non-Latin script. (0 of 452 at the smaller scale too —
the result is not a sampling artifact.)

| Dominant script | Files |
|---|---:|
| Han | 404 |
| Cyrillic | 165 |
| other letter | 149 |
| Kana | 62 |
| Hangul | 37 |
| Arabic | 23 |
| other symbol | 15 |
| **Thai** | **9** |

The predicate lives in `f_encoding` alongside NUL-byte and replacement-character
detection, so its name and its position both say "corruption". It is in fact a
policy that discards all non-Latin-script documentation. That may or may not be
what the project wants — it is a decision, and right now it is being made
silently by a threshold named after something else.

**Not changed.** Splitting `invalid_encoding` (real damage) from
`non_latin_script` (a policy) is a corpus-composition decision, not a bug fix,
and it is the project owner's call.

### Defect 2 — `pii:credit_card` has a measured ~67% false-positive rate

**MEASURED: only 29 of 89 rejected files contained any Luhn-valid number, and
only 71 of 243 individual matches were Luhn-valid.** The shipped pattern accepts
any 16-digit run with a plausible prefix and never checks the checksum, so
hashes, IDs and digit-dense data trip it.

Volume is negligible (0.04% of files), so this costs almost nothing today. The
fix is standard and non-arbitrary — require a Luhn-valid match — and
`scripts/audit_filter_precision.py` already contains a tested `luhn_ok`.

### Defect 3 — `minified` is running on one rule, and it is the weaker one

**MEASURED: all 283 rejections fired by the *filename* rule. The content rule
fired 0 times.**

The reason is the same upstream preprocessing as §4: CodeParrot dropped files
containing lines over 1000 characters, and our content rule needs
`longest > 1000` **and** `mean > 200`. Corpus-wide, only **20 of 204,418 files**
have any line over 1000 characters at all (6,211 exceed 500; longest observed
14,077).

| | Files |
|---|---:|
| `minified` rejections | 283 |
| — fired by filename rule | **283** |
| — fired by line-length rule | **0** |
| of which not `.js`/`.css` | 14 (`.html`) |

Two consequences:

1. **The content heuristic is UNTESTED on this source, not validated.** It
   cannot fire here. On a corpus built from raw clones it would be the primary
   detector, and nothing in M1.5 says whether it works.
2. **100% of the detections came from a rule measured to be 4.9% wrong.** The
   rule is `".min." in name`; R's documentation page for the `which.min()`
   function is `which.min.html`. Restricting the name rule to `.js`/`.css` is
   the obvious fix — but it cannot be justified by "the line-length heuristic
   covers the rest", because here the line-length heuristic covers nothing.

### Borderline, reported not acted on

`low_alnum` (96 files): **42 of 96 are comment/decoration-heavy** (mean
alphanumeric fraction 0.201) — hand-written C with large ASCII-art headers,
rejected for having too few alphanumeric characters. Roughly half this category
is plausibly real code. `invalid_encoding` (133): sampled
files are ordinary Java/PHP whose content genuinely contains replacement
characters, i.e. upstream decode damage — the filter is right and is surfacing a
source-quality problem.

**No threshold was changed in this stage.** Changing a filter after seeing its
output would invalidate every number in this report; all three defects are
handed forward with their measurements.

---

## 7. Tokenizer on real code — MEASURED

A pilot 32,768 tokenizer was trained on 20,000 TRAIN files (129 MB), TRAIN only.

| | Value |
|---|---:|
| Configured vocabulary | 32,768 |
| **Learned vocabulary** | **32,768 — saturated** |
| Special tokens atomic | verified (16/16, one id each) |
| **bytes/token overall** | **3.5125** |
| tokens/byte | 0.2847 |
| Identifiers — mean tokens each | 2.13 |
| Identifiers — single-token share | 43.5% |
| Paths — mean tokens each | 17.54 (over 49.7 bytes → 2.83 B/tok) |
| Indentation — newline + 2…32 spaces | **1 token in every case** |
| Documentation (11,525 markdown/rst/text files) | 3.478 bytes/token |
| Config files (JSON/YAML/TOML/XML/INI) | **NOT MEASURED** — source has none |

Per language (bytes/token): C# 4.40 · Java 3.96 · Python 3.92 · Ruby 3.71 ·
PHP 3.60 · Scala 3.60 · JavaScript 3.59 · TypeScript 3.56 · C++ 3.46 ·
Markdown 3.33 · Shell 3.29 · HTML 3.26 · C 3.21 · Go 2.93 · CSS 2.75.

Notes:

* The M1 fixture measured 2.07 bytes/token on 703 merges. That number was
  corpus-limited nonsense and is superseded by 3.5125 here. Real-corpus figures
  are the only ones that mean anything.
* The seeded whitespace ladder works: a newline plus any indent from 2 to 32
  spaces costs exactly one token, so indentation is not a per-language tax.
* **No superiority claim is made.** No reference tokenizer was benchmarked.
  Comparing against, say, StarCoder2's or CodeLlama's tokenizer on this same
  sample is a cheap, obvious next experiment and has not been done.
* `codeparrot/github-code` covers 30 *programming* languages and contains no
  JSON/YAML/TOML/XML/INI at all. The master plan's data mixture (§13.1) cannot
  be filled from this source alone.

---

## 8. Token supply

### MEASURED

| | Value |
|---|---:|
| Raw ingested | 1.665 GB |
| Accepted, deduplicated bytes | 0.704 GB |
| Byte retention | 42.29% |
| bytes/token | 3.5125 |
| **Unique usable tokens** | **200,491,351** |
| **Unique tokens per raw GB** | **120,405,610** |
| Unique tokens per accepted GB | 284,697,508 |

### EXTRAPOLATED — NOT MEASURED

> Multiplying a measured ratio out is a hypothesis, not a result. Two
> extrapolations are given because the naive one is known to be optimistic: the
> unique-tokens-per-GB ratio fell 3.6% over one doubling (§2), driven by rising
> duplication. The adjusted column compounds that −3.6% per doubling. Neither is
> a measurement, and the drift itself is measured over exactly one doubling.

| Raw input | Naive projection | Drift-adjusted |
|---|---:|---:|
| 10 GB | 1.20 B | 1.09 B |
| 50 GB | 6.02 B | 4.81 B |
| 100 GB | 12.04 B | 9.24 B |
| 500 GB | 60.20 B | 41.0 B |
| 1,000 GB (the whole dataset) | 120.41 B | 78.7 B |

**Inverted against the 35 B unique-token target for the 500M ladder:**

| | Raw input required |
|---|---:|
| Naive | ~291 GB |
| Drift-adjusted | **~390 GB** |

**The denominator has to be stated, because two are in circulation.** The
dataset card gives both: 115 M files whose *source-code bytes* sum to **873 GB**,
while the dataset *overall* is ~1 TB (the extra being the other columns), and
what is actually stored on the Hub is **324 GB of parquet** (measured from the
file listing, matching the card's "~300 GB compressed").

Our 390 GB figure is raw source-code bytes, so 873 GB is the correct
denominator; the ~1 TB figure is not comparable to it.

| Denominator | Meaning | 390 GB as a share |
|---|---|---:|
| **873 GB** | source-code bytes — comparable | **~45%** |
| ~1 TB | dataset overall, incl. other columns | ~39% |
| 324 GB | parquet on the Hub | ~145 GB to transfer |

An earlier draft quoted only "~39% of the dataset" without naming the
denominator. The like-for-like number is **~45%**.

---

## 9. Verdict on data supply

> **Data supply currently looks plausible.**

The 35 B unique permissively-licensed token target appears reachable from this
one source, needing an estimated **~45% of its 873 GB of source-code bytes**
(§8), with no relaxation of the license allowlist or the quality filters. That
is the answer to the question M1.5 was asked.

It is a *plausible*, not a *confirmed*, verdict, and the honest qualifiers are:

* We measured **0.178%** of the dataset. Both shards came from the same
  extract and the same era.
* The verdict rests on an extrapolation across ~8 doublings from a drift
  measured across **one**.
* The exact-duplicate rate is 0% by construction of the source (§4), so
  cross-corpus duplication at 100× scale is genuinely unknown.
* This source has no config-format data and no natural-language text beyond
  markdown, so it cannot supply the full §13.1 mixture on its own.

No data-quality or license standard was lowered to reach this verdict.

---

## 10. Current-implementation scale blocker

```text
CURRENT IMPLEMENTATION SCALE BLOCKER

Observed (MEASURED):
    0.829 GB input -> 1.91 GiB peak RSS
    1.665 GB input -> 3.43 GiB peak RSS      ~2.06x the input size

Naive linear extrapolation (ILLUSTRATIVE ONLY):
     15 GB ->  ~31 GB
    100 GB -> ~206 GB
    390 GB -> ~800 GB

This extrapolation is illustrative only. Memory scaling has NOT been
measured at that scale, and the ratio is taken from two points one
doubling apart.
```

What *is* established, and does not depend on the extrapolation: `run_pipeline`
materializes every record in a single list and holds it through filtering,
dedup and splitting, so peak memory is a function of total corpus size rather
than of a working set. **The current materialize-everything architecture is not
suitable for corpus-scale construction.**

That is a blocker on the *implementation*, not on the corpus — the data is
available (§9); the code that measured it is what cannot build it. It was
invisible at fixture scale.

Runtime has the same shape and is single-core (measured CPU time equalled wall
time to within 1%): **2.33 MB/s**. Of the total, 68% is dedup. Ingest, filtering
and tokenizer training are shard-parallel; near-duplicate detection is not,
because cross-shard duplicates need a shared LSH index. Within dedup, however,
MinHash signature computation — the bulk of the cost — *is* parallel, and only
index insertion and query must be serialized. A two-phase design would recover
most of it. (At 2.33 MB/s, 390 GB is ~46 hours single-core — again an
illustrative multiplication, not a measured runtime.)

---

## 11. NOT MEASURED

- `commit_or_time` — the dataset has no commit or timestamp column
- time-based holdout — follows from the above
- `execution_available` — no sandbox execution was run
- `quality_score` — no quality model exists
- benchmark / private-eval overlap — no exclusion list is present
- reference-tokenizer comparison — no baseline was benchmarked
- per-file license review — attribution is repository-level only
- exact-duplicate rate of real code — removed upstream by the source (§4)
- duplication and LSH cost beyond one doubling
- any other data source: only one was used, deliberately, until it worked
  end-to-end

---

## 12. Proposed next experiments

In the order they de-risk the most, and none of them is M2:

1. **M1.6 — Scale-Safe Corpus Pipeline** (§10). Not M2. It blocks every larger
   measurement and every real corpus build.

   ```text
   stream ingest -> parallelizable filtering/fingerprinting
                 -> disk-backed exact dedup
                 -> sharded MinHash signatures
                 -> GLOBAL deterministic LSH / near-dedup
                 -> lineage-aware split
                 -> streaming tokenizer sample -> streaming pack
   ```

   **GLOBAL is the load-bearing word.** Deduplicating each shard independently
   loses every cross-shard near-duplicate, and those are the majority once a
   corpus spans more than a few shards — §2 measured the near-dup rate rising
   25.7% for one doubling, which is exactly the signal per-shard dedup would
   hide. The acceptance criterion is equivalence on a fixture, before any
   10–20 GB run: **identical clusters, representatives, split assignment and
   packed output** between the streamed run and one giant in-memory run —
   asserted in a test, not compared as rates.
2. **Decide the three filter defects** (§6). Defects 2 and 3 are small, tested
   fixes. Defect 1 — non-Latin script — is a corpus-composition decision that
   needs a call, not a patch.
3. **Benchmark the tokenizer against a reference** on this same sample. Cheap,
   and it converts "3.5125 bytes/token" from a number into a judgement.
4. **A 10–20 GB run once (1) lands**, to test the duplication drift over three
   more doublings instead of one.
5. **A second source** for the missing mixture — config formats, and permissive
   natural-language/algorithmic text — since this one structurally cannot
   supply them.
