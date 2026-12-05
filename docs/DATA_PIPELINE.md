# Data pipeline (Phase 2 / M1)

Deterministic corpus construction and a 32K code BPE tokenizer, feeding the 40M
baseline that Phase 3 will train. **No model training happens here.**

Governing sections of `PQode_0.5B_Master_Plan_v0.5.1.md`: §6 (tokenizer), §13
(data strategy), §14 (FIM), §26 (pipeline details), §29 (evaluation-suite
hygiene).

---

## Quick start

```bash
python scripts/make_sample_corpus.py                  # writes data/sample_corpus/
python scripts/build_dataset.py --corpus data/sample_corpus \
                                --out data/processed/sample \
                                --sequence-length 512
python tests/test_data_pipeline.py                    # 97 checks
```

Nothing downloads. The sample corpus is generated locally by a committed script
and contains no third-party code.

---

## Expected raw-data layout

`LocalDirectorySource` expects one directory per repository:

```text
<root>/
  <repository_id>/
    src/...
    tests/...
    README.md
  <another_repository>/
    ...
```

The first path segment becomes `repository_id`, which is **the unit the
train/validation split operates on**. Getting it wrong silently destroys the
disjointness guarantee, so it is worth checking before a large ingest.

For a single project, pass `flat=True` and the root itself becomes the
repository.

Machine-local paths go in `configs/corpus_paths.yaml`, copied from
`configs/corpus_paths.example.yaml`. That file is git-ignored.

---

## Stages, and why they run in this order

```text
ingest -> filter -> dedup -> exclude -> split -> tokenize -> pack
```

* **filter before dedup** — a rejected file must never become the surviving
  representative of a duplicate cluster.
* **dedup before split** — the split's lineage key uses the near-duplicate
  cluster id, which does not exist until dedup has run.
* **exclude inside split** — an excluded repository is removed before it can
  influence any assignment.
* **tokenizer trained on TRAIN only** — fitting merges on validation text leaks
  held-out information into the input encoding.

Every stage returns statistics, and **nothing is dropped without attribution**:
rejected records keep `rejected=True` and a `rejection_reason`, and are written
to `rejected.jsonl` so a corpus can be audited after the fact.

---

## Repository-disjoint splitting

Master plan §26.4 forbids a random chunk-level split. This implementation goes
one step further and splits on a **lineage key**:

```text
lineage = explicit extra["lineage_id"]
          -> else near_dup_cluster
          -> else repository_id
```

Cluster outranks repository because the repository rule alone has a hole: a file
vendored into two repositories would otherwise be free to land on both sides of
the boundary. Because the cluster id is derived from content, both copies share
a lineage and therefore a split.

Assignment is a pure function of `(seed, lineage_key)` — no RNG state, no
ordering dependence, no dependence on corpus size. Re-running on a grown corpus
leaves previously-assigned lineages where they were.

`verify_disjoint()` runs automatically at the end of every pipeline run and
**raises** on violation. It is an invariant, not a warning: a leak invalidates
every validation number downstream.

### Split granularity is coarse, and the pipeline says so

With N repositories the achieved validation fraction can only take N+1 values.
A 5% target over 4 repositories is either 0% or 25%. `split_quality_warnings()`
reports this rather than leaving it to be discovered:

```text
WARNING: only 3 repositories: the achieved fraction is quantized to
         multiples of ~33% and cannot track any target closely.
```

On a real corpus a large deviation would indicate a genuine bug (a single
repository swallowing the corpus, or `repository_id` collapsing to a constant),
which is why the warning fires in both cases.

---

## Deduplication

**Exact** — blake2b over a normalized form (BOM stripped, CRLF collapsed,
trailing whitespace removed, NFC). Deliberately conservative, so "exact
duplicate rate" stays a meaningful number.

**Near** — MinHash over 5-token code shingles with banded LSH.

Two parameters were set from measurement rather than convention:

| Parameter | Value | Evidence |
|---|---|---|
| `num_perm` | 128 | estimation error vs exact Jaccard: 32→0.073, 64→0.026, **128→0.013**, 256→0.013 |
| `min_tokens_for_near_dup` | 100 | a routine 22-token vendoring header is 24% of a 92-token file and drops its true Jaccard to 0.78 — below threshold for two copies of the same code. The same header on a 550-token file leaves it at 0.83. |

The token floor is a **correctness** requirement, not a performance tweak: below
it, near-duplicate scores are not comparable to those above it. Short documents
get exact dedup only and are counted separately in the report, so the near-dup
rate is never quoted over documents that were never eligible.

`bands` is **derived from the threshold**, not set independently. Banding decides
which pairs are ever compared; a pair sharing no band never becomes a candidate.
Lowering the threshold without re-banding therefore finds no extra duplicates
while appearing to loosen the criterion. The band count targets an inflection
point a margin *below* the threshold, because a false candidate is cheap (the
exact comparison rejects it immediately) and a missed one is permanent.

Measured behaviour of the committed fixtures, at `shingle_size=5`:

```text
vendored copy (header + one word)   J = 0.827   clusters at the 0.80 default
renamed variant                     J = 0.498   does not, and should not
```

---

## Tokenizer

32,768 byte-level BPE (§6.1, revised down from 49,152 in v0.5 — at d_model=384 a
49K tied embedding is ~47% of the whole model).

Special-token registry, in stable id order. **Append only** — reordering changes
what a checkpoint's embedding rows mean:

```text
<|pad|> <|bos|> <|eos|> <|unk|>
<fim_prefix> <fim_suffix> <fim_middle>
<repo> <file> <diff>
<plan> <implement> <verify> <repair>
<tool> <tool_result>
```

The phase tokens are data-format markers only (§6.2) — R0 has no router.

`verify_special_tokens()` asserts each one encodes to **exactly one id**. A
special token that splits into pieces would corrupt every FIM example and every
trajectory marker, and would surface only as mysteriously bad training.

A whitespace ladder (space runs 2..32, tab runs, newline+indent) is seeded into
the training corpus so indentation cost is predictable across languages rather
than depending on what the corpus happened to contain.

### On efficiency claims

The report prints `bytes/token` and per-language breakdowns. It makes **no claim
of superiority over any other tokenizer**, because no reference tokenizer was
benchmarked. If a comparison is added later, it belongs beside these numbers,
not instead of them.

On a small corpus the trained vocabulary will fall far short of 32,768. That is
corpus-limited, not configuration-limited, and both the build output and the
report say so — efficiency figures from a tiny corpus do not predict a real one.

---

## FIM

PSM by default, SPM for a configurable fraction (both orders appear in real
editors). Splits are line-aligned, because real infill requests arrive at cursor
positions.

The invariant: **`prefix + middle + suffix` reconstructs the original exactly.**
`make_fim_example()` checks this on every call rather than trusting it — a lossy
transform would corrupt the objective in a way that only appears as unexplained
loss behaviour.

Whether a document gets FIM is keyed on its document id, not drawn from a stream
RNG, so the decision is stable regardless of corpus order, shard count, or
worker count. A span that lands entirely on blank lines is retried rather than
dropped; without retries the FIM subset would quietly skew toward densely packed
files.

---

## Packing

Fixed-length sequences with `<repo>`/`<file>` markers (§26.3).

Three tested invariants:

1. **Deterministic under a seed** — records are sorted by stable identity before
   any shuffle, so output does not depend on input order.
2. **No cross-split contamination** — `pack_split()` raises on mixed input
   rather than silently interleaving train and validation.
3. **FIM round-trips** — enforced in `fim.py`, re-checked per document.

---

## Benchmark / private-eval contamination

The repository carries the enforcement **mechanism** and templates; the
exclusion lists themselves are local and git-ignored (`eval/private/`). See
`eval/README.md` for the policy.

When no list is present the report records benchmark overlap as **NOT
MEASURED** — never as "clean". "We checked and found no overlap" and "we never
checked" produce identical training data and very different claims.

---

## What this phase does not measure

Enumerated in every report under `not_measured`, so the gaps are part of the
artifact:

- `execution_available` — no sandbox execution has been run
- `quality_score` — no learned or heuristic quality model exists yet
- `commit_or_time` — local-directory ingestion carries no VCS metadata
- time-based holdout — the interface exists (`SplitConfig.time_cutoff`), unused
  without commit dates
- tokenizer comparison — no reference baseline was run
- real-corpus scale — all current figures come from the tiny fixture

---

## Real-corpus ingestion (M1.5)

```bash
python scripts/recon_corpus.py --allow-download --tag pilot
python scripts/audit_filter_precision.py --tag pilot
```

`HFParquetSource` fetches whole parquet shards through `huggingface_hub` and
streams them with `pyarrow`. `datasets` is deliberately not used: its streaming
iterator has no structural ceiling, so a bounded run has to be enforced by an
out-of-band counter that a caller can forget. Here the unit of transfer is a
shard whose size is known before the fetch, and `IngestLimits` is a required
argument.

Downloads are **opt-in** (`allow_download=False` by default), so tests and
accidental imports cannot reach the network. Tests build a parquet fixture in a
temp directory instead.

### Subsample, do not truncate

The single most important thing to know about this adapter:

> **Never shrink a run by lowering `max_bytes`.** Use `sample_rate`.

Rows in `codeparrot/github-code` are clustered by license. In shard 00000, rows
0–6,000 are ~97% MIT and rows 6,000–10,000 are ~95% GPL. A reader that stops at
a byte ceiling therefore returns a *prefix*, and a prefix of a license-clustered
shard misreports the one variable this whole exercise exists to measure: an
early 8 MB read measured 99.9% permissive, where the full shard is 66.7%.

`sample_rate` gates each row on `blake2b(shard, row_index)`, so the sample is
uniform across the whole shard, identical across runs and machines, and *nested*
— a 25% sample is a subset of the 50% sample of the same shard. `IngestStats.truncated`
flags any run that a ceiling stopped early, and the report prints the warning
rather than leaving it to be noticed.

### Column maps come from the file, not the card

The dataset card for `codeparrot/github-code` documents columns `code` and
`language`. The parquet files actually carry `content` and have no language
column at all. A card-derived map fails loudly on `code` — and silently produces
`None` for every `language`. Read the schema.

## MinHash backends

`minhash_signature` has two implementations and they are **bit-exact with each
other**, which `tests/test_recon.py` asserts on random documents and on a real
source file.

The reference path is one Python modular multiply per (permutation, shingle):
128 × ~1,500 ≈ 190k bignum operations for an average 8 KB file, or hours for a
100k-file corpus. The numpy path does the same arithmetic on `uint64` arrays.
Exactness is the whole difficulty — the modulus is 2⁶¹−1, so a single `a*g`
product needs 122 bits and numpy has no 128-bit integer. The schoolbook 32-bit
split keeps every intermediate provably under 2⁶⁴, reducing with 2⁶¹ ≡ 1 (mod M)
and hence 2⁶⁴ ≡ 8 (mod M).

Measured: 4.4× on a 4,265-shingle file. An attempt to remove the `%` operations
by folding and conditionally subtracting was **slower** (0.108 s vs 0.043 s per
20 blocks) because numpy has a fast path for division by a `uint64` scalar; the
measurement is recorded in the source so it is not re-attempted.

## Auditing filters, not just counting them

A rejection *rate* says how much a filter removed, never whether it removed the
right things — a chain that drops 40% of a corpus is either working or
destroying it, and the number is identical either way.

`data_pipeline/audit.py` samples each rejection category deterministically (first
N in `(repository, path)` order — a random draw would need a seed and would
still change as the corpus grew) and describes each file **numerically**: size,
line shape, alnum fraction, entropy, distinct-line fraction. No file bodies are
emitted, because the corpus is third-party copyrighted code. For `secret:*` and
`pii:*` categories the repository and path are withheld too: a committed report
saying "this repo, this path, an AWS key" is a disclosure, not an audit.

`scripts/audit_filter_precision.py` goes further for categories whose samples
looked wrong, and measures precision directly — Luhn-validating credit-card
matches, separating decode damage from clean non-Latin script, and so on. It
changes nothing; it only measures.

## Windows / encoding

Every file read and write pins `encoding="utf-8"` explicitly. The reference host
runs a CP874 ANSI codepage, where an implicit round trip mangles every non-ASCII
character into plausible-looking garbage. This has already cost the project once
(Phase 1), and once more during M1 development.

**Do not use PowerShell `Get-Content`/`Set-Content` on these files.** Use the
`utf-8`-explicit Python helpers, or `[System.IO.File]::ReadAllText($p,
[System.Text.Encoding]::UTF8)`.

Literal BOM characters never appear in source; the BOM is written as the
escape `\ufeff` so no tool can silently rewrite it.
