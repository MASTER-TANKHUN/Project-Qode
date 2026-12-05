# Schema evidence: results of batches 1–4

Approved batches, executed under their declared ceilings. Raw evidence, with
per-response identity, is in `results/m17_schema_evidence.json`.

**Nothing was frozen.** Every allocation touched here is `SCHEMA_EVIDENCE_READY`,
not `CONTRACT_FROZEN`. A column list says what fields exist; it does not say
which one is the canonical document or which is the record identity, and where
several plausible candidates exist that decision is a review, not a parse.

| batch | ceiling | transferred | requests |
|---|---:|---:|---:|
| 1 — Parquet metadata | 1,048,576 | 636,538 | 6 |
| 2 — small whole objects | 6,291,456 | 5,500,059 | 2 |
| 3 — large-object prefixes | 8,388,608 | 7,340,032 | 4 |
| 4 — HPLT bounded proof | 4,194,304 | 3,145,728 | 2 |
| **total** | | **16,622,357** | **14** |

### Protocol deviation

The declared aggregate ceiling was written as "≤ 16 MB" and is therefore
16,000,000 bytes. It was exceeded. Reinterpreting it after the fact as 16 MiB
would make the number fit by changing the promise, which is the move this whole
layer exists to prevent, so it is recorded instead:

```text
DECLARED_TOTAL_CEILING: 16,000,000 bytes
ACTUAL_TRANSFER:        16,622,357 bytes
OVERRUN:                   622,357 bytes (+3.89%)

CAUSE:
MB/MiB unit ambiguity — the request said MB, the implementation enforced MiB.
The overrun is entirely the finemath footer re-fetch, which was needed because
the real metadata turned out to be 8.7x a 64 KB tail.

IMPACT:
no corpus payload acquired; evidence-only traffic;
every per-batch hard ceiling respected.

REPAIR:
all future ceilings expressed in exact bytes, with human-readable MiB in
parentheses.
```

This does not invalidate the schema evidence. It is logged because the point of
the exercise was to build something that does not lie about its byte envelope.

---

## The Parquet footer correction earned its keep immediately

A fixed 64 KB tail would have silently truncated **two of four** objects:

| object | real metadata length | vs a 64 KB guess |
|---|---:|---|
| `math_finemath_4plus` | 570,970 B | 8.7× too big |
| `thai_fineweb2_candidate` | 7,884,185 B | **120× too big** |
| `thai_wangchanlion_curated` | 3,479 B | fits |

Reading the length from the file's own trailer first turned a would-be silent
truncation into two explicit refusals. `finemath` was then re-fetched with an
explicit `--parquet-cap 600000`, which is why batch 1 shows 6 requests instead
of 4 — a decision made on the command line after seeing the real size, inside
the batch ceiling, and charged to the report rather than hidden.

---

## Results per allocation

### Frozen-ready evidence

| allocation | fields observed | evident content | evident identity |
|---|---|---|---|
| `math_finemath_4plus` | 16 cols, 104,679 rows in this file | `text` | `url` + warc offsets (no `id` column) |
| `thai_wangchanlion_curated` | `id`, `text`, `source`, `metadata` | `text` | `id` |
| `change_commitpack` | 12 fields | **ambiguous** — `new_contents` / `old_contents` / `message` | `commit` |
| `knowledge_pes2o` | JSON object per line | `text` | `id` |
| `english_dclm` | 8 fields | `text` | `url` (no `id`) |
| `knowledge_longform` | `added`, `id`, `metadata`, `source`, `text` | `text` | `id` |
| `thai_wangchanlion_web` | `id`, `text` | `text` | `id` |
| `thai_hplt3` | 21 fields, exactly as the card declared | `text` | `id` |

Two of these are the reason this batch produces evidence rather than contracts:

- **`change_commitpack`** carries `old_contents`, `new_contents` and `message`.
  Which of those is the document is a corpus decision — a code-change corpus
  might legitimately want the diff, the post-state, or the commit message. No
  parser can pick.
- **`knowledge_pes2o`**'s manifest derives the reader family `zst_text` from the
  `.zst` suffix, but the payload is **JSON lines**, so the rows come out as
  `{"line": "{\"id\":…}"}` — a string, not a record. The declared family is
  wrong for this source, and would have produced a corpus of JSON source text
  rather than of documents. This is exactly the failure mode that made
  extension-derived families untrustworthy; the contract must pin `jsonl_zst`.

`thai_wangchanlion_web`'s `text` was verified to be genuine Thai (131 of 201
characters in the Thai block in the first sampled row), not the TIS-620
double-decode artefact that a terminal codepage can make it look like.

### Blocked, with reasons

| allocation | outcome | detail |
|---|---|---|
| `math_nemotron_probe` | **AUTH_REQUIRED** | `401` on the pinned resolve URL — `nvidia/Nemotron-CC-Math-v1` is gated |
| `math_mathpile_commercial` | **AUTH_REQUIRED** | `401` — `GAIR/MathPile_Commercial` is gated |
| `thai_fineweb2_candidate` | **CAP_EXCEEDED** | metadata is 7,884,185 B, above the whole 1 MB batch ceiling |

No licence or gating terms were accepted, and no credential was supplied. Both
401s need a decision about accepting each dataset's terms, which is a policy
step and not something to do automatically.

`fineweb2`'s footer alone is larger than batch 1's entire approval. Fetching it
needs its own ~8 MB grant. Worth knowing before deciding: the footer is that
large because the file has many row groups, and the schema could instead be read
from a much smaller file in another language config — at the cost that the
evidence would then not be from the Thai partition we actually stage.

---

## Batch 4: bounded acquisition, proven against the publisher

| measurement | value |
|---|---|
| object | `data.hplt-project.org/three/sorted/tha_Thai/10_1.jsonl.zst` |
| declared object size | 185,128,088 B |
| transferred | 3,145,728 B (a 1 MB and a 2 MB prefix) |
| 1 MB prefix → | 11,534,336 decompressed B, **58 complete records**, 45,608 partial bytes discarded |
| 2 MB prefix → | 24,641,536 decompressed B, **121 complete records**, 31,263 partial bytes discarded |
| prefix equivalence against the source | **True** — the 58 records are byte-identical to the first 58 of the 121 |
| fields | all 21 the dataset card declared, including `text` and `id` |

So the chain holds end to end against the real publisher: HTTP partial →
incremental zstd → complete JSONL records → identical record prefix. Promotion
gate items 3, 5, 6 and 8 now have evidence; item 8 has *candidate* evidence,
since `text`/`id` being present is not the same as their being reviewed as the
canonical pair.

The compression ratio is worth carrying forward: **~11.7×**. This allocation's
share of a 100 MB stage is ~4.7 MB of text, which is roughly **400 KB of
compressed transfer** — against 88.3 GB for the collection, or 185 MB for even
the smallest shard fetched whole.

### Prefix-scoped identity, recorded

```text
PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY
  prefix_bytes        2,097,152
  prefix_sha256       e7ad960fd5b08a0456022b4326a620d39ae67e4d3709cc54d55db6e5d5ad8b33
  content_range       bytes 0-2097151/185128088
  last_modified       Fri, 08 Aug 2025 19:37:30 GMT
  etag                "b08d498-63bdfb45cf280"   (size-mtime; NOT a content hash)

guarantees:      the exact bytes consumed by this bounded acquisition
does NOT guarantee:
                 identity of the unfetched suffix
                 identity of the entire 88.3 GB shard
```

Both prefixes were checked to be the same object generation before their
contents were compared, so this is one object observed twice, not two objects
assumed to be one.

---

## Batch 3's other result: early abort works

| measurement | value |
|---|---|
| object | `thai_wangchanlion_web` / `chunk_5.jsonl` |
| object size offered by the server | **26,923,729,643 B** |
| bytes read before the connection was dropped | **1,048,576 B** |
| aborted early | yes |

This was an **unranged** `GET`: the server offered 27 GB and the connection was
closed after 1 MB. Together with the ranged fetches, both halves of "bounded"
now have evidence — the server can be asked for less, *and* a full-object
response can be abandoned.

The measurement is bytes handed to this process. A socket and kernel buffer may
hold somewhat more, so it is a close lower bound on transfer, not an exact wire
count. The claim it supports is the large one — 27 GB cost megabytes — not a
byte-exact one.

**Consequence for the tripwire.** `test_tripwire_no_adapter_currently_claims_early_abort`
still passes, correctly: no adapter *declares* `early_abort_safe`, because no
bounded adapter exists in `m17_execution` yet. The capability has now been
demonstrated, so that test is expected to go red when the adapter is declared —
which is the state change it was written to force, not a regression.

---

## What this changes, and what it does not

Contracts that could be frozen after review: `math_finemath_4plus`,
`thai_wangchanlion_curated`, `knowledge_longform`, `english_dclm`,
`thai_wangchanlion_web`, `knowledge_pes2o` (with a corrected reader family),
`thai_hplt3`, and `change_commitpack` once the content-field question is
answered — **8 of 34**.

Still blocked, unchanged by these bytes: 7 composite allocations (component
resolution), `repair_runbugrun` (no `sql_lrz` reader), `english_gneissweb`
(corpus policy), the two gated datasets, and `thai_fineweb2_candidate`.

`100MB_STAGE_ADMISSIBLE` remains **NO**, and no ceiling has been declared.

---

## Decisions applied after review

| item | decision | where it landed |
|---|---|---|
| gated math sources | stay blocked; no credential, no auto-accept | new contract status `BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW`, and a matching deferral reason in the gate |
| `thai_fineweb2_candidate` | read the footer from the exact staged Thai object at an 8 MiB cap; fail and report if larger | `parquet_metadata_cap_bytes: 8388608` recorded against the allocation |
| `knowledge_pes2o` | reader family corrected `zst_text` → `jsonl_zst` | contract file, with the derived value kept alongside so the correction is visible |
| aggregate ceiling overrun | logged as a protocol deviation, not reinterpreted | above |

The pes2o correction changes a *derived* value, not corpus semantics, so it was
applied directly. It does not make the contract freezable: the field list has
not been enumerated against real rows, which needs roughly 256 KB under a new
declared ceiling — not spent, because the previous aggregate ceiling is already
overrun and spending more under it would repeat the error being logged.

The gate now reports `BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW: 2`, and both
allocations stay reserved in the recipe at full size.

---

## Batch 5 — peS2o under its own declared ceiling (2026-08-14)

| field | value |
|---|---|
| declared ceiling | **524,288 B** (512 KiB), for this allocation alone |
| spent | **262,144 B**, one request |
| decoded | 1,315,910 B → **367 complete records**, ends mid-record (expected for a prefix) |
| fields | `added`, `created`, `id`, `metadata`, `source`, `text`, `version` |

Batch 2 fetched this same object whole (5,499,328 B) and recorded one field
called `line`, because `zst_text` reads the container and each line here is
itself a JSON document. The corrected family `jsonl_zst` reads the record. The
re-read cost 262,144 bytes rather than another 5.5 MB precisely because a prefix
answers the schema question, and it stopped there rather than filling the
ceiling: 512 KiB is the maximum envelope, not a target.

## Batch 6 — `thai_fineweb2_candidate`: NOT FETCHED, ceiling is 8 bytes short

The declared ceiling of **7,884,185 B** is the size the first probe reported for
the Parquet metadata, and it is the right number for the *footer*. It is not the
right number for the *acquisition*, because bounded footer discovery is two
requests, not one:

```text
request 1   trailer          8 bytes   -> metadata_length + PAR1 magic
request 2   footer   7,884,185 bytes   -> metadata_length + 8
                     ---------
allocation-wide total  7,884,193 bytes
```

Under the cumulative rule the trailer is already charged when the footer is
requested, so a ceiling of exactly 7,884,185 fails closed on the second request
— after spending 7.88 MB and learning nothing. The per-request cap check would
pass; the allocation budget is what refuses.

Reported rather than widened. The exact required envelope is **7,884,193 bytes**
and needs to be declared as such; the correction is +8 bytes, and its whole
point is that the 8 bytes are a real request nobody had counted.

---

## Batch 6 — FineWeb2 Thai footer, fetched at the corrected ceiling (2026-08-14)

```text
ceiling      7,884,193 B   (8 trailer + 7,884,185 footer)
spent        7,884,193 B   in 2 requests -- exactly, to the byte
```

The ceiling was consumed to its last byte, which is what the +8 correction was
about: at 7,884,185 this run would have failed closed on the second request
after paying for the first.

| | |
|---|---|
| object | `data/tha_Thai/train/000_00000.parquet`, 4,839,852,338 B |
| metadata | 7,884,177 B |
| columns | `text`, `id`, `dump`, `url`, `date`, `file_path`, `language`, `language_score`, `language_script`, `minhash_cluster_size`, `top_langs` |
| rows | 2,363,000 in **2,363 row groups** |

That last row is the evidence for boundedness class B2. The footer names the
byte range of each of the 2,363 row groups, mean ~2.05 MB, so one addressed unit
is ~0.04% of the object. The format is not prefix-decodable and is one of the
most boundable in the recipe — which is the distinction the old rule could not
make.

## Superseded evidence

`batch_2.results.knowledge_pes2o` is retained with status
`SUPERSEDED_SCHEMA_EVIDENCE`, reason `WRONG_READER_FAMILY`, `zst_text` →
`jsonl_zst`. It is kept rather than replaced because every byte of it was
correct: the right object, the right revision, a clean decode. What was wrong
was the level read — the container instead of the record. It is the clearest
evidence in this report that schema evidence can be wrong while the transfer
that produced it was right.
