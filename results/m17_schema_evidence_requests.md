# Sample-bytes requests for freezing source read contracts

**Status: REQUEST. Nothing here has been fetched.** No payload byte listed in
this document has been downloaded. Each batch is a separate permission ask, and
a batch that is not granted stays unfrozen rather than being guessed.

Why bytes are needed at all: a `source_read_contract` pins which field is the
document, what one record is, which rows are out of scope, and what makes a
record identity. None of that is derivable from a file extension or a dataset
card — the card tells us what the publisher *says*, and a frozen contract has to
match what the bytes *are*. Every allocation frozen without inspected rows would
be a guess wearing a `FROZEN` label, which is the exact failure the contract
layer exists to stop.

Ceiling for the whole document: **≤ 16 MB total network transfer**, and no
single object fetched in full above 6 MB.

---

## Batch 0 — no request needed (recorded here so the list is complete)

These need no network and no permission: the bytes are already resident, or we
generate them ourselves.

| allocation | reader family | why no request |
|---|---|---|
| `code_project_codenet_source_manifest` | `tar_gz` | resident local artifact |
| `repair_project_codenet` | `tar_gz` | resident local artifact (same artifact identity) |
| `repair_swe_gym` | `parquet` | resident local artifact |
| `repair_runbugrun` | `sql_lrz` | resident, but the reader family is not implemented — blocked on code, not on bytes |
| `synthetic_*` ×4, `repair_synthetic_code_mutation_repair` | `generated` | we author the schema; the contract is a review of our generator, not of a publisher |

Composite allocations (`repo_docs`, `repo_tests`, `repo_config_build_ci`,
`change_custom_histories`, `code_additional_repo_neighborhoods`,
`english_common_pile_prose`, `knowledge_government_legal_economic`) resolve
through components, and their contracts are blocked on component resolution
rather than on sample bytes. No request.

---

## Batch 1 — Parquet footers only

**The whole schema, none of the data.** A Parquet file stores its schema in a
footer at the *end* of the object, so a range fetch of the last ~64 KB yields
the complete column set, types, and row-group metadata without a single data
row. This is the cheapest and most precise evidence in the entire list, and it
is the reason a prefix fetch is the wrong shape for this family.

| field | value |
|---|---|
| source | HuggingFace resolve endpoints, at the pinned revisions already in the manifests |
| exact objects | `math_finemath_4plus` → `finemath-4plus/train-00060-of-00064.parquet`; `math_nemotron_probe` → `4plus_MIND/part_000089.parquet`; `thai_wangchanlion_curated` → `data/validation-00000-of-00001.parquet`; `thai_fineweb2_candidate` → `data/tha_Thai/train/000_00000.parquet` |
| expected download size | 4 × ~64 KB ≈ **256 KB** |
| maximum allowed bytes | **1 MB** total for the batch |
| Range / streaming | Yes. `Accept-Ranges: bytes` confirmed on the HF resolve endpoint; the tail range is a single request per object. |
| decision unlocked | content field, record-identity field, and metadata-kept set for 4 allocations — enough to freeze 4 contracts, or to prove they cannot be frozen as declared |

Note on `thai_fineweb2_candidate`: the manifest pins **zero bytes** for every
`tha_Thai` file, so its size is not known from the manifest. A `HEAD` on the
resolve URL reports `X-Linked-Size: 4,839,852,338` (4.8 GB) for the object
above. Headers only, zero payload — inside the metadata-only scope already
granted. The footer range is unaffected by the object's size.

---

## Batch 2 — small whole objects

Objects small enough that fetching them entire is cheaper and more honest than
reasoning about a prefix boundary.

| allocation | exact object | size | family |
|---|---|---:|---|
| `change_commitpack` | `data/omgrofl/omgrofl-0001.jsonl` | 731 B | `jsonl` |
| `change_commitpack_replacement` | same object, same revision | 0 B (identical artifact — fetched once) | `jsonl` |
| `math_mathpile_commercial` | `validation/stackexchange/proofassistants.stackexchange.com.jsonl.gz` | 4,048 B | `jsonl_gz` |
| `knowledge_pes2o` | `data/v3/valid-0002-of-0060.zst` | 5,499,328 B | `zst_text` |

| field | value |
|---|---|
| source | HuggingFace resolve endpoints at the pinned revisions |
| expected download size | **~5.5 MB** |
| maximum allowed bytes | **6 MB** |
| Range / streaming | possible but unnecessary for the first three; `pes2o` could be capped at 1 MB by range if you prefer the smaller ask |
| decision unlocked | contracts for 4 allocations, including whether `commitpack` and its replacement genuinely share one schema — which decides whether they share one contract or need two |

---

## Batch 3 — prefixes of large objects

Every object here is far past any sane whole-fetch. A prefix is sufficient
because these are line-delimited formats: the first N megabytes decode to whole
records from byte 0, and the schema is visible in the first few rows.

| allocation | exact object | full size | prefix asked |
|---|---|---:|---:|
| `english_dclm` | `global-shard_09_of_10/local-shard_9_of_10/shard_00000000_processed.jsonl.zst` | 86,795,639 B | 2 MB |
| `knowledge_longform` | `project_gutenberg-dolma-0014.json.gz` | 362,929,669 B | 2 MB |
| `thai_wangchanlion_web` | `chunk_5.jsonl` | 26,923,729,643 B | 2 MB |

| field | value |
|---|---|
| source | HuggingFace resolve endpoints at the pinned revisions |
| expected download size | **6 MB** |
| maximum allowed bytes | **8 MB**, hard-aborted per object |
| Range / streaming | required, and this batch is the first real exercise of it |
| decision unlocked | contracts for 3 allocations, and — separately — the first measured evidence that an abort actually stops transfer, which is promotion-gate item 4 for `thai_hplt3` |

`chunk_5.jsonl` is worth naming explicitly: it is a **26.9 GB** single unit that
the current cover rule can admit whole into a 100 MB stage. Reading 2 MB of it
under an abort is the smallest experiment that distinguishes "we have a range
adapter" from "we have a streaming reader behind a whole-file download".

---

## Batch 4 — HPLT bounded-acquisition proof

Separate from the schema batches because it buys a different thing: not a
contract, but the promotion gate for `thai_hplt3`.

| field | value |
|---|---|
| source | `https://data.hplt-project.org/three/sorted/tha_Thai/10_1.jsonl.zst` |
| why | prove the chain HTTP partial → incremental zstd → complete JSONL records → record-sequence prefix equality, against the real publisher rather than a local fixture |
| exact object | quality bin 10, the smallest shard, 185,128,088 B |
| expected download size | **2 MB** prefix |
| maximum allowed bytes | **4 MB**, hard-aborted |
| Range / streaming | confirmed: `Accept-Ranges: bytes`, `Content-Length: 185128088` |
| decision unlocked | gate items 3, 4, 5 and 8 (`text` as content, `id` as identity, from real rows); and the prefix SHA-256 that the identity proposal depends on |

Not included and not requested: the remaining five shards, and any fetch sized
to compute a whole-object hash.

---

## Totals

| batch | expected | ceiling |
|---|---:|---:|
| 1 — parquet footers | 256 KB | 1 MB |
| 2 — small whole objects | 5.5 MB | 6 MB |
| 3 — large-object prefixes | 6 MB | 8 MB |
| 4 — HPLT proof | 2 MB | 4 MB |
| **all** | **~13.8 MB** | **≤ 16 MB** |

Granting all four still leaves `SEMANTIC_CONTRACTS_READY` at **11/34**, because
the composite allocations and `repair_runbugrun` are blocked on code, and
`english_gneissweb` is blocked on corpus policy. That is the honest ceiling of
what bytes can buy, and it is stated here so the batch is not mistaken for a
path to a green gate.

Batches are independent. Granting 1 alone is useful; granting 4 alone is useful
for a different reason. Nothing is fetched until a batch is granted by name.
