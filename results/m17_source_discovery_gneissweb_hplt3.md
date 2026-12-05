# Source discovery: `english_gneissweb`, `thai_hplt3`

Metadata-only. No corpus payload was downloaded, no licence or gating terms
were accepted, no manifest was re-pinned, no contract was frozen, and no
allocation was substituted or removed. This is evidence for a decision, not a
decision.

Method: HuggingFace dataset API (`/api/datasets/{id}`), dataset cards
(`/raw/main/README.md`), the HPLT per-language shard map, and HTTP `HEAD`
requests against the HPLT shard URLs. `HEAD` returns headers only, so the shard
sizes below cost zero payload bytes.

---

## 1. `english_gneissweb` — **SOURCE_UNRESOLVED**

| field | value |
|---|---|
| allocation | `english_gneissweb`, 1,600,000,000 target raw bytes (~10.7% of the 14.9 GB recipe) |
| current source identity | `ibm-granite/GneissWeb` @ `b5c2e831a158fc0a1c1bdc74fa7370365a9f1311` |
| discovered canonical source | none — see below |
| revision status | **not stale.** The repo's current `sha` at HEAD equals the pinned revision. |
| payload paths | none. 31 files: 1 PDF, 1 README, 1 `.gitattributes`, 28 PNG/JPG figures. |
| gating / auth | `gated: false`, `private: false`, `disabled: false` |
| licence | `apache-2.0` (tag and cardData agree) |
| schema metadata | no `configs`, no `dataset_info`, no splits declared |

The pin is correct and the repository is intact. What is wrong is the
assumption that this repository ever contained a corpus.

The dataset card describes GneissWeb as a *recipe*: "Recipe for producing a
state-of-the-art LLM pre-training dataset having 10+ Trillion tokens, derived
from FineWeb V1.1.0". IBM released the method and the artifacts needed to
reproduce it, not the 10T-token corpus. Published artifacts:

- `ibm-granite/GneissWeb.bloom` — 28 GB rbloom filter over FineWeb 1.1.0
  document ids, probed with the `id` column to select the GneissWeb subset
- fastText classifiers used during curation (`GneissWeb.Quality_annotator`,
  `GneissWeb.Sci_classifier`, `GneissWeb.Tech_classifier`)
- a Data Prep Kit notebook reproducing the annotations and filters
- 7B ablation models trained on 350B tokens, for evaluation

**No re-pin can fix this**, because there is no revision of this repository
that holds corpus payload. Every path forward changes what the allocation
means, which makes this a corpus-policy decision:

1. **Reproduce** — run the DPK pipeline over FineWeb V1.1.0. Faithful to the
   recipe, but the acquisition envelope is the FineWeb snapshots (multi-TB),
   which no staged run can bound.
2. **Bloom-select** — download the 28 GB filter and probe FineWeb ids. Cheaper
   and closer to bounded, but the card calls the filter an approximate
   selection mechanism, so the resulting corpus is *approximately* GneissWeb.
3. **Re-scope or drop** the allocation, reallocating 1.6 GB elsewhere.

Options 1 and 2 both make the real source FineWeb V1.1.0 with a GneissWeb
selection step, which is a different acquisition shape from the one the recipe
currently records. I am not choosing between these.

---

## 2. `thai_hplt3` — **REPIN_POSSIBLE** (with an adapter change)

| field | value |
|---|---|
| allocation | `thai_hplt3`, 700,000,000 target raw bytes (~4.7% of the recipe) |
| current source identity | `HPLT/HPLT3.0` @ `3394d6ba8dae4da834e3b11771daf95028a960b1` |
| discovered canonical source | `https://data.hplt-project.org/three/sorted/tha_Thai/` (Sigma2 NIRD datalake) |
| revision status | **not stale.** HEAD `sha` equals the pinned revision; `lastModified` 2026-07-08. |
| payload paths on HF | none. 2 files: `.gitattributes`, `README.md` (51,562 bytes). |
| gating / auth | `gated: false`, `private: false`; the data host needs no credentials |
| licence | `cc0-1.0`. Card: the packaging is CC0; responsibility for downstream compliance stays with the user. |

The HF repository is a *pointer*: HPLT distributes data from its own host, not
from HuggingFace. So the allocation's intent (`source_dataset:
hplt_3_thai_residual`) is satisfiable — the payload exists, is public, and is
exactly Thai HPLT v3.0.

**Discovered payload, verified by `HEAD`** (`https://data.hplt-project.org/three/sorted/tha_Thai/{bin}_1.jsonl.zst`,
all `Last-Modified: 2025-08-08`, `Content-Type: application/zstd`):

| quality bin | bytes | |
|---|---:|---|
| `10_1.jsonl.zst` | 185,128,088 | 185 MB |
| `9_1.jsonl.zst` | 4,655,171,414 | 4.7 GB |
| `8_1.jsonl.zst` | 23,500,329,300 | 23.5 GB |
| `7_1.jsonl.zst` | 31,156,816,364 | 31.2 GB |
| `6_1.jsonl.zst` | 16,866,915,322 | 16.9 GB |
| `5_1.jsonl.zst` | 11,895,758,305 | 11.9 GB |
| **total** | **88,260,118,793** | **88.3 GB** |

This matches the card's declared `8.83 × 10¹⁰` bytes exactly, which is good
evidence the shard map is complete rather than truncated. Card also declares
4.00 × 10⁷ documents and 5.58 × 10¹⁰ tokens for Thai.

**Format**: `jsonl.zst`, one document per line — reader family `jsonl_zst`,
already implemented.

**Declared record schema** (from the card, *not* verified against bytes):
`f` filename, `o` offset, `s` size, `rs` raw size, `u` URL, `c` country,
`ts` timestamp, `de` domain extension, `crawl_id`, `lang`, `prob`, `text`,
`xml`, `html_lang`, `cluster_size`, `seg_langs`, `id`, `filter`, `pii`,
`doc_scores`, `web-register` (48 float64 register labels).

`text` is the evident content field and `id` the evident record identity, but
"evident" is not "reviewed" — freezing this contract needs the schema confirmed
against real rows, which is a sample-bytes request I have not made.

### What a re-pin would change

Three things, and only you can say whether they stay inside the recipe:

1. **Adapter changes** from `hf_dataset_revision` to `http_snapshot`. The
   manifest kind becomes `http_object_manifest`.
2. **Immutability changes shape.** There is no commit hash for the datalake.
   The available pins are per-shard `Content-Length` plus `Last-Modified`, or a
   SHA-256 we compute on first acquisition. That is weaker than a git revision.
3. **The envelope is still not staged-run sized.** The smallest legal unit is
   bin 10 at 185 MB — 40× this allocation's ~4.7 MB share of a 100 MB stage.

On (3), there is one genuinely new fact: the host returns
**`Accept-Ranges: bytes`**. A range-capable adapter could fetch a deterministic
prefix of a shard and abort — the exact `partial_fetch_supported` /
`early_abort_safe` capability that no current adapter has, and whose absence is
recorded by the tripwire test in `tests/test_m17_envelope.py`. Building one
would make HPLT bounded without touching selection semantics.

Taking bin 10 alone instead would also fit better, but quality bins are a
quality-sorted partition, so selecting only the top bin changes the corpus's
quality distribution. That is a selection-semantics change and I have not
treated it as an engineering option.

---

## Recommended actions (for decision, not applied)

| allocation | recommendation | rationale |
|---|---|---|
| `english_gneissweb` | `SOURCE_UNRESOLVED` → corpus-policy decision | no revision of this repo holds payload; every path changes the acquisition shape |
| `thai_hplt3` | `REPIN_POSSIBLE` → approve adapter change, then re-pin | payload found, public, licence CC0, format supported; needs `http_snapshot` and a non-git immutability pin |

Both allocations remain `BLOCKED_PENDING_REPIN` and reserved in the recipe.
Neither has been modified.

---

## 3. Decision recorded (2026-08-13)

### `english_gneissweb` — allocation preserved, source reclassified

| field | value |
|---|---|
| allocation intent | PRESERVED (1.6 GB stays in the recipe) |
| current manifest | INVALID_FOR_PAYLOAD |
| discovery result | SOURCE_IS_RECIPE |
| engineering status | BLOCKED |
| required policy change | `DATASET_SOURCE` → `DERIVED_RECIPE` |

Future physical inputs, once the policy revision lands: FineWeb V1.1.0 as the
base corpus, the pinned GneissWeb recipe as transform/selection semantics, the
released bloom/filter artifacts, and the classifiers where required.

Not allowed: substituting plain FineWeb, treating the repository as if it held a
corpus, or silently dropping the allocation.

The re-pin question is closed — no revision of `ibm-granite/GneissWeb` can
resolve it. The next artifact for this allocation is a `DERIVED_RECIPE`
proposal with a provenance graph, held for corpus-policy approval before any
execution. Note for that proposal: the bloom path yields an *approximate*
GneissWeb by the card's own description, so the two candidate paths are not
semantically interchangeable and the proposal must say which one the recipe
means.

### `thai_hplt3` — HTTP acquisition approved, promotion withheld

Approved: move the source location from the HF pointer repository to the
official `data.hplt-project.org` payload, and implement a bounded HTTP
streaming acquisition family. Withheld: freeze, re-pin, and 100 MB
eligibility. `IMPLEMENTATION: APPROVED / FREEZE: NOT YET / 100MB ELIGIBLE: NOT
YET`.

`Accept-Ranges: bytes` proves the server exposes the primitive. It does not
prove bounded acquisition that preserves semantics. That requires the whole
chain to hold: HTTP partial/abort → incremental zstd decode → complete JSONL
records → identical record sequence → identical stage-selection semantics.
Promotion gate, all eight required:

1. exact shard URLs and sizes pinned
2. remote identity strategy chosen and justified
3. incremental zstd reader verified against a real shard prefix
4. early abort actually stops network transfer (measured, not asserted)
5. the stop lands only on a complete-record boundary
6. full-read vs early-read prefix equivalence proven
7. selection semantics preserved exactly
8. `text` as content and `id` as identity confirmed from real sampled rows

**On (7), evidence gathered:** `plan_stage_selection` ranks by
`sha256(allocation_id \0 revision \0 path)` over *unit keys*, never over record
content, and `read_allocation` emits rows in container order until the admitted
budget. So a bounded read produces a prefix of the sequence a full read would
produce, and prefix equivalence is a property we can prove **offline against a
small local file** — requirement 6 needs no payload permission and no network.

**On (2), evidence gathered.** The tier ordering is
`publisher checksum > strong immutable ETag > local mirrored full-object SHA >
Content-Length + Last-Modified`. On this host the top two tiers do not exist:

- No published checksums. `checksums.txt`, `sha256sums.txt`, `SHA256SUMS`,
  `md5sums.txt` and `10_1.jsonl.zst.sha256` all return 404, and the directory
  index lists exactly the six `.jsonl.zst` shards and nothing else. (That index
  is also independent confirmation the shard map is complete.)
- The `ETag` is strong-form but not a content hash. For `10_1.jsonl.zst` it is
  `"b08d498-63bdfb45cf280"`, and `0xb08d498 = 185,128,088` — exactly
  `Content-Length`. It is the httpd `size-mtime` ETag, so it carries no
  information beyond `Content-Length` + `Last-Modified` and must not be recorded
  as a stronger pin than those two.

That leaves mirroring or provisional evidence — but there is a fourth option
worth considering before either: if acquisition is bounded by range anyway, pin
the **SHA-256 of the byte prefix actually admitted**, alongside the shard's
`Content-Length` and `Last-Modified`. It is cryptographic identity over exactly
the bytes that enter the corpus, it costs nothing beyond the bytes already being
fetched, and it fails closed if the publisher rewrites the shard. It proves
nothing about the bytes past the abort point — which is acceptable precisely
because those bytes are never admitted. It is weaker than a whole-object hash
and must be labelled as prefix-scoped, not object-scoped.

Not approved and not treated as an option: downloading 88 GB solely to compute
our own hash in order to close the manifest, or narrowing the allocation to
quality bin `10_1` because it fits the budget.

Expected consequence when the bounded adapter lands: the tripwire
`test_tripwire_no_adapter_currently_claims_early_abort` in
`tests/test_m17_envelope.py` should go **red**. That is the capability model
working, not a regression — the test records a current state, and the fix is to
re-state the state, not to preserve it.
