# PQR execution-grounded training pipeline

`PQR-Train.yaml` is generator output, not training data.  Model-authored
`SELFCHECK` and `[V#n] PASS` claims are declarations.  Only records emitted by
the v2 admission builder are eligible for training.

## Build the seed dataset

From the repository root on this Windows workstation:

```powershell
python scripts/build_pqr_training.py --backend local --allow-soft-sandbox
```

This produces:

- `md for extra m2/PQR-Code/PQR-Train.ready.jsonl`: admitted training records.
- `md for extra m2/PQR-Code/PQR_ADMISSION_RECEIPT_V2.json`: complete decisions,
  resource observations, hashes, and rejection reasons.

The local backend is explicitly named `guarded-local`.  It runs only candidates
that pass the static code-policy scan, uses a fresh temporary working directory,
patches Python networking, limits time/output, monitors the whole process tree,
and kills it at the memory limit.  It is not a security boundary.  For
untrusted generated code, start Docker and use a digest-pinned image:

```powershell
python scripts/build_pqr_training.py `
  --backend docker `
  --docker-image "python:3.12.3-slim@sha256:<real-immutable-digest>"
```

Docker execution uses `--network none`, a read-only root filesystem, dropped
capabilities, `no-new-privileges`, a PID limit, a memory limit, and a bounded
temporary filesystem.  The builder refuses an unpinned placeholder image.

## Add repair trajectories

The ordinary admission run can legitimately produce many `PASS_FIRST_TRY`
records.  To add a bounded repair signal without inventing judge results, run
the controlled-mutation augmenter after the ordinary build:

```powershell
python scripts/build_pqr_repair_augmentation.py --backend local --allow-soft-sandbox
```

It selects only artifacts already admitted by the v2 receipt, injects one
deterministic output or runtime fault into `X#1`, executes that fault to obtain
real `[J#1]` evidence, and restores the verified program as `X#2`.  The output
is explicitly labelled `augmentation.kind=controlled_mutation`; it is not
claimed to be a natural model failure.  The files are:

- `md for extra m2/PQR-Code/PQR-Train.repairs.ready.jsonl`
- `md for extra m2/PQR-Code/PQR-Train.ready.with-repairs.jsonl`
- `md for extra m2/PQR-Code/PQR_REPAIR_AUGMENTATION_RECEIPT.json`

Use the combined JSONL for an initial repair-aware training run, and keep the
mutation records separately when measuring natural error rates.  A real
model-generated repair still requires a subsequent harness round; this step
does not fabricate one.

## Close a batch before the next intake

Run the batch gate before accepting another batch:

```powershell
python scripts/check_pqr_batch_ready.py
```

The gate has two separate outcomes.  `next_batch_intake_ready=true` means the
current batch is structurally valid, every item has a receipt decision, and
the train-ready output is safe.  It does **not** mean every problem was solved:
items with `REJECT_NO_INDEPENDENT_ORACLE` remain explicitly blocked and are
excluded from training.  `current_batch_training_complete=true` is the stricter
condition that every staged problem has passed an independent oracle.

## TACO batch adapter and shadow evidence

For a raw TACO-selected batch that contains statements but no PQR code blocks,
first adapt the locally cached `solutions` field into TRACE artifacts:

```powershell
python scripts/adapt_taco_trace_batch.py --allow-soft-sandbox
python scripts/build_taco_shadow_records.py --allow-soft-sandbox
python scripts/build_taco_repair_augmentation.py --allow-soft-sandbox
python scripts/check_taco_batch_ready.py
```

The shadow runner defaults to four feedback and four admission cases per
problem; lower-case-count candidates are quarantined as insufficient evidence.

The adapter emits compile-safe candidates and records missing/unsafe candidates
as blocked.  The shadow runner uses cached TACO `input_output` pairs, so its
records are marked `admission_policy=SHADOW_ONLY`; they are useful for code and
repair training but are not independent-oracle admissions.  The final gate
therefore reports both `next_batch_intake_ready` and
`independent_oracle_complete` rather than conflating them.

For the separate HARD/VERY_HARD batch, the same commands were run with explicit
paths and kept out of the EASY/MEDIUM files.  The v2 files enforce at least
four feedback and four admission cases per problem:
`md for extra m2/PQR-Code/PQR-Train.taco.hard.shadow.v2.jsonl`,
`md for extra m2/PQR-Code/PQR-Train.taco.hard.repairs.v2.jsonl`, and
`md for extra m2/PQR-Code/PQR-Train.taco.hard.shadow.with-repairs.v2.jsonl`.
Its gate receipt is
`md for extra m2/PQR-Code/PQR_BATCH_300_HARD_VERY_HARD_ACCEPTANCE_V2.json`.
These records remain `SHADOW_ONLY` until an independent oracle is added.

The 100-item MIXED batch is also materialized with the same v2 gate in
`md for extra m2/PQR-Code/PQR-Train.taco.mixed.shadow.with-repairs.v2.jsonl`;
its receipt is
`md for extra m2/PQR-Code/PQR_BATCH_100_MIXED_ACCEPTANCE_V2.json`.

## Build the uniform production corpus

Use the production gate when one training file must have one operational tier:

```powershell
python scripts/build_pqr_production_corpus.py
```

The gate requires schema validity, execution-grounded records, accepted
feedback and admission splits with at least four cases each, complete
`PASS_FIRST_TRY`/`PASS_AFTER_REPAIR` pairs, and unique record/artifact IDs.  It
writes the active `PQR-Train.production.execution-gated.v2.jsonl` with the
single `quality_tier=EXECUTION_GATED_V2` (currently 1,000 records / 500 paired
problems, including the mixed, MHV, and final 118-record additions).  The independent-only
subset remains in `PQR-Train.production.independent.v2.jsonl`.

The finalizer also rebinds legacy record IDs after oracle metadata changes and
checks ID integrity, segment offsets, and masked environment blocks.

`oracle_class` remains explicit inside the common tier: `INDEPENDENT` means the
seed oracle was independent; `EXTERNAL_CASE_SPLIT` means TACO test pairs.  The
common tier is therefore an execution-quality tier, not a claim that external
shadow evidence became an independent oracle.

## Admission rules

An artifact is admitted only when all of these hold:

1. Its envelope, metadata, tag order, attempt indices, Python syntax, and code
   policy pass the computed validator.
2. Its `[U]+[C]` contract hash matches the independently pinned case manifest.
3. An independent small-instance oracle exists for the problem.
4. Every feedback case passes.
5. Every disjoint admission case passes.  Admission cases are generated from a
   separate seed and explicitly exclude feedback input hashes.
6. The final code attempt is the attempt executed.  Environment-authored
   `[J#n]` evidence is appended only after execution.

The current seed manifest validates contracts with deterministic brute-force
or reference oracles.  It does not claim to reconstruct missing upstream
problem statements or official hidden tests.  `P-553BAD4F` therefore remains
blocked because its quantified subarray predicate is ambiguous.

## Training record and loss masking

The JSONL schema is `configs/pqr_training_record.schema.json`.  Each record has
the complete `text` plus ordered `segments`.  Every segment contains
`char_start`, `char_end`, `speaker`, and `trainable`.

Tokenize the complete `text` with offset mapping.  Give a token a normal label
only if its entire character interval is contained in a `trainable=true`
segment.  Assign `-100` to:

- every environment segment (`[J#n]` and future `[H#n]` blocks),
- failed-attempt code in repair trajectories,
- separators between segments, and
- tokens crossing a segment boundary.

Do not tokenize each segment independently: BPE/SentencePiece boundaries can
change and make the concatenated token sequence differ from tokenizing `text`.

Minimal pseudocode:

```python
encoded = tokenizer(record["text"], return_offsets_mapping=True)
labels = []
for token_id, (start, end) in zip(encoded["input_ids"], encoded["offset_mapping"]):
    trainable = any(
        segment["trainable"]
        and start >= segment["char_start"]
        and end <= segment["char_end"]
        for segment in record["segments"]
    )
    labels.append(token_id if trainable and end > start else -100)
```

The repository implementation of this rule is
`data_pipeline.pqr.tokenization.tokenize_record`; use it instead of duplicating
the masking logic in a training script.

## Adding a new problem

Do not add expected values copied from a model dry-run.  Add an independent
oracle/generator in `data_pipeline/pqr/oracles.py`, pin the current contract
hash in `pqr_cases_v2.json`, and add tests.  If the full statement is missing or
ambiguous, keep the problem `BLOCKED`.  Changing `[U]` or `[C]` deliberately
breaks the contract hash and forces oracle review.

For an incoming TRACE artifact, write it to a one-artifact file and use the
guarded append-and-admit command below.  It validates the envelope, refuses a
duplicate artifact ID, appends it to `PQR-Train.yaml`, then rebuilds the actual
train-ready JSONL and receipt in one workflow:

```powershell
python scripts/admit_pqr_trace.py `
  --trace-file .\incoming_trace.yaml `
  --backend local --allow-soft-sandbox
```

The source corpus is intentionally retained even when admission rejects the
artifact; the receipt records the exact rejection, and rejected artifacts are
never emitted into `PQR-Train.ready.jsonl`.

## Verification

```powershell
python -m pytest -q tests/test_pqr_training_pipeline.py
python ".\md for extra m2\PQR-Code\pqr_harness.py" --backend local --allow-soft-sandbox
```

The historical `pqr_cases.json` and `PQR_HARNESS_RECEIPT.json` are v1 evidence
only.  They are retained for audit history and must not be used for admission.
