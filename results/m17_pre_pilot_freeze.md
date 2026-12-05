# M1.7 Pre-Pilot Freeze

Status: **PRE-PILOT READY = YES**

Generated: `2026-08-12T10:01:12+00:00`
Engineering freeze: `54bde3b596330e0a881a5728056ea2ebd62d3715`
Exact raw-byte target: `16,000,000,000` decimal bytes

## Artifact hashes

- `pilot_config_sha256`: `9bde805374d77e3bcc18c9b33ffa1f215ac98878853a0465d2968a3dad6825d5`
- `source_manifest_sha256`: `440d7e0fbda82cd6ecb7bcd4c5f9078cc48a6df1296dec309367339c2e155d69`
- `source_provenance_sha256`: `66fe85a42f247840617930bb4722a5bb0fc9604134212cfa29a460c372c903dc`
- `autonomous_metadata_closure_sha256`: `ae8086ac8a5033e5ce6b4e0cfead4bcd613e0530c08f7796269a49dcb830bf4c`
- `synthetic_generation_freeze_sha256`: `f3381acf395857d6ecc955d365de29b1d60acae41bd09fa1bdbadd2cdf1cecd8`
- `tokenizer_artifact_sha256`: `d0a2e606dc303b091d30959a0a443274e1f1b1d9b1663fa17a3cee318f69d26c`
- `tokenizer_freeze_sha256`: `a37a3e5f54d50c34a5a67bbca072babc5831f9140ed21bb4ee33b244e8123069`
- `protected_eval_policy_registry_sha256`: `d846a6cfbbd4b7a60472cc11544a7eff058ddf1fff46e8aae93944519f40680b`
- `protected_eval_release_registry_sha256`: `27569f1572672691581c415c2f62666e4ffbda092b519bc0751ddbf5c21d1435`
- `protected_eval_fingerprint_sidecar_sha256`: `7d44b8e259731cdec37fcbce2c41c5a502bcad78a596f0438251570436c642bb`
- `protected_eval_fingerprint_manifest_sha256`: `36dcf17f01284d1641d0b2060ad87d2df15d0856b354f6d28085df019ae750d9`
- `protected_eval_supplemental_sidecar_sha256`: `ba98fabd48a3f359b5482630fb8753e246f6134d639ce4b214b273e6459b2b7f`
- `protected_eval_supplemental_manifest_sha256`: `6662c5f2243151ad02516a68671dee253047cab9ec3fba2780e010a0f65d046d`
- `protected_eval_freeze_sha256`: `daf1bfac010f113ea1d85a74f479033e5070070d31e8d6b0aa03217555ca9c79`
- `rights_policy_freeze_sha256`: `7a61acc370e424366e2c39a8d771dce3fcdd64495bc6e4077b32af7d6f90bc5c`
- `schema_sha256`: `3736599cf45cbe39425e9db9380546741a45d76a739de0d254014b54dca87e12`
- `runner_sha256`: `d3e6fe9227adb93193d8e9e90c8d4b255885e994373ea829ff059c7721e1be1f`
- `runtime_storage_config_sha256`: `d515713e55830a488f680331c534a211971963e6a677f5d85e1a6f50edddb14a`

## Storage preflight

| Role | Path | Drive | Free bytes | Required bytes | Result |
|---|---|---|---:|---:|---|
| hot_work | `F:\PQode\M17Pilot\work` | F: | 314,633,236,480 | 80,000,000,000 | PASS |
| reports | `F:\PQode\M17Pilot\reports` | F: | 314,633,236,480 | 0 | PASS |
| bulk_cache | `D:\PQode\M17Pilot\raw_cache` | D: | 970,995,589,120 | 40,000,000,000 | PASS |
| downloads | `D:\PQode\M17Pilot\downloads` | D: | 970,995,589,120 | 40,000,000,000 | PASS |

## Source provenance

Resolved/acquisition-ready: **34**; blocked: **0**; total: **34**.

| Source | Raw bytes | Immutable revision | Status | Measurement | Ready | Blocker |
|---|---:|---|---|---|---|---|
| WangchanLION-Web | 1,800,000,000 | `db9f1f5914b3c84c8428942334b99099a4f685d5` | LICENSE_REVIEW | YES | YES | - |
| WangchanLION-Curated | 500,000,000 | `276e70700fa713c5ea124a826c7b4ccb22876208` | APPROVED | YES | YES | - |
| HPLT 3 Thai quality-stratified | 700,000,000 | `3394d6ba8dae4da834e3b11771daf95028a960b1` | LICENSE_REVIEW | YES | YES | - |
| FineWeb2 Thai candidate | 200,000,000 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | PILOT_ONLY | YES | YES | - |
| GneissWeb quality/category-stratified | 1,600,000,000 | `b5c2e831a158fc0a1c1bdc74fa7370365a9f1311` | LICENSE_REVIEW | YES | YES | - |
| DCLM quality-stratified | 900,000,000 | `a3b142c183aebe5af344955ae20836eb34dcf69b` | LICENSE_REVIEW | YES | YES | - |
| Common Pile open prose components | 700,000,000 | `sha256:b6dfc7093bc1a24578cd1fa6f7a4f6590ebc64e05bb1b297d1445ccaf283aff4` | APPROVED | YES | YES | - |
| Wikipedia TH/EN direct | 550,000,000 | `wikimedia-dump-20260801` | APPROVED | YES | YES | - |
| Wikidata raw + deterministic output | 150,000,000 | `wikidata-20260805-all-json` | APPROVED | YES | YES | - |
| peS2o field-stratified | 750,000,000 | `636a503e44a3ca1b58e01fb61eab0825cd574de0` | APPROVED | YES | YES | - |
| PMC OA CC0/BY | 200,000,000 | `pmc-oa-inventory-2026-08-08T01-00Z` | APPROVED | YES | YES | - |
| Common Pile/Gutenberg long-form | 300,000,000 | `3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7` | LICENSE_REVIEW | YES | YES | - |
| open government/legal/economic slices | 250,000,000 | `sha256:b7c8ed4f5f058452e4a956f5fa6ca3886998986ceaf0d66fcc4daba080ce2162` | APPROVED | YES | YES | - |
| FineMath-4+ | 700,000,000 | `e92b25a616738fe95dc186b64dfb19f9c8525594` | LICENSE_REVIEW | YES | YES | - |
| MathPile Commercial | 550,000,000 | `7d97387880ffca4f70bad1b75c9a1ff87aa90104` | PILOT_ONLY | YES | YES | - |
| mathlib4 | 50,000,000 | `905b95818eb32af7874a58b427f50c1711a5e96c` | APPROVED | YES | YES | - |
| Nemotron Math 4+ probe | 100,000,000 | `397a2502f2028c659ba411a6c4935b464a7f03aa` | PILOT_ONLY | YES | YES | - |
| Project CodeNet source slice from verified per-file manifest | 2,700,000,000 | `archive-sha256:7e96620307f874269a62cc0225f2a5a13d2de2b3c368cf61319c87ec276620fb` | PILOT_ONLY | YES | YES | - |
| CodeSearchNet audited probe | 150,000,000 | `106e827405c968597da938f6b373d30183918869` | LICENSE_REVIEW | YES | YES | - |
| additional approved repo neighborhoods | 150,000,000 | `sha256:36d8e21864f118d9748237ba7d0d00e616fde82fec1484eaee6d18f60b38f68d` | APPROVED | YES | YES | - |
| tests from approved repos | 450,000,000 | `sha256:36d8e21864f118d9748237ba7d0d00e616fde82fec1484eaee6d18f60b38f68d` | LICENSE_REVIEW | YES | YES | - |
| same-revision docs/API/README | 350,000,000 | `sha256:36d8e21864f118d9748237ba7d0d00e616fde82fec1484eaee6d18f60b38f68d` | LICENSE_REVIEW | YES | YES | - |
| config/build/CI | 200,000,000 | `sha256:36d8e21864f118d9748237ba7d0d00e616fde82fec1484eaee6d18f60b38f68d` | LICENSE_REVIEW | YES | YES | - |
| CommitPack strict slice | 500,000,000 | `5eee2c845bf88dbffcafedb6e80d2a72a43fe575` | LICENSE_REVIEW | YES | YES | - |
| CommitPack strict replacement tranche (D1) | 150,000,000 | `5eee2c845bf88dbffcafedb6e80d2a72a43fe575` | PILOT_ONLY | YES | YES | - |
| approved custom histories | 150,000,000 | `sha256:36d8e21864f118d9748237ba7d0d00e616fde82fec1484eaee6d18f60b38f68d` | APPROVED | YES | YES | - |
| RunBugRun | 300,000,000 | `bbac70b7ae7331d87892e861356cf133476bc938` | APPROVED | YES | YES | - |
| Project CodeNet | 300,000,000 | `69f2f118f3f8e92e1a748b6dc6e7719efbab35e1` | APPROVED | YES | YES | - |
| SWE-Gym | 100,000,000 | `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` | PILOT_ONLY | YES | YES | - |
| deterministic code mutation / repair replacement tranche (D4) | 100,000,000 | `sha256:1e477ea56e6b012a2dbc9becee7b96290c17751a0b042cd04de1a1747ea4fb4a` | APPROVED | YES | YES | - |
| Wikidata derived | 100,000,000 | `sha256:058e095d76d8f7964559274e1d96674af78dfceb9150d988451dcce09729f766` | APPROVED | YES | YES | - |
| grounded bilingual education | 100,000,000 | `sha256:c9207d094424f7f5051efdded2d6646af9680411df44b288fe291e36bf634bde` | APPROVED | YES | YES | - |
| verified math | 100,000,000 | `sha256:034cb0815d4c971a0de5d8155fe1d9ef40402df19e2d5856577936301cdbc2d1` | APPROVED | YES | YES | - |
| code mutation / repair | 100,000,000 | `sha256:34c458abaa4afe6029b88987dc894522d31dd92373e060342c8f9402025ddba8` | APPROVED | YES | YES | - |

## Protected evaluation freeze

Families: **27**; immutable release identities: **27**; content-fingerprint coverage: **20** families.
Fail-closed content-or-identity coverage: **27/27**; identity-safe without a new content Bloom: **7**; unresolved: **0**.

Fingerprint counts: `{"ast": 0, "exact_hash": 20242912, "minhash": 0, "ngram": 0, "normalized_hash": 52261538, "repository_problem_identity": 243374, "source_identity": 48, "temporal_scope": 1}`

Unresolved families: ``

## Current blocker classification

- **user_action_required**: none
- **large_deferred_acquisition_required**: none
- **policy_decision_required**: none
- **engineering_or_metadata_defect**: none

## Bounded external evidence

- Payload bytes downloaded this pass: **13399704137**
- Reusable evidence cache: `D:/PQode/M17Pilot/raw_cache/external_closure_evidence`

## Dry-run

- Command: `python scripts/run_m17_pilot.py --config configs/m17_pilot_16gb.yaml --runtime-config configs/local/m17_pilot_windows.yaml --dry-run --keep-workdir`
- Result: **PASS**
- Fixtures: **16/16**
- Network payload bytes: **0**

## Gates

| Gate | Status | Evidence |
|---|---|---|
| P1 | PASS | HEAD=54bde3b596330e0a881a5728056ea2ebd62d3715 |
| P2 | PASS | worktree is based on the committed audited engineering freeze |
| P3 | PASS | sum=16000000000 |
| P4 | PASS | all category allocations equal synthesis section 21 |
| P5 | PASS | current CodeNet manifest-backed source slice is disjoint from repair slice; retired Stack-v2 allocation is not active |
| P6 | PASS | 0 of 34 source allocations remain blocked |
| P7 | PASS | no active allocation blocker or unresolved ready revision |
| P8 | PASS | all 34 allocations carry an explicit measurement status |
| P9 | PASS | blocked statuses cannot enter acquisition |
| P10 | PASS | CODE_STRICT_V1 exact allowlist frozen |
| P11 | PASS | trusted exceptions are operator-controlled and row metadata has no authority |
| P12 | PASS | registry ready |
| P13 | PASS | temporal rules remain source/identity scoped |
| P14 | PASS | tokenizer=d0a2e606dc303b091d30959a0a443274e1f1b1d9b1663fa17a3cee318f69d26c |
| P15 | PASS | SQLite provenance/removal ledger=F:\PQode\M17Pilot\work\provenance.sqlite |
| P16 | PASS | runner defaults to no-download |
| P17 | PASS | real acquisition requires explicit --allow-download |
| P18 | PASS | dry-run pipeline mode=measurement |
| P19 | PASS | deterministic include-if-fits boundary fixture |
| P20 | PASS | automatic cross-source borrowing disabled |
| P21 | PASS | post-dedup mixture report emitted |
| P22 | PASS | all mandatory measurement-family schemas emitted |
| P23 | PASS | LSH tail/resource telemetry emitted |
| P24 | PASS | deterministic metadata-only audit manifest=F:\PQode\M17Pilot\reports\audit_samples.jsonl |
| P25 | PASS | 213/213 legacy bounded-memory regression checks |
| P26 | PASS | 16/16 local dry-run fixtures passed; network_bytes=0 |
| P27 | PASS | M1.7=48/48, pre-pilot=19/19 |
| P28 | PASS | 213/213 legacy checks |
| P29 | PASS | python -m compileall data_pipeline scripts tests model profiling |
| P30 | PASS | git diff --check |
| P31 | PASS | real 16GB pilot not run |
| P32 | PASS | no unauthorized large payload downloaded; authorized heavy pre-pilot evidence is recorded separately |
| P33 | PASS | model training not started |
| P34 | PASS | M2 not started |
| P35 | PASS | nothing pushed |

## Remaining blockers

- None

## Explicit confirmations

- REAL 16GB PILOT NOT RUN
- UNAUTHORIZED LARGE PAYLOAD DOWNLOAD: NO
- NO MODEL TRAINING
- M2 NOT STARTED
- NOT PUSHED

The corpus recipe remains PROVISIONAL until the real measurement pilot closes its empirical unknowns.
