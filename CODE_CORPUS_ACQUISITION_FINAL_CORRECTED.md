# Stack-v2-Independent Code Corpus Acquisition Plan — Corrected Final Draft

Continuing from the verified-source state. This is the corrected Stack-v2-independent acquisition package intended to be handed to Codex together with the M1.7 completion prompt.

## 1. Re-check findings on the admitted source set

### Architecture correction

Reaching approximately **2.70 GB of unique admitted code** from curated Git repositories alone would require a much larger repository set and would concentrate too much acquisition and maintenance risk in several very large trees.

The corrected design therefore uses a hybrid of:

- curated canonical Git repositories as high-quality anchors;
- immutable/version-pinned package-registry source artifacts for breadth;
- derived logical channels for docs/config/SQL that **reuse already admitted physical files and do not increase unique corpus bytes**.

After correcting the accounting and reallocating the 300 MB that had previously been double-counted through derived channels, package-registry artifacts contribute:

**1,470 MB / 2,700 MB = 54.4% of unique admitted bytes.**

This is the basis for the earlier “~55% registry” description.

The design remains fully independent of The Stack v2 and Software Heritage.

### Protected-eval contamination

Twelve attractive Python repositories are denylisted outright because they are SWE-bench source repositories and a pinned working-tree checkout can contain benchmark gold/post-fix states:

- django
- psf/requests
- scikit-learn
- matplotlib
- sympy
- pallets/flask
- pytest
- sphinx
- pylint
- astropy
- xarray
- seaborn

The same policy must resolve against SWE-bench Full, Verified, Multimodal, Multilingual, SWE-Gym, and SWE-bench-extra repository sets at acquisition time.

Resolution is **fail closed**.

Exercism remains **CONDITIONAL** because the Aider polyglot benchmark is derived from Exercism exercises and MultiPL-E is HumanEval-derived.

`pedagogical_exercism` may be admitted only if the protected exercise-slug denylist resolves cleanly.

If that gate fails:

- drop S20 entirely;
- reallocate its 40 MB physical target to approved sources;
- record the deviation in the source lock and acquisition report.

### Lineage / duplicate overlap

Registry artifacts can shadow admitted anchor repositories.

Examples include:

- npm TypeScript artifacts vs the TypeScript anchor;
- PyPI source distributions corresponding to admitted canonical repositories;
- Go modules corresponding to admitted anchors.

Deduplication precedence:

1. canonical anchor repository
2. registry artifact
3. pedagogical source
4. derived logical channel

An `anchor_shadow_denylist` must remove registry artifacts whose upstream maps to an already-admitted anchor source.

After exact deduplication, perform cross-source MinHash/LSH near-dedup using the project’s frozen settings.

The current planning assumption is approximately **0.80 Jaccard on 5-grams**, but the exact implementation value must remain configuration-controlled and empirically validated in the pilot.

### Generated / vendored content

Generated, minified, vendored, built, bundled, or copied third-party content must not be retained merely to meet byte targets.

Known high-risk areas include:

- npm `dist/`, `node_modules/`, minified JS, source maps;
- Rust vendored LLVM;
- generated compiler/test baselines;
- generated protobuf outputs;
- third-party and vendor subtrees;
- machine-generated fixtures where they add no useful training signal.

Filtering uses both path rules and content heuristics such as:

- `DO NOT EDIT` / generated markers;
- minification characteristics;
- abnormal mean line length;
- token/character distribution;
- known generated filename patterns.

### License / path-level risk

Repository-root licenses are not sufficient for large mixed trees.

Resolution order:

1. file-level SPDX/license declaration when present;
2. nearest applicable ancestor license;
3. repository/root license only where no more-specific license applies.

Conflicting or unresolved evidence is rejected.

Default policy:

- permissive licenses explicitly allowed by project policy: admit;
- review-tier licenses such as MPL-2.0 / EPL: default deny unless separately approved;
- GPL / AGPL / LGPL / SSPL / RSAL / custom unresolved / no-license / unknown: reject for this corpus;
- `NOASSERTION` / `UNKNOWN`: reject;
- confidence below the configured threshold: reject.

Redis must resolve to a permissive **≤ 7.2.x BSD-3-Clause** revision. Otherwise switch to the Valkey fallback.

Git, Linux, and GPL-only toolchains remain excluded from this permissive corpus.

### Dominance caps

Mixer hard caps:

- single repository: **≤ 6.0%** of unique admitted bytes;
- single organization: **≤ 12%**;
- single source_id: **≤ 18%**;
- single registry artifact/package: **≤ 0.4%**.

These caps are evaluated on **unique physical admitted bytes**, not logical modality sampling.

### Yield realism

After correcting derived-channel double-counting, the physical plan is:

- estimated raw acquisition: **13.19 GB**
- estimated filtered bytes: **4.39 GB**
- target unique admitted bytes: **2.70 GB**
- estimated admitted/raw ratio: **~20.5%**

These are **planning estimates only** until the pilot measures actual yield.

Per-source yield assumptions must be replaced with empirical pilot measurements before the full acquisition.

---

## 2. Corrected physical corpus plan — 2.70 GB UNIQUE admitted

All MB values below are decimal MB.

`raw` and `filtered` are estimates.

`admitted` is the physical unique-byte target controlled by the mixer.

| ID | Source | Mode | Raw MB (est.) | Filtered MB (est.) | Unique admitted MB |
|---|---|---:|---:|---:|---:|
| S01 | python/cpython | git sparse | 150 | 95 | 70 |
| S02 | PyPI top permissive sdists | registry | 2,950 | 875 | 480 |
| S03 | nodejs/node core | git sparse | 100 | 62 | 45 |
| S04 | npm top permissive tarballs | registry | 3,300 | 720 | 360 |
| S05 | microsoft/TypeScript src | git sparse | 90 | 48 | 35 |
| S06 | golang/go stdlib | git sparse | 380 | 205 | 150 |
| S07 | Go module proxy top | registry | 635 | 190 | 110 |
| S08 | rust-lang/rust library+compiler | git sparse | 240 | 125 | 90 |
| S09 | crates.io top | registry | 800 | 255 | 150 |
| S10 | Maven Central `-sources.jar` | registry | 1,100 | 330 | 190 |
| S11 | JVM frameworks (netty, commons, spring) | git sparse | 170 | 85 | 60 |
| S12 | C systems (postgres, curl, sqlite, zstd, libuv, openssl, redis 7.2) | git sparse | 420 | 205 | 150 |
| S13 | C++ systems (llvm subset, abseil, protobuf, fmt, json, opencv, godot) | git sparse | 700 | 345 | 250 |
| S14 | dotnet/runtime libraries | git sparse | 150 | 70 | 50 |
| S15 | RubyGems top | registry | 390 | 110 | 65 |
| S16 | rails/rails | git sparse | 95 | 48 | 35 |
| S17 | Packagist top | registry | 730 | 205 | 115 |
| S18 | neovim (Lua+C) | git sparse | 110 | 55 | 40 |
| S19 | TheAlgorithms multi-language | git full | 75 | 52 | 35 |
| S20 | Exercism tracks — CONDITIONAL | git sparse | 95 | 60 | 40 |
| S24 | Kotlin/Swift/Scala tail | git sparse | 145 | 70 | 50 |
| S25 | JS/TS frameworks (react, vue, svelte, express, d3, lodash) | git sparse | 220 | 110 | 80 |
| S26 | Functional tail (elixir, ghc, otp) | git sparse | 145 | 70 | 50 |
| **TOTAL PHYSICAL** |  |  | **13,190** | **4,390** | **2,700** |

### Registry share after correction

Registry sources:

- S02
- S04
- S07
- S09
- S10
- S15
- S17

Total registry admitted:

**1,470 MB = 54.4% of the 2.70 GB unique physical corpus.**

### Important accounting rule

The following are **not additional physical sources** and must not be included again in `unique_admitted_bytes`:

- S21 docs/markdown channel
- S22 shell/build/CI channel
- S23 SQL channel

They are logical views derived from already-admitted physical files.

Therefore:

```text
unique_admitted_bytes = 2,700,000,000
```

and NOT:

```text
physical bytes + derived channel bytes
```

---

## 3. Logical training channels

These channels classify already-admitted files for later sampling and modality construction.

They add **zero new unique corpus bytes**.

| Logical channel | Parent material | Planning sampling budget | Physical-byte contribution |
|---|---|---:|---:|
| DOC/MARKDOWN | docs, READMEs, API docs, examples from admitted sources | ~180 MB-equivalent | 0 |
| SHELL/BUILD/CI | shell, CMake, Bazel, YAML, TOML, CI/build config | ~70 MB-equivalent | 0 |
| SQL | SQL sources, migrations, test SQL, query examples | ~50 MB-equivalent | 0 |

The “MB-equivalent” values are sampling-budget guides only.

They must become explicit **sampling weights / modality weights**, not duplicated files in the immutable corpus.

A physical file should have one immutable content identity and may carry multiple logical labels.

---

## 4. Token-count policy

The previous estimate of approximately **730–780M tokens** from 2.70 GB is retained only as a rough sizing estimate.

It is **not a hard gate**.

The actual token count must be measured using the project’s frozen tokenizer.

Policy:

- `2.70 GB unique admitted bytes` is the hard corpus-size target;
- `actual_token_count` is a measured fact;
- `tokens_per_parameter` and planned epochs are derived only after real tokenization;
- do not pad, duplicate, or lower corpus quality merely to force the estimate into 730–780M.

If the measured token count differs materially from the estimate, update epoch/token scheduling rather than automatically upsampling identical data.

---

## 5. Pilot and readiness gates

Before full 2.70 GB acquisition, the project must pass the staged acquisition workflow:

1. dry run / metadata verification
2. protected-eval resolution
3. tiny end-to-end smoke
4. approximately 1 GB RAW pilot
5. empirical yield re-plan
6. full physical acquisition only after pilot PASS
7. final cross-source dedup + contamination scan
8. immutable mix/split freeze
9. real tokenizer count

### Required gates before 40M training

**Dry-run gate**
- all admitted source refs resolve to canonical upstreams;
- registry ranking snapshots are frozen and hashed;
- source configuration validates;
- intended unique target sums to exactly **2,700,000,000 bytes**;
- source lock schema validates.

**Protected-eval gate**
- resolve and union the configured protected repository/instance sets;
- SWE-bench family and other frozen protected evals are excluded according to project policy;
- inability to resolve a mandatory denylist is a hard stop.

**Exercism gate**
- protected exercise-slug denylist resolves cleanly;
- otherwise drop S20, reallocate its 40 MB to approved physical sources, and record the deviation.

**Redis gate**
- revision resolves to an approved permissive Redis ≤7.2.x state;
- otherwise use Valkey.

**Metadata gate**
- registry license metadata coverage satisfies the configured threshold;
- unresolved/unknown artifacts are rejected rather than guessed.

**Tiny-smoke gate**
- complete acquisition/filter/dedup/decontamination pipeline runs end-to-end;
- extraction guards are proven;
- rerun produces byte-identical immutable outputs where determinism is required.

**Pilot gates**
- license pass/yield satisfies project threshold;
- global physical admitted/raw yield satisfies the pilot threshold;
- no source falls catastrophically below its planned yield without a re-plan;
- generated/vendor leakage is below threshold;
- exact/near duplicate residuals are below threshold;
- anchor-shadow leakage is zero;
- protected-eval contamination hits are zero;
- language balance remains within configured tolerances;
- parser/decoding success satisfies threshold;
- no live credentials/secrets are admitted.

The earlier proposed numerical gates may remain in the machine-readable configuration, but measured pilot behavior is authoritative for the full-run re-plan.

**Yield re-plan gate**
- replace planning yield estimates with measured pilot values;
- explicitly verify npm and Maven because they are expected to be among the highest shortfall-risk sources;
- recompute raw acquisition budget required for 2.70 GB unique admitted.

**Full-run gate**
- cross-source exact and near dedup are re-run at full scale;
- full protected-eval decontamination is re-run;
- contamination hits after filtering = 0;
- no silent revision advancement;
- immutable lockfile finalized.

**Mix/split gate**
- dominance caps hold;
- train/validation split follows the project’s frozen repository/package-disjoint rule;
- no package/repository identity is allowed on both sides where the policy forbids it.

**Tokenizer gate**
- count tokens with the real frozen tokenizer;
- store measured token count and corpus digest;
- derive epoch/token schedule from this value.

**License/provenance gate**
- attribution/provenance artifacts are generated;
- unresolved license cases remain excluded;
- required review/sign-off is completed according to project policy.

---

## 6. Stack v2 status

Stack v2 / Software Heritage is **not a dependency** of this acquisition plan.

If access arrives later, it is treated as a candidate supplemental source and must earn admission through an A/B corpus experiment measuring:

- unique post-dedup token gain;
- language/domain coverage gain;
- quality distribution;
- contamination rate;
- license/provenance confidence;
- overlap with the direct-source corpus;
- downstream validation improvement at matched token/compute budget.

Do not add Stack v2 merely because it is larger.

---

## 7. Machine-actionable artifact blocks

> **INTENTIONALLY OMITTED IN THIS Markdown copy.**
>
> The long YAML / JSON / schema / Codex artifact blocks from the synthesis output are not reproduced here because they were cumbersome to extract in the current session.
>
> When the complete artifact blocks are available, preserve or reconcile them against the corrected accounting rules in this document:
>
> - `configs/code_corpus_acquisition.yaml`
> - `configs/code_corpus_sources.yaml`
> - `configs/code_corpus_license_policy.yaml`
> - `configs/code_corpus_protected_eval.yaml`
> - `configs/code_corpus_pilot_1gb.yaml`
> - `configs/code_corpus_mix_2_7gb.yaml`
> - `code_corpus_source_lock.schema.json`
> - `CODE_CORPUS_CODEX_HANDOFF.md`
> - `CODE_CORPUS_ACQUISITION_CHECKLIST.md`
>
> **Codex must not trust stale totals from those blocks if they still count S21–S23 as physical bytes.**
>
> Canonical corrected accounting from this document:
>
> - physical raw estimate: **13.19 GB**
> - physical filtered estimate: **4.39 GB**
> - unique physical admitted target: **2.70 GB**
> - registry share of unique admitted: **54.4%**
> - S21/S22/S23 physical contribution: **0 bytes**
> - S21/S22/S23 are logical labels/sampling channels only
> - token count: **MEASURE_WITH_FROZEN_TOKENIZER**

---

configs/code_corpus_acquisition.yaml
Copyschema_version: 1
package_id: code-corpus-40m-stackv2-independent
created_utc: RESOLVE_AT_ACQUISITION
owner: corpus-eng
stack_v2_dependency: none          # SWH / Stack v2 are OPTIONAL, see ab_test block

targets:
  admitted_bytes: 2700000000
  filtered_bytes_estimate: 4312000000
  raw_fetch_bytes_estimate: 11510000000
  est_tokens_low: 730000000
  est_tokens_high: 780000000
  tokenizer_for_estimate: bpe_32k_code   # replace with real tokenizer before final count

storage:
  # HARD RULE: C: never holds bulk data.
  bulk_raw_root:      'D:\corpus\raw'          # per-source immutable checkouts/artifacts
  archive_root:       'D:\corpus\archives'     # sdists, tarballs, jars, module zips
  quarantine_root:    'D:\corpus\quarantine'   # license-unknown / contaminated / secrets
  work_root:          'F:\corpus\work'         # extract, filter, minhash, shuffle
  dedup_index_root:   'F:\corpus\index'        # MinHash LSH + exact-hash store
  staging_root:       'F:\corpus\staging'      # admitted shards awaiting promotion
  admitted_root:      'F:\corpus\admitted'     # final .jsonl.zst shards
  repo_root:          'C:\code-corpus'         # configs, scripts, schemas, locks, reports
  lock_file:          'C:\code-corpus\locks\source_lock.json'
  report_dir:         'C:\code-corpus\reports'
  min_free_bytes:
    D: 30000000000
    F: 45000000000
    C: 2000000000
  forbid_bulk_writes_to: ['C:']

execution_order:                 # Codex MUST NOT skip or reorder
  - stage: dry_run               # no bytes fetched; refs + licenses + denylists resolved
    blocking: true
  - stage: metadata_verification # HEAD/manifest probes, size + license metadata only
    blocking: true
  - stage: tiny_smoke            # 200 MB raw cap, all sources represented, pipeline e2e
    blocking: true
  - stage: pilot_1gb             # configs/code_corpus_pilot_1gb.yaml
    blocking: true
    gate: pilot_pass_required
  - stage: full_acquisition
    blocking: false
    requires: pilot_pass_required == PASS
  - stage: mix_and_shard         # configs/code_corpus_mix_2_7gb.yaml
  - stage: final_audit

fail_closed_rules:
  unknown_license: drop_and_quarantine
  license_confidence_below: 0.90
  protected_eval_uncertain: drop_and_quarantine
  ref_not_found: abort_source
  ref_moved_since_lock: abort_run          # never silently advance a Git revision
  checksum_mismatch: abort_source
  registry_artifact_yanked: skip_and_log
  disk_below_min_free: abort_run

network:
  max_parallel_fetch: 6
  per_host_rps: 2
  retry: {attempts: 5, backoff: exponential, base_seconds: 2}
  user_agent: 'code-corpus-acq/1.0 (research; contact=RESOLVE_AT_ACQUISITION)'
  respect_robots: true
  git_clone: {filter: 'blob:none', depth: 1, sparse: true, no_tags: false}

pipeline:
  stages:
    - fetch
    - verify_checksums
    - extract
    - path_filter
    - binary_and_encoding_filter
    - license_resolve
    - generated_vendor_detect
    - language_detect
    - parse_validate
    - secret_pii_scan
    - exact_dedup
    - near_dedup
    - decontaminate
    - quality_filter
    - channel_extract          # produces S21/S22/S23
    - mix
    - shard
  determinism:
    seed: 20260810
    sort_before_shard: true
    record_per_file_provenance: true

provenance_record_fields:
  - source_id
  - artifact_id            # repo commit SHA or package@version
  - repo_or_package_url
  - relpath
  - sha256
  - detected_license_spdx
  - license_evidence       # path of governing LICENSE / header line span
  - language
  - byte_len
  - parse_ok
  - dedup_cluster_id
  - decontam_checked_against

ab_test_stack_v2:            # OPTIONAL, never a prerequisite
  enabled_when: 'swh_or_stack_v2_access == true'
  probe_admitted_bytes: 200000000
  constraints:
    match_language_mix_to: configs/code_corpus_mix_2_7gb.yaml
    match_license_policy_to: configs/code_corpus_license_policy.yaml
    rerun_full_decontamination: true
  accept_criteria:
    novel_content_rate_min: 0.60      # 1 - MinHash overlap vs admitted 2.7 GB corpus
    val_loss_improvement_min_nats: 0.010
    contamination_hits: 0
  decision: 'add only if ALL accept_criteria met; otherwise archive probe, do not mix'
Copy
configs/code_corpus_sources.yaml
Copyschema_version: 1
byte_unit: decimal
notes: >
  Every `revision.commit` is RESOLVE_AT_ACQUISITION and MUST be written to
  locks/source_lock.json. `revision.ref` is a TARGET; dry_run verifies existence
  and FAILS CLOSED on mismatch. ref_pattern defines the only acceptable
  substitutions, which must be recorded as a deviation.

defaults:
  license_policy: permissive_allowlist_v1
  protected_eval_policy: ngram_13_decontaminate_and_drop
  revision: {policy: pin_and_freeze, commit: RESOLVE_AT_ACQUISITION}
  global_excludes:
    - '**/node_modules/**'
    - '**/vendor/**'
    - '**/third_party/**'
    - '**/*.min.js'
    - '**/*.min.css'
    - '**/*.map'
    - '**/dist/**'
    - '**/build/**'
    - '**/*.pb.go'
    - '**/*_pb2.py'
    - '**/*.generated.*'
    - '**/testdata/**'
    - '**/fixtures/**'
    - '**/*.lock'
    - '**/*.svg'
    - '**/*.png'
    - '**/*.jpg'
    - '**/*.bin'
    - '**/*.wasm'

sources:

  - source_id: S01_anchor_cpython
    canonical_url: https://github.com/python/cpython
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v3.12.7', ref_pattern: '^v3\.12\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 150000000
    target_filtered_bytes: 95000000
    target_admitted_bytes: 70000000
    include_paths: ['Lib/', 'Modules/', 'Objects/', 'Python/', 'Parser/', 'Include/', 'Tools/']
    exclude_paths: ['Lib/test/', 'Lib/**/tests/', 'Modules/_decimal/libmpdec/literature/', 'Lib/lib2to3/tests/']
    license_policy: {expected_spdx: ['PSF-2.0', 'Python-2.0'], tier: allow}
    languages: {python: 0.68, c: 0.30, other: 0.02}
    corpus_role: reference_stdlib_python_and_c
    lm_training_value: {score: 5, rationale: 'canonical idiomatic Python + CPython C API; high docstring density'}
    protected_eval_policy: ngram_13_decontaminate_and_drop
    fallback_source: S03_anchor_micropython_expand

  - source_id: S02_pypi_top_permissive
    canonical_url: https://pypi.org/simple/
    acquisition_mode: registry_sdist_download
    revision:
      ranking_snapshot: 'https://hugovk.github.io/top-pypi-packages/top-pypi-packages.min.json'
      ranking_snapshot_date: RESOLVE_AT_ACQUISITION
      package_version_list: RESOLVE_AT_ACQUISITION   # frozen name@version+sha256 set -> lock
      policy: pin_and_freeze
    selection:
      candidate_count: 8000
      admit_target_packages: 5500
      prefer: sdist_over_wheel
      require_license_classifier_or_license_file: true
      max_bytes_per_package: 12000000
    target_raw_bytes: 2800000000
    target_filtered_bytes: 830000000
    target_admitted_bytes: 455000000
    include_paths: ['**/*.py', '**/*.pyi', '**/*.pyx', '**/*.c', '**/*.h', '**/*.md', '**/*.rst']
    exclude_paths: ['**/test/**', '**/tests/**', '**/_vendor/**', '**/site-packages/**', '**/*.egg-info/**']
    license_policy: {tier: allow, resolve: 'classifier + LICENSE + per-file SPDX', fail_closed: true}
    languages: {python: 0.90, c: 0.05, markdown_rst: 0.05}
    corpus_role: bulk_python_ecosystem
    lm_training_value: {score: 4, rationale: 'broad real-world API surface, wide domain coverage; noisier than anchors'}
    protected_eval_policy: ngram_13_decontaminate_and_drop
    denylist_overlay: [swe_bench_repo_set, anchor_shadow_denylist]
    fallback_source: S19_pedagogical_algorithms_expand

  - source_id: S03_anchor_node_core
    canonical_url: https://github.com/nodejs/node
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v20.17.0', ref_pattern: '^v20\.\d+\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 100000000
    target_filtered_bytes: 62000000
    target_admitted_bytes: 45000000
    include_paths: ['lib/', 'src/', 'tools/']
    exclude_paths: ['deps/', 'test/', 'benchmark/', 'tools/gyp/', 'src/*.gyp*']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {javascript: 0.55, cpp: 0.40, other: 0.05}
    corpus_role: anchor_js_runtime
    lm_training_value: {score: 5, rationale: 'high-quality JS stdlib + C++ binding layer'}
    fallback_source: S25_anchor_js_frameworks_expand

  - source_id: S04_npm_top_permissive
    canonical_url: https://registry.npmjs.org/
    acquisition_mode: registry_tarball_download
    revision:
      ranking_source: 'npm downloads last-month, top 12000'
      ranking_snapshot_date: RESOLVE_AT_ACQUISITION
      package_version_list: RESOLVE_AT_ACQUISITION
      policy: pin_and_freeze
    selection:
      admit_target_packages: 7000
      require_source_bearing: true          # drop bundle-only packages
      reject_if_minified_byte_ratio_gt: 0.40
      max_bytes_per_package: 6000000
    target_raw_bytes: 2750000000
    target_filtered_bytes: 600000000
    target_admitted_bytes: 300000000
    include_paths: ['**/*.js', '**/*.mjs', '**/*.cjs', '**/*.ts', '**/*.tsx', '**/*.jsx', '**/*.md']
    exclude_paths: ['**/dist/**', '**/umd/**', '**/esm/**', '**/lib/**/*.min.*', '**/*.d.ts.map', '**/bundle*.js']
    license_policy: {tier: allow, resolve: 'package.json license + LICENSE + header', fail_closed: true}
    languages: {javascript: 0.62, typescript: 0.33, markdown: 0.05}
    corpus_role: bulk_web_ecosystem
    lm_training_value: {score: 3, rationale: 'largest JS/TS diversity but highest generated/vendor pollution; strict filters mandatory'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S25_anchor_js_frameworks_expand

  - source_id: S05_anchor_typescript_compiler
    canonical_url: https://github.com/microsoft/TypeScript
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v5.5.4', ref_pattern: '^v5\.\d+\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 90000000
    target_filtered_bytes: 48000000
    target_admitted_bytes: 35000000
    include_paths: ['src/']
    exclude_paths: ['tests/', 'src/testRunner/', 'src/lib/*.generated.d.ts']
    license_policy: {expected_spdx: ['Apache-2.0'], tier: allow}
    languages: {typescript: 0.98, other: 0.02}
    corpus_role: anchor_typed_language
    lm_training_value: {score: 5, rationale: 'large coherent typed codebase, excellent long-range structure'}
    fallback_source: S04_npm_top_permissive

  - source_id: S06_anchor_go_stdlib
    canonical_url: https://github.com/golang/go
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/go1.22.6', ref_pattern: '^go1\.22\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 380000000
    target_filtered_bytes: 205000000
    target_admitted_bytes: 150000000
    include_paths: ['src/']
    exclude_paths: ['src/cmd/compile/internal/ssa/rewrite*.go', 'src/**/testdata/', 'test/', 'api/', 'src/cmd/vendor/']
    license_policy: {expected_spdx: ['BSD-3-Clause'], tier: allow}
    languages: {go: 0.96, assembly: 0.03, other: 0.01}
    corpus_role: anchor_go_stdlib
    lm_training_value: {score: 5, rationale: 'uniform style, dense doc comments, table-driven tests'}
    dominance_note: '5.6% of admitted; at repo cap boundary (6.0%)'
    fallback_source: S07_go_proxy_top_permissive

  - source_id: S07_go_proxy_top_permissive
    canonical_url: https://proxy.golang.org/
    acquisition_mode: registry_module_zip_download
    revision: {module_version_list: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    selection: {admit_target_modules: 2500, max_bytes_per_module: 5000000}
    target_raw_bytes: 520000000
    target_filtered_bytes: 155000000
    target_admitted_bytes: 90000000
    include_paths: ['**/*.go']
    exclude_paths: ['**/vendor/**', '**/*_generated.go', '**/mock_*.go', '**/testdata/**']
    license_policy: {tier: allow, resolve: 'LICENSE + go.mod origin + header', fail_closed: true}
    languages: {go: 1.00}
    corpus_role: bulk_go_ecosystem
    lm_training_value: {score: 4, rationale: 'idiomatic application-level Go complementing stdlib'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S06_anchor_go_stdlib_expand

  - source_id: S08_anchor_rust
    canonical_url: https://github.com/rust-lang/rust
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/1.80.1', ref_pattern: '^1\.\d+\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 240000000
    target_filtered_bytes: 125000000
    target_admitted_bytes: 90000000
    include_paths: ['library/', 'compiler/', 'src/tools/clippy/', 'src/tools/rustfmt/']
    exclude_paths: ['src/llvm-project/', 'tests/', 'src/doc/', '**/tests/']
    license_policy: {expected_spdx: ['MIT', 'Apache-2.0'], tier: allow, dual_license_ok: true}
    languages: {rust: 0.99, other: 0.01}
    corpus_role: anchor_systems_rust
    lm_training_value: {score: 5, rationale: 'dense trait/generic/lifetime structure; strong for typed reasoning'}
    fallback_source: S09_crates_io_top_permissive

  - source_id: S09_crates_io_top_permissive
    canonical_url: https://static.crates.io/crates/
    acquisition_mode: registry_crate_download
    revision: {crate_version_list: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    selection: {admit_target_crates: 3000, max_bytes_per_crate: 4000000}
    target_raw_bytes: 640000000
    target_filtered_bytes: 205000000
    target_admitted_bytes: 120000000
    include_paths: ['**/*.rs', '**/*.toml', '**/*.md']
    exclude_paths: ['**/tests/**', '**/benches/**', '**/*_generated.rs', '**/bindings.rs']
    license_policy: {tier: allow, resolve: 'Cargo.toml license field + LICENSE-*', fail_closed: true}
    languages: {rust: 0.93, toml: 0.04, markdown: 0.03}
    corpus_role: bulk_rust_ecosystem
    lm_training_value: {score: 4, rationale: 'application Rust, macro usage, error handling idioms'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S08_anchor_rust_expand

  - source_id: S10_maven_central_sources
    canonical_url: https://repo1.maven.org/maven2/
    acquisition_mode: registry_sources_jar_download
    revision: {gav_list: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    selection:
      admit_target_artifacts: 3500
      require_classifier: sources
      require_pom_license_in_allowlist: true
      max_bytes_per_artifact: 8000000
    target_raw_bytes: 870000000
    target_filtered_bytes: 260000000
    target_admitted_bytes: 150000000
    include_paths: ['**/*.java', '**/*.kt', '**/*.scala']
    exclude_paths: ['**/generated/**', '**/*Generated*.java', '**/antlr/**', '**/jaxb/**', '**/*_jsp.java']
    license_policy: {tier: allow, resolve: 'pom.xml <licenses> + META-INF/LICENSE + header', fail_closed: true}
    languages: {java: 0.86, kotlin: 0.09, scala: 0.05}
    corpus_role: bulk_jvm_ecosystem
    lm_training_value: {score: 4, rationale: 'verbose typed OO code; strong signal for long-context structure'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S11_anchor_jvm_frameworks_expand

  - source_id: S11_anchor_jvm_frameworks
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/netty/netty', ref: 'refs/tags/netty-4.1.112.Final', include: ['*/src/main/java/']}
      - {url: 'https://github.com/apache/commons-lang', ref: 'refs/tags/rel/commons-lang-3.15.0', include: ['src/main/java/']}
      - {url: 'https://github.com/apache/commons-io', ref: 'refs/tags/rel/commons-io-2.16.1', include: ['src/main/java/']}
      - {url: 'https://github.com/spring-projects/spring-framework', ref: 'refs/tags/v6.1.12', include: ['*/src/main/java/']}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 170000000
    target_filtered_bytes: 85000000
    target_admitted_bytes: 60000000
    include_paths: ['**/src/main/java/**']
    exclude_paths: ['**/src/test/**', '**/generated/**']
    license_policy: {expected_spdx: ['Apache-2.0'], tier: allow}
    languages: {java: 1.00}
    corpus_role: anchor_jvm_quality
    lm_training_value: {score: 5, rationale: 'gold-standard Javadoc + design patterns'}
    fallback_source: S10_maven_central_sources

  - source_id: S12_anchor_c_systems
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/postgres/postgres', ref: 'refs/tags/REL_16_4', include: ['src/backend/', 'src/include/', 'src/bin/', 'src/test/regress/sql/']}
      - {url: 'https://github.com/curl/curl', ref: 'refs/tags/curl-8_9_1', include: ['lib/', 'src/', 'include/']}
      - {url: 'https://github.com/sqlite/sqlite', ref: 'refs/tags/version-3.46.1', include: ['src/'], exclude: ['**/sqlite3.c']}
      - {url: 'https://github.com/facebook/zstd', ref: 'refs/tags/v1.5.6', include: ['lib/', 'programs/']}
      - {url: 'https://github.com/libuv/libuv', ref: 'refs/tags/v1.48.0', include: ['src/', 'include/']}
      - {url: 'https://github.com/openssl/openssl', ref: 'refs/tags/openssl-3.3.2', include: ['crypto/', 'ssl/', 'include/']}
      - {url: 'https://github.com/redis/redis', ref: 'refs/tags/7.2.5', ref_pattern: '^7\.2\.\d+$', include: ['src/'],
         license_guard: 'MUST resolve BSD-3-Clause; 7.4+ is RSALv2/SSPL -> abort_source'}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 420000000
    target_filtered_bytes: 205000000
    target_admitted_bytes: 150000000
    include_paths: ['**/*.c', '**/*.h', '**/*.sql']
    exclude_paths: ['**/*_gen.c', '**/parse.c', '**/*.tab.c', '**/*.yy.c', '**/perl/**']
    license_policy: {expected_spdx: ['PostgreSQL', 'curl', 'blessing', 'BSD-2-Clause', 'BSD-3-Clause', 'MIT', 'Apache-2.0'], tier: allow}
    languages: {c: 0.92, sql: 0.07, other: 0.01}
    corpus_role: anchor_systems_c
    lm_training_value: {score: 5, rationale: 'pointer/memory discipline, protocol + storage engines, SQL channel donor'}
    fallback_source: S13_anchor_cpp_systems

  - source_id: S13_anchor_cpp_systems
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/llvm/llvm-project', ref: 'refs/tags/llvmorg-18.1.8', include: ['llvm/lib/', 'llvm/include/', 'clang/lib/']}
      - {url: 'https://github.com/abseil/abseil-cpp', ref: 'refs/tags/20240722.0', include: ['absl/']}
      - {url: 'https://github.com/protocolbuffers/protobuf', ref: 'refs/tags/v27.3', include: ['src/google/protobuf/'], exclude: ['**/*.pb.cc', '**/*.pb.h']}
      - {url: 'https://github.com/fmtlib/fmt', ref: 'refs/tags/11.0.2', include: ['include/', 'src/']}
      - {url: 'https://github.com/nlohmann/json', ref: 'refs/tags/v3.11.3', include: ['include/'], exclude: ['single_include/']}
      - {url: 'https://github.com/opencv/opencv', ref: 'refs/tags/4.10.0', include: ['modules/*/src/', 'modules/*/include/']}
      - {url: 'https://github.com/godotengine/godot', ref: 'refs/tags/4.3-stable', include: ['core/', 'scene/', 'servers/']}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 560000000
    target_filtered_bytes: 275000000
    target_admitted_bytes: 200000000
    include_paths: ['**/*.cc', '**/*.cpp', '**/*.cxx', '**/*.hpp', '**/*.h', '**/*.inc']
    exclude_paths: ['**/*.def', '**/*Gen.inc', '**/test/**', '**/tests/**', '**/thirdparty/**', '**/3rdparty/**']
    license_policy: {expected_spdx: ['Apache-2.0', 'Apache-2.0 WITH LLVM-exception', 'MIT', 'BSD-3-Clause'], tier: allow}
    languages: {cpp: 0.98, other: 0.02}
    corpus_role: anchor_systems_cpp
    lm_training_value: {score: 4, rationale: 'templates, compiler IR, game/vision domains; watch generated .inc'}
    dominance_note: 'cap llvm-project share at 70000000 admitted bytes'
    fallback_source: S12_anchor_c_systems

  - source_id: S14_anchor_dotnet_runtime
    canonical_url: https://github.com/dotnet/runtime
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v8.0.8', ref_pattern: '^v8\.0\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 150000000
    target_filtered_bytes: 70000000
    target_admitted_bytes: 50000000
    include_paths: ['src/libraries/*/src/']
    exclude_paths: ['**/tests/**', '**/*.Generated.cs', '**/ref/**', '**/Interop.*.cs']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {csharp: 0.99, other: 0.01}
    corpus_role: anchor_csharp
    lm_training_value: {score: 4, rationale: 'only substantial C# source; async/LINQ idioms'}
    fallback_source: S10_maven_central_sources

  - source_id: S15_rubygems_top_permissive
    canonical_url: https://rubygems.org/downloads/
    acquisition_mode: registry_gem_download
    revision: {gem_version_list: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    selection: {admit_target_gems: 2000, max_bytes_per_gem: 3000000}
    target_raw_bytes: 330000000
    target_filtered_bytes: 95000000
    target_admitted_bytes: 55000000
    include_paths: ['**/*.rb', '**/*.rake']
    exclude_paths: ['**/spec/**', '**/test/**', '**/vendor/**']
    license_policy: {tier: allow, resolve: 'gemspec license + LICENSE', fail_closed: true}
    languages: {ruby: 1.00}
    corpus_role: bulk_ruby_ecosystem
    lm_training_value: {score: 3, rationale: 'dynamic/metaprogramming idioms; adds syntactic diversity'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S16_anchor_rails

  - source_id: S16_anchor_rails
    canonical_url: https://github.com/rails/rails
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v7.1.3.4', ref_pattern: '^v7\.1\.\d+(\.\d+)?$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 95000000
    target_filtered_bytes: 48000000
    target_admitted_bytes: 35000000
    include_paths: ['*/lib/']
    exclude_paths: ['*/test/', 'guides/']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {ruby: 1.00}
    corpus_role: anchor_ruby
    lm_training_value: {score: 4, rationale: 'coherent large-scale Ruby framework'}
    fallback_source: S15_rubygems_top_permissive

  - source_id: S17_packagist_top_permissive
    canonical_url: https://repo.packagist.org/
    acquisition_mode: registry_dist_zip_download
    revision: {package_version_list: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    selection: {admit_target_packages: 2500, max_bytes_per_package: 5000000}
    target_raw_bytes: 570000000
    target_filtered_bytes: 160000000
    target_admitted_bytes: 90000000
    include_paths: ['**/*.php']
    exclude_paths: ['**/Tests/**', '**/tests/**', '**/vendor/**', '**/*.blade.php']
    license_policy: {tier: allow, resolve: 'composer.json license + LICENSE', fail_closed: true}
    languages: {php: 1.00}
    corpus_role: bulk_php_ecosystem
    lm_training_value: {score: 3, rationale: 'Symfony/Laravel component ecosystem; strong interface/DI patterns'}
    denylist_overlay: [anchor_shadow_denylist]
    fallback_source: S10_maven_central_sources

  - source_id: S18_anchor_neovim
    canonical_url: https://github.com/neovim/neovim
    acquisition_mode: git_sparse_checkout
    revision: {ref: 'refs/tags/v0.10.1', ref_pattern: '^v0\.\d+\.\d+$', commit: RESOLVE_AT_ACQUISITION}
    target_raw_bytes: 110000000
    target_filtered_bytes: 55000000
    target_admitted_bytes: 40000000
    include_paths: ['runtime/lua/', 'src/nvim/']
    exclude_paths: ['test/', 'src/nvim/auto/', '**/*.generated.*']
    license_policy: {expected_spdx: ['Apache-2.0', 'Vim'], tier: allow, note: 'Vim-licensed files -> review_tier, default drop'}
    languages: {lua: 0.55, c: 0.45}
    corpus_role: anchor_lua
    lm_training_value: {score: 4, rationale: 'only substantial Lua source; C/Lua FFI boundary'}
    fallback_source: S12_anchor_c_systems

  - source_id: S19_pedagogical_algorithms
    canonical_url: https://github.com/TheAlgorithms
    acquisition_mode: git_clone_bundle
    repos: ['Python', 'Java', 'C-Plus-Plus', 'JavaScript', 'Go', 'Rust', 'C', 'C-Sharp', 'Ruby', 'PHP']
    revision: {ref: 'refs/heads/master', commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 75000000
    target_filtered_bytes: 52000000
    target_admitted_bytes: 35000000
    include_paths: ['**/*']
    exclude_paths: ['**/*.md', '.github/']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {python: 0.20, java: 0.14, cpp: 0.14, javascript: 0.12, go: 0.10, rust: 0.10, c: 0.08, csharp: 0.06, ruby: 0.03, php: 0.03}
    corpus_role: pedagogical_short_function
    lm_training_value: {score: 4, rationale: 'short self-contained functions with docstrings; disproportionately useful at 40M scale'}
    protected_eval_policy: ngram_13_decontaminate_and_drop_strict   # HumanEval/MBPP overlap risk
    fallback_source: none_required

  - source_id: S20_pedagogical_exercism
    canonical_url: https://github.com/exercism
    acquisition_mode: git_sparse_checkout_bundle
    status: CONDITIONAL
    condition: >
      Admit ONLY if the Aider-polyglot exercise-slug denylist (225 exercises across
      cpp/go/java/javascript/python/rust) and any other Exercism-derived benchmark
      slug list resolve successfully in dry_run. Otherwise DROP and reallocate.
    repos: ['python', 'javascript', 'rust', 'go', 'java', 'ruby', 'php', 'csharp', 'cpp']
    revision: {ref: 'refs/heads/main', commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 95000000
    target_filtered_bytes: 60000000
    target_admitted_bytes: 40000000
    include_paths: ['exercises/practice/*/.meta/', 'exercises/practice/*/*.{py,js,rs,go,java,rb,php,cs,cpp}']
    exclude_paths: ['**/{aider_polyglot_slugs}/**']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {python: 0.15, javascript: 0.13, rust: 0.13, go: 0.13, java: 0.13, ruby: 0.11, php: 0.08, csharp: 0.08, cpp: 0.06}
    corpus_role: pedagogical_parallel_multilingual
    lm_training_value: {score: 4, rationale: 'same task across languages -> cross-lingual transfer'}
    protected_eval_policy: drop_source_if_denylist_unresolvable
    fallback_source: 'reallocate: S19 +15000000, S02 +25000000'

  - source_id: S21_channel_docs_markdown
    canonical_url: derived
    acquisition_mode: derived_channel_extraction
    derives_from: [S01, S02, S03, S05, S06, S08, S09, S10, S11, S12, S13, S14, S16, S18, S24, S25, S26]
    revision: {policy: inherits_parent_locks}
    target_raw_bytes: 0
    target_filtered_bytes: 250000000
    target_admitted_bytes: 180000000
    include_paths: ['**/*.md', '**/*.rst', '**/docs/**', '**/README*']
    exclude_paths: ['**/CHANGELOG*', '**/AUTHORS*', '**/*.min.md', '**/i18n/**', '**/translations/**']
    license_policy: {tier: allow, inherits: parent, note: 'CC-BY-SA / CC-BY-NC docs are DENIED even if code is permissive'}
    languages: {markdown: 0.80, rst: 0.20}
    corpus_role: natural_language_code_bridge
    lm_training_value: {score: 5, rationale: 'NL<->code grounding; critical for instruction-followability at small scale'}
    fallback_source: none_required

  - source_id: S22_channel_shell_build_ci
    canonical_url: derived
    acquisition_mode: derived_channel_extraction
    derives_from: [S01, S03, S06, S08, S11, S12, S13, S14, S16, S18, S25, S26]
    revision: {policy: inherits_parent_locks}
    target_raw_bytes: 0
    target_filtered_bytes: 110000000
    target_admitted_bytes: 70000000
    include_paths: ['**/*.sh', '**/*.bash', '**/Makefile', '**/*.mk', '**/CMakeLists.txt', '**/*.cmake', '**/Dockerfile*', '.github/workflows/*.yml']
    exclude_paths: ['**/configure', '**/config.guess', '**/config.sub', '**/libtool', '**/*.m4']
    license_policy: {tier: allow, inherits: parent}
    languages: {shell: 0.45, make: 0.25, cmake: 0.15, dockerfile: 0.07, yaml_ci: 0.08}
    corpus_role: toolchain_and_ops
    lm_training_value: {score: 3, rationale: 'shell/build competence; must exclude autotools-generated blobs'}
    fallback_source: none_required

  - source_id: S23_channel_sql
    canonical_url: derived
    acquisition_mode: derived_channel_extraction
    derives_from: [S02, S12, S10, S17]
    revision: {policy: inherits_parent_locks}
    target_raw_bytes: 0
    target_filtered_bytes: 70000000
    target_admitted_bytes: 50000000
    include_paths: ['**/*.sql', '**/migrations/**/*.py', '**/*Migration*.php']
    exclude_paths: ['**/*dump*.sql', '**/seed_data*.sql']
    license_policy: {tier: allow, inherits: parent}
    languages: {sql: 0.85, migration_dsl: 0.15}
    corpus_role: data_layer
    lm_training_value: {score: 3, rationale: 'schema/DDL/query competence, otherwise absent'}
    fallback_source: none_required

  - source_id: S24_tail_kotlin_swift_scala
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/JetBrains/kotlin', ref: 'refs/tags/v2.0.20', include: ['libraries/stdlib/src/', 'compiler/frontend/src/']}
      - {url: 'https://github.com/apple/swift', ref: 'refs/tags/swift-5.10.1-RELEASE', include: ['stdlib/public/core/']}
      - {url: 'https://github.com/scala/scala', ref: 'refs/tags/v2.13.14', include: ['src/library/', 'src/compiler/']}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 115000000
    target_filtered_bytes: 55000000
    target_admitted_bytes: 40000000
    include_paths: ['**/*.kt', '**/*.swift', '**/*.scala']
    exclude_paths: ['**/testData/**', '**/*.generated.kt', '**/gyb_generated/**', '**/*.gyb']
    license_policy: {expected_spdx: ['Apache-2.0', 'Apache-2.0 WITH LLVM-exception'], tier: allow}
    languages: {kotlin: 0.40, swift: 0.30, scala: 0.30}
    corpus_role: typed_language_tail
    lm_training_value: {score: 3, rationale: 'broadens typed-language syntax coverage cheaply'}
    fallback_source: S10_maven_central_sources

  - source_id: S25_anchor_js_frameworks
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/facebook/react', ref: 'refs/tags/v18.3.1', include: ['packages/*/src/']}
      - {url: 'https://github.com/vuejs/core', ref: 'refs/tags/v3.4.38', include: ['packages/*/src/']}
      - {url: 'https://github.com/sveltejs/svelte', ref: 'refs/tags/v4.2.19', include: ['packages/svelte/src/']}
      - {url: 'https://github.com/expressjs/express', ref: 'refs/tags/4.19.2', include: ['lib/']}
      - {url: 'https://github.com/d3/d3', ref: 'refs/tags/v7.9.0', include: ['src/']}
      - {url: 'https://github.com/lodash/lodash', ref: 'refs/tags/4.17.21', include: ['*.js'], exclude: ['lodash.js', 'dist/']}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 165000000
    target_filtered_bytes: 82000000
    target_admitted_bytes: 60000000
    include_paths: ['**/*.js', '**/*.ts', '**/*.jsx', '**/*.tsx']
    exclude_paths: ['**/__tests__/**', '**/dist/**', '**/*.min.js']
    license_policy: {expected_spdx: ['MIT'], tier: allow}
    languages: {javascript: 0.55, typescript: 0.45}
    corpus_role: anchor_web_frameworks
    lm_training_value: {score: 5, rationale: 'highest-quality JS/TS available; counterweight to noisy npm bulk'}
    fallback_source: S04_npm_top_permissive

  - source_id: S26_tail_functional
    canonical_url: multi
    acquisition_mode: git_sparse_checkout_bundle
    repos:
      - {url: 'https://github.com/elixir-lang/elixir', ref: 'refs/tags/v1.17.2', include: ['lib/*/lib/']}
      - {url: 'https://github.com/ghc/ghc', ref: 'refs/tags/ghc-9.6.6-release', include: ['libraries/base/', 'compiler/GHC/']}
      - {url: 'https://github.com/erlang/otp', ref: 'refs/tags/OTP-27.0.1', include: ['lib/stdlib/src/', 'lib/kernel/src/']}
    revision: {commit_per_repo: RESOLVE_AT_ACQUISITION, policy: pin_and_freeze}
    target_raw_bytes: 115000000
    target_filtered_bytes: 55000000
    target_admitted_bytes: 40000000
    include_paths: ['**/*.ex', '**/*.exs', '**/*.hs', '**/*.erl', '**/*.hrl']
    exclude_paths: ['**/test/**', '**/*.hs-boot']
    license_policy: {expected_spdx: ['Apache-2.0', 'BSD-3-Clause'], tier: allow}
    languages: {elixir: 0.35, haskell: 0.35, erlang: 0.30}
    corpus_role: functional_paradigm_tail
    lm_training_value: {score: 3, rationale: 'paradigm diversity; pattern matching and immutability idioms'}
    fallback_source: S24_tail_kotlin_swift_scala

totals:
  raw_fetch_bytes: 11510000000
  filtered_bytes: 4312000000
  admitted_bytes: 2700000000
  check: 'sum(target_admitted_bytes) MUST equal 2700000000 exactly; validator aborts otherwise'
Copy
configs/code_corpus_license_policy.yaml
Copyschema_version: 1
policy_id: permissive_allowlist_v1
disclaimer: 'Engineering policy, not legal advice. Legal review required before release.'

allow_spdx:
  - MIT
  - MIT-0
  - Apache-2.0
  - 'Apache-2.0 WITH LLVM-exception'
  - BSD-2-Clause
  - BSD-3-Clause
  - BSD-3-Clause-Clear
  - ISC
  - 0BSD
  - Unlicense
  - CC0-1.0
  - Zlib
  - BSL-1.0
  - NCSA
  - PostgreSQL
  - PSF-2.0
  - Python-2.0
  - curl
  - blessing
  - Ruby
  - Artistic-2.0

review_tier_default_deny:
  - MPL-2.0
  - EPL-2.0
  - EPL-1.0
  - CDDL-1.1
  - Vim
  - SSH-OpenSSH
  - 'LicenseRef-*'

deny_spdx:
  - 'GPL-*'
  - 'AGPL-*'
  - 'LGPL-*'
  - SSPL-1.0
  - BUSL-1.1
  - Elastic-2.0
  - 'RSAL-*'
  - 'CC-BY-SA-*'
  - 'CC-BY-NC-*'
  - 'CC-BY-ND-*'
  - Commons-Clause
  - JSON            # 'shall be used for Good, not Evil'
  - NOASSERTION
  - UNKNOWN

resolution:
  order: [per_file_spdx_header, nearest_ancestor_license_file, package_metadata, repo_root_license]
  conflict_rule: per_file_header_wins
  dual_license_rule: admit_if_any_branch_in_allow_spdx
  min_confidence: 0.90
  detectors: [scancode-toolkit, askalono, spdx-header-regex]
  require_two_agreeing_detectors_for: [review_tier_default_deny]
  unknown_action: quarantine_and_drop        # FAIL CLOSED
  vendored_subtree_rule: 'resolve independently via nearest-ancestor LICENSE; never inherit repo root across a vendored boundary'

attribution:
  preserve_notice_files: true
  emit_attribution_manifest: 'C:\code-corpus\reports\ATTRIBUTION.jsonl'
  per_file_fields: [source_id, artifact_id, relpath, license_spdx, copyright_holders, license_evidence]
  apache_notice_aggregation: true

gates:
  min_admitted_license_resolution_rate: 0.97
  max_unknown_license_bytes_fraction_of_filtered: 0.03
  max_review_tier_admitted_bytes_fraction: 0.00
Copy
configs/code_corpus_protected_eval.yaml
Copyschema_version: 1
policy_id: protected_eval_v1
stance: fail_closed

protected_benchmarks:
  code_generation:
    - HumanEval
    - HumanEval-X
    - HumanEval+ (EvalPlus)
    - MBPP
    - MBPP+ (EvalPlus)
    - MultiPL-E
    - BigCodeBench
    - ClassEval
    - CRUXEval
    - LiveCodeBench
    - CodeContests
    - APPS
    - DS-1000
  repo_level:
    - SWE-bench (Full)
    - SWE-bench Verified
    - SWE-bench Lite
    - SWE-bench Multimodal
    - SWE-bench Multilingual
    - SWE-Gym
    - SWE-bench-extra
    - RepoBench
    - LCC (Long Code Completion)
    - Aider polyglot benchmark
  retrieval_and_nl:
    - CodeSearchNet (test split)
    - CodeXGLUE (all test splits)
    - CoNaLa (test)

repo_denylist_static:        # excluded outright from all sources
  - astropy/astropy
  - django/django
  - matplotlib/matplotlib
  - mwaskom/seaborn
  - pallets/flask
  - psf/requests
  - pydata/xarray
  - pylint-dev/pylint
  - pytest-dev/pytest
  - scikit-learn/scikit-learn
  - sphinx-doc/sphinx
  - sympy/sympy
  - openai/human-eval
  - evalplus/evalplus
  - google-research/google-research/mbpp
  - hendrycks/apps
  - bigcode-project/bigcodebench
  - princeton-nlp/SWE-bench
  - Aider-AI/aider

repo_denylist_dynamic:
  resolve_at: dry_run
  method: 'read repo field from each protected repo-level dataset; union with static list'
  on_resolution_failure: abort_run          # FAIL CLOSED
  emit: 'C:\code-corpus\locks\protected_eval_denylist.resolved.json'

package_denylist_patterns:
  - 'leetcode*'
  - '*leetcode*'
  - 'human-eval*'
  - 'humaneval*'
  - 'mbpp*'
  - 'swe-bench*'
  - 'codecontests*'
  - 'advent-of-code*'      # heavy CodeContests/APPS-style overlap

exercism_guard:
  applies_to: S20_pedagogical_exercism
  denylist_source: 'Aider polyglot exercise slug list (225 exercises)'
  resolve_at: dry_run
  on_resolution_failure: drop_source_and_reallocate

ngram_decontamination:
  enabled: true
  normalization:
    - strip_comments: false          # comments are part of eval prompts; keep
    - collapse_whitespace: true
    - lowercase: false
    - strip_string_literals: false
    - normalize_line_endings: true
  granularity: token_13gram
  tokenizer: whitespace_and_punct
  index_side: protected_eval_texts   # prompts + canonical solutions + tests
  match_rule: 'any single 13-gram hit in a candidate file -> file dropped'
  additionally_drop_file_if:
    - 'longest_common_substring_chars >= 200'
    - 'minhash_jaccard_vs_any_eval_doc >= 0.50'
  action: quarantine_and_drop
  quarantine_path: 'D:\corpus\quarantine\contamination'
  report: 'C:\code-corpus\reports\decontamination_report.json'

gates:
  admitted_contamination_hits_allowed: 0
  expected_quarantine_rate_upper_bound: 0.005    # >0.5% of files -> investigate source
  post_full_run_reverification: required
Copy
configs/code_corpus_pilot_1gb.yaml
Copyschema_version: 1
pilot_id: pilot_1gb_v1
purpose: 'Calibrate raw->admitted yields and validate all gates BEFORE full acquisition.'
do_not_run_full_acquisition_until: PASS

sampling:
  raw_fetch_budget_bytes: 1000000000
  strategy: stratified_proportional_to_target_raw
  min_bytes_per_source: 8000000
  registry_sources: 'sample N packages by deterministic hash(package_name) % k, seed 20260810'
  git_sources: 'sparse-checkout a deterministic path subset covering >=3 top-level dirs'
  derived_channels: 'extracted from the pilot parents only'
  all_26_sources_must_be_represented: true

predicted_outputs:
  filtered_bytes_expected: 375000000
  admitted_bytes_expected: 235000000
  admitted_bytes_acceptance_band: [176000000, 306000000]

gates:

  G1_license_yield:
    metric: 'permissive_resolved_bytes / filtered_bytes'
    pass: '>= 0.90'
    warn: '0.85 - 0.90'
    fail: '< 0.85'
    hard: true
    secondary:
      unknown_license_bytes_fraction: {pass: '<= 0.03', fail: '> 0.06'}
      license_detector_disagreement_rate: {pass: '<= 0.05'}

  G2_usable_yield:
    metric_global: 'admitted_bytes / raw_bytes'
    pass: '>= 0.18'
    warn: '0.15 - 0.18'
    fail: '< 0.15'
    hard: true
    metric_per_source: 'admitted/raw >= 0.5 * planned_ratio'
    per_source_fail_action: 'mark source DEGRADED; activate fallback_source; re-plan budgets'

  G3_generated_vendor_rate:
    metric: 'generated_or_vendored_bytes / admitted_bytes'
    detectors: [path_heuristics, do_not_edit_marker, mean_line_length_gt_300, minification_ratio, low_comment_high_entropy]
    pass: '<= 0.015'
    warn: '0.015 - 0.030'
    fail: '> 0.030'
    hard: true

  G4_duplication:
    exact_duplicate_rate_post_dedup: {pass: '<= 0.005', fail: '> 0.010'}
    near_duplicate_residual_rate:
      definition: 'MinHash Jaccard >= 0.80 on 5-grams, 128 perms, LSH bands=16'
      pass: '<= 0.03'
      fail: '> 0.06'
    cross_source_overlap_report: required
    anchor_shadow_leakage: {pass: '== 0', fail: '> 0', hard: true}

  G5_contamination:
    admitted_13gram_hits_against_protected_eval: {pass: '== 0', fail: '> 0', hard: true}
    quarantine_rate: {pass: '<= 0.005', warn: '0.005 - 0.02', fail: '> 0.02'}
    denylist_resolution_complete: {pass: 'true', fail: 'false', hard: true}

  G6_language_balance:
    reference: configs/code_corpus_mix_2_7gb.yaml#language_targets
    per_language_relative_deviation: {pass: '<= 0.25', warn: '0.25 - 0.40', fail: '> 0.40 and unfixable by mixer'}
    max_single_language_absolute_share: {pass: '<= 0.30', fail: '> 0.30'}
    hard: true
    dominance:
      max_single_repo_share: {pass: '<= 0.060'}
      max_single_org_share: {pass: '<= 0.12'}
      max_single_source_id_share: {pass: '<= 0.18'}
      max_single_registry_artifact_share: {pass: '<= 0.004'}

  G7_parsing_and_encoding:
    parse_success_rate:
      scope: 'languages with a tree-sitter grammar'
      pass: '>= 0.97'
      warn: '0.95 - 0.97'
      fail: '< 0.95'
      hard: true
    valid_utf8_after_normalization: {pass: '>= 0.995', fail: '< 0.99'}
    mean_file_bytes_sanity: {pass: '400 - 20000'}
    empty_or_trivial_file_rate: {pass: '<= 0.02'}

  G8_admitted_bytes:
    metric: admitted_bytes
    pass: 'within [176000000, 306000000]'
    warn: 'within [141000000, 176000000)'
    fail: '< 141000000'            # 0.60x prediction -> full run cannot reach 2.70 GB
    hard: true
    on_warn: 'recompute full-run budgets; raise raw_fetch_bytes_estimate; re-run G2 per source'

  G9_secrets_and_pii:
    detectors: [gitleaks, detect-secrets, custom_entropy]
    live_credential_classes_found: {pass: '== 0', fail: '> 0', hard: true}
    residual_secret_density_per_10mb: {pass: '<= 1.0'}
    redaction_applied: required

  G10_manual_audit:
    sample_files: 200
    stratified_by: source_id
    reviewer_checks: [license_plausibility, generated_content, contamination_smell, encoding, code_quality]
    pass: '>= 190/200 acceptable'
    hard: false

decision_rule:
  PASS:        'all hard gates PASS and <= 1 soft gate in WARN'
  CONDITIONAL: 'all hard gates PASS and 2-3 soft gates in WARN, each with a written remediation'
  FAIL:        'any hard gate FAIL'
on_fail: 'do not fetch full corpus; revise configs; re-run pilot with new pilot_id'
outputs:
  - 'C:\code-corpus\reports\pilot_1gb_report.json'
  - 'C:\code-corpus\reports\pilot_1gb_yield_calibration.csv'
  - 'C:\code-corpus\locks\pilot_source_lock.json'
Copy
configs/code_corpus_mix_2_7gb.yaml
Copyschema_version: 1
mix_id: code_mix_2_7gb_v1
total_admitted_bytes: 2700000000

language_targets:            # fractions of admitted bytes; tolerance +/-25% relative
  python:        {bytes: 620000000, share: 0.2296}
  javascript:    {bytes: 250000000, share: 0.0926}
  typescript:    {bytes: 180000000, share: 0.0667}
  c:             {bytes: 250000000, share: 0.0926}
  cpp:           {bytes: 210000000, share: 0.0778}
  rust:          {bytes: 200000000, share: 0.0741}
  go:            {bytes: 200000000, share: 0.0741}
  java:          {bytes: 180000000, share: 0.0667}
  markdown_rst:  {bytes: 180000000, share: 0.0667}
  ruby:          {bytes:  90000000, share: 0.0333}
  php:           {bytes:  90000000, share: 0.0333}
  shell_build_ci:{bytes:  70000000, share: 0.0259}
  csharp:        {bytes:  50000000, share: 0.0185}
  sql:           {bytes:  50000000, share: 0.0185}
  lua:           {bytes:  40000000, share: 0.0148}
  kotlin_swift_scala: {bytes: 40000000, share: 0.0148}
  functional_tail:    {bytes: 40000000, share: 0.0148}   # elixir/haskell/erlang
  sum_check: 2700000000

precedence_on_duplicate:
  order: [anchor, registry, pedagogical, derived_channel]
  rule: 'higher precedence copy survives near-dedup; loser recorded in dedup_cluster_id'

mixer:
  method: byte_budget_truncation_with_quality_ranking
  quality_ranking_signals:
    - comment_density
    - docstring_presence
    - identifier_naming_quality
    - parse_ok
    - repo_star_or_download_rank_percentile
    - inverse_near_dup_cluster_size
  downsample_rule: 'if a source over-delivers a language, drop lowest-ranked files first'
  upsample_rule: 'NO upsampling above 1.0 epoch for any source in v1'
  record: 'C:\code-corpus\reports\mix_report.json'

dominance_caps:
  max_single_repo_share: 0.060
  max_single_org_share: 0.120
  max_single_source_id_share: 0.180
  max_single_registry_artifact_share: 0.004
  enforcement: hard_truncate

splits:
  train: 0.98
  validation: 0.02
  split_key: repository_or_package        # repo-disjoint; NEVER file-level random split
  validation_language_stratified: true

sharding:
  format: jsonl.zst
  compression_level: 10
  target_shard_bytes: 268435456
  record_schema: [text, source_id, artifact_id, relpath, language, license_spdx, sha256]
  shuffle: 'two-pass: intra-shard seeded shuffle then cross-shard interleave, seed 20260810'
  output_dir: 'F:\corpus\admitted'
  manifest: 'C:\code-corpus\reports\shard_manifest.json'

training_budget_note:
  est_tokens: 730000000 - 780000000
  model_params: 40000000
  epochs_planned: 1.0
  chinchilla_ratio: '~19x params; do not exceed 1.3 epochs without re-checking dup rate'
Copy
code_corpus_source_lock.schema.json
Copy{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://local/code_corpus_source_lock.schema.json",
  "title": "Code Corpus Source Lock",
  "type": "object",
  "required": ["lock_version", "generated_utc", "package_id", "policy_hashes", "sources", "totals"],
  "additionalProperties": false,
  "properties": {
    "lock_version": { "type": "integer", "const": 1 },
    "generated_utc": { "type": "string", "format": "date-time" },
    "package_id": { "type": "string" },
    "stage": { "enum": ["dry_run", "tiny_smoke", "pilot_1gb", "full_acquisition"] },
    "policy_hashes": {
      "type": "object",
      "required": ["acquisition_yaml_sha256", "sources_yaml_sha256", "license_policy_sha256", "protected_eval_sha256", "mix_yaml_sha256"],
      "additionalProperties": false,
      "properties": {
        "acquisition_yaml_sha256": { "$ref": "#/$defs/sha256" },
        "sources_yaml_sha256": { "$ref": "#/$defs/sha256" },
        "license_policy_sha256": { "$ref": "#/$defs/sha256" },
        "protected_eval_sha256": { "$ref": "#/$defs/sha256" },
        "mix_yaml_sha256": { "$ref": "#/$defs/sha256" }
      }
    },
    "protected_eval_denylist_sha256": { "$ref": "#/$defs/sha256" },
    "sources": {
      "type": "array",
      "minItems": 1,
      "items": { "$ref": "#/$defs/lockedSource" }
    },
    "totals": {
      "type": "object",
      "required": ["raw_bytes", "filtered_bytes", "admitted_bytes"],
      "additionalProperties": false,
      "properties": {
        "raw_bytes": { "type": "integer", "minimum": 0 },
        "filtered_bytes": { "type": "integer", "minimum": 0 },
        "admitted_bytes": { "type": "integer", "minimum": 0 }
      }
    },
    "deviations": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["source_id", "kind", "detail", "approved_by"],
        "properties": {
          "source_id": { "type": "string" },
          "kind": { "enum": ["ref_substitution", "budget_reallocation", "source_dropped", "fallback_activated", "license_review_override"] },
          "detail": { "type": "string" },
          "approved_by": { "type": "string" }
        }
      }
    }
  },
  "$defs": {
    "sha256": { "type": "string", "pattern": "^[a-f0-9]{64}$" },
    "gitSha": { "type": "string", "pattern": "^[a-f0-9]{40}$" },
    "lockedSource": {
      "type": "object",
      "required": ["source_id", "acquisition_mode", "canonical_url", "resolved", "bytes", "license_summary", "status"],
      "additionalProperties": false,
      "properties": {
        "source_id": { "type": "string", "pattern": "^S[0-9]{2}_[a-z0-9_]+$" },
        "canonical_url": { "type": "string" },
        "acquisition_mode": {
          "enum": ["git_sparse_checkout", "git_clone_bundle", "git_sparse_checkout_bundle",
                   "registry_sdist_download", "registry_tarball_download", "registry_crate_download",
                   "registry_module_zip_download", "registry_sources_jar_download",
                   "registry_gem_download", "registry_dist_zip_download", "derived_channel_extraction"]
        },
        "status": { "enum": ["locked", "degraded", "dropped", "fallback_active"] },
        "resolved": {
          "oneOf": [
            {
              "type": "object",
              "title": "git",
              "required": ["kind", "repos"],
              "additionalProperties": false,
              "properties": {
                "kind": { "const": "git" },
                "repos": {
                  "type": "array",
                  "minItems": 1,
                  "items": {
                    "type": "object",
                    "required": ["url", "ref", "commit", "tree_sha256", "resolved_utc"],
                    "additionalProperties": false,
                    "properties": {
                      "url": { "type": "string" },
                      "ref": { "type": "string" },
                      "ref_pattern": { "type": "string" },
                      "commit": { "$ref": "#/$defs/gitSha" },
                      "tree_sha256": { "$ref": "#/$defs/sha256" },
                      "sparse_paths": { "type": "array", "items": { "type": "string" } },
                      "resolved_utc": { "type": "string", "format": "date-time" }
                    }
                  }
                }
              }
            },
            {
              "type": "object",
              "title": "registry",
              "required": ["kind", "ranking_snapshot_utc", "artifacts"],
              "additionalProperties": false,
              "properties": {
                "kind": { "const": "registry" },
                "registry": { "type": "string" },
                "ranking_snapshot_utc": { "type": "string", "format": "date-time" },
                "ranking_snapshot_sha256": { "$ref": "#/$defs/sha256" },
                "artifacts": {
                  "type": "array",
                  "minItems": 1,
                  "items": {
                    "type": "object",
                    "required": ["name", "version", "url", "sha256", "bytes"],
                    "additionalProperties": false,
                    "properties": {
                      "name": { "type": "string" },
                      "version": { "type": "string" },
                      "url": { "type": "string" },
                      "sha256": { "$ref": "#/$defs/sha256" },
                      "bytes": { "type": "integer", "minimum": 0 },
                      "declared_license": { "type": "string" },
                      "yanked": { "type": "boolean", "default": false }
                    }
                  }
                }
              }
            },
            {
              "type": "object",
              "title": "derived",
              "required": ["kind", "derives_from"],
              "additionalProperties": false,
              "properties": {
                "kind": { "const": "derived" },
                "derives_from": { "type": "array", "items": { "type": "string" } }
              }
            }
          ]
        },
        "bytes": {
          "type": "object",
          "required": ["raw", "filtered", "admitted"],
          "additionalProperties": false,
          "properties": {
            "raw": { "type": "integer", "minimum": 0 },
            "filtered": { "type": "integer", "minimum": 0 },
            "admitted": { "type": "integer", "minimum": 0 },
            "target_admitted": { "type": "integer", "minimum": 0 },
            "yield_admitted_over_raw": { "type": "number", "minimum": 0, "maximum": 1 }
          }
        },
        "license_summary": {
          "type": "object",
          "required": ["resolved_rate", "spdx_histogram", "unknown_bytes"],
          "additionalProperties": false,
          "properties": {
            "resolved_rate": { "type": "number", "minimum": 0, "maximum": 1 },
            "spdx_histogram": { "type": "object", "additionalProperties": { "type": "integer" } },
            "unknown_bytes": { "type": "integer", "minimum": 0 },
            "review_tier_bytes": { "type": "integer", "minimum": 0 }
          }
        },
        "contamination_summary": {
          "type": "object",
          "additionalProperties": false,
          "properties": {
            "files_scanned": { "type": "integer" },
            "files_quarantined": { "type": "integer" },
            "admitted_hits": { "type": "integer", "maximum": 0 }
          }
        },
        "storage": {
          "type": "object",
          "additionalProperties": false,
          "properties": {
            "raw_path": { "type": "string", "pattern": "^D:\\\\" },
            "work_path": { "type": "string", "pattern": "^F:\\\\" }
          }
        }
      }
    }
  }
}
Copy
CODE_CORPUS_CODEX_HANDOFF.md
Copy# Code Corpus Acquisition — Codex Handoff (self-contained)

## 0. Mission
Build a **2.70 GB ADMITTED** code corpus for a 40M-parameter LM, using ONLY direct
sources. Stack v2 / Software Heritage are **optional** and are NOT a dependency.
Expected yield: ~11.51 GB fetched -> ~4.31 GB filtered -> 2.70 GB admitted
(~730-780M tokens, ~1.0 epoch at 40M params).

You do NOT need the 59-page catalog. Everything required is in this file plus:
configs/code_corpus_acquisition.yaml, code_corpus_sources.yaml,
code_corpus_license_policy.yaml, code_corpus_protected_eval.yaml,
code_corpus_pilot_1gb.yaml, code_corpus_mix_2_7gb.yaml,
code_corpus_source_lock.schema.json.

## 1. Non-negotiable rules
1. **Do NOT download the full corpus** until the 1 GB pilot returns PASS.
2. Stage order is fixed: `dry-run -> metadata-verify -> tiny-smoke (200 MB) -> pilot (1 GB) -> PASS gate -> full`.
3. **Fail closed**: unknown/low-confidence license -> drop. Protected-eval uncertainty -> drop.
   Unresolvable denylist -> abort run.
4. **Never silently advance a Git revision.** Every ref resolves to a 40-hex SHA written to
   `C:\code-corpus\locks\source_lock.json`. If a locked SHA is unreachable or a ref moved,
   ABORT and require an explicit, recorded deviation entry.
5. Drive discipline:
   - `D:\` bulk/raw/archives/quarantine (immutable after fetch)
   - `F:\` hot working set: extract, filter, MinHash index, staging, admitted shards
   - `C:\` repository only: configs, scripts, schemas, locks, reports. **No bulk data on C:.**
   The runner must assert free space (D: 30 GB, F: 45 GB, C: 2 GB) and refuse bulk writes to C:.

## 2. Source model
26 sources in three classes:
- **Anchors** (`git_sparse_checkout*`): curated high-quality repos, pinned to tags.
- **Registry bulk** (`registry_*_download`): PyPI sdists, npm tarballs, crates.io, Go module
  proxy, Maven `-sources.jar`, RubyGems, Packagist. Immutable, hash-verifiable, license metadata.
  A frozen `name@version+sha256` list is written to the lock; rankings are snapshotted.
- **Derived channels** (S21 docs/markdown, S22 shell/build/CI, S23 SQL): extracted from
  already-fetched parents. `target_raw_bytes: 0`. Do not double-count their raw bytes.

Parent sources' admitted budgets are **code-only**; md/rst/sh/make/cmake/sql bytes flow to the
derived channels instead. Sum of all `target_admitted_bytes` MUST equal exactly 2,700,000,000.
The validator aborts otherwise.

## 3. Pipeline stages (implement in this order)
1. `fetch` — git: `--filter=blob:none --depth 1 --sparse`; registry: HTTP GET artifact.
2. `verify_checksums` — sha256 vs registry metadata / recorded tree hash. Mismatch -> abort source.
3. `extract` — tar/zip/jar/gem into `F:\corpus\work\extract\<source_id>\`. Zip-slip guard,
   symlink guard, max decompression ratio 200:1, max member size 64 MB.
4. `path_filter` — apply global excludes + per-source include/exclude globs.
5. `binary_and_encoding_filter` — drop non-UTF8-recoverable, NUL-containing, >2 MB single files,
   >2000 char max-line files, minified.
6. `license_resolve` — per license policy; order: per-file SPDX header > nearest-ancestor LICENSE
   > package metadata > repo root. Confidence >= 0.90, two detectors for review-tier.
   Unknown -> `D:\corpus\quarantine\license\`.
7. `generated_vendor_detect` — path heuristics + `DO NOT EDIT` / `@generated` markers +
   mean line length > 300 + minification ratio + low-comment/high-entropy.
8. `language_detect` — extension + shebang + tree-sitter confirmation; ambiguous -> drop.
9. `parse_validate` — tree-sitter parse; error-node ratio > 0.05 -> drop.
10. `secret_pii_scan` — gitleaks + detect-secrets + entropy. Live-credential class -> quarantine file.
11. `exact_dedup` — sha256 over normalized content (strip trailing WS, LF endings).
12. `near_dedup` — MinHash, 128 permutations, 5-gram shingles on normalized tokens,
    LSH bands=16 rows=8, threshold Jaccard 0.80. Keep the highest-precedence member
    (anchor > registry > pedagogical > derived). Record `dedup_cluster_id`.
13. `decontaminate` — 13-gram index built from protected-eval prompts + solutions + tests.
    ANY hit -> drop file. Plus LCS >= 200 chars or MinHash >= 0.50 vs any eval doc -> drop.
14. `quality_filter` — drop empty/trivial (<100 bytes of code), autogenerated headers-only,
    duplicate-license-text-only files, files with >60% non-ASCII in identifiers.
15. `channel_extract` — build S21/S22/S23 from the filtered pools of their parents.
16. `mix` — enforce language targets (+/-25% relative), dominance caps, precedence; downsample by
    quality rank. **No upsampling above 1.0 epoch in v1.**
17. `shard` — jsonl.zst, 256 MiB shards, repo-disjoint 98/2 train/val split, seeded two-pass shuffle.

## 4. Determinism
Global seed `20260810`. Registry package selection uses `hash(package_name) % k`, not
random sampling. Sort file lists before sharding. Every stage writes a JSON report to
`C:\code-corpus\reports\`. Re-running with the same lock file must reproduce byte-identical shards.

## 5. Protected-eval handling (highest-risk area)
- Static repo denylist includes the 12 SWE-bench Full repos (django, requests, scikit-learn,
  matplotlib, sympy, flask, pytest, sphinx, pylint, astropy, xarray, seaborn) and the benchmark
  repos themselves. These are excluded from every source, including registry packages.
- Dynamic denylist is resolved at dry-run from the repo-level benchmark datasets
  (SWE-bench Full/Verified/Multimodal/Multilingual, SWE-Gym, SWE-bench-extra) and unioned in.
  Failure to resolve = abort run.
- `S20_pedagogical_exercism` is CONDITIONAL: it may only be admitted if the Aider-polyglot
  225-exercise slug denylist resolves. Otherwise drop S20 and reallocate its 40 MB
  (+15 MB to S19, +25 MB to S02) — this reallocation is pre-approved and must be recorded
  as a `budget_reallocation` deviation.
- Registry package names matching `leetcode*`, `human-eval*`, `mbpp*`, `swe-bench*`,
  `codecontests*`, `advent-of-code*` are denied.

## 6. Known duplication/lineage traps
- `anchor_shadow_denylist`: any registry artifact whose upstream repo is an admitted anchor
  (e.g. npm `typescript`, PyPI `numpy` if numpy were an anchor, Go modules re-exporting stdlib)
  must be excluded. Leakage of an anchor shadow into admitted output is a HARD pilot failure.
- pip vendors requests/urllib3; npm packages bundle deps; Go modules carry `vendor/`;
  LLVM is vendored inside rust-lang/rust (`src/llvm-project` excluded).
- SQLite `sqlite3.c` amalgamation is generated — excluded; only `src/` is used.
- Go `rewrite*.go` (SSA) and protobuf `*.pb.*` are generated — excluded.

## 7. License handling
Allowlist: MIT, MIT-0, Apache-2.0 (+LLVM exception), BSD-2/3-Clause, ISC, 0BSD, Unlicense,
CC0-1.0, Zlib, BSL-1.0, NCSA, PostgreSQL, PSF-2.0/Python-2.0, curl, blessing, Ruby, Artistic-2.0.
Deny: all GPL/AGPL/LGPL, SSPL, BUSL, Elastic, RSAL, CC-BY-SA/NC/ND, Commons-Clause, JSON license,
NOASSERTION/UNKNOWN. MPL-2.0 and EPL are review-tier, **default deny**.
Redis MUST resolve to BSD-3-Clause (pin <= 7.2.x); 7.4+ is RSALv2/SSPL -> abort that source and
use Valkey as fallback. Emit `ATTRIBUTION.jsonl` with per-file license evidence and preserve
NOTICE files (Apache-2.0 s.4 / BSD attribution). This is engineering policy, not legal advice.

## 8. Pilot gate summary (details in configs/code_corpus_pilot_1gb.yaml)
Fetch 1.00 GB raw, stratified, all 26 sources represented, min 8 MB each.
Expect ~375 MB filtered, ~235 MB admitted.
Hard gates: license yield >= 0.90; global admitted/raw >= 0.18; generated/vendor <= 1.5%;
exact dup <= 0.5% and near-dup residual <= 3%; anchor-shadow leakage == 0; contamination hits == 0;
no language > 30% and per-language deviation <= 25% relative; parse success >= 97%;
admitted bytes within [176 MB, 306 MB]; zero live credentials.
PASS = all hard gates pass and <= 1 soft warn. Only PASS unlocks full acquisition.

## 9. Stack v2 / SWH (optional, later)
If access arrives, build a 200 MB probe matched to the same language mix and license policy,
fully re-decontaminated. Add it only if novel-content rate >= 0.60 vs the admitted corpus AND
val-loss improvement >= 0.010 nats at fixed token budget AND contamination hits == 0.
Otherwise archive the probe and do not mix.

## 10. CLI contract to implement
Copy
corpus dry-run --config configs/code_corpus_acquisition.yaml corpus verify-meta --lock locks/source_lock.json corpus smoke --budget-bytes 200000000 corpus pilot --config configs/code_corpus_pilot_1gb.yaml corpus gate --report reports/pilot_1gb_report.json # exits 0 PASS / 1 FAIL corpus fetch-full --lock locks/source_lock.json --require-gate PASS corpus mix --config configs/code_corpus_mix_2_7gb.yaml corpus audit --final

CopyEvery subcommand: `--dry-run`, `--seed`, `--resume`, `--max-parallel`, and writes a JSON report.
`fetch-full` MUST refuse to run without a PASS gate artifact whose policy hashes match the
current configs.

## 11. Failure semantics
| Condition | Action |
|---|---|
| ref not found | abort source, require deviation |
| locked SHA unreachable / ref moved | abort run |
| checksum mismatch | abort source |
| registry artifact yanked | skip, log, continue |
| unknown license | quarantine + drop file |
| contamination hit | quarantine + drop file |
| per-source yield < 0.5x plan | mark DEGRADED, activate fallback, re-plan |
| disk below min free | abort run |
| any hard pilot gate FAIL | do not fetch full corpus |
CODE_CORPUS_ACQUISITION_CHECKLIST.md
Copy# Code Corpus Acquisition Checklist

## Phase 0 — Environment
- [ ] `C:\code-corpus\` repo initialised; configs + schemas committed
- [ ] D: >= 30 GB free, F: >= 45 GB free, C: >= 2 GB free (asserted by runner)
- [ ] Bulk-write-to-C: guard active and unit-tested
- [ ] Tooling installed: git (sparse-checkout, partial clone), zstd, tree-sitter grammars,
      scancode-toolkit, askalono, gitleaks, detect-secrets, datasketch/MinHash
- [ ] Global seed 20260810 wired into every stage

## Phase 1 — Dry run (no bytes fetched)
- [ ] All 26 source entries validate against the sources schema
- [ ] `sum(target_admitted_bytes) == 2,700,000,000` (validator green)
- [ ] Every `revision.ref` verified to exist upstream; mismatches recorded as deviations
- [ ] Registry ranking snapshots pulled and hashed; `name@version` lists frozen
- [ ] Protected-eval dynamic repo denylist RESOLVED and hashed
- [ ] Aider-polyglot Exercism slug list resolved -> S20 admitted or dropped+reallocated
- [ ] `anchor_shadow_denylist` generated from admitted anchor list
- [ ] License policy hash recorded in the lock
- [ ] `source_lock.json` (stage=dry_run) validates against the JSON Schema

## Phase 2 — Metadata verification (no content fetched)
- [ ] HEAD/manifest probes confirm artifact sizes within 2x of `target_raw_bytes`
- [ ] Declared licenses collected for >= 97% of registry artifacts
- [ ] Redis ref resolves to BSD-3-Clause (else switch to Valkey fallback)
- [ ] Yanked/removed artifacts pruned from frozen lists
- [ ] Estimated total raw fetch recomputed and within 11.5 GB +/- 20%

## Phase 3 — Tiny smoke (200 MB raw)
- [ ] All 17 pipeline stages execute end-to-end without exception
- [ ] Extraction guards verified (zip-slip, symlink, 200:1 ratio, 64 MB member)
- [ ] Provenance record emitted for every admitted file (all 15 fields populated)
- [ ] Reproducibility: second run with same lock yields byte-identical shards
- [ ] Quarantine directories populate correctly and are on D:

## Phase 4 — 1 GB pilot
- [ ] Stratified sample drawn; all 26 sources represented; min 8 MB each
- [ ] G1 license yield >= 0.90, unknown <= 3%
- [ ] G2 global admitted/raw >= 0.18; per-source >= 0.5x plan
- [ ] G3 generated/vendor rate <= 1.5%
- [ ] G4 exact dup <= 0.5%, near-dup residual <= 3%, anchor-shadow leakage == 0
- [ ] G5 admitted contamination hits == 0; denylist resolution complete
- [ ] G6 language balance within +/-25% relative; no language > 30%; dominance caps held
- [ ] G7 parse success >= 97%; valid UTF-8 >= 99.5%
- [ ] G8 admitted bytes in [176 MB, 306 MB]
- [ ] G9 zero live credentials; secret density <= 1 / 10 MB
- [ ] G10 manual audit >= 190/200 acceptable
- [ ] Yield calibration CSV produced; full-run budgets re-derived from measured ratios
- [ ] **Gate decision recorded: PASS / CONDITIONAL / FAIL**

## Phase 5 — Full acquisition (only after PASS)
- [ ] Gate artifact policy hashes match current configs
- [ ] Full fetch executed against the locked SHAs / frozen artifact lists
- [ ] No silent revision advance (lock verification on every source)
- [ ] All pilot gates re-evaluated at full scale
- [ ] Decontamination re-verified on the complete admitted set (hits == 0)
- [ ] Cross-source near-dedup run globally, not per-source

## Phase 6 — Mix, shard, audit
- [ ] Mixer enforces language targets and dominance caps; `mix_report.json` written
- [ ] Admitted total == 2,700,000,000 bytes (+/- 0.5%, documented)
- [ ] Repo-disjoint 98/2 train/val split; no package appears in both
- [ ] Shards written to `F:\corpus\admitted`; manifest + sha256 per shard
- [ ] `ATTRIBUTION.jsonl` complete; NOTICE files preserved
- [ ] Final `source_lock.json` (stage=full_acquisition) validates and is committed to C:
- [ ] Token count measured with the real tokenizer (target 730-780M)

## Phase 7 — Optional Stack v2 A/B
- [ ] 200 MB Stack v2 probe built with identical policies
- [ ] Novel-content rate >= 0.60 measured
- [ ] Val-loss delta >= 0.010 nats at fixed token budget
- [ ] Contamination hits == 0
- [ ] Decision recorded: ADD or ARCHIVE

------------- 

# STACK-V2-INDEPENDENT 40M READINESS: CONDITIONAL

Stack v2 / SWH is not a required gate.

The project may proceed to real 40M training only after:

- M1.7 / pre-pilot closure is complete;
- mandatory acquisition/provenance/protected-eval gates pass;
- dry-run and tiny smoke pass;
- the real pilot passes;
- pilot measurements are used to re-plan acquisition;
- 2.70 GB unique physical admitted corpus is built and frozen;
- final dedup/decontamination returns zero protected-eval leakage;
- immutable source/data manifests and digests are frozen;
- real tokenizer count is recorded;
- train/validation split and training-input identity are frozen.

Until those conditions are satisfied, readiness remains **CONDITIONAL**.
