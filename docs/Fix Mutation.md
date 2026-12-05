# Fix Mutation

## Gold Mutation Corpus Recovery and Production Plan

วันที่จัดทำ: 2026-08-25 (Asia/Bangkok)

Workspace code:

`C:\Users\OS\3D Objects\Project Qode\pqode`

พื้นที่ข้อมูลใหม่ที่เสนอ:

`D:\PQode\M2Data\mutation_gold_v2`

เอกสารอ้างอิงหลัก:

- `..\FinalTokenizer\10_COQTOK_V6.md` ส่วน 15–16
- `docs/CLAUDE_HANDOFF_120M_FULL_V7_AUDIT_2026-08-24.md`
- `results/m2_2arm_40m/mutation_supply_audit.json`
- final execution receipts ของ 10 repositories

> เอกสารนี้ครอบคลุม **Mutation Corpus เท่านั้น** ไม่ใช่ PQR V5 1,000 records, code-instruction SFT,
> model pretraining, benchmark หรือ SWE-bench. ห้ามนำหน่วยของชุดเหล่านั้นมาบวกแทนกัน.

> **Status update 2026-08-27:** ผู้ใช้อนุมัติลด deliverable รอบนี้เป็น `PARTIAL_4096` โดยคง gateเดิม:
> V1 canonical2,094 + V2 fresh-container2,002 =4,096 unique execution-admitted pairs. Training records,
> ancestry-disjoint held-out12.55%, QTok-16k loss-masked shardsและ independent final auditสร้างเสร็จแล้ว;
> `error_count=0`, status=`PASS_PARTIAL_4096_MUTATION_QTOK16K_READY`. รายละเอียด/hashesอยู่ §28 ของ
> `docs/CLAUDE_HANDOFF_120M_FULL_V7_AUDIT_2026-08-24.md`. งานนี้ **ไม่** ปิดเป้าหมาย production
> Full-v7 15,000/12,825 ด้านล่างและห้ามเปลี่ยน checkbox Full-v7 เป็นผ่าน.

---

## 1. Executive decision

ผลเดิม 32,497 jobs ถือว่า **execution campaign จบ** แต่ยังไม่ใช่ Gold training corpus:

- static candidates: **32,497**
- classifier/execution-admitted: **2,094**
- training-admitted: **0**
- Full-v7 evidence floor: **12,825 unique training-admitted jobs**

การแก้ต้องทำสี่เรื่องพร้อมกัน:

1. ปิดช่องโหว่ environment ของทุก repo โดยเฉพาะห้า repoที่ได้ศูนย์.
2. แก้ strict temporal 4-Phase และเพิ่ม failure-causality/fingerprint gate.
3. ขยาย deterministic candidate supplyจาก cap20เป็น cap50ประมาณ **65,048 jobs**.
4. แปลง certified executionsเป็น immutable training records/shards หลัง dedup, protected split และ loss-mask audit.

เป้าหมาย production:

- Gold-certified หลัง dedupอย่างน้อย **15,000 unique jobs**.
- แยก held-outอย่างน้อย 10% โดย module/family/ancestry.
- training splitต้องเหลือ **≥12,825 unique training-admitted jobs**.
- ถ้ายอดไม่ถึง ให้เพิ่ม hermetic tests, coverage mapping, mutation sitesหรือ frozen repositories;
  **ห้ามลด Gold gateหรือปั๊มจำนวนด้วย repetition**.

คำตอบว่าแก้แล้วจะได้เยอะขึ้นหรือไม่: **ควรได้เพิ่มเป็นหลักหลายพันจากห้า repoศูนย์** แต่ไม่รับประกันจำนวนจน
preflightผ่าน. ภายใต้ planning yield 30–35%, strict recertification 90% และ conversion 95%, original failures
18,688 jobsจากห้า repoศูนย์มีศักยภาพประมาณ **4,800–5,600 Gold jobs**. เพื่อผ่าน floorอย่างมี bufferยังต้อง
ใช้ candidatesใหม่จาก cap50และปรับ test selectionด้วย dynamic coverage.

---

## 2. Current immutable snapshot

### 2.1 Final main execution results

| Repository | Candidate jobs | Classifier-admitted | Raw admit rate | Original unstable | หมายเหตุ |
|---|---:|---:|---:|---:|---|
| `getmoto_moto` | 4,796 | 1,036 | 21.6% | 1,249 | grouped V2 phase-order blocker |
| `conan-io_conan` | 3,971 | 475 | 12.0% | 2,366 | V1 bulk |
| `pydantic_pydantic` | 1,378 | 383 | 27.8% | 161 | V1 bulk |
| `dask_dask` | 1,950 | 195 | 10.0% | 1,470 | V1 bulk; timeoutสูง |
| `facebookresearch_hydra` | 666 | 5 | 0.8% | 644 | V1 bulk; environmentยังไม่ครบ |
| `bokeh_bokeh` | 3,289 | 0 | 0.0% | 2,957 | metadata failure |
| `iterative_dvc` | 3,268 | 0 | 0.0% | 3,022 | conftest/resource-limit failure |
| `modin-project_modin` | 2,561 | 0 | 0.0% | 2,521 | missing optional dependencies |
| `Project-MONAI_MONAI` | 5,987 | 0 | 0.0% | 5,857 | network/assets/dependency/build failures |
| `pandas-dev_pandas` | 4,631 | 0 | 0.0% | 4,331 | source treeไม่มี compiled extensions |
| **Total** | **32,497** | **2,094** | **6.4%** | **24,578** | `training_admitted=0` |

Decision totals:

| Decision | Count |
|---|---:|
| `ADMIT_ORIGINAL_PASS_MUTANT_FAIL` | 2,094 |
| `REJECT_ORIGINAL_NOT_STABLY_PASSING` | 24,578 |
| `REJECT_MUTANT_SURVIVED` | 3,961 |
| `REJECT_MUTATION_MATERIALIZATION` | 1,521 |
| `REJECT_TIMEOUT` | 172 |
| `REJECT_MUTANT_NONDETERMINISTIC` | 171 |

### 2.2 Artifact roots — ห้ามสรุปว่าทุกอย่างอยู่ grouped rootเดียว

- Hydra/Pydantic:
  `results/m2_2arm_40m/mutation_bulk_v7/`
- Conan/Dask:
  `results/m2_2arm_40m/mutation_bulk_v7_threads1/`
- Bokeh/DVC/Moto/Modin/MONAI/Pandas:
  `results/m2_2arm_40m/mutation_bulk_v7_grouped/`
- candidate supply:
  `results/m2_2arm_40m/mutation_candidate_jobs.jsonl`
- supply audit:
  `results/m2_2arm_40m/mutation_supply_audit.json`
- frozen archives:
  `D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives`

ทั้งสาม result rootsเดิมต้อง freeze read-only. V2 ห้าม overwrite row, receipt, contractหรือ JSONLเดิม.

### 2.3 สิ่งที่ผลเดิมพิสูจน์และยังไม่พิสูจน์

พิสูจน์แล้ว:

- 32,497 unique job IDsและ receipt/output hashesตรงกัน.
- Docker hard-sandbox flagsมี network none, read-only root, dropped capabilitiesและ no-new-privileges.
- V1 bulk admitted 1,058 ใช้ลำดับ temporal phaseถูกต้อง.
- mutantของ admittedทุกตัว exit nonzeroสองรอบตาม classifierเดิม.

ยังไม่พิสูจน์:

- grouped V2 Moto 1,036 ไม่ได้รัน `original_after` หลัง mutantจริง.
- mutant failureสองรอบเป็น failure fingerprintเดียวกัน.
- exit codeทุกชนิดเป็น code/test defect ไม่ใช่ infrastructure/pytest usage/OOM.
- equivalent mutant, patch naturalness, protected-eval leakage และ training loss policy.
- ไม่มี recordใดผ่าน conversion; `training_admitted` ยังเป็นศูนย์.

ดังนั้น V2 จะ **recertifyทั้ง 2,094** ภายใต้ schemaเดียวกัน ไม่ grandfatherผลเก่าโดยอัตโนมัติ.

---

## 3. Normative definition: อะไรจึงเรียกว่า Gold

คำว่า Gold ในแผนนี้หมายถึง jobที่ผ่าน Gate G0–G10 ครบ ไม่ใช่เพียง `pytest != 0`.

### G0 — Frozen identity

- repo archive SHA-256ตรง frozen census.
- commit/archive/source member/source bytes/test membersถูก lock.
- OCI image ID, Dockerfile hash, wheelhouse hash, overlay hashและ full dependency lockอยู่ใน receipt.
- candidate IDคำนวณจาก immutable semantic inputs ไม่ใช่ลำดับไฟล์.

### G1 — One-site materialization

- original source hashตรง archive.
- mutationแก้หนึ่ง semantic siteเท่านั้น.
- originalและmutant parse/compileผ่าน ยกเว้น mutation classที่ตั้งใจทดสอบ import/compile failureและถูก tierแยก.
- diffไม่รวม global reformat, comment lossหรือ unrelated line movement.
- V2ควรใช้ CST/token-preserving edit หรือ stable AST path+source-span hash; ไม่ใช้ line/columnอย่างเดียว.

### G2 — Hermetic baseline preflight

- selected test groupรัน originalผ่าน **3/3** ใน fresh independent containers.
- networkยังเป็น `none`; dependency/assetsต้องอยู่ใน image/offline cacheทั้งหมด.
- output/failureจาก environmentถูกจัดเป็น `ENV_BLOCKED`, ไม่ปน mutation denominator.
- preflight receiptผูก image/test/archive hashesและ median/p95 runtime.

### G3 — Strict temporal 4-Phase per candidate

ลำดับบังคับ:

```text
A  ORIGINAL_BEFORE  -> pass
B  MUTANT_FIRST     -> fail
C  MUTANT_REPEAT    -> fail
D  ORIGINAL_AFTER   -> pass   (ต้องเกิดหลัง C)
```

- certificationห้าม share A/Dข้าม candidates.
- แต่ละ phaseใช้ fresh worktree, fresh temp/cache/homeและ deterministic environment.
- Gold modeแนะนำ fresh containerต่อ phase เพื่อไม่ให้ writable stateร่วมกัน.
- หากใช้ one-container optimization ต้องผ่าน parity testกับ fresh-container referenceอย่างน้อย 200 jobs และ
  แยก mount namespace/tmpfs/cacheครบ; มิฉะนั้นใช้ได้เฉพาะ screen mode.

### G4 — Stable mutant failure fingerprint

B และ C ต้องตรงกันอย่างน้อย:

- pytest outcome class.
- failing/errored test node IDหรือ collection target.
- normalized exception class.
- normalized assertion/error signature.
- mutated module/source member.

ตัดเวลา, memory address, temp pathและrandom IDsก่อน hash. แค่ exit nonzeroเหมือนกันไม่พอ.

### G5 — Accepted evidence class

| Tier | Evidence | Disposition |
|---|---|---|
| `GOLD_TEST_FAILURE` | exit1, test collected, stable assertion/error fingerprint | admitต่อได้ |
| `GOLD_COLLECTION_CAUSAL` | exit2, mutationทำ import/collectionพัง, stackชี้ mutated module, A/Dผ่าน | admit tierแยก |
| `HANG_CANDIDATE` | controlled timeoutซ้ำ, originalเร็วและผ่าน | corpusแยก;ไม่รวม Goldหลักก่อน audit |
| `QUARANTINE_USAGE` | pytest exit4/usage/config error | reject/quarantine |
| `QUARANTINE_SIGNAL` | `-9`, OOM, killed process, empty diagnostic | reject/quarantine |
| `NONDETERMINISTIC` | fingerprint/outcomeไม่ตรง | reject |
| `SURVIVED_OR_EQUIVALENT` | mutantผ่าน | ไม่ใช้เป็น negative repairจนพิสูจน์ semantics |

### G6 — Mutation causality

- B/Cต่างจาก A/Dเพียง one-site mutationและ isolated runtime state.
- A/Dต้องผ่าน test setเดียวกันทุก argument/plugin/config.
- failureต้องหายเมื่อ restore original.
- infra signature blacklistต้องไม่ปรากฏ เช่น missing dependency, DNS, pytest usage, image/build error.
- สำหรับ import/collection failureต้องชี้ causal chainถึง mutated module ไม่ใช่ dependencyภายนอก.

### G7 — Repair target correctness

- targetคือ minimal restorationจาก mutantสู่ original semantic behavior.
- target patch applyได้กับ mutant hashที่ระบุ.
- patched result parse/compileและผ่าน selected testsอย่างน้อย 2/2ใน fresh containers.
- ห้ามใช้ unrelated cleanup/refactorเป็น target.

### G8 — Dedup, split และ leakage protection

- exact dedupบน mutant/original/diff/test/fingerprint hashes.
- near-dedupและancestry clusteringที่ function/module/repo family.
- splitก่อน tokenizeตาม repo/module/problem family; ห้าม random row split.
- scan source, tests, prompts, diffsและtargetsกับ HumanEval(+), MBPP(+), LiveCodeBench,
  SWE-bench Verified, GSM8Kและ protected internal evals.
- protected matchต้อง rejectหรืออยู่ quarantined evidence store ไม่เข้าฝึก.

### G9 — Training record and loss policy

- broken code, test log, environment metadataและprior failureเป็น context `loss_mask=0`.
- verified diagnosis/fixหรือ repaired codeและ EOSเป็น target `loss_mask=1`.
- faulty attemptห้ามเป็น assistant target.
- indentation, entry point, EOSและanti-repetition validatorsผ่าน.
- tokenizer bindingต้องเป็น frozen QTok-16k artifactของ runเป้าหมาย.

### G10 — Immutable training admission

ตั้ง `training_admitted=true` ได้เมื่อ:

- G0–G9ผ่านครบ.
- record schema/hash, protected-scan receipt, split receiptและtoken/mask hashesครบ.
- corpus/shard receiptใช้ immutable run ID.
- independent auditor recompute counts/hashesแล้ว error=0.

Gold countนับ **unique candidate jobs** ไม่ใช่ records, windows, repeated rowsหรือ epochs.

---

## 4. Runner and evidence redesign

### 4.1 เก็บ V1 filesไว้เพื่อ reproducibility

ห้ามแก้ผลย้อนหลังใน:

- `docker/coqtok_v7_mutation_bulk/phase_runner.py`
- `docker/coqtok_v7_mutation_bulk/group_phase_runner.py`
- final result rootsเดิม

แก้ behaviorด้วย V2 filenames/schema/output rootsใหม่.

### 4.2 Files ที่ต้องเพิ่มหรือ revision

เสนอ implementation surface:

- `docker/coqtok_v7_mutation_bulk/group_phase_runner_v2.py`
- `docker/coqtok_v7_mutation_bulk/gold_phase_runner_v2.py`
- `docker/coqtok_v7_mutation_bulk/Dockerfile.<repo>.v2`
- `train/coqtok_v7_mutation_v2.py`
- `scripts/build_coqtok_v7_repo_image_v2.py`
- `scripts/preflight_coqtok_v7_repo_v2.py`
- `scripts/screen_coqtok_v7_mutations_v2.py`
- `scripts/certify_coqtok_v7_mutations_v2.py`
- `scripts/audit_coqtok_v7_gold_execution_v2.py`
- `scripts/build_coqtok_v7_gold_records_v2.py`
- `scripts/build_coqtok_v7_gold_shards_v2.py`
- `configs/m2_train/mutation_gold_v2.json`
- testsแยกสำหรับ preflight, phase order, fingerprint, tiering, conversionและleakage.

ชื่อจริงปรับได้ แต่ต้องแยก screen/certify/conversionอย่างชัดเจน.

### 4.3 Two-stage execution เพื่อรักษาคุณภาพและ performance

#### Stage S — Cheap screen, ไม่นับ Gold

- ใช้ baseline preflight G2ที่ shareตาม immutable groupได้.
- รัน mutantหนึ่งครั้งแบบ grouped reset-tree.
- surviving, infra failureและobvious equivalentถูกตัดก่อน.
- output statusเป็น `SCREEN_KILLED_CANDIDATE` เท่านั้น.

#### Stage C — Strict certification

- รันเฉพาะ screen-killed candidates.
- per-candidate A→B→C→Dตาม G3.
- fresh phase isolation, full diagnosticsและfingerprint comparison.
- output statusเป็น `GOLD_EXECUTION_CERTIFIED` หรือ typed rejection.

วิธีนี้ไม่ลด Gold gate แต่ไม่เสีย 4 phaseเต็มกับ mutantsที่ surviveจำนวนมาก.

### 4.4 Full log retention

V1เก็บ headจำกัด 16 KiB จึงมี truncated/empty evidenceบางส่วน. V2ต้อง:

- เก็บ stdout/stderrเต็มแบบ compressed content-addressed blobบน drive D.
- receiptเก็บ bytes, SHA-256, compression, MIME/encodingและblob path.
- เก็บ bounded headเพื่อดูเร็วได้ แต่ห้ามใช้ headแทน full evidence.
- controllerเป็นผู้เขียน artifact; containerไม่มีสิทธิ์เขียน output rootโดยตรง.

### 4.5 Orchestrator fail-closed

แก้พฤติกรรม `scripts/run_all_remaining_mutation_batches.py` ที่ปัจจุบัน child failแล้วยัง continue/พิมพ์ complete:

- child nonzeroทำ overall nonzero.
- completionต้องตรวจ final receipt, expected job set, output hashและdecision sum.
- resumeอ่านเฉพาะ rowที่ canonical hash/identity/imageตรง.
- final receiptสร้างได้เมื่อทุก expected jobมี terminal typed decision.
- ไม่มีคำว่า completeจาก progress logเพียงอย่างเดียว.

---

## 5. Environment closure plan: 10 repositories

หลักร่วมทุก image V2:

- base image digest pinned.
- Python/system packages/wheels pinnedด้วย version+hash; ห้าม bare latest package.
- buildจาก frozen repo archiveเดียวกับ candidate source.
- networkใช้เฉพาะ image-build/acquisition stage; execution stage `--network none`เสมอ.
- assets/models/test fixturesดาวน์โหลดล่วงหน้า, hashและCOPYเข้า image/offline cache.
- image smoke importอย่างเดียวไม่พอ; ต้องรัน selected baseline groups 3/3.
- testsที่ต้อง GPU, external serviceหรือไม่สามารถทำ hermeticต้องถูก mark `ENV_UNSUPPORTED`ก่อนสร้าง candidate;
  ห้าม runtime skipแบบเงียบเพื่อทำให้ผ่าน.

### 5.1 Bokeh — 3,289 jobs, current admit 0

หลักฐานเดิม: original unstable 2,957/2,957 เพราะ
`PackageNotFoundError: No package metadata was found for bokeh`.

แก้:

1. build wheel/metadataจาก frozen Bokeh archive commitเดียวกัน.
2. ติดตั้ง wheelหรือวาง matching `.dist-info`ใน image; runtime source treeยังต้อง shadow installed Python source.
3. preflight metadata query (`importlib.metadata.version("bokeh")`) และ selected tests.
4. หลัง metadataผ่านค่อยดู dependency layerถัดไป.
5. Seleniumมีใน Dockerfileเดิมแล้ว แต่ไม่มี Chrome binary. ติดตั้ง pinned Chromium/driver **เฉพาะ** test strataที่
   preflightพิสูจน์ว่าต้องใช้; current failureไม่ใช่หลักฐานว่าต้องใส่ browserทุก group.
6. แยก browser/non-browser image strataถ้าจำเป็นเพื่อลด imageและattack surface.

Exit gate: ≥95% ของ materialized candidate groups baselineผ่าน3/3; ที่เหลือมี typed unsupported reason.

### 5.2 DVC — 3,268 jobs, current admit 0

หลักฐานเดิม: 3,021/3,022 original failuresมาจาก conftest
`not allowed to raise maximum limit`; อีก1เป็น pytest usage.

แก้:

1. pin dependency graphจาก frozen DVC revision; Dockerfileเดิมใช้ unpinned packagesจำนวนมาก.
2. reproduce conftest resource callใน one-group smokeและบันทึก requested/current soft+hard limits.
3. ตั้ง Docker `--ulimit` ที่พอและยังอยู่ใน hard security policy; ห้ามเพิ่ม `CAP_SYS_RESOURCE`โดยอัตโนมัติ.
4. ถ้า testพยายาม raiseเกิน host/container hard limit ให้จัด test groupเป็น environment-incompatible หรือใช้
   audited image-baked compatibility fixtureที่ clampเฉพาะ test infrastructure โดยไม่แก้ production semantics.
5. แยก testsที่ต้อง remote/cloud backend; vendor fixturesหรือ excludeก่อน candidate generationพร้อม receipt.
6. เพิ่ม testว่าการแก้ resource policyไม่ทำให้ mutation failureถูกกลบ.

Exit gate: resource/conftest signatureเหลือ0ใน eligible groupsและ baselineผ่าน3/3.

### 5.3 Modin — 2,561 jobs, current admit 0

หลักฐานเดิม:

- missing `boto3`: 2,492
- missing `nbformat`: 9
- missing `numpydoc`: 20

แก้:

1. เพิ่มและ pin `boto3`, `botocore`, `nbformat`, `numpydoc`พร้อม hashes.
2. ใช้ dependency matrixของ frozen Modin revision ไม่ใช้ broad latest ranges.
3. แยก execution-engine strata: Python/Pandas, Dask, Ray/HDKถ้ามี.
4. engineที่ไม่ hermetic/ไม่ติดตั้งต้องถูกตัดจาก candidate mappingก่อน ไม่ใช่ปล่อย collection fail.
5. preflight import+collection+selected testsครบทุก strata.

Exit gate: missing-dependency signaturesเหลือ0และ eligible baseline groupsผ่าน≥95%.

### 5.4 MONAI — 5,987 jobs, current admit 0

หลักฐานเดิมอย่างน้อย:

- DNS/network fetch: 2,940
- missing Ignite: 587
- native/ninja build failure: 20
- original failuresอื่นยังต้อง clusterเพิ่ม

แก้:

1. pin CPU Torch/Torchvision wheelsและทุก Python dependencyด้วย hash.
2. เพิ่ม matching `pytorch-ignite` และ optional dependenciesตาม selected tests.
3. ติดตั้ง build-essential/ninja/compilerสำหรับ CPU extension strataและ smoke buildล่วงหน้า.
4. สร้าง offline asset manifest: URLเดิม, license, bytes, SHA-256และ image cache path.
5. ตั้ง environment/cache variablesให้ testsอ่าน assetsใน imageโดยไม่เปิด network.
6. GPU/CUDA-only groupsออกจาก CPU Gold supplyหรือรันใน GPU sandboxแยก; ห้ามแกล้ง skip.
7. testsที่นิยามว่าต้องทดสอบ network failureอาจอยู่ได้ถ้า expected behavior hermeticและ fingerprintชัด.

Exit gate: eligible groupsไม่มี DNS/download attemptและ baselineผ่าน≥95%.

### 5.5 Pandas — 4,631 jobs, current admit 0

หลักฐานเดิม: 4,331/4,331 original failuresขาด
`pandas._libs.pandas_parser` จาก source tree.

แก้:

1. pin build toolchainตาม frozen Pandas revision: compiler, Meson/Meson-Python, Cythonและ NumPy ABI.
2. build Pandasจาก frozen archiveใน image-build stage.
3. สร้าง immutable repo overlayของ compiled `.so/.pyd` และ generated extension artifacts.
4. runtime runner copy overlayเข้า fresh seed treeก่อนทุก phase เช่น Hydra overlay pattern.
5. ห้ามใช้ `pip install pandas` คนละ revisionแทน source extensions.
6. smoke importต้องยืนยัน `pandas.__file__`ชี้ runtime frozen sourceและ extension module hashตรง overlay.
7. รัน representative parser/index/algos tests 3/3ก่อน full preflight.

Exit gate: compiled-extension importผ่านและ eligible baseline groupsผ่าน≥95%.

### 5.6 ห้า repoที่ได้มากกว่าศูนย์ก็ต้องซ่อม

| Repo | Original unstable | งาน environment V2 |
|---|---:|---|
| Hydra | 644 | audit generated ANTLR overlay, missing modules/plugins, matching source revision |
| Pydantic | 161 | match `pydantic-core` revision/ABIและ dev dependenciesกับ frozen source |
| Conan | 2,366 | pin Conan 1.x dev stack, conftest/compiler/system toolsและmissing modules |
| Dask | 1,470 | add matching optional deps เช่น boto3, align Dask/Distributed/Dask-expr revisions |
| Moto | 1,249 | close optional service dependencies เช่น `joserfc`; split service test strata |

เหตุผล: ถ้าซ่อมเฉพาะห้า repoศูนย์ เราจะทิ้ง original-unstableอีก5,890 jobsและอาจไม่ถึง Gold floor.

---

## 6. Better test selection: import mapping → dynamic coverage mapping

V1จับคู่ module→testsจาก import relationship จึงมี mutants surviveจำนวนมากและบาง test groupsกว้างเกินไป.

V2ต้องสร้าง immutable coverage map:

1. ใน environmentที่ preflightผ่าน รัน testsด้วย coverage contexts/test node IDs.
2. map `(repo, source file, line/branch)` → testsที่ execute siteจริง.
3. เลือก minimal test subsetที่ครอบ mutation siteพร้อม one broader regression groupถ้าราคาไหว.
4. freeze coverage tool/version, command, contextsและmap hash.
5. candidateที่ไม่มี test execute siteจริงไม่เข้าคิว Gold; เก็บเป็น coverage backlog.
6. ห้ามใช้ protected benchmark testsเป็น oracle.

ผลที่คาด:

- ลด `MUTANT_SURVIVED` ที่เกิดจากเลือก testไม่โดนบรรทัด.
- ลดเวลาเพราะ test subsetแคบลง.
- เพิ่ม causalityเพราะ failureผูกกับ executed site.
- equivalent mutantsยังเป็นไปได้ จึงต้องคง survived/equivalence gate.

---

## 7. Candidate supply expansion and diversity

### 7.1 Deterministic cap budgetจาก auditเดิม

| Per-module cap | Deterministic candidates |
|---:|---:|
| 20 (current) | 32,497 |
| 40 | 55,593 |
| 45 | 60,454 |
| 50 | 65,048 |

เลือก **cap50** เป็น V2 supply target. มันเพิ่ม 32,551 jobsจาก cap20และให้ bufferสำหรับ environment rejection,
survived/equivalent, certification quarantine, dedupและheld-out split.

ห้ามแค่เปลี่ยนเลข capใน manifestเดิม. ต้องออก:

- `CoQTokV7MutationSupplyAuditV2`
- candidate manifest V2พร้อม hashใหม่
- explicit overlap ledgerกับ 32,497 job IDsเดิม
- incremental stratumสำหรับ jobsใหม่
- operator/module/repo distributionsก่อน execution

### 7.2 Current conditional kill yield by operator

ตัวเลขต่อไปนี้ใช้เฉพาะ `admit/(admit+survived)` ของ runเดิม ไม่ใช่ guaranteed future yield:

| Mutation kind | Current jobs | Classifier-admit | Conditional kill yield |
|---|---:|---:|---:|
| `augmented_operator` | 277 | 20 | 44.4% |
| `negate_condition` | 7,598 | 630 | 43.7% |
| `remove_unary_not` | 1,229 | 85 | 40.5% |
| `replace_return_value` | 6,062 | 576 | 35.6% |
| `compare_operator` | 4,405 | 321 | 35.1% |
| `boolean_operator` | 1,478 | 101 | 33.4% |
| `binary_operator` | 3,357 | 100 | 30.6% |
| `numeric_boundary` | 5,183 | 180 | 22.0% |
| `flip_boolean` | 2,619 | 74 | 21.9% |
| `unary_sign` | 289 | 7 | 17.9% |

ใช้ yieldเพื่อจัดคิว computeได้ แต่ห้ามเลือกเฉพาะ operatorที่ฆ่าง่ายจน corpusบิด. ต้องมี preregistered diversity:

- condition/control-flow
- return/value
- comparison/arithmetic/boundary
- boolean/unary
- repo/module/test-family quotas

รายงานทั้ง raw distributionและpost-admission distribution; cap dominanceต่อ module/function.

### 7.3 Materialization V2

แก้ 1,521 AST mismatch/rejectด้วย:

- stable node path + exact source-span/snippet hash.
- token/CST-preserving editsเพื่อรักษา comments/format.
- one-site edit assertion.
- compile original/mutant.
- deterministic job IDจาก semantic edit.
- reason taxonomyแทนข้อความ errorรวม.

ห้ามเปลี่ยน materialization gateเพื่อเพิ่มจำนวนโดยรับ ambiguous edits.

---

## 8. Yield model and go/no-go forecast

### 8.1 ทำไม 32,497 current candidatesไม่น่าพอ

Current conditional killed yieldรวมคือ 34.6% (`2,094/(2,094+3,961)`) แต่ raw end-to-end yieldเพียง6.4%
เพราะ environmentล้มหนัก. แม้สมมุติ candidateทั้ง 32,497 รันได้และรักษา yield34.6% จะได้ประมาณ11,200
ก่อน strict recertification/conversion ซึ่งยังต่ำกว่า floor12,825.

ดังนั้นต้องใช้ cap50, dynamic coverageและenvironment closureร่วมกัน.

### 8.2 Planning scenario สำหรับ cap50

ไม่ใช่คำรับประกัน แต่ใช้ตัดสิน capacity:

```text
65,048 static candidates
× 95% materialize
× 90% baseline-hermetic
× 32% screen-killed
× 90% strict-certified
× 95% converted/dedup/leakage-pass
≈ 15,200 converted Gold jobs
× 90% training split
≈ 13,700 training-admitted jobs
```

กรณีต่ำกว่าแผน เช่น baseline85%และkill30% จะเหลือประมาณ13,500 convertedก่อน held-outและไม่ถึง training floor.
จึงตั้ง rolling forecast gateดังนี้:

- หลัง preflight: eligible/materialized forecastต้องรองรับ ≥45,000 executed candidates.
- หลัง screen10%: lower confidence boundของ final convertedต้อง ≥15,000.
- ถ้า forecastต่ำกว่า ให้เพิ่ม coverage/site/operator/repo supplyก่อน strict bulk certification.
- ห้ามรันจนจบแล้วค่อยลด held-outหรือยอมรับ quarantineเพื่อให้ตัวเลขสวย.

### 8.3 Planning yieldจากห้า repoศูนย์

ใช้ original-unstable 18,688 × kill30–35% × certify90% × conversion95%:

| Repo | Unlockable original failures | Planning Gold range |
|---|---:|---:|
| Bokeh | 2,957 | ~760–885 |
| DVC | 3,022 | ~775–904 |
| Modin | 2,521 | ~647–755 |
| MONAI | 5,857 | ~1,502–1,753 |
| Pandas | 4,331 | ~1,111–1,296 |
| **Total** | **18,688** | **~4,795–5,593** |

นี่เป็น capacity estimateหลัง environment closure ไม่ใช่ scoreเป้าบังคับของแต่ละ repo.

---

## 9. Execution sequence

### Phase 0 — Freeze contract and storage

Deliverables:

- Gold schema V2.
- immutable old-artifact ledger.
- D-drive free-space/Docker data-root check.
- exact target pathsและrun ID.
- CPU/RAM/worker profile; mutationไม่ต้องใช้ GPU.

Gate 0:

- source/testsผ่าน.
- old hashes recorded.
- ไม่มี process training/benchmarkที่ผู้ใช้ไม่อนุญาต.

### Phase 1 — Fix runner semantics

งาน:

- implement strict A→B→C→D.
- forbid shared A/Dใน certify mode.
- failure fingerprintและevidence tiering.
- full log blob storage.
- fail-closed orchestrator.

Gate 1 tests:

- event-order testพิสูจน์ Dเกิดหลัง C.
- state contamination test.
- fingerprint same/different cases.
- exit1/2/4/-9/timeout/OOM classification.
- interrupted resume equality.
- final receipt cannot exist with missing jobs.

### Phase 2 — Build environment V2

ลำดับแนะนำ:

1. Bokeh metadata — root causeชัดและแก้ง่ายสุด.
2. Modin dependencies.
3. Pandas compiled overlay.
4. DVC resource policy.
5. MONAI offline assets/build strata.
6. Hydra/Pydantic/Conan/Dask/Moto closure.

Gate 2:

- image receiptsครบ.
- no unpinned dependencies.
- baseline preflight3/3 ≥95% eligible groups/repo.
- zero unresolved broad infra signature.

### Phase 3 — Build dynamic coverage and supply V2

งาน:

- baseline coverage contexts.
- line→test map.
- cap50 candidate manifest.
- overlap/dedup/operator distribution audit.

Gate 3:

- ≥60,000 unique valid candidates; target65,048.
- protected tests absent.
- deterministic rebuild hashตรง.
- no source/test/archive drift.

### Phase 4 — Pilot

ใช้ stratified pilotอย่างน้อย:

- 20 jobs/repo = 200 minimum.
- ครบ operator/tier/environment strata.
- V1 known admit/survive/fail examplesเพื่อ regression.

วัด:

- baseline closure.
- screen kill yield.
- strict certification retention.
- fingerprint stability.
- phase time/p95, CPU/RAM/disk bytes.

Gate 4:

- receipt audit error0.
- no false Goldใน seeded infra/flake cases.
- performance modelและETAจาก pilotจริง.

### Phase 5 — Screen all candidates

- grouped screen CPU-only.
- resume by immutable row hash.
- rolling yield dashboardตาม repo/operator/test family.
- ห้ามนับ screen-killedเป็น Gold.

Gate 5:

- expected-job closure100%.
- lower-bound forecastรองรับ target15,000 converted Gold.

### Phase 6 — Strict certify

- recertify current2,094ทั้งหมดภายใต้ V2.
- certify screen-killedใหม่.
- quarantine typed evidenceแยก.
- audit full logs/fingerprints/phase order.

Gate 6:

- target≥15,000 unique Gold-certified jobsก่อน split.
- ถ้าต่ำกว่า กลับ Phase2/3 ไม่ลด gate.

### Phase 7 — Training conversion

ต่อ Gold jobหนึ่งตัวสร้างอย่างน้อยหนึ่ง REPAIR training record:

```text
context (mask 0): task/repo scope + mutant code/diff + selected failing test evidence
target  (mask 1): verified minimal diagnosis/fix or repaired code + EOS
```

อาจสร้าง contrast/critique viewเพิ่ม แต่ unique floorยังนับ jobเดิมหนึ่งครั้ง.

Gate 7:

- target patch apply/compile/testผ่าน2/2.
- masks/roles/EOSถูก.
- no failed codeเป็น target.
- schema/hash validation100%.

### Phase 8 — Protected split, tokenize and shard

- ancestry-aware splitก่อน tokenize.
- protected contamination scan.
- QTok-16k frozen binding.
- packโดยไม่ตัด required diagnostic/fix boundary.
- shard content/token/mask/source hashes.

Gate 8 final:

- training-admitted unique jobs ≥12,825.
- held-out≥10%และไม่มี source-family overlap.
- full audit error0.
- immutable final corpus/shard receipts.

หลัง Gate8ผ่านเท่านั้นจึงเรียกว่า **Full-v7 Gold Mutation Corpus ready for training**.

---

## 10. Proposed D-drive artifact layout

```text
D:\PQode\M2Data\mutation_gold_v2\
  00_frozen_inputs\
    archives\
    archive_ledger.json
    protected_set_ledger.json
  01_environment_builds\
    images\
    wheelhouse\
    offline_assets\
    overlays\
    receipts\
  02_preflight\
    rows\
    logs\
    receipts\
  03_coverage_and_supply\
    coverage_map.jsonl
    candidate_jobs_v2.jsonl
    supply_receipt.json
    overlap_ledger.json
  04_screen\
    rows\
    logs\
    receipts\
  05_certification\
    rows\
    full_logs\
    quarantine\
    receipts\
  06_training_records\
    records.jsonl
    admission_receipt.json
  07_splits\
    train.jsonl
    validation.jsonl
    test.jsonl
    split_receipt.json
  08_qtok16k_shards\
    *.bin
    *.mask.bin
    shard_receipt.json
  09_audits\
    final_gold_audit.json
```

Workspace Cเก็บ source/testsและ lightweight indexได้ แต่ bulk logs, wheels, assets, rowsและshardsต้องอยู่ D.

---

## 11. Tests required before any bulk rerun

### Unit tests

- temporal phase order A→B→C→D.
- fresh state and no shared baselineใน certify mode.
- canonical fingerprint normalization.
- accepted/quarantine outcome table.
- candidate semantic identity and one-site diff.
- full-log hash/blob integrity.
- immutable resume and contract mismatch rejection.
- training mask/role/EOS rules.
- protected fingerprint rejection.

### Synthetic integration matrix

สร้าง frozen toy repoที่มี:

- stable original + killed mutant.
- survived mutant.
- equivalent mutant.
- flaky original.
- flaky mutant.
- deterministic assertion failure.
- import/collection causal failure.
- pytest usage error.
- timeout/infinite loop.
- OOM/signal kill simulation.
- mutation state contamination.
- interrupted run/resume.

มีเพียง expected killed/causal casesเท่านั้นที่ต้องถึง Gold.

### Real-repo image smoke

- ≥10 representative groupsต่อ repoก่อน pilot.
- ครบ optional strataที่ candidate supplyใช้.
- network noneตั้งแต่ preflight.
- receiptยืนยัน imported moduleมาจาก frozen source/overlayที่ถูกต้อง.

---

## 12. Monitoring and resource policy

- mutation executionเป็น CPU/RAM/Docker workload ไม่ต้องใช้ GPU.
- อย่าตั้ง 12 workersจากจำนวน coreอย่างเดียว: 12×1.5 GiBมี reservationประมาณ18 GiBก่อน Docker overhead.
- pilot workers 4/8/12 แล้วเลือกจาก throughput, RAM pressure, disk latencyและfailure rate.
- worker countเปลี่ยนได้โดยไม่เปลี่ยน semantic contract แต่ต้องอยู่ใน run receipt.
- monitorจาก terminal receipts/row closure ไม่ใช่ Task Manager activityอย่างเดียว.
- ทุกหนึ่งชั่วโมงรายงาน: expected/completed, decision distribution, rolling ETA, error signatures,
  Docker/RAM/CPU และ latest immutable receipt.
- processหยุดให้ resumeจาก verified rows; ห้ามลบ/overwriteเพื่อเริ่มใหม่.

---

## 13. Stop conditions and rules that must never be relaxed

หยุดทันทีเมื่อ:

- image/archive/test hash drift.
- baseline environment failureกลับมาเป็น broad signature.
- protected-set match.
- classifierยอมรับ usage/signal/empty evidence.
- phase orderหรือfresh-state testล้ม.
- output rootชน runเดิม.
- disk Dเหลือน้อยกว่า preregistered safety margin.

ห้ามทำเพื่อปั๊มจำนวน:

- นับ candidateหรือscreen-killedเป็น Gold.
- นับ PQR V5/TACO/handmade repairแทน mutation jobs.
- duplicate/repeatหนึ่ง jobหลาย recordsแล้วเพิ่ม unique count.
- ลด baseline repetitions.
- เปลี่ยน exit4/-9/timeoutเป็น passโดยไม่มี causal tier.
- เปิด networkระหว่าง execution.
- runtime skip testsหลังเห็นผล mutation.
- สุ่ม train/eval rowsจาก moduleเดียวกัน.
- overwrite receiptหรือแก้ `training_admitted`ด้วยมือ.

---

## 14. Final Definition of Done

งาน Fix Mutationเสร็จเมื่อมีหลักฐานครบทุกข้อ:

- [ ] Runner V2และorchestrator testsผ่าน.
- [ ] Image V2ครบ10 reposพร้อม hashesและ3/3 preflight.
- [ ] Dynamic line/test coverage map immutable.
- [ ] Candidate supply V2อย่างน้อย60k; target65,048.
- [ ] Current2,094ถูก recertifyหรือ typed rejectภายใต้ V2.
- [ ] Strict Gold-certifiedหลัง dedupอย่างน้อย15,000 jobs.
- [ ] Full logs/fingerprints/causalityครบ; quarantineแยก.
- [ ] Protected leakage scanผ่าน.
- [ ] Ancestry-aware held-out≥10%.
- [ ] Training splitมี ≥12,825 unique `training_admitted=true` jobs.
- [ ] QTok-16k shardsบน Dพร้อม token/mask/source hashes.
- [ ] Independent final audit `ERROR_COUNT=0`.
- [ ] ไม่มีการอ้างว่า checkpointเก่าเคยเห็น corpusใหม่นี้.

เมื่อครบจึงอนุญาตข้อความ:

> “Full-v7 Gold Mutation Corpus ผ่าน strict execution, causality, leakage, split และ training-admission gates
> แล้ว พร้อมใช้สร้าง shards/ฝึก runใหม่.”

ก่อนครบให้ใช้คำว่า:

> “Mutation V2 work in progress” หรือ “execution-certified, not training-admitted”.
