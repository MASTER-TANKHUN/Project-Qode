# Project Qode: handoff ให้ Claude ตรวจงานทั้งหมดซ้ำ และเตรียมรอบ ~120M (ทั้งหมดนี้เป็นข้อความจากGPT ดังนั้นห้ามเชื่อ100% ให้ตรวจสอบความเป็นจริงด้วย อย่าเชื่อมาก อ่านแล้วต้องเห็นกับตาว่าใช่ เพราะผมคิดว่าน่าจะมีจุดที่อาจจะเพี้่ยนบ้างGPT compact ตัวเองไปมากกว่า20รอบ ตั่งเริ่มtrain จน benchmark จนถึงสร้างdocs handoff ให้คุณเลย)

วันที่ snapshot เดิม: 2026-08-24 (Asia/Bangkok); อัปเดต final mutation forensic audit
2026-08-25 07:07 และ master benchmark ledger 2026-08-25 (Asia/Bangkok)

Workspace หลัก: `C:\Users\OS\3D Objects\Project Qode\pqode`

เอกสารนี้เป็น handoff แบบ evidence-first ไม่ใช่คำโฆษณาผลโมเดล ทุกสถานะด้านล่างแยกเป็น
`COMPLETE`, `PROVISIONAL`, `REFERENCE/PROTOTYPE`, หรือ `BLOCKED` และต้องตรวจจากไฟล์จริงอีกครั้ง
ก่อนใช้ตัดสินใจรัน ~120M

## อ่านส่วนนี้ก่อน: ชื่อ `40M` ไม่ใช่จำนวนพารามิเตอร์จริง

ชื่อโฟลเดอร์ `m2_2arm_40m`, ค่า `--rung 40M` และชื่อ factory
`build_coqtok_v7_40m()` เป็น **nominal experiment/rung label** เท่านั้น ห้ามใช้เป็น model size.
จำนวนที่วัดจากโมเดล/checkpoint จริงเป็นดังนี้:

| Model ที่ควรเรียก | Embedding | Core non-embedding | Core LM | MTP auxiliary | Total trainable/checkpoint | น้ำหนักที่ current CLI allocate |
|---|---:|---:|---:|---:|---:|---:|
| **L-Mod / Legacy+Modern-32k / 31.47M** | 12,582,912 | 18,883,968 | **31,466,880** | 0 | **31,466,880** | **31,466,880** |
| **C-QTok-noKD / core 30.42M + MTP 19.67M** | 8,388,608 | 22,030,848 | **30,419,456** | **19,674,624** | **50,094,080** | **50,094,080** |

ข้อสรุปที่ต้องบอกผู้ใช้และเขียนในทุกตารางต่อจากนี้:

- L-Mod เป็น Legacy architecture + Modern tokenizerที่
  `D:\PQode\M2Data\QTOK1\dist-32k` (plain sweep ไม่ boostไทย) ขนาดจริง **31.47M**.
- C-QTok trunk/core ที่ใช้ NTP ปกติขนาดจริง **30.42M** แต่ตอน train มี MTP 6 modules อีก
  **19.67M**, รวม checkpoint/trainable **50.09M**; tokenizerอยู่
  `D:\PQode\M2Data\QTOK1\dist-qtok16k`. แต่ละ MTP module มี 3,279,104 parameters.
- Current chat/benchmark loader สร้างโมเดลพร้อม MTP และโหลดทั้งหมด จึง allocate 50.09M แม้ ordinary NTP
  decode ไม่เรียก MTP. ในอนาคตอาจทำ stripped NTP-only deployment ที่เก็บเพียง core 30.42M ได้ แต่ยังไม่มี
  receipt ของ artifact แบบ stripped; ห้ามรายงานว่า current served process ใช้เพียง 30.42M.
- MTP ไม่ใช่ linear head เล็ก ๆ: แต่ละ depth มี RMSNorm สองตัว, fusion projection `2d -> d` และ
  Transformer block เต็มหนึ่ง block; embedding/final norm/LM head เท่านั้นที่ share กับ trunk.
- ค่า nominal MHA-equivalent คือ L-Mod 33,826,176 และ C-QTok รวม auxiliary 52,975,616; เป็น convention
  สำหรับเทียบรูปทรง ไม่ใช่ actual allocated parameters.
- ดังนั้นทั้งสองตัว **ไม่ใช่ 40M ตามชื่อ**. ให้รายงานอย่างน้อยสี่ช่องเสมอ:
  `core`, `auxiliary`, `total trainable/checkpoint`, `allocated/served`.

## 0. คำสั่งถึง Claude

Claude โปรดอ่านเอกสารนี้ทั้งหมด แล้วทำ **read-only audit ก่อนแก้โค้ดหรือเริ่มงาน GPU ใด ๆ**

1. ตรวจว่า implementation ของ C-QTok ตรงกับ Full-v7 ใน
   `..\FinalTokenizer\10_COQTOK_V6.md` ส่วน 15–16 จริงหรือไม่ โดยตรวจ algebra, shape,
   masking, objective, inference path และ parameter/FLOP accounting จาก source code ไม่ใช่ดูแค่ test ดูว่าสถาปัตย์กรรมทั้งหมด เขียนลงบนCodeอย่างถูกต้องและครบถ้วนแล้ว
2. ตรวจ L-Mod, C-QTok, tokenizer binding, shards, loss mask, checkpoint identity/integrity,
   NaN rollback, benchmark protocol, KV cache, MTP/speculative decode, candidate default-2/adaptive-6,
   mutation hard sandbox และ data lineage ทั้งหมดซ้ำ
3. รายงาน finding เป็นระดับ `BLOCKER/HIGH/MEDIUM/LOW` พร้อม `file:line`, หลักฐาน,
   ผลกระทบ และวิธีแก้ ห้ามเปลี่ยน `FAIL` เป็น `PASS` ด้วยการลด test หรือแก้ receipt ย้อนหลัง
4. ห้ามเริ่ม training ~120M จน Gate 0–6 ในส่วน 12 ผ่านจริง
5. ห้ามเปิด teacher/KD กลับมาเป็นค่าเริ่มต้น ผู้ใช้ตัดสินใจแล้วว่า C-QTok รอบนี้เป็น **no-KD**
6. Gemini รัน mutation execution V1 ครบแล้ว; ห้ามสั่งรันซ้ำหรือ overwrite final receipts. ให้ audit V1 ก่อน
   และอ่านแผน `docs/Fix Mutation.md`. หากผู้ใช้อนุมัติการแก้ ให้สร้าง environment/runner/corpus V2 ใน output
   root ใหม่ แล้ว recertify ตาม Gold gates; ห้ามรัน generated code บน Windows host
7. ห้าม resume SWE-bench Verified จนผู้ใช้สั่งใหม่และ Docker storage อยู่ drive D
8. Repo dirty มาก ให้เก็บงานผู้ใช้อย่างระมัดระวัง ห้าม reset/checkout ทับไฟล์

ผลลัพธ์ที่ต้องส่งกลับผู้ใช้:

- pass/fail matrix เทียบ Full-v7 ทีละข้อ
- findings พร้อมตำแหน่ง source
- data-lineage diagram ตั้งแต่ raw → admitted record → shard → checkpoint
- KV numerical/memory/complexity audit
- mutation admission audit
- ข้อเสนอแก้ที่จำเป็นก่อน ~120M
- final frozen config/command/receipt schema หลังผู้ใช้อนุมัติเท่านั้น

## 1. Source of truth และข้อควรระวัง

### เอกสารหลัก

- Full-v7: `..\FinalTokenizer\10_COQTOK_V6.md` §§15–16
  - แม้ชื่อไฟล์ลงท้าย V6 แต่ §15 ระบุชัดว่าแทนที่สเปก v6 เดิม
  - §15.2: QTok-16k V2, MLA, SwiGLU 8/3, RMSNorm pre-norm, tied embedding,
    local window + anchored instruction, fixed MTP depthประมาณ6, mutation+tests เป็นแกนข้อมูล,
    candidate 2 → adaptive 6
  - §15.2 ยังกล่าวถึง byte-marginal KD k=4 เป็น auxiliary แต่ผู้ใช้ถอน teacher ออกจาก arm นี้
    ดังนั้น checkpoint ปัจจุบันต้องเรียก `C-QTok no-KD` ไม่ใช่ strict training recipe ที่มี KD
  - §16.4 บอกให้ใช้ ~120M ที่สามความลึกเพื่อ fit `L*(N)`; ห้ามตรึงความลึกจาก scale เดียว
- M1.7 corpus: `docs/M1.7_FINAL_CORPUS_SYNTHESIS.md`, `configs/corpus_sources.yaml`
- M2 40M/two-arm: `docs/M2_TWO_ARM_TRAINING.md`, `docs/M2_CORPUS_V2_AND_40M_ARMS.md`
- KV: `docs/M2_KV_CACHE.md`
- PQR: `docs/PQR_TRAINING_PIPELINE.md`
- Mutation Gold recovery/production plan: `docs/Fix Mutation.md`

### สภาพ repo

`git status --short` ณ snapshot มีไฟล์แก้แล้ว 4 ไฟล์และไฟล์ untracked จำนวนมาก รวมทั้ง model,
training, serving, eval, tests, results และ docs ส่วนใหญ่ Commit ที่ถูกเขียนใน checkpoint manifest คือ
`a77a6ef187f9544ef949ec50d9d8aadfd9972248-dirty` จึงยังไม่มี clean immutable source snapshot
ที่อธิบายทุกผลลัพธ์ได้ ต้องแก้ก่อนลงทุนรอบ ~120M

## 2. งานที่ทำเสร็จจริง: L-Mod (nominal 40M rung; actual 31.47M)

สถานะ: `COMPLETE CHECKPOINT`, แต่ยังต้อง re-audit reproducibility

Checkpoint:

`results/m2_2arm_40m/runs/l_mod/checkpoints/step_000004226`

| รายการ | ค่าจริงจาก manifest/metrics |
|---|---:|
| Architecture | Legacy dense causal trunk + GQA |
| Tokenizer | Modern-32k `V2-plain`, มาจาก `sweep2/qtok2_V2_32768.json`; ไม่มี Thai boost |
| Shape | d=384, L=12, FFN=1024, heads=6, KV heads=2, head dim=64 |
| Context | 2,048 |
| Sliding/anchors/MTP | ไม่มี |
| Parameters | 31,466,880 |
| Dataset | 284,966 sequences; 583,610,368 tokens |
| Train | 4,226 steps; micro-batch 4; grad accumulation 16 |
| Global batch | 131,072 tokens/update |
| Exposures | 553,910,272 tokens; ประมาณ 0.949 epoch |
| Optimizer | AdamW β=(0.9,0.95), wd=0.1, clip=1.0 |
| LR | peak 6e-4 (provisional, ไม่ได้ sweep), warmup 200, cosine → 6e-5 |
| Precision | BF16 compute; FP32 master/loss |
| Runtime | 3.6287 h |
| E2E throughput | 42,401 tok/s |
| Last loss | 2.737144 |
| Latest eval | step 4,000: loss 2.578603, PPL 13.1787; 256 seq/524,032 tokens (ไม่มี final-step evalที่4226) |
| MFU/VRAM | 36.06%; peak reserved 3.332 GiB |
| Resume count | 1 |

หลักฐาน: `manifest.json`, `identity.json`, `integrity.json`, `metrics.jsonl` ภายใน run/checkpoint
ดังกล่าว

## 3. งานที่ทำเสร็จจริง: C-QTok no-KD (nominal 40M rung; actual core 30.42M, total 50.09M)

สถานะ: `COMPLETE CHECKPOINT`, architecture package ใช้งานได้ แต่ Full-v7 data claim ยัง `PROVISIONAL`

Checkpoint:

`results/m2_2arm_40m/runs/c_qtok_nokd_mb4_6000_retry1/checkpoints/step_000006000`

| รายการ | ค่าจริงจาก manifest/metrics |
|---|---:|
| Tokenizer | QTok-16k V2, vocab 16,384 |
| Trunk | d=512, L=8, SwiGLU FFN=1,344, RMSNorm pre, tied embedding |
| MLA | heads=8, q rank=128, joint KV rank=128, RoPE dim=64, V dim=64 |
| Attention | layers 0–6 local window=1,024; layer 7 global |
| Semantic anchors | IDs 11/12, maximum 256 tokens |
| Native context | 2,048 |
| MTP | sequential depth=6, weight=0.1; no class-dependent depth |
| Core LM params | 30,419,456 |
| Auxiliary MTP params | 19,674,624 |
| Total trainable | 50,094,080 |
| Teacher/KD | **ไม่มี** |
| Dataset bound to checkpoint | 302,176 rows; 618,856,448 tokens |
| Train | 6,000 steps; micro-batch 4; grad accumulation 16 |
| Global batch | 131,072 tokens/update |
| Exposures | 786,432,000 tokens; ประมาณ 1.271 dataset epochs |
| Runtime | 15.723 h |
| E2E throughput | 13,893.88 tok/s |
| Last NTP/MTP/total loss | 1.96918 / 2.36267 / 2.20545 |
| Eval loss/PPL | step 6,000: 2.10945 / 8.24368; 256 seq/524,032 tokens |
| MFU/VRAM | 31.81%; peak reserved 5.9785 GiB |
| Resume count | 1 |

เหตุผลที่ช้ากว่า L-Mod ไม่ใช่ tokenizer อย่างเดียว: C-QTok มี MLA implementation, local/anchor mask,
MTP อีก 6 **full auxiliary blocks** และ total trainable 50.09M เทียบ 31.47M. Analytic FLOPs/token
คือ 659,837,952 เทียบ 245,366,784 หรือ **2.689×**; throughput E2E ที่วัดคือ 13,893.88 เทียบ
42,401.38 tok/s หรือช้ากว่า **3.052×**. C-QTok ยังเห็น tokens มากกว่า 1.420× จึงใช้ wall time
15.723/3.629 = **4.333×**; planned training FLOPs ต่างกันประมาณ 3.818×.

การเพิ่ม micro-batch ไม่ได้แปลว่าเร็วขึ้น: smoke ที่ micro-batch 8 จบ 9 steps ได้ E2E 10,356 tok/s,
recentประมาณ10.72k และใช้ 10.43 GiB (`TIGHT`) ขณะที่ micro-batch 4 2-epoch smoke จบ 17 steps
ได้ E2E 13,741.6 tok/s และใช้ 5.80 GiB. Final micro-batch 4 อยู่ราว 13.6–14.0k tok/s และ
5.8–6.0 GiB
ดังนั้นรอบ ~120M ต้อง profile micro-batch จริงแล้วชดเชย grad accumulation เพื่อคง global batch

ห้ามเทียบ L-Mod PPL 13.18 กับ C-QTok PPL 8.24 ตรง ๆ เพราะ tokenizer/vocabและหน่วย tokenต่างกัน.
ต้องใช้ byte-normalized BpB/nats-per-byteหรือ downstream evalบน raw textเดียวกันก่อนกล่าวว่า lossของใครดีกว่า.

### เหตุ NaN และ rollback

- รอบแรก step 5115 มี `grad_norm: NaN` แม้ loss ยัง finite
- step 5116 มี NTP/MTP/total loss เป็น NaN และ `note=NON_FINITE_LOSS`
- ย้อนกลับ checkpoint step 5097 แล้วคำนวณ step 5098 เป็นต้นไปใหม่; step 5116 รอบใหม่ finite
- `metrics.jsonl` จึงมี stale failed rows และเลข step ซ้ำอยู่โดยตั้งใจ แต่ไม่มี explicit resume event คั่น
- final checkpoint ไปถึง 6000 และมี integrity file

รายละเอียด forensic เพิ่มเติม:

- มี training rows 6,019 แถวสำหรับ canonical 6,000 steps เพราะ step 5098–5116 ซ้ำ 19 หมายเลข.
- failed step 5115: loss 2.122722 ยัง finite แต่ `grad_norm=NaN`; optimizer update ถูกข้าม.
- failed step 5116: loss/grad เป็น NaN และ `note=NON_FINITE_LOSS`.
- replay step 5115 ได้ grad norm 0.365961; replay step 5116 ได้ loss 2.358856/grad 0.407050.
- checkpoint step 5097 ที่ใช้ rollback ถูก retention policy ลบทิ้งแล้ว; directory ปัจจุบันเหลือ
  1000/2000/3000/4000/5000/5877/5969/6000. จึงตรวจไฟล์ recovery source ย้อนหลังไม่ได้แล้ว.
- metric ไม่มี canonical/discarded lineage marker และ preflight/run manifest ถูกเขียนใหม่เมื่อ resume;
  `resume_count=1` อย่างเดียวไม่พอ reconstruct เหตุการณ์ทั้งหมด.

Claude ต้องตรวจว่า model, optimizer, RNG, dataloader cursor, LR scheduler และ supervised-token counter
ย้อนกลับสอดคล้องกันจริง และเสนอ event schema ที่แยก discarded lineage ออกจาก canonical metrics

## 4. Data lineage mismatch ที่ห้ามมองข้าม

นี่คือ blocker สำคัญที่สุดก่อน ~120M

### สิ่งที่ checkpoint C-QTok ใช้จริง

Manifest ใน checkpoint step 6000 ผูกกับ:

- base 287,067 rows
- grounded overlay V2 จำนวน 15,109 rows (4,096 + 4,096 + 4,096 + 2,821)
- source มี 540 records = 270 TRACE + 270 REPAIR, 270 unique problems, 597 unique windows
- unique windows ถูกทำซ้ำ 25–26 รอบเพื่อให้ได้ row share 5.0001%
- supervised overlay tokens 12,102,567
- mask hashes: `e0530a...`, `3f4bca...`, `0ddb5a...`, `577767...`

### สิ่งที่ validation/active overlay ล่าสุดตรวจ

ข้อมูลถูกอัปเดตอีกครั้งหลัง handoff รุ่นแรก. `results/m2_2arm_40m/full_v7_validation.json` ล่าสุดเวลา
ประมาณ 22:37 ผูกกับ production V5 คนละตัวจาก checkpoint:

- raw active: `D:\PQode\M2Data\raw\J14_handmade\PQR_repairs\pqr_repairs.jsonl`
- production: `md for extra m2/PQR-Code/PQR-Train.production.execution-gated.v5.jsonl`
- raw/production SHA-256 ตรงกัน:
  `89b38f39bcdcfdbf0829fa2bc614514c6760d4d0aff77e3fe0bc74543ed96966`
- 1,000 records = 500 TRACE + 500 REPAIR, 500 complete problem pairs
- receipt ระบุ schema/integrity/pair checks ผ่าน, duplicate IDs/groups 0
- oracle provenance: 960 records/480 problems เป็น `EXTERNAL_CASE_SPLIT`; independent จริง 40 records/20 problems
- active overlay: `D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048`
- 1,093 unique windows/rows, repetition 1/1, row share 0.3793%
- supervised tokens 866,207; total shard tokens 2,238,464
- content hash `604dd522...`, loss-mask hash `796fc046...`
- source receipt hash `8e931fb4...`
- `uses_frozen_repo_mutation_machine=false`
- overall status ยัง `IMPLEMENTATION_READY_DATA_AXIS_PROVISIONAL`

ไฟล์ validation ล่าสุดยังมี `byte_kd.preflight.enabled=true`, SmolLM2 teacher smoke และ
`byte_kd_k4_mapping_and_alignment=PASS` แต่ระบุ `training_steps_executed=0` และ full-model forward `SKIPPED`.
นี่เป็น implementation validation ของ optional KD path ไม่ใช่ production no-KD command. ต้องแยก
`architecture/data validation` ออกจาก `selected training objective`; ห้ามใช้ไฟล์นี้เปิด teacherกลับมา.

ดังนั้น validation ล่าสุด **ยืนยัน checkpoint step 6000 ย้อนหลังไม่ได้** เพราะคนละ source receipt, จำนวน row,
hash และ sampling policy ต้องเก็บ validation/receipt แบบ immutable ชื่อตาม run ID ไม่ overwrite ไฟล์กลาง

อีกจุดที่ต้อง audit: validation ล่าสุดเรียก 500 รายการว่า
`actual_unique_mutation_repair_jobs` แต่ในไฟล์เดียวกันระบุว่าไม่ได้ใช้ frozen repo mutation machine
และ embedded candidate audit ยังบอก `execution_performed=false` แม้ bulk execution กำลังรันนอก validation.
ต้องแยกคำว่า TACO/external repair, handmade repair,
และ repo mutation hard-admitted ออกจากกัน ห้ามรวมเป็นตัวเลขเดียว

## 5. Normal benchmarks ที่รันแล้ว

สถานะ: `COMPLETE FOR CURRENT PROTOCOL`; baseline provenance บางส่วนยัง mixed

หลักฐาน:

- `results/m2_benchmarks/c_qtok_nokd_mb4_6000_final.json`
- `results/m2_benchmarks/l_mod_40m_final.json`
- `results/m2_benchmarks/baseline_gsm8k_current.json`
- `results/m2_benchmarks/c_qtok_nokd_mb4_6000_comparison.md`

Zero-shot; HellaSwag/ARC-C/PIQA/MMLU ใช้ acc_norm, ที่เหลือ accuracy. GSM8K ใช้ 200 ตัวอย่างในรอบนี้

| Model | Hella | ARC-C | PIQA | Wino | MMLU | GSM8K | LAMBADA | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C-QTok no-KD | 27.20 | 20.82 | 53.10 | 50.36 | 23.19 | 1.00 | 11.82 | 4/6 PASS |
| L-Mod | 26.98 | 20.48 | 53.48 | 48.86 | 22.97 | 0.50 | 9.64 | 3/6 no |
| Pythia-160M | 30.25 | 23.46 | 62.02 | 51.22 | 23.12 | 1.50 | 20.46 | 4/6 PASS |
| Pythia-70M | 27.09 | 21.33 | 59.03 | 53.04 | 22.96 | 1.00 | 12.45 | 4/6 PASS |
| TinyStories-33M | 27.22 | 23.38 | 52.99 | 52.33 | 24.28 | 0.50 | 3.95 | 4/6 PASS |
| SmolLM2-135M | 43.86 | 29.44 | 68.72 | 52.96 | 26.24 | 1.00 | 22.64 | 6/6 PASS |
| Chance | 25 | 25 | 50 | 50 | 25 | 0 | — | — |

C-QTok ชนะ L-Mod 6/7 tasks แต่ comparison นี้ไม่ใช่ architecture ablation ที่ compute-matched:
C-QTok เห็น 786.432M tokens ส่วน L-Mod เห็น 553.910M tokens. Core LM เกือบเท่ากัน แต่ C-QTok มี
MTP auxiliary อีก 19.67M. C-QTok ยังไม่ชนะ SmolLM2 โดยรวม และ ARC-C/MMLU ต่ำกว่า chance

ยิ่งกว่านั้น tokenหนึ่งหน่วยของ QTok16kไม่เท่ากับ Modern32k; equal token countก็ไม่รับประกัน equal raw bytes,
documents หรือ semantic exposure. Fair comparisonต้องรายงาน raw-source/document order, bytes/chars,
unique content, training FLOPsและwall/energyควบคู่กับ token exposure.

Pythia/Tiny/Smol scores ที่ไม่ใช่ GSM8K เป็นผล historical ส่วน GSM8K รันปัจจุบัน จึงควรรันทุก baseline
บน commit/harness เดียวกันพร้อม confidence interval ก่อนอ้าง tiny delta เช่น +0.07 หรือ +0.11 จุด

## 6. Code benchmarks ที่ผู้ใช้เพิ่ม

สถานะ: `CORE 3 BENCHMARKS COMPLETE`; SWE-bench `PAUSED BY USER`

Protocol ใน `D:\PQode\M2Data\code_benchmark_results\generation_receipt.json`:

- zero-shot direct completion
- greedy, temperature 0, one sample/task, pass@1
- model-native tokenizer
- `core_results.json` **กล่าวอ้าง** ว่า scoring อยู่ใน Docker `network=none`, และ scorerบังคับ env marker
  `PQODE_CODEBENCH_SANDBOX=1`; แต่ยังไม่พบ immutable Docker launch/image/network receipt จึงต้องถือ
  sandbox provenance เป็น `UNVERIFIED` จน Claudeตรวจได้ ห้าม rerun generated codeบน Windows host
- HumanEval+ 164, MBPP+ 378, LiveCodeBench v6/test6 175

ผลจาก `results/code_benchmarks/core_results.json`:

| Model | HumanEval+ | MBPP+ | LiveCodeBench v6 |
|---|---:|---:|---:|
| C-QTok | 0/164 | 0/378 | 0/175 |
| L-Mod | 0/164 | 0/378 | 0/175 |
| SmolLM2-135M | 0/164 | 10/378 = 2.646% | 0/175 |
| Pythia-160M | 1/164 = 0.610% | 0/378 | 0/175 |
| Pythia-70M | 0 | 0 | 0 |
| TinyStories-33M | 0 | 0 | 0 |

Raw JSONL ทั้ง 6 โมเดลครบทุกข้อบน drive D. Poster จริง 3 ภาพอยู่ที่
`results/code_benchmarks/posters/`. ไม่มี poster SWE เพราะไม่มีคะแนนจริง

Timeline/บทสนทนาระบุว่า generation นี้เริ่มก่อน KV cache integration และความเร็วที่ผู้ใช้เห็นสอดคล้องกับ
uncached decode; แต่ generation receiptไม่ได้เก็บ runner hash จึงพิสูจน์ source revisionย้อนหลังไม่ได้.
Current `scripts/run_code_benchmarks.py` ใช้ KV สำหรับ PQodeแล้ว. ตารางเวลาต่อไปนี้จึงต้องเรียกว่า
`historical generation timing / exact cache path unverified` ไม่ใช่ benchmarkของ current cached runtime:

| Model | HumanEval+ sec | MBPP+ sec | LCB sec |
|---|---:|---:|---:|
| L-Mod | 674.1 | 1,507.3 | 5,175.6 |
| C-QTok | 655.1 | 1,439.0 | 1,681.5 |

Claude ต้องตรวจ `eval/code_benchmarks.py`, `scripts/run_code_benchmarks.py`,
`scripts/score_code_benchmarks.py`: prompt exactness, extraction, dataset revision/hash, EvalPlus version,
LCB v6 selection, timeout, Docker restrictions, task resumption, and protected-eval contamination

### SWE-bench Verified

- 500 tasks ยังไม่รัน
- ผู้ใช้สั่งหยุดไว้จนกว่า KV cache พร้อม
- การเริ่มใหม่ยังต้องขอคำสั่งผู้ใช้, ใช้ official Docker harness และย้าย Docker store/image ไป drive D
- ก่อนหน้านี้ผู้ใช้ลด model set ที่สนใจเป็น Pythia-70M, L-Mod และ PQode; ห้ามกลับไปรัน 6 ตัวเอง

### 6.1 Master benchmark ledger — baseline 4 ตัว + โมเดลเรา 2 ตัว

ส่วนนี้เป็น index รวมเพื่อไม่ให้ Claude อ่านคะแนนตกหล่น. ทุกค่าเป็นเปอร์เซ็นต์และปัดทศนิยมสองตำแหน่ง;
ให้ถือ JSON receipts ที่ระบุด้านล่างเป็น source of truth. `0.00` หมายถึงรันและได้ศูนย์ ส่วน `NOT RUN`
หมายถึงไม่มีคะแนนจริงและห้ามแปลงเป็นศูนย์.

Normal/reasoning/language benchmarks:

| Model / exact arm | HellaSwag acc_norm | ARC-C acc_norm | PIQA acc_norm | WinoGrande acc | MMLU acc_norm | GSM8K acc (200) | LAMBADA acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C-QTok no-KD** (`step_000006000`) | 27.20 | 20.82 | 53.10 | 50.36 | 23.19 | 1.00 | 11.82 |
| **L-Mod / Legacy+Modern-32k** (`step_000004226`) | 26.98 | 20.48 | 53.48 | 48.86 | 22.97 | 0.50 | 9.64 |
| `HuggingFaceTB/SmolLM2-135M` | 43.86 | 29.44 | 68.72 | 52.96 | 26.24 | 1.00 | 22.64 |
| `EleutherAI/pythia-160m` | 30.25 | 23.46 | 62.02 | 51.22 | 23.12 | 1.50 | 20.46 |
| `EleutherAI/pythia-70m` | 27.09 | 21.33 | 59.03 | 53.04 | 22.96 | 1.00 | 12.45 |
| `roneneldan/TinyStories-33M` | 27.22 | 23.38 | 52.99 | 52.33 | 24.28 | 0.50 | 3.95 |

Code benchmarks, zero-shot direct completion, greedy pass@1:

| Model / exact arm | HumanEval+ (164) | MBPP+ (378) | LiveCodeBench v6/test6 (175) | SWE-bench Verified (500) |
|---|---:|---:|---:|---:|
| **C-QTok no-KD** | 0/164 = 0.00% | 0/378 = 0.00% | 0/175 = 0.00% | **NOT RUN — paused** |
| **L-Mod / Legacy+Modern-32k** | 0/164 = 0.00% | 0/378 = 0.00% | 0/175 = 0.00% | **NOT RUN — paused** |
| `HuggingFaceTB/SmolLM2-135M` | 0/164 = 0.00% | 10/378 = 2.65% | 0/175 = 0.00% | **NOT RUN — not in latest SWE scope** |
| `EleutherAI/pythia-160m` | 1/164 = 0.61% | 0/378 = 0.00% | 0/175 = 0.00% | **NOT RUN — not in latest SWE scope** |
| `EleutherAI/pythia-70m` | 0/164 = 0.00% | 0/378 = 0.00% | 0/175 = 0.00% | **NOT RUN — paused** |
| `roneneldan/TinyStories-33M` | 0/164 = 0.00% | 0/378 = 0.00% | 0/175 = 0.00% | **NOT RUN — not in latest SWE scope** |

Evidence mapping:

- baseline normal six tasks: `results/m2_benchmarks/benchmark_table.json`
- baseline GSM8K: `results/m2_benchmarks/baseline_gsm8k_current.json`
- C-QTok normal+GSM8K: `results/m2_benchmarks/c_qtok_nokd_mb4_6000_final.json`
- L-Mod normal+GSM8K: `results/m2_benchmarks/l_mod_40m_final.json`
- code score summary: `results/code_benchmarks/core_results.json`
- generation row counts/hashes/timing: `D:\PQode\M2Data\code_benchmark_results\generation_receipt.json`

ข้อควร audit: baseline normal tasks เป็น historical runคนละเวลาจากสอง PQode arms; เฉพาะ baseline GSM8K
ถูกรันเพิ่มด้วย current runner. นอกจากนี้ `benchmark_table.json` บันทึก LAMBADA baseline `n=30,918`
ขณะที่ dataset task countที่ตั้งใจคือ 5,153; Claudeต้องตรวจ scorer/count semanticsก่อนอ้าง sample countหรือ CI.
ห้ามสร้างคะแนนรวมเฉลี่ยข้ามตาราง เพราะ metric, จำนวนข้อ, protocolและ provenanceต่างกัน.

## 7. อาการจริงจาก interactive chat/completion

ทั้งสอง checkpoint เป็น base completion model ไม่ใช่ chat/instruction SFT การใส่ chat template อย่างเดียว
ไม่สร้าง instruction-following หรือ “think state”

ตัวอย่างที่ผู้ใช้พบ:

- C-QTok default PQR, prompt `hello` → พ่น `[C][B][P][R][X#1]` boilerplate โจทย์แข่งขันทั่วไปจนชน
  max tokens แทนตอบทักทาย
- C-QTok chat, `hello` → hallucinated biography “Stereo Craft Association” ซ้ำ ๆ ถึง 256 tokens
- C-QTok Thai, `สวัสดี` → ต่อข้อความเอกสาร “รายการ ๑๔๐ ... ประกาศ ณ ...” ไม่ใช่คำทักทาย
- `Write a Python function named add...` → สร้างข้อจำกัด n≤3e5 และแผน dynamic programming ที่ไม่เกี่ยวข้อง
  ไม่มีฟังก์ชันถูกต้องใน 256 tokens
- raw completion `def add(a, b): return` → `a.divide(a, b)` แล้ว duplicate invalid defs/indentation
- L-Mod Thai → วน “User is a user-friendly...” ถึง max tokens
- L-Mod `hello` บาง sampling ให้ประโยคอังกฤษสั้นและ EOS ได้ แต่ไม่สม่ำเสมอ

สิ่งนี้อธิบาย score code = 0 ได้ตรงกว่า “architecture เสีย”: pretraining สอน next-token distribution แต่ไม่ได้
สอน contract `prompt → ฟังก์ชันที่ถูกต้อง`, entry point, concise answer, EOS และ compile/test discipline.
Grounded overlay ที่ซ้ำ 25–26 รอบยังเสี่ยงสอนรูปทรง PQR boilerplate มากกว่าสาระของโจทย์

## 8. KV cache ที่เขียนให้ทั้ง L-Mod และ C-QTok

สถานะ: `REFERENCE IMPLEMENTATION VALIDATED`, ยังไม่ใช่ production serving kernel

ไฟล์หลัก:

- `model/kv_cache.py`
- `model/layers.py`
- `model/transformer.py`
- `eval/benchmarks.py`
- `eval/code_benchmarks.py`
- `serving/model_roles.py`
- `scripts/chat_pqode.py`
- `tests/test_kv_cache.py`
- `scripts/benchmark_kv_cache.py`
- `docs/M2_KV_CACHE.md`

แนวทาง:

- L-Mod GQA เก็บ K/V หลัง RoPE แบบ `n_kv_heads` โดยยังไม่ repeat เป็น query heads
- C-QTok MLA เก็บ normalized compressed `c_KV` + shared decoupled-RoPE key; 192 elements/token/layer
- local C-QTok cache retain semantic anchor union recent window; final global layerเก็บทั้งหมด
- absolute position เดินต่อแม้ cache local ตัด token เก่า

ผล `results/m2_benchmarks/kv_cache_validation.json`, prompt 1,800 + decode 16, RTX 4070:

| Model | Uncached tok/s | Cached tok/s | Speedup | Cache bytes | Parity |
|---|---:|---:|---:|---:|---|
| L-Mod | 51.58 | 84.19 | 1.632× | 22,489,344 (~21.45 MiB) | tokens equal; max logit diff 1.14e-5 |
| C-QTok | 35.35 | 72.47 | 2.050× | 6,966,152 (~6.64 MiB) | tokens equal; max logit diff 1.43e-5 |

C-QTok local layersเก็บ 1,023 tokens หลัง decode ส่วน global layerเก็บ 1,816; นี่อาจถูกตาม
`W-1 historical + current query` แต่ Claude ต้องตรวจ off-by-one เทียบ training mask ให้ชัด

สิ่งที่ต้อง audit เพิ่ม:

- absorbed MLA algebra สำหรับ Q/K/V/O projection และ dtype accumulation
- RoPE absolute positions เมื่อ local cache discontinuous
- anchor หลาย segment, latest segment, batch>1, padding, packed rows และ anchor ที่ถูก truncate
- local retention `W` เทียบ `W-1`, context overflow และ cache invalidation
- memory report ว่านับ capacity หรือ live storage, allocator overhead และ dtype ถูกหรือไม่
- batch decode, beam/candidate branching, prefill chunking และ stop token
- parity หลาย seeds, sampling, context 1/1023/1024/1025/2048 และเกิน native context
- cache ยังเป็น eager PyTorch ไม่มี static bucket, CUDA graph, fused kernel หรือ paged allocator
- chat CLI พิมพ์ “anchors latest [U] IDs 11/12” แม้เลือก `--template chat` ที่ไม่ได้ใส่ anchors;
  เป็นข้อความ misleading และอาจทำให้ผล chat ต่างจาก grounded training format

KV cache เปลี่ยนความเร็ว/หน่วยความจำ ไม่ได้เพิ่มความฉลาด และไม่จำเป็นต้อง retrain checkpoint เดิม

## 9. MTP, speculative decode, candidate system และ think state

### MTP

- training objective ใน `model/transformer.py` เป็น NTP + 0.1 × mean sequential MTP depths 1–6
- `mtp_draft()` มีอยู่ และ `serving/speculative.py` มี reference prompt-lookup-first → MTP fallback →
  greedy verification
- ordinary chat/KV decode และ code benchmark ยังใช้ NTP ทีละ token ไม่ได้ใช้ hybrid speculative loop
- verifier reference ยัง forward full combined sequence และไม่ได้รวม KV cache จึงยังไม่มี end-to-end speed receipt
- MTP คือ heads ทำนาย token ล่วงหน้า ไม่ใช่ hidden reasoning หรือ think state

### Candidate 2 → adaptive 6

Reference code ยังอยู่:

- `serving/adaptive_candidates.py`
- `serving/model_candidates.py`
- `serving/model_roles.py`
- `tests/test_adaptive_candidates.py`
- `tests/test_model_roles.py`

Policy ที่เขียนไว้: default 2; agreement >0.8 ตอบ, <0.2 บอกไม่มั่นใจ, ช่วง 0.2–0.8 ขยายรวม 6
แล้ว role-separated critic/judge และ final blind verifier

แต่สถานะเป็น `REFERENCE/PROTOTYPE` เพราะ:

- ไม่ได้เชื่อม chat CLI, benchmark หรือ production server
- current agreement คือ `sum(p²)` ของ full-vocabulary ที่ **token แรก** ไม่ใช่ answer-level independent-candidate agreement
- beam enumeration จาก logits เดียวไม่พิสูจน์ independence ของคำตอบ
- base 30M core ที่ยังทำ code task ไม่ได้ไม่น่าเชื่อถือในบท critic/judge ของตัวเอง
- threshold ยังไม่มี calibration บน held-out pass/fail labels

ห้ามบอกผู้ใช้ว่าระบบ adaptive candidate “พร้อมใช้จริง” จนกว่าจะ integrate และวัด selector accuracy,
pass@k, accepted answer accuracy, latency, VRAM และ failure modes

### Think/tool state

- checkpoint 40M ไม่มี reserved `<think>/<answer>` contract หรือ hidden-state controller ที่ train แล้ว
- PQR visible tags ไม่ใช่ hidden reasoning
- `configs/m2_agent/agent_protocol_v1.json` เป็น machine-readable action/sidecar schema แต่ยังไม่ใช่ training
  corpus, model head หรือ agent runtime ที่ checkpoint ใช้ได้
- หากต้องการ tool/web/python agent ต้องทำ SFT/trajectory + sandboxed runtime + observation-uptake eval แยก

## 10. Mutation+tests: สิ่งที่มีจริงและสิ่งที่ยังขาด

Folder ที่ผู้ใช้ถามถึงมีอยู่จริง:

`D:\PQode\M2Data\raw\J14_handmade\PQR_repairs\pqr_repairs.jsonl`

raw active ถูกสลับเป็น V5 แล้ว:

- 1,000 JSONL rows, 26,497,653 bytes, SHA-256 `89b38f39...`
- 500 complete TRACE/REPAIR pairs; target outcomes PASS_FIRST_TRY 500/PASS_AFTER_REPAIR 500
- receipt checks schema, record/artifact IDs และ pair completeness ผ่าน; duplicate 0
- 960 records ใช้ external case split; independent จริง 40 records/20 problems
- raw เดิม 540 rows ถูก backup เป็น
  `pqr_repairs.before_v5_540.jsonl`, SHA-256 `ef037e20...`

V5 เป็น PQR/TACO repair material ที่มี execution casesและ quality tier `EXECUTION_GATED_V2` แต่ receipt
รักษา shadow provenance ไว้และไม่ได้อัปเกรด external case split ให้เป็น independent. มันไม่ใช่ output ของ
frozen-repository hard-sandbox mutation machine จึงใช้เป็นแหล่ง SFT/repair หลัง audit ได้ แต่ห้ามนับแทน
12,825 repo mutation jobs หรือเรียกว่า hard-Docker repo-admitted โดยอัตโนมัติ

`results/m2_2arm_40m/mutation_supply_audit.json` พบ 10 repos, 2,565 test-covered modules และ
32,497 static mutation candidates (cap 20/module), มากกว่า floor 12,825 ใน §15

แต่ static candidate ยังไม่ใช่ data. Admission ที่ถูกต้องต้องพิสูจน์ใน hard sandbox อย่างน้อย:

1. original passes reproducibly
2. mutant fails reproducibly
3. reset แล้ว original หลัง mutation passes
4. provenance/image/test selection/diff immutable
5. จากนั้นค่อย convert เป็น training record โดยไม่ชน protected eval และไม่รั่ว split

### Final main execution receipts — Gemini run, independently re-audited

**Attribution ที่ต้องบอก Claude ให้ถูก:** Gemini เป็นผู้รัน/เฝ้าและรายงาน mutation ชุดสุดท้าย ไม่ใช่ Claude.
ข้อความแชตของ Gemini เป็นเพียง run log; ตารางด้านล่างมาจากการอ่าน final receipt/JSONL/row artifactsบน
เครื่องซ้ำเมื่อ 2026-08-25. Claude ต้องตรวจซ้ำจาก artifactsเอง ห้ามรับคำว่า “100% complete” จากแชตเป็น
source of truth.

| Repo | Jobs | Exec-admit | Original unstable | Mutant survived | Materialization reject | Timeout / nondeterministic | Training-admit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hydra | 666 | 5 | 644 | 16 | 1 | 0 / 0 | 0 |
| Pydantic | 1,378 | 383 | 161 | 826 | 8 | 0 / 0 | 0 |
| Conan | 3,971 | 475 | 2,366 | 934 | 22 | 3 / 171 | 0 |
| Dask | 1,950 | 195 | 1,470 | 115 | 2 | 168 / 0 | 0 |
| Bokeh | 3,289 | 0 | 2,957 | 0 | 332 | 0 / 0 | 0 |
| DVC | 3,268 | 0 | 3,022 | 0 | 246 | 0 / 0 | 0 |
| Moto | 4,796 | 1,036 | 1,249 | 2,020 | 490 | 1 / 0 | 0 |
| Modin | 2,561 | 0 | 2,521 | 0 | 40 | 0 / 0 | 0 |
| MONAI | 5,987 | 0 | 5,857 | 50 | 80 | 0 / 0 | 0 |
| Pandas | 4,631 | 0 | 4,331 | 0 | 300 | 0 / 0 | 0 |
| **รวม final main receipts** | **32,497** | **2,094** | **24,578** | **3,961** | **1,521** | **172 / 171** | **0** |

Final audit invariants ที่ผ่าน:

- final receiptครบ 10/10 repos; `jobs = row JSON files = executions.jsonl lines = 32,497`.
- `job_id` ไม่ซ้ำทั้งชุด 32,497 รายการ และตรงกับชื่อ row fileทุกตัว.
- SHA-256 ของ contract/output ตรง receiptทั้ง 10; canonical per-row receipt hashตรงทุกแถว.
- decision sumsตรง receipt; admitted flagตรง `ADMIT_ORIGINAL_PASS_MUTANT_FAIL`ทุกแถว.
- admitted 2,094 แถวผ่าน **classifier exit-code invariant** ที่บันทึกไว้: originalสอง phase pass,
  mutant-first/repeat fail และไม่มี phase timeout. ในจำนวนนี้ V1 bulk 1,058 ใช้ temporal phase orderเดิม;
  grouped V2/Moto 1,036 มี phase-order blockerด้านล่าง.
- `python -m pytest -q tests/test_v7_mutation_grouped.py tests/test_v7_mutation_execution.py
  tests/test_v7_mutation_supply.py` = **53 passed**.
- ณ final auditไม่มี `pqode-v7*` Docker containerหรือ mutation runner/supervisor processค้างอยู่.
- pilot/validation receiptsเก่ายังแยกต่างหาก; ห้ามเอามาบวกกับ main 2,094 เพราะเสี่ยง double-count.

**BLOCKER ที่พบภายหลังจากอ่าน in-container source:** grouped runnerใน
`docker/coqtok_v7_mutation_bulk/group_phase_runner.py` รันลำดับจริงเป็น
`original_before → original_after → mutant_first → mutant_repeat`, ไม่ใช่
`original_before → mutant_first → mutant_repeat → original_after`. Originalสอง phaseยังถูก shareให้ทุก
candidateใน groupเดียวกัน. `run_phase()` reset source treeจาก immutable seedทุกครั้งจึงลด contaminationจากไฟล์,
แต่ original phaseที่ชื่อ “after” ไม่ได้เกิดหลัง mutantและไม่ตรวจ external/container side effectหลัง mutation.
ดังนั้น **grouped V2 receipts**พิสูจน์ “baselineผ่านสองรอบ + mutantตกสองรอบ” แต่ยังไม่พิสูจน์ strict
post-mutation restorationตามชื่อ phase. ใน final admitted set ปัญหานี้กระทบ Moto **1,036** รายการ;
Hydra/Pydantic/Conan/Daskรวม **1,058** ใช้ V1 bulk runnerซึ่งลำดับเป็น
`original_before → mutant_first → mutant_repeat → original_after`. Claudeต้องตัดสิน normative requirementจาก
§15, แก้ grouped phase order/isolationและ rerunหรือ recertify Motoใน output rootใหม่ก่อนเรียก total2,094 ว่า
Gold Standard; ห้ามแก้ receiptย้อนหลัง.

Admission gateยังรับ mutantทุกตัวที่ exit nonzeroซ้ำโดยไม่บังคับ pytest failure class/fingerprintเดียวกัน:

- admitted 2,058 รายการ exit 1ทั้งสองรอบ; 22 รายการ exit 2; 12 รายการ exit 4; 2 รายการ exit -9.
- มี admittedอย่างน้อย 1 รายการไม่มี diagnostic output, 6 รายการ outputถูก truncate และ exit -9สองรายการควร
  quarantine. จึงไม่จริงที่ว่า stack trace/error “ครบถ้วนทุกคู่”.
- classifierตรวจเพียง pass/fail determinism ไม่ตรวจ normalized failure fingerprint, mutation causality,
  equivalent-mutant status, patch naturalness, protected-eval contamination หรือ training loss policy.
- เพิ่ม tiering: assertion/test failureที่ fingerprintตรงกันสองรอบเป็น Tier A; import/collection failureเป็น Tier B;
  pytest usage error, signal kill, empty/truncated evidenceเป็น quarantineจน manual/automated secondary gateผ่าน.

ข้อควรแก้ใน orchestration ก่อนใช้ซ้ำ: `scripts/run_all_remaining_mutation_batches.py` log child nonzero exit
แล้ว continue และท้ายสุดยังพิมพ์ `ALL ... COMPLETE` โดยไม่ return failure. ครั้งนี้ final receiptsผ่าน independent
auditจึงยืนยันผลได้ แต่ข้อความจบของ scriptเองไม่ใช่ completion gate. นอกจากนี้ Gemini ขยาย grouped CLI worker
boundเป็น 1..16เพื่อใช้ 12 workers; mutation regression 53 ข้อผ่าน แต่ Claudeยังต้อง review resource/contract
semanticsและเพิ่ม orchestrator final-receipt test.

0-admitในห้า repoไม่ใช่หลักฐานว่า candidateไม่มีคุณภาพ เพราะ original environment/preflightล้มจำนวนมาก.
นับ signatureจาก `original_before` rowsจริงได้ดังนี้:

- Bokeh: 2,957/2,957 เป็น `PackageNotFoundError: No package metadata was found for bokeh`; ไม่มี
  Chrome/Selenium signatureใน captured evidence. คำอธิบายว่า Bokehตกเพราะ Headless Chromeยังไม่มีหลักฐานใน runนี้.
- DVC: 3,021/3,022 เป็น conftest resource-limit `not allowed to raise maximum limit`, อีก1เป็น pytest usage;
  ไม่ใช่ networkเป็นเหตุหลักของ runนี้.
- Modin: 2,492 missing `boto3`, 9 missing `nbformat`, 20 missing `numpydoc`; เป็น image dependency gap.
- MONAI: 2,940 มี DNS/network fetch failure, 587 missing Ignite, 20 native/ninja build failure; ที่เหลือเป็น
  original failuresกลุ่มอื่น. Network claimถูกบางส่วนสำหรับ MONAIเท่านั้น.
- Pandas: 4,331/4,331 missing compiled extension `pandas._libs.pandas_parser`; ข้อนี้ตรงกับ evidence.

อย่าใช้ raw admit/jobs 10–28% เรียกว่า “mutation-testing industry standard” โดยไม่มี protocol-equivalent source.
ตัวเลขนั้นปน image failure/materialization/timeout. เมื่อใช้เฉพาะ deterministic baseline-stable outcomes
`admit/(admit+survived)`, runนี้ได้ Hydra23.8%, Pydantic31.7%, Conan33.7%, Dask62.9%, Moto33.9% และ
รวม34.6% (2,094/6,055). นี่เป็น internal conditional kill yield ไม่ใช่ค่าที่เทียบ paper/toolอื่นได้โดยตรง.
`MUTANT_SURVIVED` อาจมาจาก test coverage gap, equivalent mutation, weak selected testsหรือ masked behavior;
ไม่ใช่ coverage gapอย่างเดียว.

รอบ salvage ต้องสร้าง image/environmentใหม่แบบ immutable, preflight original test groupsก่อน fan-out และรันเฉพาะ
rejected strataที่เกี่ยวข้องเข้า output rootใหม่; ห้าม overwrite final receiptsชุดนี้.

คำว่า `training_admitted=0` สำคัญที่สุด: hard-sandbox execution-admitted 2,094 รายการยังไม่ได้ convert
เป็น PQR repair records/shards ที่ตรวจ lineage, protected split, minimal patch, role/loss mask และ tokenizerแล้ว.
จึงยังไม่อยู่ใน active V5 overlay, training shards หรือ checkpointใด ๆ. ถ้า convert 2,094 ผ่านทั้งหมด ก็ยังขาด
**10,731 unique jobs** จาก Full-v7 evidence floor 12,825; ณตอนนี้ strict training-admitted deficitยังเป็น
**12,825** เพราะ training-admittedจริงเท่ากับศูนย์.

Full-v7 12,825 ไม่ใช่กฎคณิตศาสตร์ที่ทำให้ optimizer รันไม่ได้ แต่เป็น evidence floor สำหรับคำกล่าวอ้างว่า
“mutation+tests เป็นแกนข้อมูลหลักของ Full-v7”. ถ้าผู้ใช้เลือก train ก่อนครบ ต้องตั้งชื่อ variant ว่า
`C-QTok-v7-architecture / provisional-data` อย่างซื่อสัตย์ ห้ามเรียก strict Full-v7

## 11. Test status ณ handoff

คำสั่งที่รัน:

```powershell
python -m pytest -q tests/test_coqtok_architecture.py tests/test_kv_cache.py `
  tests/test_two_arm_v7_protocol.py tests/test_adaptive_candidates.py `
  tests/test_model_roles.py tests/test_eval_loss_masks.py
```

ผล: 30 passed, 1 failed

Forensic recheck 2026-08-24 หลังขยาย handoff (ไม่ใช้ GPU):

- architecture + ladder + KV + speculative + adaptive candidates + model roles: **59 passed in 4.44s**.
- two-arm protocol + eval loss masks: **4 passed, 1 failed in 1.53s**; failureเดียวกันด้านล่าง.
- independent `ModelConfig` recountยืนยัน D8/D12/D16 core/aux/totalตรงตารางใน Gate1; arithmetic assertions
  สำหรับ final exposure, MTP6, 30× targets, ceil stepsและ≤2/3-epoch corpus floorsผ่านทั้งหมด.
- final mutation forensic recheck 2026-08-25: grouped/execution/supply regression **53 passed** และ
  independent scanของ 32,497 JSONL rows/receiptsได้ `ERROR_COUNT=0`; รายละเอียดอยู่ §10.

Failure:

`tests/test_two_arm_v7_protocol.py::test_c_qtok_command_uses_frozen_factory_and_grounded_kd_contract`

Test เดิมคาดว่า command ต้องมี byte-KD flags แต่ `training_command(..., c_byte_kd=False)` เปลี่ยน default ตามคำสั่ง
ผู้ใช้ที่เอา teacher ออก นี่คือ spec/test debt: แก้ test และ naming ให้ no-KD สอดคล้องกัน ห้ามแก้ด้วยการเปิด teacher
กลับมาเอง และควรเก็บ test แยกสำหรับ optional KD ablation

## 12. สเปกและลำดับงานสำหรับรอบ ~120M

### หลักใหญ่

“120M” ต้องหมายถึง **core inference LM parameters** ไม่รวม auxiliary MTP. ต้องรายงานสามคอลัมน์เสมอ:
core, auxiliary, total trainable. หากนับรวม MTP โมเดลที่เรียก 120M อาจกลายเป็น 175–222M trainable

Full-v7 §16.4 บังคับภาระการพิสูจน์ที่ scale นี้: ใช้สามความลึกเพื่อ fit `L*(N)` ไม่ใช่เดาความลึกตัวเดียว

### Gate 0 — Freeze software/reproducibility

- Claude audit findings จบและ blocker ถูกแก้
- repo clean commit หรือ immutable source bundle/hash
- lock Python/Torch/CUDA/Docker/dataset revisions
- test no-KD contract ผ่าน
- checkpoint save/resume determinism smoke ผ่าน รวม RNG/data cursor/scheduler
- receipts ใช้ชื่อ run-specific และ immutable; ห้าม overwrite `full_v7_validation.json`

### Gate 1 — Matched-parameter depth screen (~120–127M core)

เสนอสามแขนที่ head dim 64, QTok16k, MLA และ SwiGLUประมาณ8/3 โดย core spreadประมาณ1.14%:

| Arm | Layers | d | FFN | Heads/KV heads | MLA q rank | Core params | Aux MTP6 | Totalถ้า MTP6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D8 | 8 | 1,152 | 3,072 | 18/2 | 256 | 125,655,168 | 96,023,808 | 221,678,976 |
| D12 | 12 | 960 | 2,560 | 15/3 | 192 | 127,085,760 | 66,748,800 | 193,834,560 |
| D16 | 16 | 832 | 2,176 | 13/1 | 192 | 125,271,872 | 50,181,504 | 175,453,376 |

ทำ depth screen ด้วย `MTP=0` เพื่อไม่ให้ auxiliary params ที่ต่างกันมหาศาล confound depth.
ใช้ tokenizer/data order/global batch/LR sweep/context และ token exposure เท่ากันทุกแขน เริ่ม screen สั้น เช่น
400M tokens/arm, 1 seed; confirm top 2 ด้วย seed เพิ่มก่อนเลือก Pareto. ถ้าคุณภาพต่างไม่เกิน preregistered
ประมาณ0.5% ให้เลือกตัวที่ throughput/VRAM ดีกว่า ตาม §16

อย่าตรึงตารางนี้โดยไม่ตรวจ exact counter และ profiler อีกครั้ง โดยเฉพาะ odd heads, kernel efficiency,
global-layer cadence และ MTP cost

### Gate 2 — Tokenizer recheck

QTok-16k V2 เป็น default แต่ §15.2 ระบุว่า corpus regime โตเกิน 3× ต้องเปิดคำถาม tokenizer ใหม่
รอบ 40M ใช้ corpusประมาณ0.6B tokens ขณะที่ 120M@30× อยู่ราว3.76–3.81B (>6×)

- rerun small controlled QTok 12k/16k/24k Protocol-B ที่ data sample/shape ใกล้ 120M
- วัด quality, fertility ไทย/อังกฤษ/code, embedding tax, throughput และ memory
- คง QTok16k เว้นแต่ challenger ชนะ gate ที่ preregister; ห้ามเปลี่ยนจากความรู้สึก

### Gate 3 — Data/admission/shards

- hard mutation execution pipelineจบครบ 32,497 jobsแล้ว; freeze 10 final receiptsและ convert
  execution-admitted 2,094 → training-admitted อย่างตรวจสอบได้
- ถ้าจะอ้าง strict Full-v7 ต้องมีอย่างน้อย 12,825 **unique concrete training-admitted jobs**
- original pass/mutant fail/fixed pass, deterministic, minimal patch, immutable receipts
- repository/problem/family/ancestry split; protected benchmark identity/fingerprint scanก่อนและหลัง transform
- no train item จาก HumanEval(+), MBPP(+), LCB, SWE-bench Verified, GSM8K หรือ protected set
- ห้ามทำ materialized repetition 25× ของ PQR จำนวนเล็กเพื่อปั๊ม row share
- report unique tokens, exposure tokens และ epochs; มี unique pool พอให้วนไม่เกิน 2–3 epochs
- build shards ใหม่บน drive D; hash content/mask/tokenizer/source receipt ทุก shard
- loss mask: context/environment/failed candidate/padding ไม่เป็น target; verified answer/fix/EOS เป็น target

เริ่มจาก M1.7 recipe ที่มีหลักฐาน แต่ถือเป็น hypothesis ที่ต้องวัด:

- overall: Thai natural 17%, English natural 45%, non-synthetic code/SWE 27%, symbolic math 6%,
  all synthetic 5%
- stages: broad pretraining 82.5%, quality/knowledge anneal 12.5%, SWE/reasoning midtraining 5%
- code domain: source 36, repo context 14, tests 11, docs 8, config/build 4, diffs 7,
  issues/review 3, repair 5, algorithmic 3, execution 2, synthetic verified 7 (% ภายใน code)
- FIM: 45% eligible code; PSM/SPM 50/50; ห้าม cross-file middle ที่ context ไม่ครบ

เพราะ Project Qode เน้น code ให้ preregister ablation codeประมาณ27% เทียบ33% แทนเพิ่มโดยไม่วัด

### Gate 4 — Native context และ long-context design

ข้อเสนอรอบ ~120M: **native 8K**, local windowเริ่มที่2K, anchor cap256, RoPE thetaเริ่ม100k แล้ววัด

เหตุผล: 120M เป็น scale สำหรับพิสูจน์ local/global/anchor/KV/long-data ก่อนเดิมพัน native64K ที่ 676M.
ไม่ควร train 128K เพียง 500 steps แล้วอ้างว่า 64K “จำแม่นกว่า”; ความยาวที่สูงกว่าไม่แทนข้อมูล coherent,
position coverage และ retrieval/needle/repo eval

ตัวอย่าง starting curriculum ที่ต้อง ablate ไม่ใช่ค่าศักดิ์สิทธิ์:

- broad 82.5%: token-weighted 70% ที่2K, 25% ที่4K, 5% ที่8K
- quality anneal 12.5%: 40%/40%/20%
- SWE 5%: 10%/30%/60%, เน้น coherent repo/test/diff context

วัด FLOPs ไม่ใช่แค่ token count เพราะ global attention costโตตาม context². ที่ 8/12/16 layers และ
`attention_every_n=8` จำนวน global layersไม่เท่ากัน ต้อง profile และอาจต้อง match training compute เพิ่มเติม

เป้าระยะ 676M: native64K เป็น product goal ได้ และ extension128K–256K เป็น experiment แต่ current
“periodic/full global layer” อาจแพงเกินไปที่64K. ต้องพิสูจน์ block-sparse/local+landmark/retrieval design,
FlashAttention kernel, paged KV, real 64K data, RoPE/YaRN/LongRoPE choice และ RULER/needle/multifile
eval ก่อน freeze. 120M ไม่ควรถูกโฆษณาว่ารองรับสิ่งนั้นจาก config อย่างเดียว

### Gate 5 — Objective/MTP/speculative path

- no teacher/KD ใน production run ตามคำสั่งผู้ใช้
- base objective NTP; z-loss 1e-4
- หลังเลือก trunk ทำ controlled MTP ablation depth 0/2/4/6 และ weight 0.05/0.1
- MTP6 auxiliary cost ตามตารางสูงมาก; ต้องชนะด้าน quality หรือ **end-to-end accepted tok/s** หลัง verification
  จึงเก็บไว้ ไม่ใช่ชนะเพียง MTP loss
- integrate prompt-lookup-first + MTP fallback + target verification + KV cache ให้ครบก่อน final MTP decision
- แยก training depth จาก decode draft limit ตาม §15

### Gate 6 — Optimizer, batch และ 30× budget

ห้าม copy peak LR 6e-4 จาก 40M โดยไม่ sweep. เริ่ม pilot 2.5e-4 / 3.5e-4 / 4.5e-4 ที่ fixed tokens,
เลือกด้วย protected dev loss + stability + code diagnostics. Suggested base: AdamW β=.9/.95, wd=.1 เฉพาะ
2D non-embedding weights, clip1, BF16 compute, FP32 master/norm/softmax/loss, warmupประมาณ1%, cosine→10%

Global batch targetเริ่ม 524,288 หรือ786,432 tokens/update แล้ว profile. Micro-batchเลือกจาก measured
tok/s/MFU/VRAM (1/2/4 และ activation checkpointing) ไม่ใช่เลือกเลขสูงสุด; ใช้ grad accumulation ชดเชย

ถ้าใช้ 30× ของ **actual core** และ global batch 786,432:

| Selected shape | 30× target tokens | Steps (ceil) | Actual exposures |
|---|---:|---:|---:|
| D8 | 3,769,655,040 | 4,794 | 3,770,155,008 |
| D12 | 3,812,572,800 | 4,848 | 3,812,622,336 |
| D16 | 3,758,156,160 | 4,779 | 3,758,358,528 |

ไฟล์ `configs/m2_train/corpus_mix_v2.yaml` ปัจจุบันยังเขียน 22× และใช้ 79,319,680 เป็นฐานของ rung
“100M”; เลขนั้นคือ MHA-convention **non-embedding** count ไม่ใช่ actual total. ใน
`configs/m2_train/model_ladder_v1.yaml` รูปทรง GQA เดิมมี actual total 89,805,440,
actual non-embedding 68,833,920 และ nominal MHA total 100,291,200 แต่ `derivation_note` ยังเขียนผิดว่า
100.29M เป็น actual count. ทั้งหมดเป็นคนละ architecture กับสาม C-QTok ~125–127M core arms ที่เสนอ.
นี่เป็น accounting/config blocker: ต้องแก้คำอธิบายและสร้าง config ใหม่โดยบันทึก user decision 30× ชัดเจน;
ห้าม reuse q100m หรือเอา 79.32M ไปคูณ token budget.

ETA ต้องคำนวณจาก profiler ของ config/context จริง:
`ETA hours = remaining exposure tokens / measured end-to-end tok/s / 3600`.
แค่เอา 3.8B หาร throughput C-QTok 40M เดิม 13.9k ก็เกิน75ชั่วโมงแล้ว และ 120M+8K จะช้ากว่า;
local RTX4070 จึงไม่ใช่ target ที่ปลอดภัยสำหรับ full run ควร profile A100/H100 ก่อนเช่ารายชั่วโมง

### Gate 7 — Code-instruction SFT หลัง base pretraining

นี่คือส่วนที่ checkpoint 40M ขาดและตรงกับอาการจริงมากที่สุด

เสนอ high-quality SFT 20–40M **unique assistant-target tokens**, ไม่เกิน 2 epochs โดยมี:

- verified direct function generation ตาม signature/entry point
- compile/test-passing repairs และ mutation pairs
- repo-context/FIM/test-writing/build/config tasks
- bilingual Thai/English instructions และ short conversational control เช่น greeting/clarification
- tool call/result trajectories ภายใต้ schema `configs/m2_agent/agent_protocol_v1.json`
- explicit concise answer, EOS, indentation และ formatting cases

Admission/metrics ระหว่าง SFT:

- parse/syntax-valid rate
- compile rate และ test pass rate
- entry-point/signature match
- EOS-within-budget, premature EOS และ max-token hit rate
- indentation correctness
- duplicate line, repeated n-gram และ degeneration rate
- direct-answer vs PQR-format routing accuracy
- Thai instruction-following และ English guardrail

EOS ต้องเป็น supervised target จริง; padding ต้อง masked. Anti-repetition เริ่มจาก dedup/quality filter,
ไม่ทำซ้ำ boilerplate, short correct targets และ metric gate; unlikelihood loss เป็น ablation ไม่ใช่เปิดอัตโนมัติ

### Gate 8 — Think/tool/candidate serving (หลัง SFT)

- อย่าเรียก MTP ว่า think state
- ถ้าจะมี reasoning state ให้กำหนด reserved tokens/schema, answer boundary, hide/retain policy และ verified
  scratchpad corpus; ทำ think-on/off ablation
- tool actions ต้อง validate schema และรันใน hard sandbox; generated Python ห้ามรันบน host
- candidate default2/adaptive6 ต้องเปลี่ยนจาก first-token collision เป็น answer-level calibrated evidence หรือพิสูจน์
  ว่า metric เดิมทำนาย correctness ได้จริง
- integrate chat/runtime แล้ววัด pass@1, oracle pass@6, selector accuracy, abstention calibration, latency และ VRAM

### Gate 9 — Final evaluation

ก่อนประกาศผล ~120M:

- normal 7-task suite ทุก model บน harness/commit เดียวกัน พร้อม bootstrap CI
- HumanEval+, MBPP+, LCB v6 pass@1 ใน Docker network none
- syntax/entrypoint/EOS/repetition diagnostics ราย checkpoint ระหว่าง train/SFT
- Thai/English capability and instruction tests
- long-context 2K/4K/8K: needle, variable tracking, repo multifile, anchor retention และ perplexity by distance
- KV cached vs uncached token/logit parity และ end-to-end generation speed
- MTP hybrid accepted-token distribution และ real speedup
- candidate controller tests ถ้าเปิดใช้
- SWE-bench Verified เฉพาะหลังผู้ใช้สั่งและ infrastructure gate ผ่าน
- compare equal core params/tokens และ report training FLOPs; อย่าสรุปจาก model name หรือ total incl. MTP

## 13. เป้าหมายที่สมเหตุผลสำหรับ ~120M

ผู้ใช้ต้องการให้ 120M ชนะ L-Mod, C-QTok 40M และหวังชนะ baseline 125/160M นั่นเป็น research target ไม่ใช่
ผลที่ architecture รับประกัน. Gate ขั้นต่ำที่ป้องกันตัวเองได้คือ:

- ชนะ old C-QTok/L-Mod อย่างมี CI บน aggregate ที่ preregister
- ARC-C/MMLU ไม่ต่ำกว่า chance แบบเดิม
- code benchmark ไม่เป็นศูนย์หลัง verified SFT
- syntax-valid/entrypoint/EOS ดีขึ้นมากโดยไม่ทำ general/Thai regression
- throughput/VRAM ต่อ quality ดีกว่า matched dense baseline
- agent targetตาม §15.4 คือ Terminal-Benchประมาณ1–2%/อย่างน้อยไม่เป็นศูนย์ ภายใต้งบเล็ก ไม่ใช่คำกล่าวอ้าง
  ว่าชนะ 4B; ต้องเทียบ modelทั้งคู่ที่ optimizeแล้วภายใต้ latency/VRAM/energyเดียวกัน

อย่าประกาศว่า “เก่งกว่า 125M/160M” จาก benchmark เดียวหรือ delta ต่ำกว่า uncertainty

## 14. Checklist source code ที่ Claude ต้องอ่านทีละไฟล์

### Architecture/training

- `model/config.py`
- `model/coqtok_v7.py`
- `configs/m2_train/model_ladder_v1.yaml`
- `configs/m2_train/corpus_mix_v2.yaml`
- `model/registry.py`
- `model/layers.py`
- `model/transformer.py`
- `model/chunked_ce.py`
- `scripts/train_pqode.py`
- `train/trainer.py`
- `train/optim.py`
- `train/data_loader.py`
- `train/checkpoint.py`
- `train/manifest.py`
- `train/metrics.py`
- `train/coqtok_v7_data.py`

### Tokenizer/data/PQR/mutation

- `train/tokenizer_qtok.py`
- `data_pipeline/pqr/`
- `scripts/build_coqtok_v7_grounded_shards.py`
- `scripts/validate_coqtok_v7_full.py`
- `train/coqtok_v7_mutation.py`
- `scripts/audit_coqtok_v7_mutation_supply.py`
- `scripts/run_coqtok_v7_mutation_bulk.py`
- `scripts/run_coqtok_v7_mutation_grouped.py`
- `scripts/run_all_remaining_mutation_batches.py`
- `scripts/build_pqr_repair_augmentation.py`
- `scripts/build_taco_repair_augmentation.py`

### Inference/serving

- `model/kv_cache.py`
- `serving/speculative.py`
- `serving/adaptive_candidates.py`
- `serving/model_candidates.py`
- `serving/model_roles.py`
- `scripts/chat_pqode.py`
- `tests/test_speculative_serving.py`
- `tests/test_adaptive_candidates.py`

### Evaluation

- `eval/benchmarks.py`
- `eval/code_benchmarks.py`
- `eval/harness.py`
- `scripts/run_2arm_posttrain_benchmarks.py`
- `scripts/run_code_benchmarks.py`
- `scripts/score_code_benchmarks.py`
- protected eval configs under `configs/`
- checkpoint `identity.json`, `integrity.json`, `manifest.json`, run `preflight.json/metrics.jsonl/data_trace.json`
- `D:\PQode\M2Data\code_benchmark_results\generation_receipt.json` และ raw/prepared score files
- `D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048\coqtok_v7_grounded.receipt.json`

## 15. สิ่งที่ห้าม Claude สรุปเกินหลักฐาน

- ห้ามบอกว่า current 40M เป็น strict Full-v7 data run
- ห้ามบอกว่า 32,497 static candidates คือ 32,497 verified repair pairs
- ห้ามบอกว่า final 2,094 execution-admittedถูกใช้ trainแล้วหรือ “พร้อม train ทันที”; training-admitted ยัง 0
- ห้ามบอกว่า Geminiเป็น Claudeหรือว่า Claudeรัน mutationรอบสุดท้าย; Geminiเป็นผู้รัน/รายงานและ Claudeเป็นผู้รับ
  handoffไปตรวจซ้ำ
- ห้ามใช้ validation/overlay V5 ล่าสุดยืนยัน overlay V2 ใน checkpoint
- ห้ามบอกว่า candidate adaptive6 ใช้งานใน chat แล้ว
- ห้ามบอกว่า MTP เป็น think state หรือให้ speedup แล้ว
- ห้ามบอกว่า KV production-ready จาก 16 decode tokens
- ห้ามบอกว่า code benchmark 0 หมายถึง MLA ใช้ไม่ได้; model ยังไม่มี instruction/code SFT
- ห้ามบอกว่า C-QTok 50M core; core คือ30.42M, total incl. MTP คือ50.09M
- ห้ามบอกว่า normal benchmark เป็น compute-matched architecture win
- ห้าม resume SWE, teacher/KD หรือ training ~120M โดยไม่ได้รับคำสั่ง

## 16. Suggested first audit commands (read-only)

```powershell
Set-Location 'C:\Users\OS\3D Objects\Project Qode\pqode'
git status --short
python -m pytest -q tests/test_coqtok_architecture.py tests/test_kv_cache.py tests/test_two_arm_v7_protocol.py tests/test_adaptive_candidates.py tests/test_model_roles.py tests/test_eval_loss_masks.py
python scripts/benchmark_kv_cache.py --device cuda --prompt-tokens 1800 --new-tokens 16 --models l_mod c_qtok --output results/m2_benchmarks/kv_cache_validation_claude_audit.json
```

คำสั่ง KV ใช้ GPU เล็กน้อย; ให้รอหรือข้ามถ้า GPU มีงานผู้ใช้. อย่าเรียก trainer, SWE harness หรือ bulk mutation
ซ้ำใน audit แรก ให้ตรวจ receipts/process ที่มีอยู่ก่อน

## 17. Coverage map ของเอกสารต้นฉบับ — สิ่งที่ summary เดิมไม่ได้เล่า

ความครบของ handoff ไม่ควรวัดจากจำนวนบรรทัดอย่างเดียว แต่ต้องมี disposition สำหรับข้อ normative ทุกข้อ
และมี hash/path กลับไปอ่านหลักฐานเต็ม. `10_COQTOK_V6.md` มี 1,983 บรรทัด/172,535 bytes;
เอกสารนี้ไม่ควร copy ทั้งไฟล์ แต่ Claude ต้องอ่านต้นฉบับครบและใช้แผนที่นี้กันตกหล่น:

| ส่วนใน `10_COQTOK_V6.md` | สิ่งที่วัด/ถก | ข้อสรุปที่ต้อง carry forward |
|---|---|---|
| §§0–1 | context lookup และ syntactic n-gram feature | กลไกสองตัวนี้ตาย/เพดานต่ำ; ห้ามคืนเป็น core feature |
| §2 | quantization, byte-marginal KD, anchor, segment bias, class-MTP | มีทั้งแนวคิดที่รอดและตัวเลขเก่าที่ภายหลังถูกแก้; อ่านร่วม §15 เท่านั้น |
| §3 | เป้า 676M เทียบ 4B | คำกล่าวอ้าง “676M ตบ 4B” ถูกถอน; เป้าที่ป้องกันได้อยู่ §15.4 |
| §4 | v6 spec เดิม | **ถูก §15 แทนที่ทั้งส่วน**; ห้าม implement ตาม §4 โดยข้าม §15 |
| §§5–7 | architecture headroom, CPU measurements, OSM | OSM กลไก/ข้อเสนอไม่ผ่าน evidence; ผู้ใช้ตัด arm เหลือ 2 แล้ว ห้าม resurrect เป็น arm ที่สาม |
| §8 | candidate selection ไม่มี external verifier | แนว majority/selection เดิมบางส่วนถูกถอน; threshold สุดท้ายอยู่ §§12–15 |
| §§9,11 | tokenizer Protocol B หลาย scale | QTok-16k V2 เป็น default ที่มี evidence แต่ corpus regime >3× ต้องเปิดคำถามใหม่ |
| §10 | Mixture of Trajectories/internal branching | ข้อตั้งบางส่วนมีค่า แต่ internal branching/value selector ตาย; ห้ามใส่ OSM/MoT/value head ใน core |
| §12 | independent candidates | candidate ต้องอิสระเพื่อเป็นสัญญาณ; token-level ceiling ต่ำและไม่เท่ากับ answer correctness |
| §13 | adaptive escalation | default 2, middle confidenceค่อยเพิ่มถึง6, low abstain, highตอบ; final verifier ต้อง blind |
| §14 | ตรวจคำวิจารณ์/แก้หน่วย | แก้ speed, KD, class-MTP, candidate และ quant claims; ห้ามอ้างตัวเลข pre-correction |
| §15 | **Full-v7 normative spec** | แหล่งหลักสำหรับ kept/experimental/removed/order |
| §16 | depth Pareto | L8–16 quality saturation; ต้อง fit `L*(N)` ด้วย ~120M/~250M หรือเทรน 676M สองความลึก |

อีกสองแหล่งประวัติที่ Claude ต้องอ่านแบบแยกสถานะ:

- `goal/conversation.md` มี 9,624 บรรทัด/355,493 bytes. เป็นบทสนทนา เป้าหมาย และ decision history;
  ไม่ใช่ frozen spec. ให้ใช้คำสั่งผู้ใช้ล่าสุดชนะคำสั่งเก่า เช่น 2 arms, no-KD, final 40M budget 6000 steps,
  future ~120M ใช้ 30 tokens/core-parameter, SWE paused.
- attachment
  `C:\Users\OS\.codex\attachments\0cb4dbf8-e51d-45cc-97f7-7ba77751beae\pasted-text.txt`
  มี 108 บรรทัด. มันบันทึกจุดเริ่มที่ Claude เคยพบเพียง cost-model และคิดว่าต้อง implement MLA/MTP;
  ต่อมามี trainable implementation แล้ว. Attachment ยังพูดถึง 3 arms รวม OSM/RawByte แต่ผู้ใช้ตัดเหลือ
  **L-Mod = Legacy+Modern32k** และ **C-QTok = CoQTok+QTok16k** เท่านั้น.

ข้อจำกัดของผลสอง arm: นี่เป็น diagonal/package comparison เพราะเปลี่ยนทั้ง architecture และ tokenizerพร้อมกัน.
มันตอบว่า package ไหนดีกว่าในรอบนี้ แต่แยก causal effect ของ CoQTok ออกจาก QTok16k ไม่ได้; ถ้าต้องการ
architecture-only/tokenizer-only conclusion ต้องทำ factorial controls เพิ่ม.

## 18. Training chronology และ token/step/corpus/epoch ledger

### 18.1 Final runs ที่ใช้ประกาศผล

นิยามเพื่อไม่ให้สับสน:

- `corpus tokens` = tokens ที่ materialize อยู่ใน shard set หนึ่งรอบ.
- `exposure tokens` = global-batch tokens ที่ optimizer loop consume; อาจวน corpus.
- `epoch equivalent = exposure tokens / corpus tokens`; ไม่ได้แปลว่าเห็นทุก rowเท่ากันเมื่อ shuffle/overlay sampling.
- `optimizer step` ในตารางคือ canonical final step. Physical attempts อาจมากกว่าเพราะ rollback.

| Arm | Rows/sequences | Corpus tokens | Global batch | Canonical steps | Exposure tokens | Epoch equivalent | Planned FLOPs | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L-Mod final | 284,966 | 583,610,368 | 131,072 | 4,226 | 553,910,272 | **0.949110** | 1.3591e17 | 3.6287 h |
| C-QTok final | 302,176 | 618,856,448 | 131,072 | 6,000 | 786,432,000 | **1.270783** | 5.1892e17 | 15.7230 h |

L-Mod ใช้ micro-batch 4 × sequence 2,048 × grad accumulation 16 = 131,072 tokens/update.
C-QTok final ใช้ค่าเดียวกัน. Target ของ L-Mod คือ 553,859,328 แต่ batch ceiling ทำให้ exposureจริง
553,910,272. C-QTok targetหาร batchลงตัวพอดี.

### 18.2 C-QTok attempts ที่ถูกหยุดก่อน final

ทุกแถวด้านล่างเริ่ม initialization ของตัวเอง; ไม่ใช่ continuation chain เดียว และมีเพียง
`c_qtok_nokd_mb4_6000_retry1` ที่ promote เป็น final checkpoint.

| Run ID | Objective/teacher | micro × accum | Plan | ทำจริง | Exposure จริง | Corpus epochsจริง | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| `c_qtok` | NTP+MTP+byte-KD; SmolLM2 teacher | 1×64 | 4,226 steps / 553,910,272 tokens | metricsถึง step88 | 11,534,336 | 0.018638 | stopped; checkpointล่าสุดเพียง step76 |
| `c_qtok_nokd_mb8_2ep` | NTP+MTP; no-KD | 8×8 | 8,970 / 1,175,715,840 | 9 steps | 1,179,648 | 0.001906 | interrupted smoke; VRAM tight |
| `c_qtok_nokd_mb4_2ep` | NTP+MTP; no-KD | 4×16 | 8,970 / 1,175,715,840 | 17 steps | 2,228,224 | 0.003601 | interrupted smoke; faster than mb8 |
| `c_qtok_nokd_mb4_6000` | NTP+MTP; no-KD | 4×16 | 6,000 / 786,432,000 | 11 steps | 1,441,792 | 0.002330 | abandoned; no checkpoint directory |
| `c_qtok_nokd_mb4_6000_retry1` | NTP+MTP; no-KD | 4×16 | 6,000 / 786,432,000 | canonical 6,000 | 786,432,000 | 1.270783 | **final** |

ชื่อ `2ep` ในสอง smoke misleading: planned 1,175,715,840 tokens เท่ากับเพียง **1.899820 epochs**
ของ combined corpus 618,856,448 tokens ไม่ใช่ 2.000 epochs. ห้ามใช้ run nameแทนการคำนวณ.

### 18.3 เวลาและ incident sequence

- 2026-08-22 18:50 Bangkok: metrics file ของ L-Mod เริ่ม; มี pause/resumeหนึ่งครั้ง.
- 2026-08-22 23:29 Bangkok: L-Mod final step 4,226/checkpoint complete.
- 2026-08-23 07:27–07:45: C-QTok teacher+micro1 attempt ถึง metrics step88; หยุดตาม user decision.
- 07:49–07:56: micro8, micro4-2ep และ first 6000 smoke ตามลำดับ.
- 07:57: final no-KD micro4 run เริ่ม; preflight/run manifest ถูก overwriteตอน resumeประมาณ21:35.
- ระหว่าง run user pause/resumeหลังเล่นเกมและเครื่อง crash; final summaryระบุ resume_count=1.
- step 5115–5116 เกิด non-finite branch; rollback checkpoint5097, replay 5098–5116 แล้วเดินต่อ.
- 2026-08-23 23:59 Bangkok: final step6000/checkpoint complete.

`metrics.jsonl` creation time จึงเป็นหลักฐาน start ที่ดีกว่า mutable preflight timestamp. Claude ต้องออกแบบ
append-only `RUN_STARTED/PAUSED/RESUMED/ROLLBACK_FROM/BRANCH_DISCARDED/FINALIZED` events ในรอบถัดไป.

## 19. Full-v7 §15–16 requirement/disposition matrix

### 19.1 Frozen/kept mechanisms

| Requirement | Current 40M implementation | Verdict | สิ่งที่ต้องทำก่อน ~120M |
|---|---|---|---|
| QTok-16k V2 | bound hashถูกใน C checkpoint | PASS ที่ corpus regimeเดิม | rerun 12k/16k/24k เพราะ budgetโต >3× |
| MLA | implemented และ weights trainจริง | PROVISIONAL | audit algebra/shapes/gradients; profile kernelจริง |
| SwiGLU≈8/3, RMSNorm pre, tied embedding | implemented | PASS | exact param counterต่อ shape |
| depth evidence ไม่ตรึง40 | currentเลือก L8 adaptation | PASS เฉพาะ40M | three-depth matched-core screen ~120M แล้ว fit Pareto |
| local window + anchored latest instruction | 7 local + final global; IDs11/12 cap256 | REFERENCE PASS | replace dense mask; audit RoPE discontinuity/static buckets |
| MTP fixed global depth≈6; no class table | 6 sequential full modules, weight0.1 | IMPLEMENTED | MTP0/2/4/6 และ weight ablation;วัด accepted tok/s |
| training depthแยก decode limit | API มี decode limit | REFERENCE | integrate hybrid loopและ receipt |
| prompt lookup n=3 เป็นฐาน | `serving/speculative.py` reference | NOT IN RUNTIME | integrate with KV; measure fire rate/domain speed |
| MTPเติม prompt-lookup silence | reference `hybrid_draft` | NOT IN RUNTIME | target verification/cache integration |
| constrained decodeเฉพาะ tool envelope | ไม่มี end-to-end runtime | MISSING | schema validator + sandbox + eval |
| quant ladder W8A8→INT4 posthoc→W4 QATทีหลัง | ไม่มี | MISSING/DEFERRED | kernel measurementก่อนเลือก |
| CUDA graph + fusion เป็นเงื่อนไข | ไม่มี | MISSING BLOCKER FOR SPEED CLAIM | static buckets/fused path/receipt |
| byte-marginal KD k=4 เป็น auxiliary ablation | codeและ teacher attemptมี | USER OVERRIDE: production no-KD | เก็บ optional testเท่านั้น;ห้ามเปิดเอง |
| mutation+tests เป็น data core | hard executionครบ32,497; exec-admit2,094; training-admit0 | PROVISIONAL/BLOCKED | repair environments/salvageเพื่อ floor, convert/protected split, shard ใหม่ |
| candidate default2/adaptive6 | policy/reference testsมี | NOT IN RUNTIME | answer-level calibration/integration |

ตัวเลข prompt-lookup 1.71× code, 1.30× English, 2.09× Thai ใน §15 เป็น measurement history ของสเปก
ไม่ใช่ receipt ของ current chat loop; current CLI ยัง decode NTPทีละ token.

### 19.2 Experimental/deferred, ห้ามลอบใส่ใน core

| Feature | Spec status | Current status | Gate |
|---|---|---|---|
| in-context symbol grounding | measured headroom 21.82pt แต่ยังไม่ใช่ recovered accuracy | absent | controlled λ=0 baseline/ablation |
| segment-type bias | experimental-unmeasured;สูตรเดิมมี bug | absent | corpus segment structure + query×key formulation |
| calibration/value head | รอ real pass/fail labels | absent | train/calibrate held-out mutation labelsเท่านั้น |
| sequence-KD vs byte-marginal | experimentลำดับ6 | no-KD user default | ทำเฉพาะถ้าผู้ใช้อนุมัติ ablation |
| native64K/extension128–256K | product/research goalภายหลัง | current native2K | long-kernel/data/RoPE/retrieval evalก่อน claim |

### 19.3 Removed/withdrawn — regression test ต้องกันไม่ให้กลับมา

- context lookup feature และ syntactic-state feature.
- class FFN router และ class-dependent MTP depth.
- OSM/Mixture-of-Trajectories/internal value-head branching.
- segment biasจาก frozen core; calibration headก่อนมี labels.
- W4A8 QATเป็น default headline.
- early-exit drafting.
- TCC Thai pretokenizer.
- old claims int4=4×, 2,728 tok/s, MTP 1.844 tok/stepเป็น speedup, หรือ “676M beats4B”.

### 19.4 ลำดับจาก §15.6 และ user override

1. mutation+tests production line.
2. M0 บน real agent harness.
3. real kernel measurement.
4. depth sweep/Pareto.
5. symbol-grounding ablation.
6. sequence-KD vs byte-marginal เฉพาะถ้าผู้ใช้ยอมเปิด teacher experiment; productionยัง no-KD.

Current plan ที่จะกด 30× pretrain ต้องไม่ทำให้ลำดับนี้หายไป. อย่างน้อย gates ที่กระทบ correctness/data/kernel
ต้องผ่านก่อน full run; ถ้าข้าม mutation floor ต้องเปลี่ยนชื่อ variantเป็น architecture/provisional-data.

### 19.5 ตัวเลข evidence ในสเปกที่ต้องรักษาหน่วยให้ถูก

ตัวเลขต่อไปนี้เป็น measurementsใน `10_COQTOK_V6.md`, ไม่ใช่ผลของ current 40M checkpoints.
Claudeต้องตาม script/artifactต้นทางก่อนนำไป preregรอบใหม่:

Depth Paretoที่ matchedประมาณ24–29M, Protocol B 15,517 steps/552MB:

| L×d | Params | OOD BpB | tok/s | เทียบ L24 |
|---|---:|---:|---:|---|
| 4×704 | 23.6M | 1.00182 | 1,803.6 | BpBแย่3.37%; speed+261% |
| 8×512 | 24.9M | 0.97449 | 1,234.0 | BpBแย่0.55%; speed+147% |
| 16×384 | 28.3M | 0.97037 | 708.6 | BpBแย่0.12%; speed+42% |
| 24×320 | 29.0M | 0.96916 | 499.5 | reference lowest OOD BpB |

Code BpBดีที่สุดที่ L16 (0.90975) และแย่ขึ้น L24 (0.91404); evalรวมก็ L16ดีที่สุด.
ที่ประมาณ790M measured throughput L20/28/40/56/72 =165.4/150.4/134.8/113.1/97.6 tok/s;
L20→L40เสียประมาณ18.5%. นี่รองรับ “ต้อง sweep depth” ไม่ได้พิสูจน์ว่า L8ชนะที่125Mโดยตรง.

Kernel/quant measurementในสเปกใช้ d1280/L40≈783M, RTX4070 fp16 batch1 + CUDA graph:

- measured 7.798ms/token =128.2 tok/s; roofline321.7, efficiency39.9%.
- per-layer 59.2%เป็น fixed overheadที่ quantแตะไม่ได้.
- bandwidth shrink4×จึงประมาณ1.43× end-to-end ไม่ใช่4×.
- chain estimateที่แก้แล้วคือ fp16≈148 → int4≈211 → prompt-lookup≈361 tok/s;
  เป็น extrapolation/history ไม่ใช่ current 676M receipt.

Byte-marginal evidence:

- usable signal k=1: Thai18.79%, English33.25%, code36.67%.
- usable signal k=4: Thai65.84%, English75.03%, code73.50%.
- จึงต้อง DP top-K k=4หากทำ ablation;ยังไม่พิสูจน์ว่าชนะ sequence-KDและ userเลือก no-KD.

Prompt-lookup n=3 evidence:

- fire rate code45.1%, English25.8%, Thai37.7%.
- ที่ c=.05/D6 historical end-to-end 1.71×/1.30×/2.09×.
- n-gram silence code54.9%, English74.2%; MTPควรเติม silence ไม่ใช่แทน prompt lookup.

Candidate evidenceในสเปกยังเป็น token-level:

- agreement>0.8ประมาณ26%ของ code, token correctness≈95.9%, marginal escalation≈0.09pt/candidate.
- 0.2–0.8ประมาณ33%, arbitration gain≈8.7–8.9pt, escalation≈1.8–4.6pt/candidate.
- <0.2ประมาณ41%, escalationถึง6ยังเพียง≈24.5% correct จึงควรขอ external verifier/บอกไม่แน่ใจ.
- agreement>0.8หมายถึงมั่นใจใกล้หนึ่ง token; run-of-4 correctnessในตารางยังเพียง31.56%, ไม่ใช่ answer confidence.

## 20. Architecture implementation audit และ scaling blockers

### 20.1 สิ่งที่ code ทำจริง

- `model/coqtok_v7.py` freeze L8,d512,FFN1344,H8,q-rank128,kv-rank128,RoPE64,V64,
  window1024, global layer7, anchor11/12 cap256,MTP6,weight0.1.
- `model/layers.py::MultiheadLatentAttention.forward()` train path expand K/V เป็น per-head tensorsแล้วส่ง SDPA.
  MLA จึงลด **inference cache** แต่ current training pathไม่ได้ลด historical K/V compute/memoryแบบ absorbed decoder.
- `model/layers.py::MultiheadLatentAttention.forward_cached()` absorb key/value/output algebra และ cache
  `latent + rope`; ใช้ eager `einsum -> FP32 score -> softmax` เป็น correctness reference.
- `model/transformer.py` สร้าง local maskครั้งเดียว, ใช้กับ 7 trunk local layersและ MTP blocks; final trunk layer global.
- MTP teacher-forcing cropหนึ่งตำแหน่งต่อ depth, share embedding/norm/head แต่มี fusion+blockของตัวเอง.

### 20.2 Dense attention mask เป็น blocker ก่อน 8K/64K

`build_anchored_local_attention_mask()` materialize Boolean `(B,1,T,T)` แม้ attentionเป็น local:

| Context | mask bytes ต่อ sequence โดยประมาณ |
|---:|---:|
| 2,048 | 4 MiB |
| 8,192 | 64 MiB |
| 65,536 | **4 GiB** |
| 131,072 | **16 GiB** |

นี่เป็นเพียง mask ไม่รวม activations/QKV/optimizer. Explicit dense maskยังอาจกัน ideal Flash/window kernel.
ดังนั้น native8K depth screenต้อง profile peakจริง และ native64Kห้ามทำโดยแค่เพิ่ม `max_context`; ต้องมี
block-sparse/fused local+anchor kernelหรือ representationที่ไม่สร้าง T² mask.

Final global layerยัง O(T²). ที่64K แม้ local layersแก้แล้ว global layerเดียวอาจแพงมาก; ต้องตัดสิน periodic
global, landmark/retrieval/block-sparse และคุณภาพด้วย long-context eval. ค่า `attention_every_n=8`/one final
globalเป็น engineering adaptation ของ 40M ไม่ใช่ตัวเลขที่ §15 freeze โดยตรง.

### 20.3 Anchor/RoPE/static-shape debt

- ตรวจ latest start/end pairing, open segment, multiple packed segments, cap256, no-anchor row, paddingและbatch>1.
- local cacheมี absolute positionที่ขาดช่วงระหว่าง retained anchorกับrecent window; audit RoPE equivalence.
- variable prefix/anchor lengthขัด CUDA graph static shapeตามสเปก; ต้อง bucket/padโดยไม่เปิด attentionผิด.
- `--template chat` ไม่ใส่ IDs11/12 แต่ CLIยังพิมพ์ว่า anchor latest `[U]`; แก้ข้อความและ test template contract.

### 20.4 MTP cost/risk

MTP6 เพิ่ม 64.68% เหนือ core (19.67M/30.42M) ใน current shape และเพิ่มหลาย vocab projectionsต่อ step.
ในสาม proposed ~120M shapes auxอยู่ 50.18–96.02M; total trainable 175.45–221.68M. ห้ามเรียกว่า “free heads”.
Depth screenจึงต้องใช้ MTP0 แล้วค่อย ablate; final keep criterionคือ qualityหรือ verified accepted-tok/s ชนะ
หลังนับ target verification, ไม่ใช่ MTP lossต่ำ.

### 20.5 Current architecture ที่ยังไม่มี

- ไม่มี think/answer reserved state, hidden reasoning controller หรือ scratchpad objective.
- ไม่มี symbol grounding.
- ไม่มี tool-envelope constrained decoder/runtime.
- ไม่มี quantized/fused/CUDA-graph/paged serving path.
- ไม่มี M0 real agent harness.
- ไม่มี end-to-end prompt lookup→MTP→target verify→KV receipt.
- candidate systemยังไม่เชื่อม CLI/server/bench.

## 21. Reproducibility, command และ provenance gaps

### 21.1 Checkpoint identity ที่เชื่อได้

| Artifact | L-Mod | C-QTok final |
|---|---|---|
| checkpoint | `step_000004226` | `step_000006000` |
| identity SHA-256 | `303adfff...7b3402` | `b0f224e5...b7eeab` |
| integrity SHA-256 | `bf0413ef...e1c0ff` | `d8a7af39...04d3ba` |
| model.pt | 125,902,322 B; `12211593...cf4818` | 200,437,498 B; `bd6b6cc5...19cc2b` |
| optimizer.pt | 251,829,370 B; `e11f1512...ab10bf` | 400,913,082 B; `2043d022...b14027` |
| total checkpoint bytes | 384,001,457 | 608,509,016 |
| dataset manifest hash | `5fc11503...335e5e` | `b21e2cd0...d834cc` |
| tokenizer artifact hash | `76578609...1e22a4` | `8bd17034...5e4604` |

### 21.2 Exact original argv ไม่ได้ถูกเก็บอย่างน่าเชื่อถือ

`results/m2_2arm_40m/preregistration.json` มี `created_utc=2026-08-23T14:35:08Z`, หลัง L-Mod
จบแล้วเกือบหนึ่งวันและตรงกับ C-QTok resume. L-Mod commandในไฟล์นี้เขียน `--steps 6000` และ
`--target-tokens 786432000` แต่ checkpointจริงคือ4226/553,910,272. จึงเป็น reconstructed/current-plan
command ไม่ใช่ immutable original launch receipt.

คำสั่ง reproduce ต้อง deriveจาก checkpoint identity/preflightและเขียนป้ายว่า `RECONSTRUCTED`, ตัวอย่างแกน:

```powershell
# L-Mod reconstructed identity, อย่ารันระหว่าง audit
python scripts/train_pqode.py --rung 40M `
  --data 'D:\PQode\M2Data\work\M2_SHARDS_lmod_2048' `
  --val-data 'D:\PQode\M2Data\work\M2_SHARDS_lmod_2048' `
  --run-dir 'results\m2_2arm_40m\runs' --run-id l_mod `
  --steps 4226 --target-tokens 553859328 --micro-batch 4 `
  --global-batch-tokens 131072 --peak-lr 0.0006 --seed 20260822 --ce-chunk 512

# C-QTok final reconstructed identity, อย่ารันระหว่าง audit
python scripts/train_pqode.py --rung 40M `
  --data 'D:\PQode\M2Data\work\M2_SHARDS_q40m_2048' `
  --val-data 'D:\PQode\M2Data\work\M2_SHARDS_q40m_2048' `
  --aux-data 'D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048' `
  --run-dir 'results\m2_2arm_40m\runs' --run-id c_qtok_nokd_mb4_6000_retry1 `
  --steps 6000 --target-tokens 786432000 --micro-batch 4 `
  --global-batch-tokens 131072 --peak-lr 0.0006 --seed 20260822 `
  --coqtok-v7 --allow-provisional-v7-data --ce-chunk 256
```

Flags checkpoint interval/eval/log/abort-on-spill/resumeต้องดึงจาก prereg/preflightก่อน reproduceจริง.
รอบ ~120M ต้องบันทึก argvตั้งแต่ก่อน process start พร้อม SHA/hash environment; resumeห้าม overwriteต้นฉบับ.

### 21.3 Source freeze ยังไม่ผ่าน

- checkpointระบุ commit `a77a6ef...-dirty`.
- snapshotปัจจุบันมี tracked modified 4 filesและ untrackedประมาณ150 entries; architecture/trainer/evalส่วนใหญ่ untracked.
- normal benchmarkบันทึก scorer hash `c6254c05...c4c85`, แต่ current `eval/benchmarks.py` hashเป็น
  `b66c225b...91228f` หลัง KV edits. ต้องใช้ recorded hash/source bundleเมื่อตีความผลเก่า.
- code generation receiptไม่บันทึก runner/scorer/dataset/package hashes แม้ raw outputมี per-file hash.
- recovery checkpoint5097ถูก prune; PQR/validationไฟล์กลางบางชื่อถูก overwrite. ทั้งหมดต้องแก้ด้วย immutable run IDs.

## 22. PQR/data/mutation lineage ledger

### 22.1 PQR production revisions

| Revision artifact | Records | Problems/pairs | Oracle split | SHA-256 | หมายเหตุ |
|---|---:|---:|---|---|---|
| historical rawที่ 40M checkpointใช้ | 540 | 270 | ต้องดู frozen receiptใน checkpoint | `ef037e20...29bb2` backup | สร้าง 597 unique windowsแล้ว repeat25–26× |
| production V3 | 760 | 380 | 720 external / 40 independent records | `bc87dd6b...aedda` | superseded |
| production V4 | 882 | 441 | 842 external / 40 independent | `ba050c5a...9d25` | inputหลักของ V5 |
| production V5/current raw | 1,000 | 500 | 960 external / 40 independent | `89b38f39...96966` | active raw + current overlay |

ไฟล์ชื่อ `PQR_PRODUCTION_EXECUTION_GATED_V2_RECEIPT.json` ปัจจุบันกลับมี counts/outputของ V4และชี้
`...v4.jsonl`; นี่เป็นหลักฐานว่าชื่อกลางเคยถูก overwrite. ห้ามใช้ filename revisionอย่างเดียว; ใช้ content hash.

V5 current overlayมี 1,093 unique windows, 2,238,464 total tokens, 866,207 supervised target tokens,
1× repetition, row share0.3793%. มันยังไม่ได้ mergeเข้า corpus fullรอบใหม่; เป็น shard overlayแยก.

Checkpoint 40M C-QTokยังผูก old combined corpus:

- base 287,067 rows/587,913,216 tokens.
- old overlay 15,109 rows/30,943,232 tokensโดยประมาณ.
- combined 302,176 rows/618,856,448 tokens.
- exposure 786,432,000 =1.270783 combined epochs.

V5 ห้ามใช้ certify checkpointเก่า และ checkpointเก่าห้ามใช้บอกว่าเห็น V5/mutationที่ทำภายหลัง.

### 22.2 12,825 หมายถึงอะไร

§15 ระบุ 2,565 modulesที่มี test coverage → potential 12.8k–128k grounded mutation jobs.
Local validator operationalize floorเป็น 2,565×5 = **12,825 unique concrete jobs**. นี่เป็น evidence/data
floor สำหรับ claim “mutation+tests is the primary axis”, ไม่ใช่ mathematical optimizer prerequisite.

อย่าสับสนหน่วย:

- 32,497 = static candidate jobs **และตอนนี้ executeครบแล้ว**; ไม่ได้แปลว่าผ่านทั้ง 32,497.
- 2,094 = final unique execution-admittedจาก main receipts 10 repo; ยังไม่ training-admitted.
- 30,403 = final rejected executions: original unstable 24,578, mutant survived 3,961,
  materialization 1,521, timeout 172, nondeterministic 171.
- 0 = training-admittedจริง; ถ้า convert 2,094 ผ่านทั้งหมดก็ยังเหลือ gap 10,731 จาก floor 12,825.
- 1,000 V5 PQR records = 500 TRACE/REPAIR pairsจาก TACO/PQR lineage; ไม่ใช่ 500 repo-mutation jobs.
- repeated windows/recordsไม่เพิ่ม unique-job count.

### 22.3 Conversion ที่ยังขาดจาก execution-admitted → training-admitted

Claude ต้องหา/สร้างและ testขั้นตอนต่อไปนี้; ตอน snapshotยังไม่มี receiptยืนยัน conversionครบ:

1. lock repo archive/image/source/test/diff hashesและทั้ง four phases original-before, mutant-first/repeat,
   original-after.
2. สร้าง repair targetจาก original correct codeเทียบ mutant โดยรักษา minimal audited patch.
3. dedup exact/near/ancestryและ assign repository/problem/family splitก่อน tokenize.
4. scan protected benchmark identity/fingerprintทั้ง source, tests, prompt, diffและgenerated text.
5. materialize modes/rolesชัดเจน: failed mutant/environmentเป็น context mask=0; verified fix/EOSเป็น target=1.
6. frame anchorsถูกต้อง, packโดยไม่ตัด required context, hash token rows/loss masks.
7. ออก immutable corpus+shard receiptและเพิ่ม `training_admitted` หลังทุก gateผ่านเท่านั้น.
8. report unique jobs, records, unique tokens, exposure tokensและeffective epochsแยกกัน.

ก่อน fan-outหรือ salvageให้ preflight original testsใน image. Bokeh/DVC/Modin/MONAI/Pandas 0-admitส่วนใหญ่
สะท้อน environment/baseline unstable ไม่ใช่หลักฐานว่า mutation generatorไม่มีคุณภาพ. รักษา final receiptเดิม,
ใช้ image+output-root revisionใหม่ และ dedup job identityข้ามรอบก่อนนับ training floor.

## 23. Benchmark forensic ledger

### 23.1 Normal seven-task protocol

| Task | n | Headline metric | หมายเหตุ |
|---|---:|---|---|
| HellaSwag | 10,042 | acc_norm | zero-shot |
| ARC-Challenge | 1,172 | acc_norm | chanceประมาณ25% |
| PIQA | 1,838 | acc_norm | chance50% |
| WinoGrande | 1,267 | acc | chance50% |
| MMLU | 14,042 | acc_norm | chanceประมาณ25% |
| GSM8K | 200 | acc | greedy96 tokens/final number; subsetแรก200 |
| LAMBADA | 5,153 | acc | exact final word;ไม่อยู่ denominator chance gate |

L-Mod benchmarkรัน UTC 2026-08-22 16:36–16:55; C-QTok UTC 2026-08-23 17:00–17:18.
Runner hash `5c8d3a8e...22bf46`, recorded scorer `c6254c05...c4c85`, eval-suite receipt
`20340471...655d0`, Python3.12.3/Torch2.6.0+cu124.

`4/6 PASS` เป็น heuristicจาก goal conversationที่ไม่นับ LAMBADA; ไม่ใช่มาตรฐาน benchmark. C-QTok “ผ่าน”
เพราะ Hella/PIQA/Wino/GSMอยู่เหนือ nominal chance แต่ GSM 2/200และ baseline 1–3/200มี uncertaintyสูงมาก.
ต้อง bootstrap CI/full GSMและ rerun historical baselinesบน sourceเดียวก่อนกล่าวอ้าง.

### 23.2 Code datasets และ hashes

| Dataset artifact | bytes | SHA-256 |
|---|---:|---|
| HumanEvalPlus-v0.1.10 | 925,932 | `272720b9...09f101` |
| MbppPlus-v0.2.0 | 336,032 | `af43697e...25db63` |
| LiveCodeBench `test6.jsonl` | 134,303,240 | `bb4c364f...6fd1f5` |
| SWE Verified Arrow | 7,782,360 | `0d119efe...2ac46e` |
| SWE dataset_info/state | 1,821 / 261 | `85c959b1...9b660` / `19fe71da...8f17f` |
| SWE BM25-27K parquet | 128,412,020 | `39561931...f3815b` |

Generation receipt SHA `d96337d7...486b6`, started/finished UTC 07:30–13:15 on 2026-08-24.
Current script hashes: runner `10b49bcd...93b4d`, scorer `bd21ae25...768ce`, task loader
`6309331d...e63a5`. Receiptไม่ได้ฝังสาม hashนี้หรือ package/Docker image version; Claudeต้องเพิ่ม schema.

### 23.3 ทำไม generation time ต่างกันมาก — ไม่ใช่ “คิดก่อนตอบ”

ทุก modelใช้ direct greedy completion ไม่มี hidden think phase. จำนวน output tokensเป็นตัวขับเวลาหลัก:

| Model | HE+ avg tokens / budget-hit | MBPP+ avg / hit | LCB avg / hit | HE/MBPP/LCB seconds |
|---|---:|---:|---:|---:|
| TinyStories-33M | 31.8 / 4.9% | 18.2 / 0.3% | 8.6 / 0% | 15.9 / 20.5 / 5.8 |
| Pythia-70M | 512 / 100% | 510.8 / 99.7% | 768 / 100% | 296.6 / 667.4 / 449.4 |
| Pythia-160M | 493.9 / 96.3% | 512 / 100% | 768 / 100% | 491.0 / 1,109.6 / 780.8 |
| SmolLM2-135M | 156.0 / 29.3% | 421.6 / 79.4% | 764.7 / 99.4% | 458.0 / 2,840.8 / 2,428.6 |
| L-Mod | 512 / 100% | 512 / 100% | 768 / 100% | 674.1 / 1,507.3 / 5,175.6 |
| C-QTok | 512 / 100% | 512 / 100% | 768 / 100% | 655.1 / 1,439.0 / 1,681.5 |

L-Mod/C-QTokชน max budgetทุกข้อเพราะ EOS/repetition controlล้มเหลว; Tinyเร็วเพราะหยุดเร็ว ไม่ใช่คิดน้อยกว่า.
Generationรอบนี้เกิดก่อน KV integrationและทำ growing full-prefix forwards. เวลา LCBจึงไม่ใช่ production latency.

### 23.4 Scoring/sandbox/status

- HE+164, MBPP+378, LCB175 ครบ6 modelsและ scoreแล้ว;ผลอยู่ section6.
- `score_code_benchmarks.py --evaluate` เรียก EvalPlus/LCBผ่าน `sys.executable` โดยตรงและตรวจเพียง
  `PQODE_CODEBENCH_SANDBOX=1`; markerนี้ถูก spoofบน hostได้. ไม่พบ Docker launcher/immutable image/network
  receiptใน repo. ดังนั้นผล score filesมีอยู่จริง แต่ claimว่า executionเกิดใน Docker network-noneยัง
  `UNVERIFIED PROVENANCE`. Claudeต้องหา external command/logหรือ rerunใน recorded hard containerภายหลัง;
  **ห้าม**ทดสอบ generated codeบน Windowsเพื่อพิสูจน์.
- `core_results.json` เป็น summaryมือ/โปรแกรมขนาดเล็กและไม่ฝัง full provenance; authoritative detailอยู่ raw/eval files.
- postersสามภาพเป็น presentation artifact ไม่ใช่ score source.
- SWE500ยัง paused; eventual model setตามคำสั่งล่าสุดคือ Pythia-70M/L-Mod/C-QTok, official Docker only,
  Docker storeบนD และต้องขอ userก่อนเริ่ม.

## 24. KV, speculative, candidate และ chat runtime audit

### 24.1 KV memory dtype ที่ receipt บอกโดยอ้อม

Smoke cacheเป็น **FP32 tensors**, ไม่ใช่ BF16:

- L-Mod observed 1,874,112 bytes/layer /1,816 tokens =1,032 bytes/token =
  `2×2 KV heads×64×4 bytes + 8-byte positions`.
- C-QTok observed 793,848/1,023 =776 bytes/token =
  `192 latent+RoPE elements×4 bytes + 8-byte positions`.

ดังนั้น 21.45MiB/6.64MiB comparisonถูกสำหรับ current FP32 loader. Production BF16อาจลด tensor component
ประมาณครึ่งแต่ต้องทำ parity/speed receiptใหม่; ห้ามโฆษณา BF16 memoryจากการหารในหัว.

Current KV scopeยังขาด batch/beam/paged allocator/static capacity/chunked prefill/CUDA graph/fusion,
context overflowและlong-run fragmentation. 16 decode tokensเป็น smoke correctness ไม่ใช่ sustained throughput claim.

### 24.2 MTP/speculative

- `mtp_draft()` เป็น full-sequence correctness reference;ไม่ใช้ absorbed cached MTP path.
- `verify_greedy_draft()` forward combined prompt+draft;ยังไม่ reuse target KV.
- ไม่มี accepted-length distribution, rejected-token handling end-to-end, sampling verifierหรือ speed receipt.
- ordinary chat/code benchmarkไม่ได้ใช้ MTP;แต่ current processยัง allocate MTP weightsทั้งหมด.

### 24.3 Candidate controller

Policy class enforce 2→6/threshold .2,.8/independent digest/blind verifier contractใน unit tests.
แต่ `EnumeratedBeamCandidateSource` ใช้ deterministic beamจาก logitsเดียว และ agreement=`Σp²` tokenแรก.
นี่ไม่ใช่ measured answer-level agreement. ต้อง calibrateกับ held-out correctness, วัด pass@1/oracle pass@6,
selector accuracy, abstention, latency/VRAM และพิสูจน์ candidate independenceก่อน production.
คำว่า candidateสองตัว “ฟรีในแง่ latency” ในสเปกอาศัยการ batch parallelและhardware headroom; current reference
ยังไม่มี end-to-end concurrency/VRAM receipt จึงห้ามถือว่าฟรีบน RTX4070หรือ production GPUโดยอัตโนมัติ.

### 24.4 Chat/model behavior

- CLIเป็น base-completion demo ไม่ใช่ chat-SFT.
- auto template C-QTok=`pqr`, L-Mod=`chat`;การเปลี่ยน templateไม่เปลี่ยนความสามารถ.
- current `Ready: 50.09M parameters` สำหรับ C-QTokถูกในแง่ allocated full checkpoint แต่ควรพิมพ์
  `core30.42M + inactive/active MTP19.67M = allocated50.09M` เพื่อไม่ทำให้ผู้ใช้เข้าใจว่า trunk50M.
- ไม่มี think state; PQR `[C][B][P][R][X]` เป็น visible formatที่ modelเลียนแบบ.
- 40M failuresเรื่อง greeting/code/EOS/indent/repetitionเป็น data/objective/SFT gapsที่ต้องใช้เป็น regression set.

## 25. รอบ ~120M: frozen decision register ที่ต้องทำให้เสร็จก่อน train

### 25.1 ชื่อและ parameter budget

สาม shapeที่เสนอมี **actual core 125.27–127.09M**, ไม่ใช่เป๊ะ120M. ให้ตั้งชื่อรายงานตาม actual core;
`~120M` เป็น experiment familyเท่านั้น. Depth screenต้อง MTP0. หลังเลือกค่อย ablate auxiliary:

| Arm | Core | MTP6 aux | Total trainableถ้าเปิด | Aux/core |
|---|---:|---:|---:|---:|
| D8 L8×d1152 | 125,655,168 | 96,023,808 | 221,678,976 | 76.42% |
| D12 L12×d960 | 127,085,760 | 66,748,800 | 193,834,560 | 52.52% |
| D16 L16×d832 | 125,271,872 | 50,181,504 | 175,453,376 | 40.06% |

ตรวจ odd heads/kernel efficiencyและ exact analytic/measured counterทุก arm. อย่า reuse Legacy GQA “100M” rung
ซึ่ง actual totalเพียง89.81M.

### 25.2 30× token budget, steps, epochs และ corpus floor

คำว่า 30× ในแผนนี้คือ **user-selected 30 training tokensต่อ actual core parameter**, ไม่ควรเรียกว่า
canonical Chinchilla theorem. ที่ global batch786,432:

| Arm | 30× target | Steps ceil | Exposureจริง | Unique corpusขั้นต่ำเพื่อ≤2 epochs | เพื่อ≤3 epochs |
|---|---:|---:|---:|---:|---:|
| D8 | 3,769,655,040 | 4,794 | 3,770,155,008 | 1,884,827,520 | 1,256,551,680 |
| D12 | 3,812,572,800 | 4,848 | 3,812,622,336 | 1,906,286,400 | 1,270,857,600 |
| D16 | 3,758,156,160 | 4,779 | 3,758,358,528 | 1,879,078,080 | 1,252,718,720 |

ก่อน freeze commandต้อง build final shardsแล้วรายงาน **unique packed corpus tokens**. ถ้าน้อยกว่าคอลัมน์
1.25–1.27B จะเกิน3 epochs;น้อยกว่า1.88–1.91Bจะเกิน2 epochs. Domain-specific small high-quality sources
มี epoch capsแยก; overall large poolไม่ได้รับประกันว่า PQR/Thai/code subsetsไม่ overrepeat.

### 25.3 Training sequence

1. read-only audit/fix blockersและfreeze clean source/environment.
2. freeze final mutation receipts; repair/salvage environment-rejected supplyให้ถึง preregistered floor;
   ทำ execution→training conversion/protected split แล้ว merge V5+training-admitted mutationเป็น corpusใหม่.
3. tokenizer recheck 12k/16k/24kเพราะ data regimeโต >6×จาก current ~0.6B corpus.
4. profile three MTP0 shapes at proposed native8K, micro1/2/4, activation checkpointing,
   global batchคงที่;วัด E2E tok/s/MFU/VRAM/FLOPs.
5. short depth screenประมาณ400M tokens/arm, one seed;confirm top2เพิ่ม seed/CI.
6. LR sweep 2.5e-4/3.5e-4/4.5e-4 fixed tokens;freeze warmup≈1%, cosine floor10%หลังเลือก.
7. full no-KD 30× runบน selected core;checkpoints/resume/NaN canonical lineage.
8. MTP0/2/4/6 and weight .05/.1 controlled ablation;ไม่จำเป็นต้องเปิด MTP6ถ้าไม่คุ้ม.
9. verified code/instruction SFT 20–40M **unique assistant-target tokens**, ≤2 epochs.
10. integrate KV+hybrid speculative+tool envelope;candidate controllerหลัง calibration.
11. unified normal/code/Thai/long-context/agent evaluation;SWEเมื่อ userสั่ง.

### 25.4 Context roadmap

- current checkpoints native2Kเท่านั้น.
- proposed ~120M native8K/local2K/anchor256/RoPE thetaเริ่ม100kเป็น **starting hypothesis**,ไม่ใช่ §15 freeze.
- future ~676M native64Kเป็น product goalที่ผู้ใช้ต้องการ headroomสำหรับ code/agent/tool context.
- Full-v7 textให้แกนกว้างประมาณ d_model1280 แต่ไม่ freeze depth; current Legacy
  `model_ladder_v1.yaml` ที่ชื่อ676Mเป็น GQA L32/native8K/actual592.53M, ไม่ใช่ final CoQTok-676M config
  และห้าม reuseโดยเปลี่ยนเพียง context.
- extension128K–256Kเป็นภายหลัง;ต้องมี coherent long data, scalable attention/KV, RoPE extension ablation,
  RULER/needle/repo retrievalและper-distance PPL. Train128K 500 stepsแล้วserve64Kไม่ได้รับประกัน “จำแม่นกว่า”.

## 26. Artifact/hash index สำหรับ auditแบบเห็นกับตา

| Artifact | SHA-256/identity |
|---|---|
| `FinalTokenizer/10_COQTOK_V6.md` | `0f2b5437...664ec` |
| `goal/conversation.md` | `c237c02d...f368` |
| initial Claude attachment | `5b4ea61a...152b` |
| L-Mod identity/integrity | `303adfff...7b3402` / `bf0413ef...e1c0ff` |
| C-QTok identity/integrity | `b0f224e5...b7eeab` / `d8a7af39...04d3ba` |
| Modern-32k tokenizer artifact | `76578609...1e22a4` |
| QTok-16k V2 artifact | `8bd17034...5e4604` |
| V5 PQR source/current raw | `89b38f39...96966` |
| V5 receipt | `8e931fb4...5e35` |
| V5 overlay content/mask | `604dd522...9942b` / `796fc046...52c57` |
| mutation candidate manifest | `622e1e1b...69b20` |
| final mutation receipt set: Hydra/Pydantic/Conan/Dask/Bokeh/DVC/Moto/Modin/MONAI/Pandas | `0e342fe9...791b4` / `ccf77579...eabf` / `b8cc45f6...d431` / `94d970e6...1d6b` / `be237a66...2038` / `03b45e10...ac0f` / `d3d4d645...3c67b` / `6e7dfbe2...21a30` / `491d4c84...3e76` / `d30b9f81...43331` |
| normal benchmark runner/recorded scorer | `5c8d3a8e...22bf46` / `c6254c05...c4c85` |
| current normal scorer (หลัง KV edits) | `b66c225b...91228f` |
| code generation receipt | `d96337d7...486b6` |
| code runner/scorer/loader current | `10b49bcd...93b4d` / `bd21ae25...768ce` / `6309331d...e63a5` |
| normal eval-suite receipt | `20340471...655d0` |

Claude ต้อง recompute hashเต็มเอง; prefixในตารางมีไว้ค้น/เทียบเร็ว ไม่ใช่แทน full digestใน receipt.

## 27. Deliverable ที่ Claude ต้องส่งหลังอ่านครบ ไม่ใช่เพียง “ดูแล้วโอเค”

1. Source-by-source coverage checklist: 1,983-line spec, 9,624-line goal chat, attachment, code/filesใน§14.
2. Full-v7 matrixทุก rowใน§19 พร้อม `PASS/PARTIAL/MISSING/REMOVED`, `file:line`, testและevidence.
3. Independent parameter recountจาก instantiated models: core/embedding/non-embedding/MTP/total/allocated,
   เทียบ analytic counterและ checkpoint tensors.
4. Training ledgerที่ recompute corpus tokens, exposure, steps, physical attempts, epoch equivalents, FLOPs,
   start/pause/resume/rollback lineageและcheckpoint retention.
5. Mask/MLA/MTP/KV numerical review รวม long-context complexity;พิสูจน์หรือแก้ dense-mask blocker.
6. Data-lineage DAG raw V3/V4/V5 + mutation candidates/executions/training admission → shards → checkpoint;
   ชี้ไฟล์ overwritten/staleและเสนอ immutable schema.
7. Benchmark protocol reviewพร้อม dataset/script/image/package hashes, CIs, stop/EOS diagnosticsและcontamination scan.
8. Final 120M prereg draftที่ใช้ชื่อ actual core, MTP0 depth screen, 30× budget, corpus epoch floor,
   native-context profiler, LR sweep, SFTและacceptance gates.
9. รายการ findingsระดับ BLOCKER/HIGH/MEDIUM/LOW;ห้ามแก้หรือเริ่ม GPU full runจนผู้ใช้เห็นรายงานและอนุมัติ.

คำถามบังคับที่ Claudeต้องตอบจาก source ไม่ใช่คาดเดา:

- parameter tensorทุกตัวรวมได้ตรง31,466,880และ50,094,080หรือไม่; current CLI strip MTPได้จริงหรือยัง?
- anchor mask semanticsเท่ากับ cached retentionทุก boundaryหรือไม่?
- MTP label shift/depth crop/loss maskถูกเมื่อ packed/PQR/paddingหรือไม่?
- non-finite skipก่อน rollbackเคย advance scheduler/data cursorอย่างไร และ final canonical stateย้อนครบหรือไม่?
- old 540-row overlay reconstructจาก frozen hashesได้หรือไม่หลัง receipt filesถูก overwrite?
- execution-admitted mutationจะ convertเป็น training recordโดยไม่ leak protected evalอย่างไร?
- normal gateทำไม denominator6ทั้งที่รัน7 tasks; uncertaintyของ tiny deltasเท่าใด?
- code scorerใช้ exact EvalPlus/LCB revision/imageใด; generation receiptขาดอะไร?
- proposed 8K masks/kernels fitแต่ละ D8/D12/D16จริงหรือไม่; ETAบน target GPUเท่าใดจาก profiler?
- MTP6คุ้ม total trainable/VRAM/verification costหรือควรลด/ตัดใน production?

---

Bottom line ณ audit เดิม 2026-08-24 (สถานะ mutation ในย่อหน้านี้ถูก supersede โดย §28): checkpoint ทั้งสอง train จบจริง—L-Mod actual31.47M และ C-QTok core30.42M+
MTP19.67M=50.09M trainable ไม่ใช่40Mตามชื่อ. Normal/code score artifactsมีจริงและ KV referenceให้
parity/speedupใน smoke แต่ code sandbox provenanceยังต้องพิสูจน์; Geminiรัน main mutation executionจบ
32,497 jobsและ receipt-integrity auditยืนยัน classifier-admitted2,094 แต่ grouped temporal phase orderไม่ตรงชื่อ
strict original-after, evidenceบางส่วนต้อง quarantine, training-admittedยัง0และต่ำกว่า strict floorแม้ convertทั้งหมด.
C-QTok data lineageจึงยัง provisional, instruction/code behaviorยังล้มเหลว,
MTP/candidate/toolingยังไม่เป็น end-to-end runtime และ repoยังไม่ frozen. รอบ ~120M ควรเป็น
สาม-depth screen → เลือก Pareto → 30× no-KD pretraining → verified code/instruction SFT → unified evaluation,
ไม่ใช่ขยาย config 40M แล้วกด train ทันที

## 28. Mutation PARTIAL_4096 ปิดงานจริงแล้ว — 2026-08-27

ส่วนนี้ supersede ข้อความ mutation-status เดิมใน Bottom line ด้านบน แต่ **ไม่** เปลี่ยนคำเตือนอื่นของ
Full-v7/120M audit. ผู้ใช้ลดเป้าหมายรอบนี้จาก Full-v7 15,000/12,825 เป็น corpus ชั่วคราวที่ exact
4,096 pairs สำหรับรอบประมาณ120M–360M; ต้องติดป้าย `PARTIAL_4096` เสมอและห้ามอ้างว่าเป็น Full-v7.

### 28.1 Execution evidence และ deterministic selection

- V1 canonical hard-sandbox A/B/C/D จาก frozen ledger: **2,094** execution-admitted pairs.
- V2 fresh-container A→B→C→D ที่หาได้จริง: **2,028** Gold pairs.
- เลือก V2 exact **2,002** แบบ immutable: batch name ascending แล้ว job ID ascending.
- Final selected corpus: **4,096 unique jobs / 4,096 unique semantic-site keys**;
  cross-generation job overlap=0 และ semantic-site overlap=0.
- V2 ที่ถูกเลือก: batch001=524, batch002=496, batch003=552, batch004=255, batch005=175.
- Batch005 ปิดครบ 1,000 cheap-screen rows → 213 killed candidates → 201 strict Gold:
  Pydantic13/13, Conan63/65, Dask63/71, Moto62/64; อีก12ถูก reject เพราะ mutant failure fingerprint drift.
- Candidate/preflight/screen ไม่ถูกนับเป็น Gold และ training-admitted ยังคง false จนผ่าน conversion/protected scan.

Canonical selection:

- `D:\PQode\M2Data\mutation_gold_v2\target4096\05_certification\partial4096_selected_jobs.jsonl`
- `...\05_certification\selection_receipt.json`
- selection receipt file SHA-256:
  `6ea00fd2566449df540015e6637b3e55fa4b62b906274ae3c7724b4a23820248`

### 28.2 Training records, protected scan และ ancestry-disjoint split

- training records **4,096**, unique jobs **4,096**, unique semantic sites **4,096**.
- provenanceแบ่งชัด V1=2,094 และ V2=2,002; V1ไม่ถูกปลอมเป็น fresh-container V2.
- `U/C/A` segmentsปิด offsetsครบ; trainable policy=`False/False/True`; verified repairและ final EOSเท่านั้นที่ supervise.
- protected-eval blocked records=0; nonblocking findings=0; registry SHA-256
  `d846a6cfbbd4b7a60472cc11544a7eff058ddf1fff46e8aae93944519f40680b`.
- split: train **3,582**, validation **256**, test **258**; held-out **12.548828125%**.
- ancestry clusters train/validation/test=280/21/11; cross-split job overlap=0 และ ancestry overlap=0.

Artifactsและ hashes:

- `...\06_training_records\records.jsonl`; content SHA-256
  `e009cfeebeb7cb68167a4107c6304ebd80c5039e28c66f4dda5de9b858dd58a6`.
- admission receipt file SHA-256
  `c2a7ade34d95c7adf3bd3c336cbb80764c7fea6d31f7a1353e853a8bad42c069`.
- split receipt file SHA-256
  `e187322dcc05f11661879119609c26a988802845749994c1348b26351fda1ce8`.

### 28.3 QTok-16k loss-masked shards

- frozen tokenizer=`QTok-16k` revision V2, exact vocab **16,384**; tokenizer artifact SHA-256
  `8bd17034a88d64c93467cfd4fd0079b97d07679343598590f1f5a217225e4604`.
- sequence length=2,048; continuation context=512; anchor cap=256; anchors IDs11/12.
- 4,096 records → **4,126 rows** → three binary shards (train/validation/test).
- supervised target tokensรวม **1,713,621**:
  train1,497,569 / validation109,811 / test106,241.
- records requiring continuation: train13 / validation3 / test1.
- loss-mask policyตรวจ byte-for-byteจาก recordsใหม่: instruction/context/padding=0;
  verified `[A]` repairและ final EOS=1.
- shard receipt file SHA-256
  `0aa892ff6a8435e9cf33dc7adf7570826b940bdc51a91e75af5c7fd96fbfd677`.
- root: `D:\PQode\M2Data\mutation_gold_v2\target4096\08_qtok16k_shards`.

### 28.4 Independent final audit และ regression

- report: `D:\PQode\M2Data\mutation_gold_v2\target4096\09_audits\final_partial4096_audit.json`.
- status: **`PASS_PARTIAL_4096_MUTATION_QTOK16K_READY`**.
- `error_count=0`; report file SHA-256
  `23dfb020f97ab4793b688ae79a18e8d3280827e8491750af61f8eef9d2cf1a0e`.
- auditorเปิด canonical V1/V2 receiptsซ้ำ, hydrateและ hash full V2 log blobs, reclassify strict phases,
  reconstruct deterministic selection,ตรวจ record receipts/protected binding/split union/ancestry isolation,
  เปิด shardทุกไฟล์และ rebuild expected token rows+loss masksจาก split recordsเพื่อเทียบ byte-for-byte.
- regression command:
  `python -m pytest -q tests/test_v7_mutation_v2.py tests/test_coqtok_v7_grounded_shards.py tests/test_eval_loss_masks.py tests/test_coqtok_v7_data_gate.py`
  → **35 passed in 3.19s**.

Implementationใหม่/แก้ไข:

- `scripts/build_coqtok_v7_mutation_partial4096_records.py`
- `scripts/audit_coqtok_v7_mutation_partial4096.py`
- `scripts/split_coqtok_v7_mutation_gold_records_v2.py` รองรับ partial admission status/label.
- `scripts/build_coqtok_v7_mutation_gold_shards_v2.py` bind partial labelและ anchor capใน receipt.
- reverse-edit extractionของ mixed builderใช้ exact longest-common-prefix/suffix O(n) แทน
  `SequenceMatcher(autojunk=False)` O(n²);ทุก editยังถูก applyกลับและ assertว่าเท่ากับ certified original exact.

ไม่มี model trainingและไม่มี GPU processถูกเริ่มในงานนี้. Corpusนี้พร้อมเป็น verified mutation overlay/input
สำหรับการประกอบ final 120M data mixture แต่ยังไม่ใช่หลักฐานว่า **full overall pretraining corpus**, tokenizer choice,
120M architecture/LR/step budgetหรือ code-instruction SFT gate พร้อมทั้งหมด.
