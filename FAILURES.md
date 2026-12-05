# PQode failure log

One line per mistake: what broke, why, and the rule that prevents it. Add a line every time something goes wrong.
Newest first. Details live in the linked report or memory file.

| Date | Area | What broke | Root cause | Rule / fix |
|---|---|---|---|---|
| 2026-12-01 | SFT2 training | SFT2 trained on 8,505 of 16,697 rows (train_0001 missing), ~2 epochs on the other half | Drive copy of train_0001.mask.bin was truncated; `shards.py` silently skipped the bad shard; preflight never checked the row count. I verified only the LOCAL files | Check the Drive copy (size + SHA) after upload; loader must raise on a bad shard; preflight asserts n_sequences == BUILD_RECEIPT train_rows (report.md P1). FIXED 2026-12-01: ShardTruncated, check_receipt_and_hashes in train_pqode.py, Drive size re-check in upload-shards, test added |
| 2026-12-01 | SFT2 data | Effort medium/high rows got an empty think pair (Gemini chats 703 rows + hand 5 rows had no thinking; empty_think() filled ""), so the model learned to skip thinking | Rule filled empty think for every effort | Empty think ONLY for effort low; medium/high reply turns need real thinking, else effort auto (tool-continuation turns exempt). FIXED 2026-12-01: think_rule() in build_sft_676m.py + audit_think.py (THINK_AUDIT_OK on sft2r) |
| 2026-12-02 | Rollout r2 pilot | Forcing SFT2r to think on code (logit_bias bans </think> for 96 tokens) gave junk thinking (<|reserved_0|> tokens, rambling), 7.6% pass | A model that never thinks on code cannot be forced into useful thinking | Get code-thinking rows from data that has real thinking (OpenCodeReasoning, Gemini reason v1 R1/R7), not from forcing the model |
| 2026-12-02 | SFT2r bench | Docker scoring failed after a reboot (Docker Desktop not running); bench script went on | Script does not check Docker first | Start Docker Desktop before scoring; re-score by hand from the saved jsonl |
| 2026-12-01 | SFT2 data | Thinking collapsed: closes `</think>` at once on 542/542 code tasks | `prep_sft2_parts.py` empty_think() put empty think on effort medium/high rows; f1_chat had ~150k empty-think code rows vs ~80 real ones | Empty think ONLY for effort low; medium/high must carry real thinking (report.md P2) |
| 2026-12-01 | SFT2 data | NIAH 16K 95% -> 75%, bpb worse | No long rows and no anneal replay in SFT2 | Every SFT stage keeps 8-16K rows + some replay (report.md P3) |
| 2026-12-01 | SFT2 training | No validation curve, no mid-run checkpoint to roll back to | EVAL_EVERY / CKPT_STEPS set to 100000 | Always keep validation and periodic checkpoints. launch_sft2r.sh: eval 150 / ckpt 275 / keep 3 |
| 2026-12-01 | LCB | 3/454 | Many answers define `main()` but never call it (149) or read no input (81) | Train stdio rows that call main and read stdin; check this in the harness (report.md P4) |
| 2026-12-01 | Eval | LCB scored nothing on the first try | Docker Desktop was not running | Check `docker info` before scoring |
| 2026-12-01 | Eval | Qwen3-0.6B-Base got 0/454 (garbage loops) | A base model cannot use a chat template | Base models get a completion/base prompt (`--hf-format base`) |
| 2026-12-01 | Eval | First Qwen run wrote 0 rows | New transformers `apply_chat_template` returns a dict | Use `tokenize=False`, then tokenize the text |
| 2026-12-01 | Eval | Qwen gen in PyTorch far too slow | One problem at a time | Use llama-server with 8 parallel slots |
| 2026-12-01 | Colab | `colab download` of model.pt crashed WSL | Out of memory on a 2 GB file | Split into 512 MB parts on the VM, download the parts, join and check SHA |
| 2026-12-01 | Colab | VM split step never ran | `colab exec` ignores a code argument | Pipe the code through stdin |
| 2026-12-01 | Colab | Launcher always reported success | Script ended with exit 0 | `exit $rc` |
| 2026-12-01 | Colab | Watcher said "mounted" and "ask" at once | Read an old log | Check the session name on the log's first line |
| 2026-12-01 | Colab | G4 "Service Unavailable" | No free G4 | Retry script (no CU spent when no VM is assigned) |
| 2026-12-01 | Windows | WSL paths became `C:/Program Files/Git/mnt/...` | Git Bash path rewrite | `MSYS_NO_PATHCONV=1` |
| 2026-12-01 | Windows | Thai print crashed | cp874 console | `PYTHONIOENCODING=utf-8` |
| 2026-12-01 | Windows | HF download WinError 1314 (symlink privilege) | Windows symlinks | Retry; it passed the second time |
| 2026-12-01 | Windows | C: fell to 177 MB | HF cache (26 GB) on C: | HF cache moved to D: with a junction; never fill C: |
| 2026-12-01 | Downloads | typhoon2 "not found" | Wrong org (scb10x); real one is `typhoon-ai` | Search the Hub before guessing a repo name |
| 2026-10-04 | Sandbox | KodCode code ran `shutdown /r` (PC restarted 3x), deleted scripts | Foreign/model code ran on the host | ALL foreign/model code runs in Docker `pqode-sandbox` |
| 2026-10 | Data | PQR-H repair traces were fabricated | Trusted generated traces without checking | Read samples; fixed copies in work/pqr_h_fixed |
| 2026-10 | Data | Haiku-written data was rejected | Low quality | Use Sonnet/Opus for data writing; read samples |
| 2026-10 | Corpus | OpenR1/NuminaMath contamination | Bench leaks in reasoning sets | Decontam scan on every build |
| 2026-10 | Eval | Code BPB off | CRLF in code | Normalise to LF |
| 2026-10 | Eval | PIQA loader trap, z-loss counted in eval loss | Harness bugs | See memory notes 40m-gate-and-eval, gpu-kernel-facts |
| 2026-10 | GPU | Run got slow with no OOM error | Windows WDDM spills to system RAM | Watch VRAM; size the batch below the limit |
| - | Drives | - | M: is a fake 49-baht flash drive | Never use M: |
| - | Process | Relayed AI analysis acted on unchecked | - | Verify relayed claims against files first (done for Gemini report P1, P4) |
- 2026-12-01 decision: fix empty-think rule in SFT2 data BEFORE the SFT2 redo; see TODO_MASTER stage A.
| 2026-12-01 | Identity | Web: "มึงชื่อไร" -> PQode OK, but "เธอชื่ออะไร" (3 variants) -> form template "ชื่อ: [ชื่อ]", "คุณแทน", or asks back | Too few name-question phrasings, esp. turn 2 after a greeting; model = SFT2-old (half data) | Voice prompt V2 = 100 rows of many name phrasings; add these to the chat probe set |
