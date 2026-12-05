#!/usr/bin/env bash
# The whole chain: acquire -> extract -> select+pack -> repack -> 7 arms -> score.
#
# One stage at a time, each gating the next, because every stage after the first
# consumes the previous stage's *receipt*, not just its files. A partially
# extracted source that the mixer then samples from would produce a corpus whose
# composition nobody can state afterwards.
#
# Every stage is idempotent: re-running skips work that already has a PASS
# receipt on disk. On a chain this long that is not a nicety -- it is what makes
# a crash, a reboot or a usage limit survivable.
#
#   bash pipeline.sh              run every stage that is not already done
#   bash pipeline.sh pack arms    run specific stages
#   bash pipeline.sh --status     show where the chain is
#
set -uo pipefail

PQODE="C:/Users/OS/3D Objects/Project Qode/pqode"
QDIR="$PQODE/scripts/corpus_queue"
LOGS="D:/PQode/M2Data/logs/corpus_queue"
RECEIPTS="D:/PQode/M2Data/manifests/CORPUS_QUEUE_V1"
MIX="$PQODE/configs/m2_train/corpus_mix_v2.yaml"
PROFILE="${PQODE_PROFILE:-q40m}"
SHARDS_2048="D:/PQode/M2Data/work/M2_SHARDS_${PROFILE}_2048"
SHARDS_1024="D:/PQode/M2Data/work/M2_SHARDS_${PROFILE}_1024"
ARMS_DIR="$PQODE/results/m2_arms_40m"

mkdir -p "$LOGS" "$RECEIPTS"
note() { printf '\n%s  === %s ===\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }

STAGES=(acquire acquire_q2 evalsuite extract pack repack arms score)

stage_done() {
  case "$1" in
    acquire)    [[ -f "$RECEIPTS/J09.receipt.json" || -f "$RECEIPTS/queue_status.tsv" ]] ;;
    acquire_q2) [[ -f "$RECEIPTS/J12.receipt.json" ]] ;;
    evalsuite)  [[ -f "$RECEIPTS/eval_suite.receipt.json" ]] ;;
    extract)    [[ -f "$RECEIPTS/J08.extract.json" && -f "$RECEIPTS/J12.extract.json" ]] ;;
    pack)       [[ -f "$RECEIPTS/corpus_v2_shards.receipt.json" ]] ;;
    repack)     [[ -n "$(ls "$SHARDS_1024"/train_*.bin 2>/dev/null)" ]] ;;
    arms)       [[ -f "$ARMS_DIR/ARM_RESULTS.json" ]] ;;
    # A benchmark table exists as soon as the baselines are scored, so the
    # stage is only done once an ARM appears in it -- otherwise a baseline
    # smoke run marks the final stage complete.
    score)      [[ -f "$PQODE/results/m2_benchmarks/benchmark_table.json" ]] &&
                grep -q '"A1_' "$PQODE/results/m2_benchmarks/benchmark_table.json" ;;
  esac
}

if [[ "${1:-}" == "--status" ]]; then
  echo "profile: $PROFILE"
  for s in "${STAGES[@]}"; do
    stage_done "$s" && echo "  $s  DONE" || echo "  $s  pending"
  done
  echo
  echo "extraction receipts:"
  for f in "$RECEIPTS"/J*.extract.json; do
    [[ -f "$f" ]] || continue
    python - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"  {d['job']:5} {d['status']:6} {d.get('docs_emitted',0):>12,} docs "
      f"{d.get('text_bytes',0)/2**30:>8.2f} GB  tiers={d.get('quality_tier_histogram')}")
PY
  done
  exit 0
fi

WANTED=("$@")
want() {
  [[ ${#WANTED[@]} -eq 0 ]] && return 0
  local s; for s in "${WANTED[@]}"; do [[ "$s" == "$1" ]] && return 0; done
  return 1
}

run_stage() {
  local name="$1"; shift
  if stage_done "$name" && [[ ${#WANTED[@]} -eq 0 ]]; then
    note "$name SKIP (already done)"
    return 0
  fi
  note "$name START"
  "$@" 2>&1 | tee "$LOGS/stage_$name.log"
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then
    note "$name FAILED rc=$rc — chain stops so the next stage cannot consume a partial result"
    exit $rc
  fi
  note "$name DONE"
}

want acquire    && run_stage acquire    bash "$QDIR/queue.sh"
want acquire_q2 && run_stage acquire_q2 bash "$QDIR/queue_q2.sh"
want evalsuite  && run_stage evalsuite  python "$QDIR/fetch_eval_suite.py"
want extract    && run_stage extract    python "$QDIR/extract_to_jsonl.py"

want pack && run_stage pack python "$QDIR/build_corpus_v2_shards.py" \
    --mix "$MIX" --profile "$PROFILE" --out "$SHARDS_2048"

want repack && run_stage repack python "$QDIR/repack_context.py" \
    --src "$SHARDS_2048" --dst "$SHARDS_1024" --context 1024

if want arms; then
  note "arms START  (7 arms x 22 tok/param, ~3 h each)"
  python "$PQODE/scripts/run_40m_arms.py" \
      --data "$SHARDS_2048" \
      --data-1024 "$SHARDS_1024" \
      --val-data "$SHARDS_2048" \
      --run-dir "$ARMS_DIR" \
      --run 2>&1 | tee "$LOGS/stage_arms.log"
  note "arms finished rc=${PIPESTATUS[0]}"
fi

# Baselines and arms go through one invocation so the protocol is provably
# identical -- conversation.md's whole point about not trusting model cards.
if want score; then
  note "score START  (7 arms + 4 baselines, one harness)"
  python "$PQODE/scripts/run_benchmarks.py" \
      --arms "$ARMS_DIR" --baselines \
      --only hellaswag arc_challenge piqa winogrande mmlu gsm8k lambada \
      2>&1 | tee "$LOGS/stage_score.log"
  note "score finished rc=${PIPESTATUS[0]}"
fi

note "PIPELINE COMPLETE"
bash "$0" --status
