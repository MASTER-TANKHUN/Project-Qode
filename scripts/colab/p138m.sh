#!/usr/bin/env bash
# Train p138m on Google Colab from WSL, with the Colab CLI (Linux/macOS only).
#
#   scripts/colab/p138m.sh upload-shards      # once: shards -> Drive via a CPU VM
#   scripts/colab/p138m.sh sweep              # 3 x 300-step LR runs on one A100, ~5 CU
#   PQODE_LR=3e-3 scripts/colab/p138m.sh train   # main run; run it again to resume
#   scripts/colab/p138m.sh status             # CU balance, sessions, log tail
#   scripts/colab/p138m.sh stop               # release the VM now
#
# The VM releases itself when training exits (PQODE_RELEASE=1), so a launcher
# that dies with the local machine does not leave an idle runtime burning
# units. Each session stops itself after PQODE_MAX_SECONDS (default 11 h),
# under Colab's ~12 h cap; `train` again resumes from the last checkpoint on
# Drive.
#
# Any PQODE_* variable set in the environment is forwarded to the VM; see
# p138m_remote.py for the list (PQODE_STEPS, PQODE_MICRO_BATCH, ...).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
REMOTE="$HERE/p138m_remote.py"
SESSION="${SESSION:-p138m}"
GPU="${GPU:-A100}"
SHARDS_LOCAL="${SHARDS_LOCAL:-/mnt/d/PQode/M2Data/work/M2_SHARDS_p138m_2048}"
DRIVE_DIR="/content/drive/MyDrive/pqode"

has_session() { colab sessions 2>/dev/null | grep -qw -- "$1"; }

provision() {
  if ! has_session "$SESSION"; then
    colab new -s "$SESSION" --gpu "$GPU" ${HIGH_MEM:+--high-mem}
  fi
  colab drivemount -s "$SESSION"
  local tgz
  tgz="$(mktemp -d)/pqode_code.tgz"
  tar -czf "$tgz" -C "$REPO" --exclude=__pycache__ \
    model train eval scripts/train_pqode.py configs/m2_train
  colab upload -s "$SESSION" "$tgz" /content/pqode_code.tgz
}

# remote MODE TIMEOUT [KEY=VALUE ...] -- explicit pairs override the environment.
remote() {
  local mode="$1" timeout="$2"
  shift 2
  local -A vars=()
  local kv
  while IFS= read -r kv; do vars["${kv%%=*}"]="${kv#*=}"; done < <(env | grep '^PQODE_' || true)
  for kv in "$@"; do vars["${kv%%=*}"]="${kv#*=}"; done
  vars[PQODE_MODE]="$mode"
  local args=()
  for key in "${!vars[@]}"; do args+=(--env "$key=${vars[$key]}"); done
  colab exec -s "$SESSION" -f "$REMOTE" --timeout "$timeout" "${args[@]}"
}

train() {
  : "${PQODE_LR:?set PQODE_LR, e.g. the sweep winner}"
  provision
  remote start 3600
  remote watch 90000
  colab stop -s "$SESSION" 2>/dev/null || true
}

sweep() {
  local lrs=(${SWEEP_LRS:-1.5e-3 3e-3 6e-3})
  provision
  local i=0 lr release
  for lr in "${lrs[@]}"; do
    i=$((i + 1))
    release=0
    [ "$i" -eq "${#lrs[@]}" ] && release=1
    remote start 3600 PQODE_LR="$lr" PQODE_RUN_ID="p138m_sweep_lr$lr" \
      PQODE_STEPS=300 PQODE_WARMUP=60 PQODE_EVAL_EVERY=300 PQODE_CKPT_STEPS=300 \
      PQODE_LR_PROVENANCE="sweep ${lrs[*]} at 300 steps, $(date -u +%F)" PQODE_RELEASE="$release"
    remote watch 20000 PQODE_RUN_ID="p138m_sweep_lr$lr" PQODE_RELEASE="$release"
  done
  colab stop -s "$SESSION" 2>/dev/null || true
}

upload_shards() {
  # A CPU runtime costs a small fraction of a GPU's units; the upload is bound
  # by this machine's uplink. Files already on Drive with the same size are
  # skipped, so an interrupted upload can simply be re-run.
  local s="${SESSION}-upload"
  has_session "$s" || colab new -s "$s"
  colab drivemount -s "$s"
  echo "import os; os.makedirs('$DRIVE_DIR/M2_SHARDS_p138m_2048', exist_ok=True)" | colab exec -s "$s"
  local listing f name size
  listing="$(echo "import os,json; d='$DRIVE_DIR/M2_SHARDS_p138m_2048'; print(json.dumps({n: os.path.getsize(os.path.join(d,n)) for n in os.listdir(d)}))" | colab exec -s "$s")"
  for f in "$SHARDS_LOCAL"/*; do
    name="$(basename "$f")"
    size="$(stat -c %s "$f")"
    if grep -q "\"$name\": $size[,}]" <<<"$listing"; then continue; fi
    echo "uploading $name ($((size / 1048576)) MB)"
    colab upload -s "$s" "$f" "$DRIVE_DIR/M2_SHARDS_p138m_2048/$name"
  done
  colab stop -s "$s"
}

status() {
  colab usage || true
  colab sessions || true
  if has_session "$SESSION"; then
    local log
    log="$(mktemp)"
    colab download -s "$SESSION" /content/pqode_train.log "$log" && tail -n 5 "$log"
  fi
}

case "${1:-}" in
  train) train ;;
  sweep) sweep ;;
  upload-shards) upload_shards ;;
  status) status ;;
  stop) colab stop -s "$SESSION" ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
