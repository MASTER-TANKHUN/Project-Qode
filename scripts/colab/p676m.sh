#!/usr/bin/env bash
# Train p676m (PQode1) on Google Colab from WSL, with the Colab CLI (Linux/macOS only).
#
#   (shards: the user uploads M2_SHARDS_p676m_4k_v2 to Drive once; found by name)
#   scripts/colab/p676m.sh train              # main run (LR 3e-4, MTP 0.5); run it again to resume
#   scripts/colab/p676m.sh sweep              # 150-step LR runs at 1M tokens/step on one A100
#   scripts/colab/p676m.sh status             # CU balance, sessions, log tail
#   scripts/colab/p676m.sh stop               # release the VM now
#
# The VM releases itself when training exits (PQODE_RELEASE=1), so a launcher
# that dies with the local machine does not leave an idle runtime burning
# units. Each session stops itself after PQODE_MAX_SECONDS (default 11 h),
# under Colab's ~12 h cap; `train` again resumes from the last checkpoint on
# Drive.
#
# Any PQODE_* variable set in the environment is forwarded to the VM; see
# p676m_remote.py for the list (PQODE_STEPS, PQODE_MICRO_BATCH, ...).
set -euo pipefail
# If any step fails (e.g. the VM lost its GPU and `start` refuses), release the VM instead of leaving an
# assigned runtime billing A100 rates with nothing running.
trap 'rc=$?; if [ $rc -ne 0 ]; then colab stop -s "${SESSION:-p676m}" 2>/dev/null || true; fi' EXIT

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
REMOTE="$HERE/p676m_remote.py"
SESSION="${SESSION:-p676m}"
GPU="${GPU:-A100}"
SHARDS_LOCAL="${SHARDS_LOCAL:-/mnt/d/PQode/M2Data/work/M2_SHARDS_p676m_4k_v2}"
SHARD_NAME="$(basename "$SHARDS_LOCAL")"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/pqode}"

has_session() { colab sessions 2>/dev/null | grep -qw -- "$1"; }

# `colab drivemount` may print a Google consent URL and then read "press Enter
# once granted" from /dev/tty, not stdin. In a terminal that just works. For
# unattended use set GRANT_FLAG: the mount then runs under script(1), the URL
# (if Colab asks) lands in $DRIVE_LOG, and Enter is sent once the flag exists.
mount_drive() {
  if [ -z "${GRANT_FLAG:-}" ]; then
    colab drivemount -s "$1"
    return
  fi
  local log="${DRIVE_LOG:-/tmp/pqode_drive.log}" attempt
  # The first mount after a fresh grant has always failed; the second, with
  # the grant in place, usually goes through without asking again. If it does
  # ask again (2026-10-23), a flag left over from attempt 1 would press Enter
  # before the new grant, so each attempt waits for its own flag.
  for attempt in 1 2; do
    rm -f "$log" "$GRANT_FLAG"
    (
      until [ -f "$GRANT_FLAG" ] || grep -q "Script done" "$log" 2>/dev/null; do sleep 2; done
      printf '\n'
      until grep -q "Script done" "$log" 2>/dev/null; do sleep 2; done
    ) | timeout 1800 script -qfec "PYTHONUNBUFFERED=1 colab drivemount -s $1" "$log" >/dev/null || true
    grep -q "Mounted at" "$log" && return 0
  done
  return 1
}

provision() {
  if ! has_session "$SESSION"; then
    colab new -s "$SESSION" --gpu "$GPU" ${HIGH_MEM:+--high-mem}
  fi
  mount_drive "$SESSION"
  local tgz
  tgz="$(mktemp -d)/pqode_code.tgz"
  tar -czf "$tgz" -C "$REPO" --exclude=__pycache__ \
    model train eval profiling scripts/train_pqode.py configs/m2_train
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
  # Part of the run identity: LR and its provenance must read the same in every session.
  export PQODE_LR="${PQODE_LR:-3e-4}"
  export PQODE_LR_PROVENANCE="${PQODE_LR_PROVENANCE:-Colab 150-step sweep (2.5e-4 best, 32L unstable early at >=6e-4) + 8L 4070 proxy; 3e-4 w500, 2026-10-22}"
  provision
  remote start 3600
  # Disarm EXIT trap once training has started; reconnect watch if WebSocket drops transiently
  trap - EXIT
  while has_session "$SESSION"; do
    if remote watch 90000; then
      break
    fi
    sleep 15
  done
  colab stop -s "$SESSION" 2>/dev/null || true
}

sweep() {
  local lrs=(${SWEEP_LRS:-6e-4 1e-3 1.6e-3})
  provision
  local i=0 lr release
  for lr in "${lrs[@]}"; do
    i=$((i + 1))
    release=0
    [ "$i" -eq "${#lrs[@]}" ] && release=1
    remote start 3600 PQODE_LR="$lr" PQODE_RUN_ID="p676m_sweep_lr$lr${SWEEP_TAG:-}" \
      PQODE_STEPS=150 PQODE_WARMUP=30 PQODE_MTP_WEIGHT=0 PQODE_EVAL_EVERY=150 PQODE_CKPT_STEPS=100000 \
      PQODE_LR_PROVENANCE="sweep ${lrs[*]} at 150 steps, $(date -u +%F)" PQODE_RELEASE="$release"
    remote watch 20000 PQODE_RUN_ID="p676m_sweep_lr$lr${SWEEP_TAG:-}" PQODE_RELEASE="$release"
  done
  colab stop -s "$SESSION" 2>/dev/null || true
}

upload_shards() {
  # `colab upload` sends a file as one request, which Colab's proxy drops for a
  # 131 MB shard; chunked_upload.py sends 16 MB pieces through the same API and
  # skips files already there, so re-running resumes. A CPU runtime costs
  # ~0.08 CU/h; the time is set by this machine's uplink (6.8 MB/s measured).
  local s="${SESSION}upload"   # no separator: has_session greps whole words
  local py
  py="$(head -1 "$(command -v colab)" | sed 's/^#!//')"
  has_session "$s" || colab new -s "$s"
  mount_drive "$s"
  echo "import os; os.makedirs('$DRIVE_DIR/$SHARD_NAME', exist_ok=True)" | colab exec -s "$s"
  "$py" "$HERE/chunked_upload.py" -s "$s" "$SHARDS_LOCAL" "$DRIVE_DIR/$SHARD_NAME"
  # A file accepted by the mount can vanish if the VM stops before Drive has
  # synced it (one shard did); flush first.
  echo "from google.colab import drive; drive.flush_and_unmount()" | colab exec -s "$s" --timeout 600
  # Re-mount and compare every file's size as Drive holds it now. The per-file size check above sees
  # the VM's view before sync; SFT2's train_0001.mask.bin still reached Drive truncated (2026-12-01).
  # SHA is re-checked on the training VM before step 0 (train_pqode.py check_receipt_and_hashes).
  mount_drive "$s"
  local want got
  want="$(cd "$SHARDS_LOCAL" && find . -maxdepth 1 -type f -printf '%f %s\n' | sort)"
  got="$(echo "import os; d='$DRIVE_DIR/$SHARD_NAME'; print('\n'.join(f'{n} {os.path.getsize(os.path.join(d, n))}' for n in os.listdir(d)))" \
    | colab exec -s "$s" | grep -E '^[^ ]+ [0-9]+$' | sort)"
  if [ "$want" != "$got" ]; then
    echo "UPLOAD_VERIFY_FAILED: Drive sizes differ from local (< local, > Drive); re-run upload-shards" >&2
    diff <(echo "$want") <(echo "$got") >&2 || true
    exit 1
  fi
  echo "UPLOAD_VERIFIED $(echo "$want" | wc -l) files, sizes match on Drive"
  colab stop -s "$s"
}

status() {
  colab usage || true
  colab sessions || true
  if has_session "$SESSION"; then
    local log
    log="$(mktemp)"
    # || true: no log yet must not fail `status`, or the EXIT trap stops a live session (2026-10-24)
    colab download -s "$SESSION" /content/pqode_train.log "$log" && tail -n 5 "$log" || true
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
