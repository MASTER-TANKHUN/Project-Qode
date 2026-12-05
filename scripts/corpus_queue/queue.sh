#!/usr/bin/env bash
# Sequential corpus acquisition queue — one job at a time, resumable, fail-soft.
#
# Sequential on purpose. Parallel downloads look faster and are not: they share
# one WAN link, they interleave writes on one spinning-rust volume, and when the
# machine is interrupted you cannot say which slice is complete. One job at a
# time means the receipt for job N is final before job N+1 starts.
#
# Fail-soft on purpose too. A single unavailable source must not strand the
# other eight; failures are recorded and the queue moves on. The queue's exit
# code is nonzero if anything failed, so a caller can still gate on it.
#
# Ordering: cheap-and-scarce first, bulk last. If the run is cut short, what
# survives is the material the corpus is most short of (Thai curated, math),
# not another 45 GB of web text.
#
#   bash queue.sh          run everything not already PASS
#   bash queue.sh --list   print the plan and exit
#   bash queue.sh J03 J07  run only these jobs
#
set -uo pipefail

PQODE="C:/Users/OS/3D Objects/Project Qode/pqode"
RAW="D:/PQode/M2Data/raw"
LOGS="D:/PQode/M2Data/logs/corpus_queue"
RECEIPTS="D:/PQode/M2Data/manifests/CORPUS_QUEUE_V1"
FETCH="$PQODE/scripts/corpus_queue/fetch_hf_subset.py"
STATUS="$RECEIPTS/queue_status.tsv"

mkdir -p "$RAW" "$LOGS" "$RECEIPTS"

GB=$((1024*1024*1024))

# job_id | gap it fills | repo | budget GB | allow globs (comma separated)
JOBS=(
"J01|modern English web (100% Gutenberg today)|HuggingFaceFW/fineweb-edu|11|sample/10BT/*.parquet"
"J02|Thai curated, plan's #1 'First' source|aisingapore/WangchanLION-Curated|3|data/*.parquet"
"J03|math — zero files on disk today|HuggingFaceTB/finemath|9|finemath-4plus/*.parquet"
"J04|academic English prose|allenai/peS2o|9|data/v3/train-*.zst"
"J05|synthetic educational / textbook prose|HuggingFaceTB/cosmopedia|9|data/stories/*.parquet,data/auto_math_text/*.parquet,data/stanford/*.parquet,data/wikihow/*.parquet,data/openstax/*.parquet,data/khanacademy/*.parquet"
"J06|English Wikipedia (we only have Thai)|wikimedia/wikipedia|11|20231101.en/*.parquet"
"J07|reasoning traces|open-r1/OpenR1-Math-220k|3|data/*.parquet"
"J08|Thai web — the largest single gap|aisingapore/WangchanLION-Web|46|chunk_0.jsonl"
)

# TypeScript / modern web repos. Today the code corpus is 1.5% JavaScript and
# zero TypeScript, so this is a coverage hole rather than a volume one.
# Permissive only (MIT / Apache-2.0), shallow, and no submodules.
TS_REPOS=(
"microsoft/TypeScript"      # Apache-2.0
"microsoft/vscode"          # MIT
"vuejs/core"                # MIT
"sveltejs/svelte"           # MIT
"vercel/next.js"            # MIT
"angular/angular"           # MIT
"nestjs/nest"               # MIT
"vitejs/vite"               # MIT
"trpc/trpc"                 # MIT
"colinhacks/zod"            # MIT
"TanStack/query"            # MIT
"remix-run/react-router"    # MIT
"storybookjs/storybook"     # MIT
"prisma/prisma"             # Apache-2.0
)

note() { printf '%s  %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }

job_done() {  # $1 = job id ; PASS receipt already on disk?
  local r="$RECEIPTS/$1.receipt.json"
  [[ -f "$r" ]] && grep -q '"status": "PASS"' "$r"
}

if [[ "${1:-}" == "--list" ]]; then
  printf '%-5s %-9s %-46s %s\n' ID BUDGET REPO GAP
  for spec in "${JOBS[@]}"; do
    IFS='|' read -r id gap repo gb allow <<< "$spec"
    state=$(job_done "$id" && echo "[done]" || echo "")
    printf '%-5s %-9s %-46s %s %s\n' "$id" "${gb}G" "$repo" "$gap" "$state"
  done
  printf '%-5s %-9s %-46s %s\n' J09 "~2G" "git: ${#TS_REPOS[@]} permissive TS/web repos" "TypeScript = 0% of code corpus today"
  exit 0
fi

WANTED=("$@")
want() {
  [[ ${#WANTED[@]} -eq 0 ]] && return 0
  local j; for j in "${WANTED[@]}"; do [[ "$j" == "$1" ]] && return 0; done
  return 1
}

note "QUEUE START  raw=$RAW  free=$(df -h /d | awk 'NR==2{print $4}')"
: > "$STATUS.tmp"
FAILED=0

for spec in "${JOBS[@]}"; do
  IFS='|' read -r id gap repo gb allow <<< "$spec"
  want "$id" || continue

  if job_done "$id"; then
    note "$id SKIP (receipt already PASS) $repo"
    printf '%s\tSKIP\t%s\n' "$id" "$repo" >> "$STATUS.tmp"
    continue
  fi

  allow_args=()
  IFS=',' read -ra pats <<< "$allow"
  for p in "${pats[@]}"; do allow_args+=(--allow "$p"); done

  note "$id START $repo  budget=${gb}G  ($gap)"
  log="$LOGS/$id.log"
  python "$FETCH" \
      --job "$id" \
      --repo "$repo" \
      --out "$RAW/$id" \
      --budget-bytes $(( gb * GB )) \
      "${allow_args[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}

  if [[ $rc -eq 0 ]]; then
    note "$id PASS  $(du -sh "$RAW/$id" 2>/dev/null | cut -f1)"
    printf '%s\tPASS\t%s\n' "$id" "$repo" >> "$STATUS.tmp"
  else
    note "$id FAIL rc=$rc — queue continues, see $log"
    printf '%s\tFAIL\t%s\n' "$id" "$repo" >> "$STATUS.tmp"
    FAILED=1
  fi
done

# ---- J09: permissive TypeScript / modern-web repositories -------------------
if want J09; then
  DEST="$RAW/J09_ts_web"
  mkdir -p "$DEST"
  note "J09 START ${#TS_REPOS[@]} TS/web repos -> $DEST"
  j09_fail=0
  for repo in "${TS_REPOS[@]}"; do
    name="${repo//\//__}"
    if [[ -d "$DEST/$name/.git" ]]; then
      note "  J09 skip $repo (already cloned)"
      continue
    fi
    note "  J09 clone $repo"
    # --filter=blob:none keeps history metadata without the blob bulk; depth 1
    # then materializes exactly one working tree. Provenance stays resolvable.
    if git clone --quiet --depth 1 --filter=blob:none --no-tags \
        "https://github.com/$repo.git" "$DEST/$name" 2>>"$LOGS/J09.log"; then
      ( cd "$DEST/$name" && git rev-parse HEAD > .pqode_pinned_commit )
    else
      note "  J09 FAIL $repo"
      j09_fail=1
    fi
  done
  if [[ $j09_fail -eq 0 ]]; then
    note "J09 PASS  $(du -sh "$DEST" 2>/dev/null | cut -f1)"
    printf 'J09\tPASS\tgit-ts-web\n' >> "$STATUS.tmp"
  else
    note "J09 PARTIAL — see $LOGS/J09.log"
    printf 'J09\tPARTIAL\tgit-ts-web\n' >> "$STATUS.tmp"
    FAILED=1
  fi
fi

mv "$STATUS.tmp" "$STATUS"
note "QUEUE END  free=$(df -h /d | awk 'NR==2{print $4}')"
column -t "$STATUS" 2>/dev/null || cat "$STATUS"
exit $FAILED
