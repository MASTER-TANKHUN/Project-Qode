#!/usr/bin/env bash
# Wave 2 — quality, not volume.
#
# Wave 1 answered "do we have enough tokens". This one answers "are the good
# ones actually good". Everything here is picked because a human wrote it to
# *teach* or to *state how engineering should be done*, which is the highest
# information-per-token material available to a 40M model whose whole problem is
# that capacity is scarce.
#
# Nothing from wave 1 is deleted. dataset_knowledge.md's own multi-stage
# schedule wants the broad pool for the 80-90% of compute and the dense pool for
# the anneal, and the 360M/676M rungs need the volume regardless. Scaling down
# for the 40M is a *selection* at mix time, which is why extract_to_jsonl.py now
# writes a per-document quality tier to a `.q8` sidecar instead of dropping rows.
#
#   bash queue_q2.sh          # everything not already done
#   bash queue_q2.sh --list
#
set -uo pipefail

PQODE="C:/Users/OS/3D Objects/Project Qode/pqode"
RAW="D:/PQode/M2Data/raw"
LOGS="D:/PQode/M2Data/logs/corpus_queue"
RECEIPTS="D:/PQode/M2Data/manifests/CORPUS_QUEUE_V1"
FETCH="$PQODE/scripts/corpus_queue/fetch_hf_subset.py"
GB=$((1024*1024*1024))

mkdir -p "$RAW" "$LOGS" "$RECEIPTS"

# id | why it is here | repo | budget GB | allow globs
JOBS=(
"J10|real textbooks: calculus, physics, chemistry, full courses|common-pile/libretexts_filtered|1|*.json.gz"
"J11|textbook-style prose written to teach|open-phi/textbooks|1|data/*.parquet"
"J12|human Q&A on real problems, license-clean route|common-pile/stackexchange_filtered|9|stackexchange-dolma-000*.json.gz,stackexchange-dolma-001*.json.gz"
"J15|more FineWeb-Edu, to widen the score-4+ band|HuggingFaceFW/fineweb-edu|17|sample/10BT/*.parquet"
)

# Engineering-practice prose: how to write and review code, not code itself.
# Licenses resolved by reading each LICENSE file rather than trusting GitHub's
# detector, which reports NOASSERTION for all four.
#   google/eng-practices        CC BY 3.0
#   google/styleguide           CC BY 3.0
#   rust-lang/book              Apache-2.0 OR MIT
#   microsoft/TypeScript-Website CC BY 4.0
PRACTICE_REPOS=(
"google/eng-practices"
"google/styleguide"
"rust-lang/book"
"microsoft/TypeScript-Website"
)
# mdn/content is deliberately NOT here: its LICENSE file says "various open
# source licenses" per content type, mixing CC-BY-SA prose with MPL code
# samples. The corpus policy rejects unresolved and review-tier licences rather
# than guessing, and resolving MDN per-file is its own piece of work.

# The four hand-made sets. Tiny -- 7.5 MB, ~2.1M tokens -- but they are the only
# material in the whole corpus with zero contamination risk and exact domain
# match, so they carry the top tier and belong in the anneal, not diluted to
# 0.03% of a broad pool.
declare -A LOCAL_SETS=(
  ["my_own_Ui_dataset"]="D:/PQode/my_own_Ui_dataset"
  ["Exam_web"]="C:/Users/OS/Downloads/Exam_web"
  ["Exam_Django"]="C:/Users/OS/Downloads/Exam_Django"
)
PQR_JSONL="$PQODE/md for extra m2/PQR-Code/PQR-Train.ready.with-repairs.jsonl"

note() { printf '%s  %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }
job_done() { local r="$RECEIPTS/$1.receipt.json"; [[ -f "$r" ]] && grep -q '"status": "PASS"' "$r"; }

if [[ "${1:-}" == "--list" ]]; then
  printf '%-5s %-8s %-42s %s\n' ID BUDGET REPO WHY
  for spec in "${JOBS[@]}"; do
    IFS='|' read -r id why repo gb allow <<< "$spec"
    printf '%-5s %-8s %-42s %s %s\n' "$id" "${gb}G" "$repo" "$why" "$(job_done "$id" && echo '[done]')"
  done
  printf '%-5s %-8s %-42s %s\n' J13 "~0.4G" "git: ${#PRACTICE_REPOS[@]} engineering-practice repos" "how to write and review code"
  printf '%-5s %-8s %-42s %s\n' J14 "7.5M" "local hand-made sets" "zero contamination, exact domain"
  exit 0
fi

note "WAVE 2 START  free=$(df -h /d | awk 'NR==2{print $4}')"
FAILED=0

for spec in "${JOBS[@]}"; do
  IFS='|' read -r id why repo gb allow <<< "$spec"
  if job_done "$id"; then note "$id SKIP (already PASS)"; continue; fi
  allow_args=(); IFS=',' read -ra pats <<< "$allow"
  for p in "${pats[@]}"; do allow_args+=(--allow "$p"); done
  note "$id START $repo  budget=${gb}G  ($why)"
  # J15 reuses J01's directory on purpose: the fetcher skips files already
  # present at the right size, so raising the budget appends new shards to the
  # same slice instead of minting a second, overlapping copy of FineWeb-Edu.
  out="$RAW/$id"; [[ "$id" == "J15" ]] && out="$RAW/J01"
  python "$FETCH" --job "$id" --repo "$repo" --out "$out" \
      --budget-bytes $(( gb * GB )) "${allow_args[@]}" 2>&1 | tee "$LOGS/$id.log"
  rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then note "$id PASS  $(du -sh "$out" 2>/dev/null | cut -f1)"
  else note "$id FAIL rc=$rc"; FAILED=1; fi
done

# ---- J13: engineering-practice prose ---------------------------------------
DEST="$RAW/J13_practice"
mkdir -p "$DEST"
note "J13 START ${#PRACTICE_REPOS[@]} engineering-practice repos"
for repo in "${PRACTICE_REPOS[@]}"; do
  name="${repo//\//__}"
  if [[ -d "$DEST/$name/.git" ]]; then note "  J13 skip $repo (cloned)"; continue; fi
  note "  J13 clone $repo"
  if git clone --quiet --depth 1 --filter=blob:none --no-tags \
      "https://github.com/$repo.git" "$DEST/$name" 2>>"$LOGS/J13.log"; then
    ( cd "$DEST/$name" && git rev-parse HEAD > .pqode_pinned_commit )
  else
    note "  J13 FAIL $repo"; FAILED=1
  fi
done
note "J13 done  $(du -sh "$DEST" 2>/dev/null | cut -f1)"

# ---- J14: the hand-made sets -----------------------------------------------
DEST="$RAW/J14_handmade"
mkdir -p "$DEST"
note "J14 START staging local hand-made sets"
for name in "${!LOCAL_SETS[@]}"; do
  src="${LOCAL_SETS[$name]}"
  if [[ ! -d "$src" ]]; then note "  J14 MISSING $name at $src"; FAILED=1; continue; fi
  if [[ -d "$DEST/$name" ]]; then note "  J14 skip $name (staged)"; continue; fi
  mkdir -p "$DEST/$name"
  # Copy source-like files only. Exam_web is 194 MB of which 188 MB is
  # node_modules; copying the tree wholesale would drown 596 KB of hand-written
  # TypeScript in third-party packages nobody in this project wrote.
  ( cd "$src" && find . -type f \
      \( -name "*.ts" -o -name "*.tsx" -o -name "*.mts" -o -name "*.js" -o -name "*.jsx" \
         -o -name "*.py" -o -name "*.html" -o -name "*.css" -o -name "*.md" -o -name "*.svg" \) \
      -not -path "*/node_modules/*" -not -path "*/dist/*" -not -path "*/build/*" \
      -not -path "*/__pycache__/*" -not -name "*.min.*" -not -name "*.map" \
      -exec cp --parents {} "$DEST/$name/" \; ) 2>>"$LOGS/J14.log"
  note "  J14 $name -> $(du -sh "$DEST/$name" 2>/dev/null | cut -f1)"
done
if [[ -f "$PQR_JSONL" ]]; then
  mkdir -p "$DEST/PQR_repairs"
  cp "$PQR_JSONL" "$DEST/PQR_repairs/pqr_repairs.jsonl"
  note "  J14 PQR_repairs -> $(du -sh "$DEST/PQR_repairs" | cut -f1)"
else
  note "  J14 MISSING PQR jsonl at $PQR_JSONL"; FAILED=1
fi

note "WAVE 2 END  free=$(df -h /d | awk 'NR==2{print $4}')  failed=$FAILED"
exit $FAILED
