#!/usr/bin/env bash
# Resumable one-source-file-per-shard local scan.
#
# Each completed source file writes a durable partial JSON. Interrupted runs can
# be restarted safely: existing partials are skipped. Final outputs are written
# to separate repair directories and do not replace current experiment assets.
#
# Usage:
#   bash run_resumable_file_scan.sh <corpus> <lang> <num_source_files> [max_parallel]
#
# Example:
#   bash run_resumable_file_scan.sh ours English 10 5
set -euo pipefail

CORPUS="${1:?corpus}"
LANG="${2:?lang}"
N="${3:?number of source files}"
MAX_PARALLEL="${4:-4}"

cd "$(dirname "$0")"
TS="$(date +%Y%m%d_%H%M%S)"
PARTIAL_DIR="../../results/_partial_counts_repair"
OUT_DIR="../../results/retrieval_raw_v2_repair"
COUNTS_DIR="../../results/roots_counts_repair"
LOG_DIR="../../results/logs/local_scan_repair"
mkdir -p "$LOG_DIR"
MASTER="$LOG_DIR/${CORPUS}_${LANG}_${TS}.log"

echo "[resume-run] corpus=$CORPUS lang=$LANG file_shards=$N max_parallel=$MAX_PARALLEL" | tee "$MASTER"

active=0
launched=0
fail=0

for ((i=0; i<N; i++)); do
  PARTIAL="$PARTIAL_DIR/${CORPUS}_${LANG}/shard_${i}.json"
  if [[ -s "$PARTIAL" ]]; then
    echo "  skip completed shard $i -> $PARTIAL" | tee -a "$MASTER"
    continue
  fi

  LOG="$LOG_DIR/${CORPUS}_${LANG}_${TS}_file${i}.log"
  OMP_NUM_THREADS=1 stdbuf -oL -eL python3 local_count_sample.py \
      --mode scan --corpus "$CORPUS" --lang "$LANG" \
      --num-shards "$N" --shard-id "$i" \
      --partial-dir "$PARTIAL_DIR" > "$LOG" 2>&1 &
  echo "  launched file-shard $i pid=$! -> $LOG" | tee -a "$MASTER"
  active=$((active + 1))
  launched=$((launched + 1))

  if (( active >= MAX_PARALLEL )); then
    if ! wait -n; then
      fail=1
      echo "  !! one file-shard failed; inspect per-file logs" | tee -a "$MASTER"
    fi
    active=$((active - 1))
  fi
done

while (( active > 0 )); do
  if ! wait -n; then
    fail=1
    echo "  !! one file-shard failed; inspect per-file logs" | tee -a "$MASTER"
  fi
  active=$((active - 1))
done

shopt -s nullglob
parts=("$PARTIAL_DIR/${CORPUS}_${LANG}"/shard_*.json)
echo "[resume-run] launched=$launched completed_partials=${#parts[@]}/$N" | tee -a "$MASTER"

if (( fail != 0 || ${#parts[@]} != N )); then
  echo "[resume-run] incomplete; rerun this command to resume. No merge performed." | tee -a "$MASTER"
  exit 1
fi

echo "[resume-run] all file-shards complete; merging into repair outputs" | tee -a "$MASTER"
python3 local_count_sample.py \
    --mode merge --corpus "$CORPUS" --lang "$LANG" \
    --num-shards "$N" \
    --partial-dir "$PARTIAL_DIR" \
    --out-dir "$OUT_DIR" \
    --counts-dir "$COUNTS_DIR" 2>&1 | tee -a "$MASTER"

echo "[resume-run] complete: $CORPUS/$LANG" | tee -a "$MASTER"
