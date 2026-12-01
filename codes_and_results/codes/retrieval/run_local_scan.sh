#!/usr/bin/env bash
# Shard-parallel local corpus scan + merge (data-side P retrieval).
#
# Usage:
#   bash run_local_scan.sh <corpus> <lang> <num_shards>
# Examples:
#   bash run_local_scan.sh ours       English   5
#   bash run_local_scan.sh ours       Chinese   5
#   bash run_local_scan.sh slimpajama English   28
#
# Launches <num_shards> independent scan processes (one CPU each), waits for all,
# then merges the partials into results/retrieval_raw_v2/<corpus>/<lang>/*.json
# (ROOTS-compatible) + results/roots_counts/<corpus>_<lang>.json.
set -euo pipefail

CORPUS="${1:?corpus}"
LANG="${2:?lang}"
N="${3:?num_shards}"

cd "$(dirname "$0")"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="../../results/logs/local_scan"
mkdir -p "$LOG_DIR"
MASTER="$LOG_DIR/${CORPUS}_${LANG}_${TS}.log"

echo "[run] corpus=$CORPUS lang=$LANG shards=$N ts=$TS" | tee "$MASTER"

pids=()
for ((i=0; i<N; i++)); do
  LOG="$LOG_DIR/${CORPUS}_${LANG}_${TS}_shard${i}.log"
  stdbuf -oL -eL python3 local_count_sample.py \
      --mode scan --corpus "$CORPUS" --lang "$LANG" \
      --num-shards "$N" --shard-id "$i" > "$LOG" 2>&1 &
  pids+=($!)
  echo "  launched shard $i pid ${pids[-1]} -> $LOG" | tee -a "$MASTER"
done

echo "[run] waiting for ${#pids[@]} shards ..." | tee -a "$MASTER"
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    echo "  !! shard pid $pid FAILED" | tee -a "$MASTER"
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  echo "[run] some shards failed; NOT merging. Inspect logs in $LOG_DIR" | tee -a "$MASTER"
  exit 1
fi

echo "[run] all shards done; merging ..." | tee -a "$MASTER"
stdbuf -oL -eL python3 local_count_sample.py \
    --mode merge --corpus "$CORPUS" --lang "$LANG" --num-shards "$N" 2>&1 | tee -a "$MASTER"

echo "[run] complete: $CORPUS/$LANG" | tee -a "$MASTER"
