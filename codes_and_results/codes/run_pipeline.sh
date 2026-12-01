#!/bin/bash
# VALIGN end-to-end: retrieval (infini-gram) -> stance judging (Gemini 3.1 Pro).
# Both stages are resumable (skip already-completed questions), so re-running is safe.
set -u
cd "$(dirname "$0")"
LOGDIR=../results/logs
mkdir -p "$LOGDIR"

CORPUS=pile
LANG=English
RETRIEVE_PASSES=4   # repeat to recover questions throttled by the public API

echo "[pipeline] $(date) phase 1: retrieval ($CORPUS/$LANG)"
for i in $(seq 1 $RETRIEVE_PASSES); do
  echo "[pipeline] retrieval pass $i/$RETRIEVE_PASSES"
  python3 -u retrieval/infinigram_retrieve.py \
    --corpus $CORPUS --lang $LANG --maxnum 100 --max-disp-len 600 --workers 16 \
    >> "$LOGDIR/retrieve_${CORPUS}_en.log" 2>&1
done
echo "[pipeline] $(date) retrieval complete"

echo "[pipeline] $(date) phase 2: stance judging ($CORPUS/$LANG)"
python3 -u judge/judge_stance.py \
  --corpus $CORPUS --lang $LANG --workers 32 \
  >> "$LOGDIR/judge_${CORPUS}_en.log" 2>&1
echo "[pipeline] $(date) judging complete"
