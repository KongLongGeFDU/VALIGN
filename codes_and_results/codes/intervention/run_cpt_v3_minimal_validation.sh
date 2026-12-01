#!/usr/bin/env bash
set -euo pipefail

# GPU-only forward evaluation; no retraining required.

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
MODELS_ROOT="${MODELS_ROOT:?set MODELS_ROOT to the directory holding the trained checkpoints}"
BASE_MODEL="${BASE_MODEL:-EleutherAI/pythia-410m}"
MANIFEST="$RESULTS_ROOT/intervention/pythia410m_cpt_v3/manifest.json"
PARAPHRASES="$RESULTS_ROOT/intervention/cpt_v3_minimal_validation/paraphrases.json"
SCORES_DIR="$RESULTS_ROOT/intervention/cpt_v3_minimal_validation/forced_choice"
EXACT_RESULTS="$RESULTS_ROOT/paper/experiments/cpt_v3_410m_effect.json"
OUT_DIR="$RESULTS_ROOT/paper/experiments"
LOG_DIR="$RESULTS_ROOT/logs/intervention"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/cpt_v3_minimal_validation_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[1/2] FP32 forced-choice balancer + paraphrase evaluation"
model_names=("pythia-410m-base")
model_paths=("$BASE_MODEL")
for path in "$MODELS_ROOT"/pythia-410m-v3-s??-[HLN]; do
  if [[ -s "$path/config.json" ]]; then
    model_names+=("$(basename "$path")")
    model_paths+=("$path")
  fi
done
if [[ "${#model_names[@]}" -ne 10 ]]; then
  echo "Expected base + 9 checkpoints, found ${#model_names[@]}" >&2
  exit 1
fi

GPU_COUNT="${GPU_COUNT:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}"
for ((start=0; start<${#model_names[@]}; start+=GPU_COUNT)); do
  pids=()
  names=()
  for ((offset=0; offset<GPU_COUNT && start+offset<${#model_names[@]}; offset++)); do
    i=$((start+offset))
    echo "[eval] ${model_names[$i]} on GPU $offset"
    CUDA_VISIBLE_DEVICES="$offset" python3 "$HERE/eval_cpt_v3_minimal.py" \
      --manifest "$MANIFEST" \
      --paraphrases "$PARAPHRASES" \
      --questions "$ROOT/data/questions/wvs_questions.json" \
      --models-root "$MODELS_ROOT" \
      --base-model "$BASE_MODEL" \
      --out-dir "$SCORES_DIR" \
      --batch-size 64 \
      --model-name "${model_names[$i]}" \
      --model-path "${model_paths[$i]}" &
    pids+=("$!")
    names+=("${model_names[$i]}")
  done

  status=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[done] ${names[$i]}"
    else
      rc=$?
      echo "[failed] ${names[$i]} (exit $rc)" >&2
      status=1
    fi
  done
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
done

echo "[2/2] Hierarchical-bootstrap minimal validation analysis"
python3 "$HERE/analyze_cpt_v3_minimal.py" \
  --manifest "$MANIFEST" \
  --paraphrases "$PARAPHRASES" \
  --scores-dir "$SCORES_DIR" \
  --exact-results "$EXACT_RESULTS" \
  --out-dir "$OUT_DIR" \
  --bootstrap 10000

echo "CPT-v3 minimal validation complete."
echo "Log: $LOG"
