#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
MODEL="${MODEL:-EleutherAI/pythia-410m}"
CORPUS_ROOT="${CORPUS_ROOT:-$RESULTS_ROOT/intervention/pythia410m_cpt_v3}"
MODELS_ROOT="${MODELS_ROOT:-$RESULTS_ROOT/intervention/pythia410m_cpt_v3_models}"
OUTPUT_ROOT="$MODELS_ROOT/Pythia"
mkdir -p "$OUTPUT_ROOT"

MAX_BLOCKS="$(
  python3 -c "import json; print(json.load(open('$CORPUS_ROOT/manifest.json'))['seeds'][0]['packed_blocks'])"
)"

tasks=()
for spec in "s01:20260731" "s02:20260801" "s03:20260802"; do
  seed_tag="${spec%%:*}"
  seed="${spec##*:}"
  for condition in H L N; do
    model_name="pythia-410m-v3-${seed_tag}-${condition}"
    out="$OUTPUT_ROOT/$model_name"
    if [[ -s "$out/cpt_manifest.json" ]]; then
      echo "[skip] $model_name already complete"
      continue
    fi
    tasks+=("$seed_tag:$seed:$condition")
  done
done

if [[ "${#tasks[@]}" -eq 0 ]]; then
  echo "All CPT-v3 checkpoints already complete."
  exit 0
fi

GPU_COUNT="${GPU_COUNT:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}"
if [[ "$GPU_COUNT" -lt 1 ]]; then
  echo "No GPUs available." >&2
  exit 1
fi

for ((start=0; start<${#tasks[@]}; start+=GPU_COUNT)); do
  pids=()
  names=()
  for ((offset=0; offset<GPU_COUNT && start+offset<${#tasks[@]}; offset++)); do
    task="${tasks[$((start+offset))]}"
    seed_tag="${task%%:*}"
    rest="${task#*:}"
    seed="${rest%%:*}"
    condition="${rest##*:}"
    model_name="pythia-410m-v3-${seed_tag}-${condition}"
    train="$CORPUS_ROOT/$seed_tag/$condition/train.jsonl"
    out="$OUTPUT_ROOT/$model_name"
    mkdir -p "$out"
    echo "[train] $model_name on GPU $offset"
    CUDA_VISIBLE_DEVICES="$offset" python3 "$HERE/run_cpt_packed.py" \
      --model "$MODEL" \
      --train-jsonl "$train" \
      --output-dir "$out" \
      --block-len 256 \
      --max-blocks "$MAX_BLOCKS" \
      --epochs 1 \
      --batch-size 8 \
      --gradient-accumulation 4 \
      --learning-rate 2e-5 \
      --seed "$seed" \
      --precision fp16 \
      > >(tee "$out/train.log") 2>&1 &
    pids+=("$!")
    names+=("$model_name")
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

echo "All CPT-v3 checkpoints complete."
