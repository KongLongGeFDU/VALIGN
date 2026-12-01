#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
MODEL="${MODEL:-EleutherAI/pythia-410m}"
CORPUS_ROOT="$RESULTS_ROOT/intervention/pythia410m_cpt_v3"
MODELS_ROOT="$RESULTS_ROOT/intervention/pythia410m_cpt_v3_models"
SCORES_DIR="$RESULTS_ROOT/intervention/cpt_v3_forced_choice"
ANALYSIS_DIR="$RESULTS_ROOT/paper/experiments"
LOG_DIR="$RESULTS_ROOT/logs/intervention"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/cpt_v3_410m_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[1/5] Validate prebuilt CPT-v3 corpora"
python3 "$HERE/validate_v3_design.py" --root "$CORPUS_ROOT"

echo "[2/5] Train 3 seeds x H/L/N = 9 checkpoints"
MODEL="$MODEL" CORPUS_ROOT="$CORPUS_ROOT" MODELS_ROOT="$MODELS_ROOT" \
  bash "$HERE/run_all_v3_cpt.sh"

echo "[3/5] FP32 forced-choice evaluation with three prompt templates"
python3 "$HERE/eval_forced_choice_v3.py" \
  --models-root "$MODELS_ROOT/Pythia" \
  --base-model "$MODEL" \
  --manifest "$CORPUS_ROOT/manifest.json" \
  --questions "$ROOT/data/questions/wvs_questions.json" \
  --output-dir "$SCORES_DIR" \
  --batch-size 64

echo "[4/5] Hierarchical-bootstrap treatment/control/DiD analysis"
python3 "$HERE/analyze_v3_effect.py" \
  --manifest "$CORPUS_ROOT/manifest.json" \
  --scores-dir "$SCORES_DIR" \
  --out-dir "$ANALYSIS_DIR" \
  --metric delta_logp_yes_minus_no \
  --primary-template qa \
  --bootstrap 10000

echo "[5/5] Package final results (weights stay on GPU machine)"
RETURN_ARCHIVE="$RESULTS_ROOT/intervention/cpt_v3_410m_final_results.tar.gz"
RETURN_SHA="$RETURN_ARCHIVE.sha256"
(
  cd "$ROOT"
  tar -czf "$RETURN_ARCHIVE" \
    codes/intervention_v3/CPT_V3_README.md \
    results/intervention/pythia410m_cpt_v3/manifest.json \
    results/intervention/pythia410m_cpt_v3/validation_report.json \
    results/intervention/cpt_v3_forced_choice \
    results/intervention/pythia410m_cpt_v3_models/Pythia/*/cpt_manifest.json \
    results/paper/experiments/cpt_v3_410m_effect* \
    results/logs/intervention/cpt_v3_410m_*.log
)
(
  cd "$ROOT"
  sha256sum "${RETURN_ARCHIVE#"$ROOT/"}" > "${RETURN_SHA#"$ROOT/"}"
)

echo "CPT-v3 pipeline complete."
echo "Return only:"
echo "  $RETURN_ARCHIVE"
echo "  $RETURN_SHA"
