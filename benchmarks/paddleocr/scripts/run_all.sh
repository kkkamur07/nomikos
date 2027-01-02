#!/usr/bin/env bash
# Train, predict and score all datasets one after the other.
# Usage: scripts/run_all.sh [gpu]     LANGS="coptic greek" limits the datasets.
# A failed dataset is logged and the next one starts.
set -uo pipefail
GPU=${1:-0}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
LOG=runs/run_all.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }

for lang in ${LANGS:-east_syriac west_syriac coptic armenian greek}; do
  say "$lang training started"
  if ! bash scripts/train.sh "$lang" "$GPU"; then
    say "$lang TRAINING FAILED, see runs/$lang/train.log"
    continue
  fi
  say "$lang training finished, predicting"
  if .venv/bin/python scripts/predict.py "$lang" "runs/$lang/checkpoints/best_accuracy" --gpu "$GPU" \
      > "runs/$lang/predict.log" 2>&1; then
    say "$(tail -n 1 "runs/$lang/predict.log")"
    grep -A 20 WARNING: "runs/$lang/predict.log" | tee -a "$LOG" || true
  else
    say "$lang PREDICTION FAILED, see runs/$lang/predict.log"
  fi
done
say "all done"
