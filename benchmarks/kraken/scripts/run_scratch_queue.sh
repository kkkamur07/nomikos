#!/usr/bin/env bash
# From-scratch kraken PP-OCRv6 small runs, one dataset after the other on one GPU:
# train (train_scratch.sh), then recognise and score the test split with the best model.
# Usage: scripts/run_scratch_queue.sh <gpu> <lang> [lang ...]
# Example: PRECISION=bf16-mixed AUGMENT=1 scripts/run_scratch_queue.sh 1 east_syriac west_syriac greek
# A failed dataset is logged and the next one starts. Log: runs/scratch_queue.log
set -uo pipefail
GPU=${1:?usage: run_scratch_queue.sh <gpu> <lang> [lang ...]}; shift
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
LOG=runs/scratch_queue.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }

for lang in "$@"; do
  run=runs/${lang}_scratch
  say "$lang scratch training started on GPU $GPU"
  if ! bash scripts/train_scratch.sh "$lang" "$GPU"; then
    say "$lang scratch TRAINING FAILED, see $run/train.log"
    continue
  fi
  best=$(ls -t "$run"/checkpoints/best_*.safetensors 2>/dev/null | head -1)
  if [[ -z $best ]]; then say "$lang scratch finished but no best_*.safetensors"; continue; fi
  say "$lang scratch training finished, predicting with $best"
  if .venv/bin/python scripts/predict.py "$lang" "$best" --out "$run/predictions_test.tsv" --device "cuda:$GPU" \
      > "$run/predict.log" 2>&1; then
    say "$(tail -n 1 "$run/predict.log")"
  else
    say "$lang scratch PREDICTION FAILED, see $run/predict.log"
  fi
done
say "queue on GPU $GPU done: $*"
