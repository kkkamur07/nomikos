#!/usr/bin/env bash
# Sequential multi-language 3-seed parallel runner for Flat 3-Op Random Augmentation (150 ep, no early stopping).
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU="${GPU:?set GPU=0 or GPU=1}"

for lang in "$@"; do
  echo "[$(date +%H:%M:%S)] GPU $GPU launching ${lang}/finetuning FLAT-3OPS (3 seeds parallel, 150 ep, no early stopping, cache_ram=true, fp16, log_steps=100)"
  GPU="$GPU" \
  LANG_NAME="$lang" \
  SPLIT=finetuning \
  LR=0.001 \
  EPOCHS=150 \
  PATIENCE=null \
  MIN_DELTA=0.001 \
  TAG=noes \
  GROUP="${lang}_aug_flat3ops_lr1e-3_noes" \
  SEEDS="1111 1112 1113" \
  PARALLEL=1 \
  WORKERS=4 \
  CACHE_RAM=true \
  AMP_BF16=false \
  TORCH_COMPILE=false \
  LOG_STEPS=100 \
    bash scripts/bibocr/run_flat3ops_3seed.sh
done

echo "[$(date +%H:%M:%S)] GPU $GPU ALL QUEUED FLAT-3OPS LANGUAGES FINISHED!"
