#!/usr/bin/env bash
# 3-seed from-scratch Flat 3-Op Random Augmentation (all=5) runner for BibOCR clean splits.
# Usage:
#   GPU=1 LANG_NAME=armenian SPLIT=finetuning PARALLEL=1 bash scripts/bibocr/run_flat3ops_3seed.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU="${GPU:?set GPU=0 or GPU=1}"
LANG_NAME="${LANG_NAME:?set LANG_NAME (e.g. armenian, west_syriac)}"
SPLIT="${SPLIT:-finetuning}"
LR="${LR:-0.001}"
EPOCHS="${EPOCHS:-150}"
PATIENCE="${PATIENCE:-null}"
MIN_DELTA="${MIN_DELTA:-0.001}"
TAG="${TAG:-noes}"
GROUP="${GROUP:-${LANG_NAME}_aug_flat3ops_lr1e-3_${TAG}}"
SEEDS="${SEEDS:-1111 1112 1113}"
PARALLEL="${PARALLEL:-1}"
WORKERS="${WORKERS:-4}"
CACHE_RAM="${CACHE_RAM:-true}"
AMP_BF16="${AMP_BF16:-false}"
TORCH_COMPILE="${TORCH_COMPILE:-false}"
LOG_STEPS="${LOG_STEPS:-100}"
OUT_ROOT="${OUT_ROOT:-final-checkpoints/bibocr/clean_splits}"
LOG_ROOT="${LOG_ROOT:-final_model_logs/clean_splits}"

export LD_LIBRARY_PATH="$HOME/nvidia-580.178/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
mkdir -p "$OUT_ROOT" "$LOG_ROOT/stdout"

run_one() {
  local seed="$1"
  local name="${LANG_NAME}_${SPLIT}_scratch_flat3ops_lr${LR}_ep${EPOCHS}_${TAG}_seed${seed}"
  if [[ -f "$OUT_ROOT/$name/test_metrics.json" ]]; then
    echo "[$(date +%H:%M:%S)] GPU $GPU SKIP $name (test_metrics.json exists)"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] GPU $GPU START $name"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m src.train.bibocr \
    data="${SPLIT}/${LANG_NAME}" \
    data.text_order=display \
    model.arch=slim \
    augmentation.probability=1.0 \
    augmentation.copies.none=0 \
    augmentation.copies.easy=0 \
    augmentation.copies.mild=0 \
    augmentation.copies.hard=0 \
    augmentation.copies.all=5 \
    augmentation.copies.random=0 \
    augmentation.operations_per_copy=null \
    training=finetuning \
    training.mode=train \
    training.learning_rate="$LR" \
    training.epochs="$EPOCHS" \
    training.early_stopping_patience="$PATIENCE" \
    training.early_stopping_min_delta="$MIN_DELTA" \
    training.seed="$seed" \
    training.batch_size=16 \
    training.num_workers="$WORKERS" \
    training.cache_images_in_ram="$CACHE_RAM" \
    training.amp_bf16="$AMP_BF16" \
    training.torch_compile="$TORCH_COMPILE" \
    logging.steps="$LOG_STEPS" \
    wandb.project=BIBOCR \
    wandb.mode=online \
    wandb.group="$GROUP" \
    wandb.name="$name" \
    output.root="$OUT_ROOT" \
    logging.root="$LOG_ROOT" \
    > "$LOG_ROOT/stdout/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] GPU $GPU DONE  $name"
}

if [[ "$PARALLEL" == "1" ]]; then
  pids=()
  for seed in $SEEDS; do
    run_one "$seed" &
    pids+=($!)
  done
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "[$(date +%H:%M:%S)] GPU $GPU ONE OR MORE SEEDS FAILED for ${LANG_NAME}/${SPLIT}" >&2
    exit 1
  fi
else
  for seed in $SEEDS; do
    run_one "$seed"
  done
fi
echo "[$(date +%H:%M:%S)] GPU $GPU ALL SEEDS FINISHED for ${LANG_NAME}/${SPLIT}"
