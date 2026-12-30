#!/usr/bin/env bash
# Syriac from-scratch reruns with display-order CTC targets (data.text_order=display,
# the new default). Same settings as the Table 6 tiered arm: slim encoder, finetuning
# schedule (LR 1e-4, 100 epochs, early stopping), batch 16, tiered augmentation, seed 1.
# Compare against east_syriac_aug_tiered_seed1 (70.21) and west_syriac_aug_tiered_seed1 (40.63).
#
#   GPU=1 bash scripts/bibocr/aug_study/launch_syriac_display.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
GPU="${GPU:?set GPU=0 or GPU=1}"
SEED="${SEED:-1}"
WORKERS="${WORKERS:-6}"
OUT_ROOT="final-checkpoints/bibocr/aug_study"
LOG_ROOT="final_model_logs/logs"
mkdir -p "$OUT_ROOT" "$LOG_ROOT/aug_study_stdout"

run_one() {
  local lang="$1"
  local name="${lang}_aug_tiered_display_seed${SEED}"
  echo "[$(date +%H:%M:%S)] GPU $GPU start $name"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m src.train.bibocr \
    data="finetuning/${lang}" data.text_order=display \
    model.arch=slim \
    training=finetuning training.mode=train training.seed="$SEED" \
    training.batch_size=16 training.num_workers="$WORKERS" \
    wandb.mode=online wandb.group=aug_study wandb.name="$name" \
    output.root="$OUT_ROOT" logging.root="$LOG_ROOT" \
    > "$LOG_ROOT/aug_study_stdout/${name}.log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] GPU $GPU done  $name" \
    || echo "[$(date +%H:%M:%S)] GPU $GPU FAILED $name (see $LOG_ROOT/aug_study_stdout/${name}.log)"
}

run_one east_syriac &
run_one west_syriac &
wait
echo "[$(date +%H:%M:%S)] GPU $GPU all done"
