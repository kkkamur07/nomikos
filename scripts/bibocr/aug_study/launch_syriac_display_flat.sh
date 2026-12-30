#!/usr/bin/env bash
# Syriac flat-random ("all" tier) augmentation arm with display-order CTC targets, the
# partner of launch_syriac_display.sh (tiered arm). Same setup as the Table 4 study:
# slim encoder, finetuning schedule (LR 1e-4, 100 epochs, early stopping), batch 16,
# five copies with three operations each drawn from the union of all pools, seed 1.
#
#   GPU=0 bash scripts/bibocr/aug_study/launch_syriac_display_flat.sh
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
  local name="${lang}_aug_all_display_seed${SEED}"
  echo "[$(date +%H:%M:%S)] GPU $GPU start $name"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m src.train.bibocr \
    data="finetuning/${lang}" data.text_order=display \
    model.arch=slim \
    training=finetuning training.mode=train training.seed="$SEED" \
    training.batch_size=16 training.num_workers="$WORKERS" \
    augmentation.copies.easy=0 augmentation.copies.mild=0 augmentation.copies.hard=0 augmentation.copies.all=5 \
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
