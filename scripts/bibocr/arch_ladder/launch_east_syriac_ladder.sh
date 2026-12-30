#!/usr/bin/env bash
# Architecture ladder on East Syriac, from scratch, display order, finetuning
# hyperparameters, one seed: the current ResNet encoder + 2 BiLSTM decoder
#   step A  no augmentation, no center normalisation   (slim)
#   step B  + tiered augmentation                      (slim)
#   step C  + center normalisation: the existing aug_study run
#           east_syriac_aug_tiered_display_seed1 (slim, 11.00 CER)
# "No augmentation" keeps five identical copies so every arm sees the same
# number of optimizer steps. Usage: GPU=1 scripts/bibocr/arch_ladder/launch_east_syriac_ladder.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
GPU="${GPU:?set GPU=0 or GPU=1}"
SEED="${SEED:-1}"
OUT_ROOT="final-checkpoints/bibocr/arch_ladder_east_syriac"
LOG_ROOT="final_model_logs/logs"
mkdir -p "$OUT_ROOT" "$LOG_ROOT/arch_ladder_stdout"

NOAUG=(augmentation.copies.none=5 augmentation.copies.easy=0 augmentation.copies.mild=0 augmentation.copies.hard=0)
NOCN=(+data.center_normalization=false)

run_one() {
  local arch="$1" name="$2"; shift 2
  echo "[$(date +%H:%M:%S)] GPU $GPU start $name"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m src.train.bibocr \
    data=finetuning/east_syriac data.text_order=display \
    model.arch="$arch" \
    training=finetuning training.mode=train training.seed="$SEED" \
    training.batch_size=16 training.num_workers=6 \
    wandb.mode=online wandb.group=arch_ladder_east_syriac wandb.name="$name" \
    output.root="$OUT_ROOT" logging.root="$LOG_ROOT" "$@" \
    > "$LOG_ROOT/arch_ladder_stdout/${name}.log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] GPU $GPU done  $name" \
    || echo "[$(date +%H:%M:%S)] GPU $GPU FAILED $name (see $LOG_ROOT/arch_ladder_stdout/${name}.log)"
}

run_one slim east_syriac_slim_noaug_nocn "${NOAUG[@]}" "${NOCN[@]}"
run_one slim east_syriac_slim_aug_nocn "${NOCN[@]}"
echo "[$(date +%H:%M:%S)] GPU $GPU ladder done"
