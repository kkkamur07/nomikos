#!/usr/bin/env bash
# Finetune East and West Syriac from an interim West Syriac pretraining
# checkpoint (slim or base) while the pretraining itself keeps running.
#
#   scripts/bibocr/arch_bs16/launch_syriac_interim_finetune.sh <gpu> <arch> <best.pt> <tag>
#
# <tag> names the snapshot, for example ep29. Runs East and West in parallel on
# the given GPU. Outputs go to final-checkpoints/bibocr/arch_bs16_display_interim/
# <lang>_syriac_<arch>_bs16_finetune_display_<tag>, W&B group arch_bs16_display_interim.
set -euo pipefail

GPU="${1:?gpu index}"
ARCH="${2:?slim or base}"
CKPT="${3:?path to best.pt}"
TAG="${4:?snapshot tag, e.g. ep29}"

cd "$(dirname "$0")/../../.."
ROOT=final-checkpoints/bibocr/arch_bs16_display_interim
LOGS=final_model_logs/logs/arch_bs16_display_interim_stdout
mkdir -p "$ROOT" "$LOGS"

run() {
  local lang="$1"
  local name="${lang}_syriac_${ARCH}_bs16_finetune_display_${TAG}"
  echo "[$(date -u +%H:%M:%S)] GPU $GPU start $name from $CKPT"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m src.train.bibocr \
    "data=finetuning/${lang}_syriac" \
    "model.arch=$ARCH" \
    training=finetuning \
    "training.checkpoint=$CKPT" \
    training.batch_size=16 \
    training.num_workers=6 \
    wandb.mode=online \
    wandb.group=arch_bs16_display_interim \
    "wandb.name=$name" \
    "output.root=$ROOT" \
    logging.root=final_model_logs/logs \
    > "$LOGS/$name.log" 2>&1
  echo "[$(date -u +%H:%M:%S)] GPU $GPU done  $name (exit $?)"
}

run east &
run west &
wait
echo "[$(date -u +%H:%M:%S)] all finetunes from $CKPT finished"
