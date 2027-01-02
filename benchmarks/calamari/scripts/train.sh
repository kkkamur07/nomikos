#!/usr/bin/env bash
# Train Calamari from scratch on one dataset with its default recipe.
# Usage: scripts/train.sh <lang> [gpu]
# lang: coptic | armenian | greek | east_syriac | west_syriac
# Environment overrides (all lossless):
#   NUM_PROCESSES (default min(16, nproc); speeds up n_augmentations=5 preloading)
#   VAL_PROCESSES (default min(8, nproc))
#   USE_SHARED_MEMORY (default True; avoids pickle-queue IPC between workers)
#   GPU_AUTO_TUNE (default empty; set to True to enable TF_CUDNN_USE_AUTOTUNE)
#   WRITE_CHECKPOINTS (default empty/True; set to False to skip per-epoch resume checkpoints while keeping best.ckpt)
#   OMP_NUM_THREADS (default 4), TF_NUM_INTEROP_THREADS (default 2), TF_NUM_INTRAOP_THREADS (default 8)
#   RUN_DIR (output folder), EPOCHS (smoke tests only)
# Note: Do NOT set TF_XLA_FLAGS=--tf_xla_auto_jit=2 — variable-width lines trigger XLA recompilation storms.
set -euo pipefail

LANG_NAME=${1:?usage: train.sh <lang> [gpu]}
GPU=${2:-1}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
RUN_DIR=${RUN_DIR:-runs/$LANG_NAME}
DATA=runs/$LANG_NAME/data
PY=.venv/bin/python
export TF_CPP_MIN_LOG_LEVEL=1  # hide the info messages of TensorFlow
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TF_NUM_INTEROP_THREADS=${TF_NUM_INTEROP_THREADS:-2}
export TF_NUM_INTRAOP_THREADS=${TF_NUM_INTRAOP_THREADS:-8}

HOST_CPUS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)
DEFAULT_TRAIN_PROCS=$(( HOST_CPUS < 16 ? HOST_CPUS : 16 ))
DEFAULT_VAL_PROCS=$(( HOST_CPUS < 8 ? HOST_CPUS : 8 ))
NUM_PROCESSES=${NUM_PROCESSES:-$DEFAULT_TRAIN_PROCS}
VAL_PROCESSES=${VAL_PROCESSES:-$DEFAULT_VAL_PROCS}
USE_SHARED_MEMORY=${USE_SHARED_MEMORY:-True}

if [[ -e "$RUN_DIR/checkpoints" ]]; then
  echo "$RUN_DIR/checkpoints exists, move it away first" >&2
  exit 1
fi
[[ -f "$DATA/train.txt" ]] || $PY scripts/build_dataset.py "$LANG_NAME"
mkdir -p "$RUN_DIR"

# The globs are quoted: Calamari expands them itself. progress_bar_mode only
# affects the log (no progress bar redraws). Calamari preloads data in RAM by default.
CMD=(.venv/bin/calamari-train
  --device.gpus "$GPU"
  --train.images "$DATA/train/*.jpg" --train.gt_extension .gt.txt
  --val.images "$DATA/val/*.jpg" --val.gt_extension .gt.txt
  --train.num_processes "$NUM_PROCESSES"
  --val.num_processes "$VAL_PROCESSES"
  --train.use_shared_memory "$USE_SHARED_MEMORY"
  --val.use_shared_memory "$USE_SHARED_MEMORY"
  --n_augmentations 5
  --trainer.output_dir "$RUN_DIR/checkpoints"
  --trainer.progress_bar_mode 2)
if [[ -n "${GPU_AUTO_TUNE:-}" ]]; then CMD+=(--device.gpu_auto_tune "$GPU_AUTO_TUNE"); fi
if [[ -n "${WRITE_CHECKPOINTS:-}" ]]; then CMD+=(--trainer.write_checkpoints "$WRITE_CHECKPOINTS"); fi
if [[ -n "${EPOCHS:-}" ]]; then CMD+=(--trainer.epochs "$EPOCHS"); fi

{
  echo "# started $(date -Is), working directory $ROOT"
  echo "# $($PY -c 'from importlib.metadata import version as v; print("calamari-ocr", v("calamari-ocr"), "tfaip", v("ocrd-fork-tfaip"), "tensorflow", v("tensorflow"))' 2>/dev/null)"
  printf '%q ' "${CMD[@]}"
  echo
} > "$RUN_DIR/command.txt"

cp "$RUN_DIR/command.txt" "$RUN_DIR/train.log"
"${CMD[@]}" >> "$RUN_DIR/train.log" 2>&1
{
  echo "# effective parameters (read from $RUN_DIR/checkpoints/best.ckpt.json)"
  $PY scripts/show_config.py "$RUN_DIR/checkpoints/best.ckpt.json"
} >> "$RUN_DIR/command.txt"
echo "# finished $(date -Is)" >> "$RUN_DIR/train.log"
