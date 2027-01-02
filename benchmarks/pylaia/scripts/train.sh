#!/usr/bin/env bash
# Train PyLaia from scratch on one dataset with its default settings, plus its
# built-in augmentation (off by default).
# Usage: scripts/train.sh <lang> [gpu]
# lang: coptic | armenian | greek | east_syriac | west_syriac
# Environment overrides (all lossless):
#   NUM_WORKERS (default 4; prevents PyLaia spawning 1 worker per host core = 48-64 workers every epoch)
#   OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS (default 1)
#   RUN_DIR (output folder), EPOCHS (smoke tests only)
set -euo pipefail

LANG_NAME=${1:?usage: train.sh <lang> [gpu]}
GPU=${2:-1}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
RUN_DIR=${RUN_DIR:-runs/$LANG_NAME}
DATA=runs/$LANG_NAME/data
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUTF8=1  # PyLaia opens its files with the locale encoding
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
NUM_WORKERS=${NUM_WORKERS:-4}

if [[ -e "$RUN_DIR/checkpoints" ]]; then
  echo "$RUN_DIR/checkpoints exists, move it away first" >&2
  exit 1
fi
[[ -f "$DATA/train.txt" ]] || $PY scripts/build_dataset.py "$LANG_NAME"
mkdir -p "$RUN_DIR/checkpoints"

# The logging, progress bar, and num_workers options do not alter optimization.
# --data.num_workers caps worker forks (PyLaia defaults to multiprocessing.cpu_count(),
# respawning 48-64 workers for train and again for val on every single epoch).
CREATE=(.venv/bin/pylaia-htr-create-model "$DATA/syms.txt"
  --common.train_path "$RUN_DIR/checkpoints"
  --logging.to_stderr_level INFO)
TRAIN=(.venv/bin/pylaia-htr-train-ctc "$DATA/syms.txt" "[$DATA]"
  "$DATA/train.table" "$DATA/val.table"
  --common.train_path "$RUN_DIR/checkpoints"
  --train.augment_training true
  --data.num_workers "$NUM_WORKERS"
  --trainer.gpus 1
  --trainer.progress_bar_refresh_rate 100000
  --logging.to_stderr_level INFO)
if [[ -n "${EPOCHS:-}" ]]; then TRAIN+=(--trainer.max_epochs "$EPOCHS"); fi

{
  echo "# started $(date -Is), working directory $ROOT, CUDA_VISIBLE_DEVICES=$GPU, NUM_WORKERS=$NUM_WORKERS"
  echo "# $($PY -c 'from importlib.metadata import version as v; print(*(f"{p} {v(p)}" for p in ("pylaia", "torch", "pytorch-lightning", "python-bidi")))')"
  printf '%q ' "${CREATE[@]}"; echo
  printf '%q ' "${TRAIN[@]}"; echo
} > "$RUN_DIR/command.txt"

cp "$RUN_DIR/command.txt" "$RUN_DIR/train.log"
{
  echo "# all settings of pylaia-htr-create-model (--print_config)"
  "${CREATE[@]}" --print_config 2>/dev/null | sed 's/^/#   /'
  echo "# all settings of pylaia-htr-train-ctc (--print_config)"
  "${TRAIN[@]}" --print_config 2>/dev/null | sed 's/^/#   /'
} >> "$RUN_DIR/command.txt"

"${CREATE[@]}" >> "$RUN_DIR/train.log" 2>&1
"${TRAIN[@]}" >> "$RUN_DIR/train.log" 2>&1

# PyLaia names the checkpoint with the lowest validation CER in its last line
BEST=$(sed -n 's/.*obtained with model=\(.*\.ckpt\).*/\1/p' "$RUN_DIR/train.log" | tail -n 1)
[[ -f "$BEST" ]] || { echo "no best checkpoint" >> "$RUN_DIR/train.log"; exit 1; }
ln -s "$(realpath --relative-to="$RUN_DIR/checkpoints" "$BEST")" "$RUN_DIR/checkpoints/best.ckpt"
{
  echo "# result (scripts/show_config.py $RUN_DIR)"
  $PY scripts/show_config.py "$RUN_DIR" 2>/dev/null
} >> "$RUN_DIR/command.txt"
echo "# finished $(date -Is)" >> "$RUN_DIR/train.log"
