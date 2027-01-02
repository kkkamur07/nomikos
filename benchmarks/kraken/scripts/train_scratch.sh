#!/usr/bin/env bash
# Train kraken PP-OCRv6 small FROM SCRATCH on one dataset (no pretrained
# checkpoint), exactly like the Coptic run: ppocrv6 defaults, kraken's own
# augmentation when AUGMENT=1, NFD codec built from the training data.
# Usage: scripts/train_scratch.sh <lang> [gpu]
# Output goes to runs/<lang>_scratch (the fine-tuned runs stay in runs/<lang>).
# The line images and lists are shared with runs/<lang>/data (built if missing).
# Environment overrides as in train.sh:
#   WORKERS (default 6), THREADS (default 1), PRECISION, FORMAT (path|binary),
#   AUGMENT, BATCH_SIZE, MAX_WIDTH (default 1600), ACCUMULATE, RUN_DIR.
set -euo pipefail

LANG_NAME=${1:?usage: train_scratch.sh <lang> [gpu]}
GPU=${2:-0}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export COLUMNS=160
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

RUN_DIR=${RUN_DIR:-runs/${LANG_NAME}_scratch}
DATA=runs/$LANG_NAME/data
PY=.venv/bin/python
WORKERS=${WORKERS:-6}
THREADS=${THREADS:-1}
FORMAT=${FORMAT:-path}

INIT=(--arch ppocrv6 --variant small); SHOW=()
OVERRIDES=()
override() {
  if [[ -n "$3" ]]; then OVERRIDES+=("$1" "$3"); SHOW+=("$2=$3"); fi
}
override -B batch_size "${BATCH_SIZE:-}"
override --max-width max_width "${MAX_WIDTH:-1600}"
override --accumulate-grad-batches accumulate_grad_batches "${ACCUMULATE:-}"

if compgen -G "$RUN_DIR/checkpoints/*" > /dev/null; then
  echo "$RUN_DIR/checkpoints is not empty, move it away first" >&2
  exit 1
fi

[[ -f "$DATA/train.txt" ]] || $PY scripts/build_dataset.py "$LANG_NAME"
mkdir -p "$RUN_DIR/checkpoints"

if [[ "$FORMAT" == "binary" ]]; then
  TRAIN_DATA="$DATA/train.arrow"
  VAL_DATA="$DATA/val.arrow"
  [[ -f "$TRAIN_DATA" && -f "$VAL_DATA" ]] || {
    echo "FORMAT=binary requires $TRAIN_DATA and $VAL_DATA (run ketos compile first)" >&2
    exit 1
  }
else
  TRAIN_DATA="$DATA/train.txt"
  VAL_DATA="$DATA/val.txt"
fi

CMD=(.venv/bin/ketos -v -d "cuda:$GPU" --workers "$WORKERS" --threads "$THREADS")
if [[ -n "${PRECISION:-}" ]]; then CMD+=(--precision "$PRECISION"); fi
if [[ "${AUGMENT:-}" == 1 ]]; then INIT+=(--augment); SHOW+=(augment=on); fi
CMD+=(train "${INIT[@]}"
  -f "$FORMAT" -t "$TRAIN_DATA" -e "$VAL_DATA" -u NFD
  ${OVERRIDES[@]+"${OVERRIDES[@]}"} -o "$RUN_DIR/checkpoints")

{
  echo "# started $(date -Is), working directory $ROOT"
  echo "# $($PY -c 'from importlib.metadata import version as v; print("kraken", v("kraken"), "torch", v("torch"))')"
  printf '%q ' "${CMD[@]}"
  echo
  $PY scripts/show_config.py ${SHOW[@]+"${SHOW[@]}"} normalization=NFD
} > "$RUN_DIR/command.txt"

tee "$RUN_DIR/train.log" < "$RUN_DIR/command.txt"
"${CMD[@]}" 2>&1 | tee -a "$RUN_DIR/train.log"
LAST=$(ls -t "$RUN_DIR"/checkpoints/checkpoint_*.ckpt | head -1)
$PY scripts/show_config.py --checkpoint "$LAST" >> "$RUN_DIR/command.txt"
echo "# finished $(date -Is)" | tee -a "$RUN_DIR/train.log"
