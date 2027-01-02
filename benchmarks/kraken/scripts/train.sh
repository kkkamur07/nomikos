#!/usr/bin/env bash
# Train kraken PP-OCRv6 small on one dataset (from scratch for coptic,
# fine-tuned from pretrained small.safetensors with --resize union for the rest).
# Usage: scripts/train.sh <lang> [gpu]
# Environment overrides:
#   WORKERS (default 6; ketos defaults to 1 which starves GPU when AUGMENT=1)
#   THREADS (default 1; caps OpenMP/BLAS threads per process)
#   PRECISION (e.g. bf16-mixed — required on 24GB/48GB cards for batch 64)
#   FORMAT (default path; set to binary if train.arrow & val.arrow were precompiled with ketos compile)
#   AUGMENT (1 to enable kraken's DefaultAugmenter)
#   LRATE SCHEDULE OPTIMIZER BATCH_SIZE PAD QUIT LAG EPOCHS MAX_WIDTH ACCUMULATE RUN_DIR
set -euo pipefail

LANG_NAME=${1:?usage: train.sh <lang> [gpu]}
GPU=${2:-0}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export COLUMNS=160
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

RUN_DIR=${RUN_DIR:-runs/$LANG_NAME}
DATA=runs/$LANG_NAME/data
PY=.venv/bin/python
WORKERS=${WORKERS:-6}
THREADS=${THREADS:-1}
FORMAT=${FORMAT:-path}

case "$LANG_NAME" in
  coptic)
    INIT=(--arch ppocrv6 --variant small); SHOW=() ;;
  armenian|greek|east_syriac|west_syriac)
    INIT=(-i models/kraken-ppocrv6-small/small.safetensors --resize union); SHOW=(resize=union) ;;
  *) echo "unknown dataset: $LANG_NAME" >&2; exit 2 ;;
esac

OVERRIDES=()
override() {  # flag, config key, value
  if [[ -n "$3" ]]; then OVERRIDES+=("$1" "$3"); SHOW+=("$2=$3"); fi
}
override -r lrate "${LRATE:-}"
override --schedule schedule "${SCHEDULE:-}"
override --optimizer optimizer "${OPTIMIZER:-}"
override -B batch_size "${BATCH_SIZE:-}"
override --pad padding "${PAD:-}"
override -q quit "${QUIT:-}"
override --lag lag "${LAG:-}"
override -N epochs "${EPOCHS:-}"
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
