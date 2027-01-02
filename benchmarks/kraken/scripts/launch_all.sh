#!/usr/bin/env bash
# Start the full trainings in parallel, one window per dataset (kraken_<lang>)
# in the tmux session `bench`.
# Usage: LAUNCH_OK=1 scripts/launch_all.sh [gpu]
# LANGS="coptic greek" limits the datasets. The override variables of train.sh
# (MAX_WIDTH, PRECISION, ...) are passed on to every window.
#
# One run with the default batch 64 needs 30 GB or more, so five parallel runs
# do not fit on one 48 GB card. See "Memory" in README.md before launching.
set -euo pipefail

if [[ "${LAUNCH_OK:-}" != 1 ]]; then
  sed -n '2,9p' "${BASH_SOURCE[0]}" >&2
  echo "Not started: set LAUNCH_OK=1 to launch." >&2
  exit 1
fi

GPU=${1:-0}
SESSION=bench
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# windows of a running tmux server do not see this shell's environment
PASS=()
for name in LRATE SCHEDULE OPTIMIZER BATCH_SIZE PAD QUIT LAG EPOCHS MAX_WIDTH \
            ACCUMULATE PRECISION WORKERS THREADS FORMAT AUGMENT PYTORCH_ALLOC_CONF; do
  if [[ -n "${!name:-}" ]]; then PASS+=("$name=${!name}"); fi
done

tmux has-session -t "=$SESSION" 2>/dev/null || tmux new-session -d -s "$SESSION" -c "$ROOT"
for lang in ${LANGS:-coptic armenian greek east_syriac west_syriac}; do
  if tmux list-windows -t "=$SESSION" -F '#W' | grep -qx "kraken_$lang"; then
    echo "window kraken_$lang already exists, skipped" >&2
    continue
  fi
  # -d keeps the current window in front; the shell stays open after the run
  tmux new-window -d -t "=$SESSION:" -n "kraken_$lang" -c "$ROOT" \
    "env ${PASS[*]:-} bash scripts/train.sh $lang $GPU; exec bash"
  echo "started kraken_$lang on GPU $GPU"
done
