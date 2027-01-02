#!/usr/bin/env bash
# Wait for each training run to finish, then recognise the test split with its
# best model and score it. Usage: scripts/score_when_done.sh "<lang:gpu> ..."
# Example: scripts/score_when_done.sh "east_syriac:0 armenian:0 greek:0 west_syriac:1 coptic:1"
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
PENDING=(${1:?})
while (( ${#PENDING[@]} )); do
  REMAIN=()
  for item in "${PENDING[@]}"; do
    lang=${item%%:*}; gpu=${item##*:}
    log=runs/$lang/train.log
    if [[ -f $log ]] && grep -q "^# finished" "$log"; then
      best=$(ls -t runs/$lang/checkpoints/best_*.safetensors 2>/dev/null | head -1)
      if [[ -z $best ]]; then echo "$(date -Is) $lang finished but no best_*.safetensors" | tee -a runs/score_when_done.log; continue; fi
      echo "$(date -Is) scoring $lang with $best" | tee -a runs/score_when_done.log
      .venv/bin/python scripts/predict.py "$lang" "$best" --device "cuda:$gpu" 2>&1 | tail -n 3 | tee -a runs/score_when_done.log
    else
      REMAIN+=("$item")
    fi
  done
  PENDING=("${REMAIN[@]}")
  (( ${#PENDING[@]} )) && sleep 120
done
echo "$(date -Is) all scored" | tee -a runs/score_when_done.log
