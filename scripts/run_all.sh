#!/usr/bin/env bash
# Full pipeline: train every condition (missing seeds only, in parallel), evaluate the grid, analyse.
# Usage: scripts/run_all.sh [conditions...]          default: the seven standard-balance conditions
#        SEEDS="0 1 2 3 4" scripts/run_all.sh ...    default seeds: 0 1 2 3 4
# Keep a WSL terminal open while this runs: WSL kills background jobs when the last session closes.
set -euo pipefail
if [ $# -gt 0 ]; then
  conditions=("$@")
else
  conditions=(baseline naive mean_freeze set_freeze mean_clean set_clean naive_masked)
fi
read -r -a seeds <<< "${SEEDS:-0 1 2 3 4}"
for condition in "${conditions[@]}"; do
  missing=()
  for seed in "${seeds[@]}"; do
    [ -f "results/runs/${condition}-seed${seed}/actor.pt" ] || missing+=("$seed")
  done
  if [ ${#missing[@]} -eq 0 ]; then
    echo "skip ${condition} (all seeds trained)"
    continue
  fi
  echo "$(date -Is) train ${condition} seeds ${missing[*]}"
  scripts/train_seeds.sh "configs/${condition}.yaml" "${missing[@]}"
done
echo "$(date -Is) evaluate"
uv run python -m freeze_marl.evaluate --runs results/runs/*-seed* --out results/eval/grid.csv > results/logs/evaluate.log 2>&1
uv run python scripts/analyze.py
echo "$(date -Is) done"
