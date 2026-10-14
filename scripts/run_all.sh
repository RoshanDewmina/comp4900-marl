#!/usr/bin/env bash
# Full pipeline: train every condition (3 seeds each, seeds in parallel), evaluate the grid, analyse.
# Conditions that already have all seeds trained are skipped.
# Usage: scripts/run_all.sh [conditions...]   (default: all seven conditions)
set -euo pipefail
if [ $# -gt 0 ]; then
  conditions=("$@")
else
  conditions=(baseline naive mean_freeze set_freeze mean_clean set_clean naive_masked)
fi
seeds=(0 1 2)
for condition in "${conditions[@]}"; do
  trained=$(find results/runs -path "*/${condition}-seed*/actor.pt" 2>/dev/null | wc -l)
  if [ "$trained" -ge "${#seeds[@]}" ]; then
    echo "skip ${condition} (already trained)"
    continue
  fi
  echo "$(date -Is) train ${condition}"
  scripts/train_seeds.sh "configs/${condition}.yaml" "${seeds[@]}"
done
echo "$(date -Is) evaluate"
uv run python -m freeze_marl.evaluate --runs results/runs/*-seed* --out results/eval/grid.csv > results/logs/evaluate.log 2>&1
uv run python scripts/analyze.py
echo "$(date -Is) done"
