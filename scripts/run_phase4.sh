#!/usr/bin/env bash
# Phase 4: headroom study (energy cost 0.3; seeds 1-5) + standard balance extended to seeds 0-4,
# then evaluation of every run, saturation diagnostic and analysis. About 5 hours on one RTX 5070.
# Keep a WSL terminal open while this runs.
set -euo pipefail
for condition in h_baseline h_naive h_mean_freeze h_set_freeze h_mean_clean h_set_clean; do
  missing=()
  for seed in 1 2 3 4 5; do
    [ -f "results/runs/${condition}-seed${seed}/actor.pt" ] || missing+=("$seed")
  done
  [ ${#missing[@]} -eq 0 ] && { echo "skip ${condition}"; continue; }
  echo "$(date -Is) train ${condition} seeds ${missing[*]}"
  scripts/train_seeds.sh "configs/${condition}.yaml" "${missing[@]}"
done
SEEDS="0 1 2 3 4" scripts/run_all.sh
uv run python scripts/diagnose_saturation.py results/runs/*-seed* > results/logs/saturation.log 2>&1
uv run python scripts/analyze.py
echo "$(date -Is) phase 4 done"
