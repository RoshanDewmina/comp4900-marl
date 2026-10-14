#!/usr/bin/env bash
# Phase 5 oracle diagnostic: train h_oracle_freeze (seeds 1-5), re-evaluate all runs, saturation, analysis.
# Keep a WSL terminal open while this runs.
set -euo pipefail
missing=()
for seed in 1 2 3 4 5; do [ -f "results/runs/h_oracle_freeze-seed${seed}/actor.pt" ] || missing+=("$seed"); done
[ ${#missing[@]} -gt 0 ] && scripts/train_seeds.sh configs/h_oracle_freeze.yaml "${missing[@]}"
uv run python -m freeze_marl.evaluate --runs results/runs/*-seed* --out results/eval/grid.csv > results/logs/evaluate.log 2>&1
uv run python scripts/diagnose_saturation.py results/runs/*-seed* > results/logs/saturation.log 2>&1
uv run python scripts/analyze.py
echo "$(date -Is) phase 5 done"
