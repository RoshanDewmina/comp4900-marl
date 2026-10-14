#!/usr/bin/env bash
# Train one config for several seeds in parallel; logs go to results/logs/<name>-seed<k>.log
# Usage: scripts/train_seeds.sh configs/baseline.yaml 0 1 2
set -euo pipefail
config="$1"; shift
name="$(basename "$config" .yaml)"
mkdir -p results/logs
for seed in "$@"; do
  OMP_NUM_THREADS=${OMP_PER_RUN:-3} uv run python -m freeze_marl.train --config "$config" --seed "$seed" \
    > "results/logs/${name}-seed${seed}.log" 2>&1 &
done
wait
