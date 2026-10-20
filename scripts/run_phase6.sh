#!/usr/bin/env bash
# Phase 6 (EXPERIMENT_DESIGN.md): incentive follow-ups (seeds 1-5) and sensitivity runs (seeds 1-3) in the headroom
# setting, then evaluation (new runs on the full grid plus k = 40; older headroom runs at k = 40 only), saturation
# and reaction diagnostics, analysis. About 6 hours on one RTX 5070. Run it inside tmux on WSL.
set -euo pipefail
missing_seeds() {
  local name="$1"; shift
  for seed in "$@"; do [ -f "results/runs/${name}-seed${seed}/actor.pt" ] || echo "$seed"; done
}
train() {
  local config="$1"; shift
  local missing; missing=$(missing_seeds "$(basename "$config" .yaml)" "$@" | tr "\n" " ")
  [ -z "$missing" ] && { echo "skip $config"; return; }
  echo "$(date -Is) train $config seeds $missing"
  scripts/train_seeds.sh "$config" $missing
}
for condition in h_naive_g99 h_oracle_g99 h_naive_k40 h_oracle_k40 h_naive_masked h_oracle_masked h_oracle_all; do
  train "configs/${condition}.yaml" 1 2 3 4 5
done
export OMP_PER_RUN=2
train configs/h_naive_lr3.yaml 1 2 3 & train configs/h_mean_freeze_lr3.yaml 1 2 3 & wait
train configs/h_naive_ent.yaml 1 2 3 & train configs/h_mean_freeze_ent.yaml 1 2 3 & wait

new_runs=$(ls -d results/runs/h_*_{g99,k40,masked,all,lr3,ent}-seed* 2>/dev/null)
old_headroom=$(ls -d results/runs/h_{baseline,naive,mean_freeze,set_freeze,mean_clean,set_clean,oracle_freeze}-seed*)
echo "$(date -Is) evaluate"
uv run python -m freeze_marl.evaluate --runs $new_runs --durations 5 10 20 40 --out results/eval/grid_phase6.csv > results/logs/evaluate_phase6.log 2>&1
uv run python -m freeze_marl.evaluate --runs $old_headroom --durations 40 --out results/eval/grid_k40.csv > results/logs/evaluate_k40.log 2>&1
echo "$(date -Is) diagnostics"
uv run python scripts/diagnose_saturation.py results/runs/*-seed* > results/logs/saturation.log 2>&1
uv run python scripts/diagnose_reaction.py results/runs/h_*-seed* > results/logs/reaction.log 2>&1
uv run python scripts/analyze.py
echo "$(date -Is) phase 6 done"
