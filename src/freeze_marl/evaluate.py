"""Evaluate trained policies over a grid of freeze probabilities p and durations k.

Report: section 4.1 (evaluation grid).

Every (policy, p, k) cell uses a fresh environment with the same evaluation seed, so all
policies see the same initial states and the same freeze events.

Usage:
    uv run python -m freeze_marl.evaluate --runs results/runs/baseline-seed* --out results/eval/grid.csv
"""

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

import torch

from freeze_marl.config import EnvConfig, ExperimentConfig
from freeze_marl.env import make_env
from freeze_marl.jsonio import write_json
from freeze_marl.mappo import collect_rollout, summarize_episodes
from freeze_marl.provenance import provenance
from freeze_marl.train import build_actor

FREEZE_PROBS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
FREEZE_DURATIONS = (5, 10, 20)
EVAL_SEED = 2026
EVAL_EPISODES = 1000


def load_policy(run_dir: Path, device: torch.device):
    checkpoint = torch.load(run_dir / "actor.pt", map_location=device)
    config = ExperimentConfig()
    config.name = checkpoint["config"]["name"]
    config.env = EnvConfig(**checkpoint["config"]["env"])
    for key, value in checkpoint["config"]["train"].items():
        setattr(config.train, key, value)
    actor = build_actor(config).to(device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    return actor, config


def evaluate_cell(actor, env_config: EnvConfig, freeze_prob: float, freeze_duration: int,
                  device: torch.device, episodes: int = EVAL_EPISODES, seed: int = EVAL_SEED) -> dict:
    cell_config = replace(env_config, freeze_prob=freeze_prob, freeze_duration=freeze_duration)
    env = make_env(cell_config, episodes, "cpu", seed=seed)
    rollout = collect_rollout(env, actor, cell_config.max_steps, device, deterministic=True)
    summary = summarize_episodes(rollout.episode_stats)
    summary["return_std"] = rollout.episode_stats["return"].std().item()
    counts = rollout.episode_stats["frozen_counts_per_agent"]
    shares = (counts / counts.sum()).tolist() if counts.sum() > 0 else [float("nan")] * len(counts)
    summary |= {f"frozen_share_agent{i}": share for i, share in enumerate(shares)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories containing actor.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--probs", type=float, nargs="+", default=list(FREEZE_PROBS))
    parser.add_argument("--durations", type=int, nargs="+", default=list(FREEZE_DURATIONS))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in map(Path, sorted(args.runs)):
        if not (run_dir / "actor.pt").exists():
            print(f"skipping {run_dir.name}: no actor.pt (run unfinished)", flush=True)
            continue
        actor, config = load_policy(run_dir, device)
        for freeze_prob, freeze_duration in itertools.product(args.probs, args.durations):
            summary = evaluate_cell(actor, config.env, freeze_prob, freeze_duration, device, args.episodes, args.seed)
            rows.append({
                "run_id": run_dir.name,
                "condition": config.name,
                "train_seed": config.train.seed,
                "train_freeze_prob": config.env.freeze_prob,
                "obs_mode": config.env.obs_mode,
                "freeze_prob": freeze_prob,
                "freeze_duration": freeze_duration,
                "eval_seed": args.seed,
                "episodes": args.episodes,
            } | summary)
            print(f"{run_dir.name} p={freeze_prob:<5} k={freeze_duration:<3} "
                  f"ret {summary['return_mean']:7.2f} succ {summary['success_rate']:.3f} "
                  f"frozen {summary['frozen_fraction']:.3f}", flush=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out_path.with_suffix(".meta.json"), {
        "runs": sorted({row["run_id"] for row in rows}),
        "freeze_probs": args.probs, "freeze_durations": args.durations,
        "episodes": args.episodes, "eval_seed": args.seed,
    } | provenance())
    print(f"wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
