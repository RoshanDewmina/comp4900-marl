"""Train a shared-parameter MAPPO policy on (freeze) VMAS balance.

Report: section 3.2; one run directory per config and seed (section 6).

Usage:
    uv run python -m freeze_marl.train --config configs/baseline.yaml --seed 0
    uv run python -m freeze_marl.train --config configs/baseline.yaml --seed 0 train.total_frames=600000
"""

import argparse
import csv
import time
from pathlib import Path

import torch

from freeze_marl.config import ExperimentConfig, load_config
from freeze_marl.env import LOCAL_OBS_SIZE, make_env, obs_size, set_size
from freeze_marl.jsonio import write_json
from freeze_marl.mappo import MAPPO, SUMMARY_KEYS, collect_rollout, summarize_episodes
from freeze_marl.networks import Actor, CentralCritic
from freeze_marl.provenance import provenance, seed_everything

ACTION_SIZE = 2
EVAL_SEED_OFFSET = 1_000_000


def build_actor(config: ExperimentConfig) -> Actor:
    return Actor(
        obs_size=obs_size(config.env),
        action_size=ACTION_SIZE,
        hidden_sizes=config.train.hidden_sizes,
        set_size=set_size(config.env),
        embed_size=config.train.set_embed_size,
    )


def run_id_for(config: ExperimentConfig) -> str:
    return f"{config.name}-seed{config.train.seed}"


def train(config: ExperimentConfig, results_dir: Path) -> Path:
    cfg = config.train
    run_dir = results_dir / run_id_for(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    start_provenance = provenance()  # recorded at start, so the git commit is the code that actually ran
    seed_everything(cfg.seed)
    device = torch.device(cfg.train_device if torch.cuda.is_available() else "cpu")

    env = make_env(config.env, cfg.num_envs, cfg.env_device, seed=cfg.seed)
    eval_env = make_env(config.env, cfg.eval_episodes, cfg.env_device, seed=cfg.seed + EVAL_SEED_OFFSET)
    actor = build_actor(config).to(device)
    critic = CentralCritic(config.env.n_agents * LOCAL_OBS_SIZE, cfg.hidden_sizes).to(device)
    algorithm = MAPPO(actor, critic, cfg, device)

    write_json(run_dir / "config.json", config.to_dict())
    train_log = (run_dir / "train_log.csv").open("w", newline="")
    writer = None
    frames, iteration, start = 0, 0, time.perf_counter()

    while frames < cfg.total_frames:
        iteration += 1
        rollout = collect_rollout(env, actor, config.env.max_steps, device)
        losses = algorithm.update(rollout)
        frames += losses.pop("frames")
        row = {"iteration": iteration, "frames": frames, "wall_seconds": round(time.perf_counter() - start, 2)}
        row |= {f"train_{k}": v for k, v in summarize_episodes(rollout.episode_stats).items()}
        row |= losses
        row["action_std"] = actor.log_std.exp().mean().item()
        evaluate_now = iteration % cfg.eval_every_iters == 0 or frames >= cfg.total_frames
        if evaluate_now:
            eval_rollout = collect_rollout(eval_env, actor, config.env.max_steps, device, deterministic=True)
            eval_summary = summarize_episodes(eval_rollout.episode_stats)
        else:
            eval_summary = {key: float("nan") for key in SUMMARY_KEYS}
        row |= {f"eval_{k}": v for k, v in eval_summary.items()}
        if writer is None:
            writer = csv.DictWriter(train_log, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        train_log.flush()
        message = (
            f"[{run_id_for(config)}] it {iteration:4d} frames {frames:>10,} "
            f"ret {row['train_return_mean']:8.2f} succ {row['train_success_rate']:.2f} "
            f"fall {row['train_fall_rate']:.2f} std {row['action_std']:.3f}"
        )
        if evaluate_now:
            message += f" | eval ret {row['eval_return_mean']:8.2f} succ {row['eval_success_rate']:.2f}"
        print(f"{message} ({row['wall_seconds']:.0f}s)", flush=True)

    train_log.close()
    torch.save({"actor": actor.state_dict(), "config": config.to_dict()}, run_dir / "actor.pt")
    metadata = start_provenance | {
        "run_id": run_id_for(config),
        "frames": frames,
        "iterations": iteration,
        "wall_seconds": round(time.perf_counter() - start, 1),
    }
    write_json(run_dir / "metadata.json", metadata)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. env.freeze_prob=0.05")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if args.seed is not None:
        config.train.seed = args.seed
    run_dir = train(config, Path(args.results_dir))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
