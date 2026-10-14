"""Phase 4 pilot input: package speeds of the trained standard baseline.

Measures the median package speed with all 4 agents acting, and with one agent frozen for the
whole episode (3 agents acting). The speed-cap candidate is set to 70% of the 4-agent median
(fixed in docs/EXPERIMENT_DESIGN.md). If that cap is below the 3-agent median, three agents can
reach the cap and a freeze should cost little in that variant.

Usage: uv run python scripts/measure_payload_speed.py results/runs/baseline-seed0 ...
"""

import sys
from pathlib import Path

import torch

from freeze_marl.env import make_env
from freeze_marl.evaluate import EVAL_SEED, load_policy
from freeze_marl.jsonio import write_json

EPISODES = 1000


@torch.no_grad()
def package_speeds(run_dir: Path, device: torch.device, freeze_prob: float, freeze_duration: int) -> torch.Tensor:
    actor, config = load_policy(run_dir, device)
    config.env.freeze_prob, config.env.freeze_duration = freeze_prob, freeze_duration
    env = make_env(config.env, EPISODES, "cpu", seed=EVAL_SEED)
    obs = torch.stack(env.reset(), dim=1).to(device)
    alive = torch.ones(EPISODES, dtype=torch.bool)
    speeds = []
    for _ in range(config.env.max_steps):
        _, action = actor.act(obs, deterministic=True)
        next_obs, _, dones, _ = env.step([action[:, i].cpu() for i in range(env.n_agents)])
        speeds.append(env.scenario.package.state.vel.norm(dim=-1)[alive])
        alive &= ~dones
        obs = torch.stack(next_obs, dim=1).to(device)
    return torch.cat(speeds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [Path(r) for r in sys.argv[1:]]
    four = torch.cat([package_speeds(r, device, 0.0, 1) for r in runs])
    three = torch.cat([package_speeds(r, device, 1.0, 100) for r in runs])  # one agent frozen all episode
    result = {
        "runs": [r.name for r in runs],
        "median_speed_4_agents": four.median().item(),
        "median_speed_3_agents": three.median().item(),
        "speed_cap_candidate": 0.7 * four.median().item(),
    }
    result["cap_reachable_by_3_agents"] = result["speed_cap_candidate"] <= result["median_speed_3_agents"]
    print(result)
    write_json("results/summary/payload_speed.json", result)


if __name__ == "__main__":
    main()
