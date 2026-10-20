"""Exploratory diagnostic: do agents have spare force to compensate for a frozen teammate?

Report: section 4.3 (saturation) and 4.5 (H6, H7).

For each trained policy, run deterministic episodes with freezes (p=0.05, k=10) and compare the
actions of *unfrozen* agents on steps where a teammate is frozen vs steps where nobody is frozen.
If actions are already near the bound of +-1 when nobody is frozen, compensation is physically
impossible (actuator saturation).

Usage: uv run python scripts/diagnose_saturation.py results/runs/baseline-seed0 ...
"""

import sys
from pathlib import Path

import torch

from freeze_marl.env import make_env
from freeze_marl.evaluate import EVAL_SEED, load_policy
from freeze_marl.jsonio import write_json

EPISODES = 1000
SATURATED = 0.95


@torch.no_grad()
def diagnose(run_dir: Path, device: torch.device, freeze_prob=0.05, freeze_duration=10) -> dict:
    actor, config = load_policy(run_dir, device)
    config.env.freeze_prob, config.env.freeze_duration = freeze_prob, freeze_duration
    env = make_env(config.env, EPISODES, "cpu", seed=EVAL_SEED)
    obs = torch.stack(env.reset(), dim=1).to(device)
    alive = torch.ones(EPISODES, dtype=torch.bool, device=device)
    actions_calm, actions_teammate_frozen = [], []
    for _ in range(config.env.max_steps):
        _, action = actor.act(obs, deterministic=True)  # [E, N, 2]
        next_obs, _, dones, infos = env.step([action[:, i].cpu() for i in range(env.n_agents)])
        frozen = torch.stack([info["frozen"] for info in infos], dim=1).to(device)  # [E, N]
        anyone_frozen = frozen.any(dim=1, keepdim=True).expand_as(frozen)
        calm = alive.unsqueeze(1) & ~anyone_frozen
        teammate_frozen = alive.unsqueeze(1) & anyone_frozen & ~frozen
        actions_calm.append(action[calm])
        actions_teammate_frozen.append(action[teammate_frozen])
        alive &= ~dones.to(device)
        obs = torch.stack(next_obs, dim=1).to(device)

    def stats(actions: torch.Tensor) -> dict:
        return {
            "samples": actions.shape[0],
            "mean_abs_x": actions[:, 0].abs().mean().item(),
            "mean_y": actions[:, 1].mean().item(),
            "mean_force_norm": actions.norm(dim=-1).mean().item(),
            "fraction_y_saturated": (actions[:, 1].abs() > SATURATED).float().mean().item(),
            "fraction_any_saturated": (actions.abs() > SATURATED).any(dim=-1).float().mean().item(),
        }

    return {
        "run_id": run_dir.name,
        "unfrozen_agents_when_nobody_frozen": stats(torch.cat(actions_calm)),
        "unfrozen_agents_when_a_teammate_is_frozen": stats(torch.cat(actions_teammate_frozen)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = [diagnose(Path(run), device) for run in sys.argv[1:]]
    for r in results:
        calm, frz = r["unfrozen_agents_when_nobody_frozen"], r["unfrozen_agents_when_a_teammate_is_frozen"]
        print(f"{r['run_id']}: y-saturated {calm['fraction_y_saturated']:.3f} -> {frz['fraction_y_saturated']:.3f}, "
              f"mean y {calm['mean_y']:.3f} -> {frz['mean_y']:.3f}, |a| {calm['mean_force_norm']:.3f} -> {frz['mean_force_norm']:.3f}")
    out = Path("results/summary/saturation.json")
    write_json(out, {"freeze_prob": 0.05, "freeze_duration": 10, "episodes": EPISODES, "eval_seed": EVAL_SEED,
                     "saturation_threshold": SATURATED, "runs": results})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
