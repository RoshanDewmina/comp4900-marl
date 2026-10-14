"""Reference scores on the evaluation setup: uniform-random actions and VMAS's built-in balance heuristic.

They give the trained returns a scale. Same evaluation seed and episode count as the grid.
Usage: uv run python scripts/reference_policies.py
"""

from pathlib import Path

import torch
from vmas.scenarios.balance import HeuristicPolicy

from freeze_marl.config import EnvConfig
from freeze_marl.env import LOCAL_OBS_SIZE
from freeze_marl.jsonio import write_json
from freeze_marl.provenance import provenance, seed_everything
from freeze_marl.evaluate import EVAL_EPISODES, EVAL_SEED, evaluate_cell


class RandomActor:
    def act(self, obs, deterministic=False):
        action = torch.rand(*obs.shape[:-1], 2, device=obs.device) * 2 - 1
        return torch.atanh(action.clamp(-0.999, 0.999)), action

    def log_prob(self, obs, pre_tanh):
        return torch.zeros(obs.shape[:-1], device=obs.device)


class HeuristicActor:
    """Wraps vmas.scenarios.balance.HeuristicPolicy (pushes up until the package is above the goal)."""

    def __init__(self):
        self.policy = HeuristicPolicy(continuous_action=True)

    def act(self, obs, deterministic=False):
        flat = obs[..., :LOCAL_OBS_SIZE].reshape(-1, LOCAL_OBS_SIZE)
        action = self.policy.compute_action(flat, u_range=1.0).reshape(*obs.shape[:-1], 2)
        return torch.atanh(action.clamp(-0.999, 0.999)), action

    def log_prob(self, obs, pre_tanh):
        return torch.zeros(obs.shape[:-1], device=obs.device)


def main():
    device = torch.device("cpu")
    seed_everything(0)
    results = {}
    for name, actor in {"random": RandomActor(), "vmas_heuristic": HeuristicActor()}.items():
        for p, k in [(0.0, 10), (0.05, 10)]:
            summary = evaluate_cell(actor, EnvConfig(), p, k, device)
            results[f"{name}_p{p}_k{k}"] = summary
            print(name, p, k, {key: round(v, 3) for key, v in summary.items()})
    out = Path("results/summary/reference_policies.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {"episodes": EVAL_EPISODES, "eval_seed": EVAL_SEED, "results": results} | provenance())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
