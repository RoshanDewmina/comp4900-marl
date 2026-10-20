"""Phase 6 diagnostic (H8): do unfrozen agents react *locally* to a frozen teammate?

Report: section 4.5 (H8).

Runs deterministic episodes with freezes (p=0.05, k=10, evaluation seed) for each policy and records every
agent's upward action, its rank along the beam, who is frozen, and which step of the freeze it is.
The measure itself is in src/freeze_marl/reaction.py.

Usage: uv run python scripts/diagnose_reaction.py results/runs/h_naive-seed1 ...
Output: results/summary/reaction.json
"""

import sys
from pathlib import Path

import torch

from freeze_marl.env import make_env
from freeze_marl.evaluate import EVAL_SEED, load_policy
from freeze_marl.jsonio import write_json
from freeze_marl.reaction import EARLY_STEPS, beam_ranks, reaction_summary

EPISODES = 1000
FREEZE_PROB, FREEZE_DURATION = 0.05, 10


@torch.no_grad()
def diagnose(run_dir: Path, device: torch.device) -> dict:
    actor, config = load_policy(run_dir, device)
    config.env.freeze_prob, config.env.freeze_duration = FREEZE_PROB, FREEZE_DURATION
    env = make_env(config.env, EPISODES, "cpu", seed=EVAL_SEED)
    obs = torch.stack(env.reset(), dim=1).to(device)
    alive = torch.ones(EPISODES, dtype=torch.bool)
    upward, ranks, frozen_steps, alive_steps, step_in_freeze = [], [], [], [], []
    for _ in range(config.env.max_steps):
        _, action = actor.act(obs, deterministic=True)
        x_positions = torch.stack([agent.state.pos[:, 0] for agent in env.agents], dim=1)
        next_obs, _, dones, infos = env.step([action[:, i].cpu() for i in range(env.n_agents)])
        upward.append(action[..., 1].cpu())
        ranks.append(beam_ranks(x_positions))
        frozen_steps.append(torch.stack([info["frozen"] for info in infos], dim=1))
        alive_steps.append(alive.clone())
        step_in_freeze.append(FREEZE_DURATION - env.scenario.freeze_steps_left)
        alive &= ~dones
        obs = torch.stack(next_obs, dim=1).to(device)
    summary = reaction_summary(torch.stack(upward), torch.stack(ranks), torch.stack(frozen_steps),
                               torch.stack(alive_steps), torch.stack(step_in_freeze))
    return {"run_id": run_dir.name} | summary


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = [diagnose(Path(run), device) for run in sys.argv[1:] if (Path(run) / "actor.pt").exists()]
    for r in results:
        print(f"{r['run_id']}: response all {r['all']['response']:+.4f}  d1 {r['d1']['response']:+.4f}  "
              f"d2 {r['d2']['response']:+.4f}  d3 {r['d3']['response']:+.4f}  "
              f"d1 early {r['d1_early']['response']:+.4f}  late {r['d1_late']['response']:+.4f}", flush=True)
    out = Path("results/summary/reaction.json")
    write_json(out, {"freeze_prob": FREEZE_PROB, "freeze_duration": FREEZE_DURATION, "episodes": EPISODES,
                     "eval_seed": EVAL_SEED, "early_steps": EARLY_STEPS, "runs": results})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
