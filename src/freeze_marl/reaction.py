"""Local reaction measure (Phase 6, H8): how an unfrozen agent's upward push changes when a teammate is frozen,
split by how far along the beam it is from the frozen agent.

Report: section 4.5 (H8).

An agent's response is its upward action minus the mean upward action of agents at the same place along the
beam (same x-rank) on steps when nobody is frozen. Comparing by rank matters: the end agents and the middle
agents push differently, and a reaction could be two-sided (near agents push harder, far agents ease off).
"""

import torch

RANK_DISTANCES = (1, 2, 3)
EARLY_STEPS = 3


def beam_ranks(x_positions: torch.Tensor) -> torch.Tensor:
    """[..., N] x-positions -> rank of each agent along the beam (0 = leftmost)."""
    return x_positions.argsort(dim=-1).argsort(dim=-1)


def reaction_summary(upward: torch.Tensor, ranks: torch.Tensor, frozen: torch.Tensor, alive: torch.Tensor,
                     step_in_freeze: torch.Tensor) -> dict:
    """Inputs over steps S, environments E and agents N: upward [S, E, N], ranks [S, E, N], frozen [S, E, N] (bool),
    alive [S, E] (bool), step_in_freeze [S, E] (1 = first step of the current freeze)."""
    n_agents = upward.shape[-1]
    anyone_frozen = frozen.any(dim=-1)
    calm = alive & ~anyone_frozen
    calm_upward, calm_ranks = upward[calm], ranks[calm]
    calm_by_rank = torch.stack([calm_upward[calm_ranks == r].mean() for r in range(n_agents)])

    response = upward - calm_by_rank[ranks]
    frozen_rank = (ranks * frozen).sum(dim=-1, keepdim=True)
    distance = (ranks - frozen_rank).abs()
    helping = (alive & anyone_frozen).unsqueeze(-1) & ~frozen
    early = (step_in_freeze <= EARLY_STEPS).unsqueeze(-1)

    def bucket(mask: torch.Tensor) -> dict:
        return {"response": response[mask].mean().item(), "samples": int(mask.sum())}

    summary = {"calm_upward_by_rank": calm_by_rank.tolist(), "all": bucket(helping)}
    for d in RANK_DISTANCES:
        summary[f"d{d}"] = bucket(helping & (distance == d))
    summary["d1_early"] = bucket(helping & (distance == 1) & early)
    summary["d1_late"] = bucket(helping & (distance == 1) & ~early)
    return summary
