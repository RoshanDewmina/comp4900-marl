"""VMAS balance with freeze events and optional anonymous information about other agents.

Report: section 3.1 (freeze event), 3.3 (team inputs), 3.4 (headroom, oracle).

Freeze event model (see docs/EXPERIMENT_DESIGN.md):
  * At every environment step, in every parallel environment that has no active freeze,
    a freeze starts with probability `freeze_prob` on one agent chosen uniformly at random.
  * The freeze covers the step on which it starts and lasts `freeze_duration` steps in total.
  * While a freeze is active no new freeze can start, so at most one agent is frozen at a time.
  * A frozen agent still observes and still chooses an action, but its applied control `u`
    is replaced by zero (no control force). Gravity and contacts still act on it.

Optional "headroom" variants (Phase 4; both off by default, leaving standard balance unchanged):
  * `energy_cost` c adds -c * mean_over_agents(|a|^2) to the shared reward, a = applied action in [-1, 1].
  * `payload_max_speed` caps the speed of the beam and the package.
"""

import torch
from vmas.simulator.core import Agent
from vmas.scenarios.balance import Scenario as BalanceScenario

OBS_MODES = ("local", "mean_others", "set_others", "frozen_fraction")
OTHER_AGENT_FEATURES = 4


class FreezeBalanceScenario(BalanceScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.freeze_prob = float(kwargs.pop("freeze_prob", 0.0))
        self.freeze_duration = int(kwargs.pop("freeze_duration", 1))
        self.obs_mode = kwargs.pop("obs_mode", "local")
        freeze_seed = int(kwargs.pop("freeze_seed", 0))
        self.energy_cost = float(kwargs.pop("energy_cost", 0.0))
        payload_max_speed = kwargs.pop("payload_max_speed", None)
        assert 0.0 <= self.freeze_prob <= 1.0
        assert self.freeze_duration >= 1
        assert self.obs_mode in OBS_MODES, f"obs_mode must be one of {OBS_MODES}"

        world = super().make_world(batch_dim, device, **kwargs)
        if payload_max_speed is not None:
            # VMAS only takes max_speed in the entity constructor, and balance builds these
            # entities itself, so set the stored value directly.
            self.package._max_speed = float(payload_max_speed)
            self.line._max_speed = float(payload_max_speed)
        self.energy_rew = torch.zeros(batch_dim, device=device)

        # Separate generators: the freeze schedule depends only on freeze_seed, never on the
        # policy or the observation mode, so different policies face identical freeze events.
        self.freeze_rng = torch.Generator(device=device)
        self.freeze_rng.manual_seed(freeze_seed)
        self.shuffle_rng = torch.Generator(device=device)
        self.shuffle_rng.manual_seed(freeze_seed + 1)

        self.freeze_steps_left = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.frozen_agent = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.frozen_mask = torch.zeros(batch_dim, self.n_agents, dtype=torch.bool, device=device)
        return world

    def reset_world_at(self, env_index: int = None):
        super().reset_world_at(env_index)
        if env_index is None:
            self.freeze_steps_left[:] = 0
            self.frozen_mask[:] = False
        else:
            self.freeze_steps_left[env_index] = 0
            self.frozen_mask[env_index] = False

    def start_new_freezes(self):
        batch_dim = self.world.batch_dim
        device = self.world.device
        can_start = self.freeze_steps_left == 0
        starts = can_start & (torch.rand(batch_dim, device=device, generator=self.freeze_rng) < self.freeze_prob)
        new_agents = torch.randint(0, self.n_agents, (batch_dim,), device=device, generator=self.freeze_rng)
        self.frozen_agent = torch.where(starts, new_agents, self.frozen_agent)
        self.freeze_steps_left = torch.where(
            starts, torch.full_like(self.freeze_steps_left, self.freeze_duration), self.freeze_steps_left
        )
        agent_ids = torch.arange(self.n_agents, device=device)
        self.frozen_mask = (self.freeze_steps_left > 0).unsqueeze(1) & (
            self.frozen_agent.unsqueeze(1) == agent_ids.unsqueeze(0)
        )

    def process_action(self, agent: Agent):
        agent_index = self.world.agents.index(agent)
        if agent_index == 0:
            self.start_new_freezes()
        frozen = self.frozen_mask[:, agent_index]
        agent.action.u = torch.where(frozen.unsqueeze(-1), torch.zeros_like(agent.action.u), agent.action.u)

    def post_step(self):
        self.freeze_steps_left = (self.freeze_steps_left - 1).clamp(min=0)

    def reward(self, agent: Agent):
        task_reward = super().reward(agent)
        if self.energy_cost == 0.0:
            return task_reward
        if agent == self.world.agents[0]:
            effort = torch.stack(
                [(a.action.u / a.action.u_multiplier_tensor).pow(2).sum(dim=-1) for a in self.world.agents], dim=1
            )
            self.energy_rew = -self.energy_cost * effort.mean(dim=1)
        return task_reward + self.energy_rew

    def other_agent_features(self, agent: Agent) -> torch.Tensor:
        """Per-other-agent features (relative position, velocity): shape [batch, n_agents - 1, 4]."""
        others = [other for other in self.world.agents if other is not agent]
        return torch.stack(
            [torch.cat([other.state.pos - agent.state.pos, other.state.vel], dim=-1) for other in others],
            dim=1,
        )

    def observation(self, agent: Agent):
        local_obs = super().observation(agent)
        if self.obs_mode == "local":
            return local_obs
        if self.obs_mode == "frozen_fraction":
            # Phase 5 oracle diagnostic: fraction of the OTHER agents frozen on the previous step.
            # Anonymous and order-free; the agent is never told about its own freeze.
            agent_index = self.world.agents.index(agent)
            others_frozen = self.frozen_mask.sum(dim=1) - self.frozen_mask[:, agent_index].long()
            return torch.cat([local_obs, (others_frozen / (self.n_agents - 1)).unsqueeze(-1)], dim=-1)
        others = self.other_agent_features(agent)
        if self.obs_mode == "mean_others":
            return torch.cat([local_obs, others.mean(dim=1)], dim=-1)
        # set_others: the network pools these with a permutation-invariant sum, and the
        # rows are shuffled every step so no slot can carry a fixed identity.
        permutation = torch.argsort(
            torch.rand(others.shape[:2], device=others.device, generator=self.shuffle_rng), dim=1
        )
        shuffled = torch.gather(others, 1, permutation.unsqueeze(-1).expand_as(others))
        return torch.cat([local_obs, shuffled.flatten(start_dim=1)], dim=-1)

    def info(self, agent: Agent):
        agent_index = self.world.agents.index(agent)
        reached_goal = self.world.is_overlapping(self.package, self.package.goal)
        return {
            "pos_rew": self.pos_rew,
            "energy_rew": self.energy_rew,
            "ground_rew": self.ground_rew,
            "fell": self.on_the_ground.clone(),
            "reached_goal": reached_goal & ~self.on_the_ground,
            "frozen": self.frozen_mask[:, agent_index].clone(),
        }
