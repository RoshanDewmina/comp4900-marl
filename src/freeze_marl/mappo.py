"""Minimal MAPPO: one shared actor for all agents, one centralised critic, PPO-clip updates.

Report: section 3.2 (learner), 3.4 (masked policy loss).

Every rollout resets all parallel environments together and runs exactly `max_steps`
steps, so one rollout is exactly `num_envs` complete episodes. Steps after an
environment terminates are masked out of every loss and metric.
"""

from dataclasses import dataclass

import torch
from torch import nn

from freeze_marl.env import LOCAL_OBS_SIZE


@dataclass
class Rollout:
    obs: torch.Tensor  # [T, E, N, obs_size]
    pre_tanh: torch.Tensor  # [T, E, N, action_size]
    log_prob: torch.Tensor  # [T, E, N]
    reward: torch.Tensor  # [T, E] shared team reward
    terminated: torch.Tensor  # [T, E] episode ended on this step
    alive: torch.Tensor  # [T, E] episode still running when this step was taken
    frozen: torch.Tensor  # [T, E, N] agent was frozen on this step (used only by the optional masked loss)
    state: torch.Tensor  # [T + 1, E, N * LOCAL_OBS_SIZE] critic input, last row is for bootstrapping
    episode_stats: dict[str, torch.Tensor]


def central_state(obs: torch.Tensor) -> torch.Tensor:
    """Concatenate every agent's local observation (identical for all obs modes)."""
    return obs[..., :LOCAL_OBS_SIZE].flatten(start_dim=-2)


def stack_agents(per_agent: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    return torch.stack(per_agent, dim=1).to(device)


@torch.no_grad()
def collect_rollout(env, actor, max_steps: int, device: torch.device, deterministic: bool = False) -> Rollout:
    n_envs, n_agents = env.num_envs, env.n_agents
    obs = stack_agents(env.reset(), device)

    obs_buf, pre_buf, logp_buf, reward_buf, term_buf, alive_buf, state_buf, frozen_buf = [], [], [], [], [], [], [], []
    alive = torch.ones(n_envs, dtype=torch.bool, device=device)
    episode_return = torch.zeros(n_envs, device=device)
    episode_progress = torch.zeros(n_envs, device=device)
    reached_goal = torch.zeros(n_envs, dtype=torch.bool, device=device)
    fell = torch.zeros(n_envs, dtype=torch.bool, device=device)
    episode_length = torch.full((n_envs,), max_steps, dtype=torch.long, device=device)
    frozen_steps = torch.zeros(n_envs, device=device)
    frozen_counts_per_agent = torch.zeros(n_agents, device=device)

    for t in range(max_steps):
        pre_tanh, action = actor.act(obs, deterministic=deterministic)
        log_prob = actor.log_prob(obs, pre_tanh)
        next_obs, rewards, dones, infos = env.step([action[:, i].to(env.device) for i in range(n_agents)])

        reward = rewards[0].to(device)
        done = dones.to(device)
        terminated = done & alive
        frozen = torch.stack([info["frozen"] for info in infos], dim=1).to(device)

        obs_buf.append(obs)
        pre_buf.append(pre_tanh)
        logp_buf.append(log_prob)
        reward_buf.append(reward)
        term_buf.append(terminated)
        alive_buf.append(alive.clone())
        frozen_buf.append(frozen)
        state_buf.append(central_state(obs))

        episode_return += reward * alive
        episode_progress += infos[0]["pos_rew"].to(device) * alive
        reached_goal |= infos[0]["reached_goal"].to(device) & alive
        fell |= infos[0]["fell"].to(device) & alive
        frozen_steps += frozen.any(dim=1).float() * alive
        frozen_counts_per_agent += (frozen & alive.unsqueeze(1)).float().sum(dim=0)
        episode_length = torch.where(terminated, torch.full_like(episode_length, t + 1), episode_length)

        alive = alive & ~done
        obs = stack_agents(next_obs, device)

    state_buf.append(central_state(obs))
    return Rollout(
        obs=torch.stack(obs_buf),
        pre_tanh=torch.stack(pre_buf),
        log_prob=torch.stack(logp_buf),
        reward=torch.stack(reward_buf),
        terminated=torch.stack(term_buf),
        alive=torch.stack(alive_buf),
        frozen=torch.stack(frozen_buf),
        state=torch.stack(state_buf),
        episode_stats={
            "return": episode_return,
            "progress": episode_progress,
            "reached_goal": reached_goal,
            "fell": fell,
            "length": episode_length.float(),
            "frozen_fraction": frozen_steps / episode_length.float(),
            "frozen_counts_per_agent": frozen_counts_per_agent,
        },
    )


SUMMARY_KEYS = ("return_mean", "progress_mean", "success_rate", "fall_rate", "steps_to_goal", "frozen_fraction")


def summarize_episodes(stats: dict[str, torch.Tensor]) -> dict[str, float]:
    success = stats["reached_goal"]
    return {
        "return_mean": stats["return"].mean().item(),
        "progress_mean": stats["progress"].mean().item(),
        "success_rate": success.float().mean().item(),
        "fall_rate": stats["fell"].float().mean().item(),
        "steps_to_goal": stats["length"][success].mean().item() if success.any() else float("nan"),
        "frozen_fraction": stats["frozen_fraction"].mean().item(),
    }


@torch.no_grad()
def compute_gae(rollout: Rollout, critic: nn.Module, gamma: float, gae_lambda: float):
    values = critic(rollout.state)  # [T + 1, E]
    advantages = torch.zeros_like(rollout.reward)
    running = torch.zeros_like(rollout.reward[0])
    for t in reversed(range(rollout.reward.shape[0])):
        not_terminal = (~rollout.terminated[t]).float()
        delta = rollout.reward[t] + gamma * values[t + 1] * not_terminal - values[t]
        running = delta + gamma * gae_lambda * not_terminal * running
        advantages[t] = running
    returns = advantages + values[:-1]
    return advantages, returns


class MAPPO:
    def __init__(self, actor: nn.Module, critic: nn.Module, train_config, device: torch.device):
        self.actor, self.critic, self.config, self.device = actor, critic, train_config, device
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=train_config.lr, eps=train_config.adam_eps)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=train_config.lr, eps=train_config.adam_eps)

    def update(self, rollout: Rollout) -> dict[str, float]:
        cfg = self.config
        advantages, returns = compute_gae(rollout, self.critic, cfg.gamma, cfg.gae_lambda)

        alive = rollout.alive
        obs = rollout.obs[alive]  # [M, N, obs_size]
        pre_tanh = rollout.pre_tanh[alive]
        old_log_prob = rollout.log_prob[alive]
        acted = ~rollout.frozen[alive]  # [M, N] the agent's chosen action was actually applied
        state = rollout.state[:-1][alive]
        advantages, returns = advantages[alive], returns[alive]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = obs.shape[0]
        minibatch_size = min(cfg.minibatch_size, n_samples)
        totals = {
            key: torch.zeros((), device=self.device)
            for key in ("policy_loss", "value_loss", "entropy", "clip_fraction")
        }
        n_updates = 0
        for _ in range(cfg.epochs):
            permutation = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples - minibatch_size + 1, minibatch_size):
                idx = permutation[start : start + minibatch_size]
                new_log_prob = self.actor.log_prob(obs[idx], pre_tanh[idx])  # [B, N]
                ratio = torch.exp(new_log_prob - old_log_prob[idx])
                adv = advantages[idx].unsqueeze(-1)  # same team advantage for every agent
                clipped = ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
                surrogate = torch.min(ratio * adv, clipped * adv)
                if cfg.mask_frozen_in_policy_loss:
                    # Exploratory (H4): frozen agents did not cause the outcome, so they get no policy gradient.
                    weight = acted[idx].float()
                    policy_loss = -(surrogate * weight).sum() / weight.sum().clamp(min=1)
                else:
                    policy_loss = -surrogate.mean()
                entropy = self.actor.distribution(obs[idx]).entropy().sum(-1).mean()
                actor_loss = policy_loss - cfg.entropy_coef * entropy

                value_loss = (self.critic(state[idx]) - returns[idx]).pow(2).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                (cfg.value_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()

                totals["policy_loss"] += policy_loss.detach()
                totals["value_loss"] += value_loss.detach()
                totals["entropy"] += entropy.detach()
                totals["clip_fraction"] += ((ratio - 1).abs() > cfg.clip_epsilon).float().mean().detach()
                n_updates += 1
        return {key: (value / n_updates).item() for key, value in totals.items()} | {"frames": n_samples}
