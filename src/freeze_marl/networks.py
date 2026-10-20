"""Report: section 3.2 (actor, critic) and 3.3 (DeepSets encoder)."""

import torch
from torch import nn
from torch.distributions import Normal

from freeze_marl.scenario import OTHER_AGENT_FEATURES


def mlp(input_size: int, hidden_sizes: list[int], output_size: int, output_gain: float = 1.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_size
    for hidden in hidden_sizes:
        layers += [nn.Linear(previous, hidden), nn.Tanh()]
        previous = hidden
    layers.append(nn.Linear(previous, output_size))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=2**0.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=output_gain)
    return nn.Sequential(*layers)


class SetEncoder(nn.Module):
    """DeepSets encoder: sum_j phi(x_j). Summing makes the output independent of the order of the rows."""

    def __init__(self, embed_size: int):
        super().__init__()
        self.phi = mlp(OTHER_AGENT_FEATURES, [embed_size], embed_size)

    def forward(self, others: torch.Tensor) -> torch.Tensor:
        return self.phi(others).sum(dim=-2)


class Actor(nn.Module):
    """Shared policy for all agents (full parameter sharing). Outputs a tanh-squashed Gaussian."""

    def __init__(self, obs_size: int, action_size: int, hidden_sizes: list[int], set_size: int = 0, embed_size: int = 64):
        super().__init__()
        self.set_size = set_size
        if set_size > 0:
            self.local_size = obs_size - set_size * OTHER_AGENT_FEATURES
            self.set_encoder = SetEncoder(embed_size)
            body_input = self.local_size + embed_size
        else:
            body_input = obs_size
        self.mean_net = mlp(body_input, hidden_sizes, action_size, output_gain=0.01)
        self.log_std = nn.Parameter(torch.zeros(action_size))

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if self.set_size == 0:
            return obs
        local, flat_others = obs[..., : self.local_size], obs[..., self.local_size :]
        others = flat_others.unflatten(-1, (self.set_size, OTHER_AGENT_FEATURES))
        return torch.cat([local, self.set_encoder(others)], dim=-1)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.mean_net(self.features(obs))
        return Normal(mean, self.log_std.exp().expand_as(mean))

    @staticmethod
    def squash(pre_tanh: torch.Tensor) -> torch.Tensor:
        return torch.tanh(pre_tanh)

    def log_prob(self, obs: torch.Tensor, pre_tanh: torch.Tensor) -> torch.Tensor:
        """Log-probability of the squashed action tanh(pre_tanh), with the tanh change-of-variables term."""
        dist = self.distribution(obs)
        correction = torch.log(1 - torch.tanh(pre_tanh) ** 2 + 1e-6)
        return (dist.log_prob(pre_tanh) - correction).sum(dim=-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pre_tanh sample, squashed action in [-1, 1])."""
        dist = self.distribution(obs)
        pre_tanh = dist.mean if deterministic else dist.sample()
        return pre_tanh, self.squash(pre_tanh)


class CentralCritic(nn.Module):
    """Centralised value function V(s) used only during training (MAPPO).

    Input is the concatenation of every agent's local observation, which is the same
    for all observation modes so the critic is identical across experiments.
    """

    def __init__(self, state_size: int, hidden_sizes: list[int]):
        super().__init__()
        self.net = mlp(state_size, hidden_sizes, 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
