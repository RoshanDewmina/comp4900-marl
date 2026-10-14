import torch

from freeze_marl.config import EnvConfig, ExperimentConfig
from freeze_marl.env import LOCAL_OBS_SIZE, make_env
from freeze_marl.mappo import MAPPO, Rollout, collect_rollout, compute_gae
from freeze_marl.networks import Actor, CentralCritic
from freeze_marl.train import build_actor


class ConstantCritic(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, state):
        return torch.full(state.shape[:-1], self.value)


def make_rollout(reward, terminated):
    T, E = reward.shape
    return Rollout(
        obs=torch.zeros(T, E, 1, 1), pre_tanh=torch.zeros(T, E, 1, 1), log_prob=torch.zeros(T, E, 1),
        reward=reward, terminated=terminated, alive=torch.ones(T, E, dtype=torch.bool),
        frozen=torch.zeros(T, E, 1, dtype=torch.bool),
        state=torch.zeros(T + 1, E, 1), episode_stats={},
    )


def test_gae_matches_hand_computation_and_stops_at_termination():
    reward = torch.tensor([[1.0], [2.0], [3.0]])
    terminated = torch.tensor([[False], [True], [False]])
    adv, ret = compute_gae(make_rollout(reward, terminated), ConstantCritic(0.5), gamma=0.9, gae_lambda=1.0)
    # t=1 terminal: delta = 2 - 0.5; t=0: delta = 1 + 0.9*0.5 - 0.5, plus 0.9 * adv[1]
    assert torch.isclose(adv[1, 0], torch.tensor(1.5))
    assert torch.isclose(adv[0, 0], torch.tensor(0.95 + 0.9 * 1.5))
    # t=2 is the last step and not terminal: bootstrap from V(s_T)
    assert torch.isclose(adv[2, 0], torch.tensor(3 + 0.9 * 0.5 - 0.5))
    assert torch.allclose(ret, adv + 0.5)


def test_set_actor_is_invariant_to_order_of_other_agents():
    torch.manual_seed(0)
    actor = Actor(obs_size=LOCAL_OBS_SIZE + 12, action_size=2, hidden_sizes=[32], set_size=3, embed_size=8)
    obs = torch.randn(10, LOCAL_OBS_SIZE + 12)
    others = obs[:, LOCAL_OBS_SIZE:].unflatten(-1, (3, 4))
    permuted = torch.cat([obs[:, :LOCAL_OBS_SIZE], others[:, [2, 0, 1]].flatten(1)], dim=1)
    assert torch.allclose(actor.distribution(obs).mean, actor.distribution(permuted).mean, atol=1e-6)


def test_log_prob_of_squashed_action_is_finite_for_large_samples():
    actor = Actor(obs_size=4, action_size=2, hidden_sizes=[8])
    pre_tanh = torch.tensor([[10.0, -10.0]])
    assert torch.isfinite(actor.log_prob(torch.zeros(1, 4), pre_tanh)).all()


def test_rollout_masks_steps_after_termination_and_update_runs():
    config = ExperimentConfig()
    config.env = EnvConfig(freeze_prob=0.1, freeze_duration=5, obs_mode="set_others")
    config.train.hidden_sizes = [32]
    config.train.epochs = 1
    config.train.minibatch_size = 256
    env = make_env(config.env, 16, "cpu", seed=0)
    actor = build_actor(config)
    critic = CentralCritic(config.env.n_agents * LOCAL_OBS_SIZE, [32])
    rollout = collect_rollout(env, actor, max_steps=100, device=torch.device("cpu"))
    alive = rollout.alive.float()
    assert torch.all(alive[1:] <= alive[:-1]), "once an episode ends it stays ended"
    assert torch.all(rollout.terminated.sum(dim=0) <= 1)
    assert torch.allclose(rollout.episode_stats["return"], (rollout.reward * alive).sum(dim=0))
    stats = MAPPO(actor, critic, config.train, torch.device("cpu")).update(rollout)
    assert stats["frames"] == int(alive.sum())
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())


def test_masked_policy_loss_ignores_frozen_agents():
    """With every agent frozen on every step, the masked actor gets no gradient and stays unchanged."""
    config = ExperimentConfig()
    config.env = EnvConfig(freeze_prob=1.0, freeze_duration=100)
    config.train.hidden_sizes = [16]
    config.train.epochs = 1
    config.train.minibatch_size = 64
    config.train.mask_frozen_in_policy_loss = True
    env = make_env(config.env, 8, "cpu", seed=0)
    actor = build_actor(config)
    critic = CentralCritic(config.env.n_agents * LOCAL_OBS_SIZE, [16])
    rollout = collect_rollout(env, actor, max_steps=20, device=torch.device("cpu"))
    rollout.frozen[:] = True
    before = [p.clone() for p in actor.parameters()]
    MAPPO(actor, critic, config.train, torch.device("cpu")).update(rollout)
    assert all(torch.equal(a, b) for a, b in zip(before, actor.parameters()))
