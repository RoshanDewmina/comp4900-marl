import torch
import vmas

from freeze_marl.config import EnvConfig
from freeze_marl.env import make_env


def constant_actions(env, value):
    return [torch.full((env.num_envs, 2), value) for _ in env.agents]


def test_defaults_match_standard_vmas_balance():
    """With both headroom options off, rewards and positions equal the unmodified VMAS scenario."""
    ours = make_env(EnvConfig(), 16, "cpu", seed=3)
    standard = vmas.make_env("balance", num_envs=16, device="cpu", continuous_actions=True, clamp_actions=True,
                             seed=3, n_agents=4, package_mass=5, random_package_pos_on_line=True)
    ours.reset(seed=3), standard.reset(seed=3)  # VMAS shares one RNG state across env instances
    for _ in range(15):
        _, our_rewards, _, _ = ours.step(constant_actions(ours, 0.6))
        _, std_rewards, _, _ = standard.step(constant_actions(standard, 0.6))
        assert torch.allclose(our_rewards[0], std_rewards[0])
    assert torch.allclose(ours.scenario.package.state.pos, standard.scenario.package.state.pos)


def test_energy_cost_is_mean_squared_applied_action():
    cost, action = 0.3, 0.5
    plain = make_env(EnvConfig(), 8, "cpu", seed=4)
    priced = make_env(EnvConfig(energy_cost=cost), 8, "cpu", seed=4)
    plain.reset(seed=4), priced.reset(seed=4)
    _, plain_rewards, _, _ = plain.step(constant_actions(plain, action))
    _, priced_rewards, _, infos = priced.step(constant_actions(priced, action))
    expected = -cost * 2 * action**2  # two action components, same for every agent
    assert torch.allclose(priced_rewards[0] - plain_rewards[0], torch.full((8,), expected), atol=1e-6)
    assert torch.allclose(infos[0]["energy_rew"], torch.full((8,), expected), atol=1e-6)


def test_frozen_agent_pays_no_energy():
    env = make_env(EnvConfig(energy_cost=1.0, freeze_prob=1.0, freeze_duration=50), 8, "cpu", seed=5)
    env.reset()
    _, _, _, infos = env.step(constant_actions(env, 1.0))
    # one of four agents frozen: mean over agents of |a|^2 = 3 * 2 / 4
    assert torch.allclose(infos[0]["energy_rew"], torch.full((8,), -1.5), atol=1e-6)


def test_payload_speed_cap_holds():
    cap = 0.05
    env = make_env(EnvConfig(payload_max_speed=cap), 32, "cpu", seed=6)
    env.reset()
    for _ in range(40):
        env.step(constant_actions(env, 1.0))
        for entity in (env.scenario.package, env.scenario.line):
            assert torch.all(entity.state.vel.norm(dim=-1) <= cap + 1e-5)
