import copy

import pytest
import torch

from freeze_marl.config import EnvConfig
from freeze_marl.env import LOCAL_OBS_SIZE, make_env, obs_size

N_ENVS = 256


def constant_actions(env, value: float = 0.8):
    return [torch.full((env.num_envs, 2), value) for _ in env.agents]


def test_frozen_agent_applied_action_is_exactly_zero():
    env = make_env(EnvConfig(freeze_prob=0.3, freeze_duration=5), N_ENVS, "cpu", seed=0)
    env.reset()
    saw_frozen = False
    for _ in range(30):
        env.step(constant_actions(env))
        frozen = env.scenario.frozen_mask
        for i, agent in enumerate(env.agents):
            applied = agent.action.u
            assert torch.all(applied[frozen[:, i]] == 0.0)
            # Not frozen: the chosen action (0.8) times u_multiplier (0.7) is applied unchanged.
            assert torch.allclose(applied[~frozen[:, i]], torch.full_like(applied[~frozen[:, i]], 0.8 * 0.7))
        saw_frozen |= bool(frozen.any())
    assert saw_frozen


def test_at_most_one_agent_frozen_and_freeze_lasts_k_steps():
    k = 4
    env = make_env(EnvConfig(freeze_prob=0.5, freeze_duration=k), N_ENVS, "cpu", seed=1)
    env.reset()
    history = []
    for _ in range(40):
        env.step(constant_actions(env))
        assert torch.all(env.scenario.frozen_mask.sum(dim=1) <= 1)
        history.append(env.scenario.frozen_mask.clone())
    frozen_any = torch.stack(history).any(dim=2)  # [T, E]
    for env_index in range(8):
        run = 0
        for t in range(frozen_any.shape[0]):
            if frozen_any[t, env_index]:
                run += 1
            elif run:
                assert run % k == 0, "back-to-back freezes are allowed, partial ones are not"
                run = 0


def test_frozen_agent_is_not_always_the_same_one():
    env = make_env(EnvConfig(freeze_prob=0.2, freeze_duration=3), N_ENVS, "cpu", seed=2)
    env.reset()
    counts = torch.zeros(env.n_agents)
    for _ in range(50):
        env.step(constant_actions(env))
        counts += env.scenario.frozen_mask.float().sum(dim=0)
    assert torch.all(counts > 0)
    shares = counts / counts.sum()
    assert torch.all((shares - 1 / env.n_agents).abs() < 0.03), shares


def test_freeze_does_not_change_observations_only_dynamics():
    """With the same state, a frozen agent observes exactly what an unfrozen agent would."""
    env = make_env(EnvConfig(freeze_prob=0.0), 4, "cpu", seed=3)
    env.reset()
    for _ in range(3):
        env.step(constant_actions(env))
    obs_before = [env.scenario.observation(agent).clone() for agent in env.agents]
    env.scenario.frozen_mask[:] = True
    obs_while_frozen = [env.scenario.observation(agent) for agent in env.agents]
    for before, during in zip(obs_before, obs_while_frozen):
        assert torch.equal(before, during)


def test_freeze_changes_trajectory_but_zero_prob_does_not():
    def final_positions(freeze_prob):
        env = make_env(EnvConfig(freeze_prob=freeze_prob, freeze_duration=10), 32, "cpu", seed=4)
        env.reset()
        for _ in range(20):
            env.step(constant_actions(env, 0.5))
        return torch.stack([agent.state.pos for agent in env.agents])

    no_freeze = final_positions(0.0)
    assert torch.equal(no_freeze, final_positions(0.0))
    assert not torch.allclose(no_freeze, final_positions(0.5))


def test_long_run_frozen_fraction_matches_renewal_formula():
    p, k = 0.05, 10
    env = make_env(EnvConfig(freeze_prob=p, freeze_duration=k), 2000, "cpu", seed=5)
    env.reset()
    frozen_steps, steps = 0.0, 400
    for _ in range(steps):
        env.step(constant_actions(env, 0.0))
        frozen_steps += env.scenario.frozen_mask.any(dim=1).float().mean().item()
    expected = k * p / (k * p + 1 - p)
    assert abs(frozen_steps / steps - expected) < 0.02


def test_freeze_schedule_is_independent_of_actions_and_obs_mode():
    def schedule(obs_mode, action_value):
        env = make_env(EnvConfig(freeze_prob=0.1, freeze_duration=5, obs_mode=obs_mode), 64, "cpu", seed=6)
        env.reset()
        masks = []
        for _ in range(30):
            env.step(constant_actions(env, action_value))
            masks.append(env.scenario.frozen_mask.clone())
        return torch.stack(masks)

    reference = schedule("local", 0.0)
    assert torch.equal(reference, schedule("set_others", 0.9))
    assert torch.equal(reference, schedule("mean_others", -0.3))


@pytest.mark.parametrize("obs_mode", ["local", "mean_others", "set_others"])
def test_observation_sizes(obs_mode):
    config = EnvConfig(obs_mode=obs_mode)
    env = make_env(config, 8, "cpu", seed=0)
    obs = env.reset()
    assert all(o.shape == (8, obs_size(config)) for o in obs)


def test_extra_observations_are_anonymous_and_permutation_invariant():
    env = make_env(EnvConfig(obs_mode="mean_others"), 16, "cpu", seed=7)
    env.reset()
    for _ in range(5):
        env.step(constant_actions(env, 0.3))
    agent = env.agents[0]
    others = env.scenario.other_agent_features(agent)
    mean_before = env.scenario.observation(agent)[:, LOCAL_OBS_SIZE:]
    assert torch.allclose(mean_before, others.mean(dim=1))
    # Swapping two other agents' physical states leaves agent 0's extra features unchanged.
    a, b = env.agents[1], env.agents[2]
    pos_a, vel_a = a.state.pos.clone(), a.state.vel.clone()
    a.state.pos, a.state.vel = b.state.pos.clone(), b.state.vel.clone()
    b.state.pos, b.state.vel = pos_a, vel_a
    assert torch.allclose(env.scenario.observation(agent)[:, LOCAL_OBS_SIZE:], mean_before, atol=1e-6)


def test_set_observation_rows_are_shuffled_but_same_multiset():
    env = make_env(EnvConfig(obs_mode="set_others"), 64, "cpu", seed=8)
    env.reset()
    for _ in range(3):
        env.step(constant_actions(env, 0.3))
    agent = env.agents[0]
    others = env.scenario.other_agent_features(agent)
    rows = env.scenario.observation(agent)[:, LOCAL_OBS_SIZE:].unflatten(-1, (3, 4))
    sort_key = lambda x: x.sort(dim=1).values  # noqa: E731
    assert torch.allclose(sort_key(rows), sort_key(others))
    assert not torch.equal(rows, others)


def test_frozen_fraction_oracle_counts_only_other_agents():
    env = make_env(EnvConfig(obs_mode="frozen_fraction", freeze_prob=1.0, freeze_duration=50), 16, "cpu", seed=9)
    env.reset()
    obs, _, _, _ = env.step(constant_actions(env))
    frozen = env.scenario.frozen_mask  # exactly one agent frozen per env
    for i, agent_obs in enumerate(obs):
        expected = torch.where(frozen[:, i], torch.tensor(0.0), torch.tensor(1 / 3))
        assert torch.allclose(agent_obs[:, LOCAL_OBS_SIZE], expected)
