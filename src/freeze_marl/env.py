"""Report: section 3.2 (environment construction)."""

import vmas

from freeze_marl.config import EnvConfig
from freeze_marl.scenario import OTHER_AGENT_FEATURES, FreezeBalanceScenario


def make_env(env_config: EnvConfig, num_envs: int, device: str, seed: int, freeze_seed: int | None = None):
    """Build a vectorized VMAS environment with the freeze scenario.

    `max_steps` is deliberately not passed to VMAS: the rollout loop runs exactly
    `env_config.max_steps` steps, so `env.done()` reports only true termination
    (package reached the goal or something touched the floor), never time-outs.
    """
    return vmas.make_env(
        scenario=FreezeBalanceScenario(),
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        clamp_actions=True,
        seed=seed,
        n_agents=env_config.n_agents,
        package_mass=env_config.package_mass,
        random_package_pos_on_line=env_config.random_package_pos_on_line,
        freeze_prob=env_config.freeze_prob,
        freeze_duration=env_config.freeze_duration,
        obs_mode=env_config.obs_mode,
        energy_cost=env_config.energy_cost,
        payload_max_speed=env_config.payload_max_speed,
        freeze_seed=seed if freeze_seed is None else freeze_seed,
    )


# balance observation: own pos (2), own vel (2), pos minus package (2), pos minus line (2),
# package minus goal (2), package vel (2), line vel (2), line angular vel (1), line angle (1).
LOCAL_OBS_SIZE = 16


def set_size(env_config: EnvConfig) -> int:
    return env_config.n_agents - 1 if env_config.obs_mode == "set_others" else 0


def obs_size(env_config: EnvConfig) -> int:
    extra = {
        "local": 0,
        "mean_others": OTHER_AGENT_FEATURES,
        "set_others": OTHER_AGENT_FEATURES * (env_config.n_agents - 1),
        "frozen_fraction": 1,
    }[env_config.obs_mode]
    return LOCAL_OBS_SIZE + extra
