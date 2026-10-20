"""Report: section 3.2 (settings); every field can be overridden from the command line."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class EnvConfig:
    n_agents: int = 4
    max_steps: int = 100
    package_mass: float = 5.0
    random_package_pos_on_line: bool = True
    freeze_prob: float = 0.0
    freeze_duration: int = 10
    obs_mode: str = "local"
    energy_cost: float = 0.0
    payload_max_speed: float | None = None


@dataclass
class TrainConfig:
    seed: int = 0
    total_frames: int = 10_000_000
    num_envs: int = 600
    env_device: str = "cpu"
    train_device: str = "cuda"
    gamma: float = 0.9
    gae_lambda: float = 0.9
    lr: float = 5e-5
    adam_eps: float = 1e-6
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.0
    value_coef: float = 1.0
    max_grad_norm: float = 5.0
    epochs: int = 45
    minibatch_size: int = 4096
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    set_embed_size: int = 64
    mask_frozen_in_policy_loss: bool = False
    eval_every_iters: int = 10
    eval_episodes: int = 200


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _update_dataclass(instance, values: dict):
    known = {f.name for f in fields(instance)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {type(instance).__name__}: {sorted(unknown)}")
    for key, value in values.items():
        setattr(instance, key, value)
    return instance


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a YAML config, then apply `section.key=value` overrides from the command line."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    config = ExperimentConfig()
    config.name = raw.get("name", config.name)
    _update_dataclass(config.env, raw.get("env", {}))
    _update_dataclass(config.train, raw.get("train", {}))
    for override in overrides or []:
        dotted_key, value = override.split("=", 1)
        section, key = dotted_key.split(".", 1) if "." in dotted_key else (None, dotted_key)
        target = config if section is None else getattr(config, section)
        _update_dataclass(target, {key: yaml.safe_load(value)})
    return config
