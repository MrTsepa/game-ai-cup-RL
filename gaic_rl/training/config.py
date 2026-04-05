"""Dataclasses and YAML loading for multi-phase training configs."""

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Union, get_type_hints, get_origin

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (returns new dict)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _make_config(cls, data: dict | None):
    """Construct a dataclass from a dict, converting nested dataclasses and tuples."""
    if data is None:
        return cls()
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        hint = hints[f.name]
        if is_dataclass(hint) and isinstance(val, dict):
            kwargs[f.name] = _make_config(hint, val)
        elif get_origin(hint) is tuple and isinstance(val, list):
            kwargs[f.name] = tuple(val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def _asdict_clean(obj) -> dict:
    """Convert dataclass to dict, converting tuples to lists for merge compatibility."""
    if is_dataclass(obj):
        result = {}
        for f in fields(obj):
            result[f.name] = _asdict_clean(getattr(obj, f.name))
        return result
    elif isinstance(obj, tuple):
        return list(obj)
    elif isinstance(obj, list):
        return [_asdict_clean(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Reward configs
# ---------------------------------------------------------------------------

@dataclass
class ApproachAsteroidConfig:
    enabled: bool = True
    push_range_padding: float = 20.0
    scale: float = 5.0
    clip: tuple[float, float] = (-0.05, 0.05)
    target: str = "nearest_to_ship"  # "nearest_to_ship" or "nearest_to_base"


@dataclass
class BasewardSpeedConfig:
    enabled: bool = True
    scale: float = 0.05
    clip: tuple[float, float] = (-0.1, 0.1)


@dataclass
class ScoreProximityConfig:
    """Reward for the closest-to-base asteroid getting closer to the base collection zone."""
    enabled: bool = False
    scale: float = 5.0
    clip: tuple[float, float] = (-0.2, 0.2)


@dataclass
class ShapingConfig:
    approach_asteroid: ApproachAsteroidConfig = field(default_factory=ApproachAsteroidConfig)
    baseward_speed: BasewardSpeedConfig = field(default_factory=BasewardSpeedConfig)
    score_proximity: ScoreProximityConfig = field(default_factory=ScoreProximityConfig)


@dataclass
class RewardConfig:
    score_weight: float = 1.0
    win_bonus: float = 10.0
    lose_penalty: float = 10.0
    shaping: ShapingConfig = field(default_factory=ShapingConfig)


# ---------------------------------------------------------------------------
# Env / Model / PPO configs
# ---------------------------------------------------------------------------

@dataclass
class EnvConfig:
    opponent: str | dict = "idle"  # str or dict of {opponent: proportion}
    max_ticks: int = 500
    num_ships: int = 1
    obs_mode: str = "default"  # "default", "enriched", "ego"
    multi_ship_vec: bool = False  # True: parallel MultiShipVecEnv, False: cycling (legacy)
    spawn_behind_asteroid: bool = False
    push_threshold: float = 0.0  # action[2] > threshold to push
    random_asteroid_velocity: float = 0.0  # std of initial asteroid velocity in game units/tick (0 = stationary)
    random_ship_positions: bool = False  # randomize ship starting positions
    random_side: bool = False  # randomly assign agent to player 0 or 1


@dataclass
class ModelConfig:
    arch: str = "mlp"  # "mlp" or "transformer"
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    embed_dim: int = 128  # transformer embed dim


@dataclass
class PPOConfig:
    n_steps: int = 2048
    batch_size: int = 128
    n_epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5  # value function loss coefficient
    lr: float = 3e-4
    target_kl: float | None = None  # early-stop epochs if KL exceeds this


# ---------------------------------------------------------------------------
# Phase configs
# ---------------------------------------------------------------------------

@dataclass
class BCPhaseConfig:
    name: str = ""
    type: str = "bc"
    replay_dir: str = ""
    max_replays: int = 100
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    env: dict | None = None
    reward: dict | None = None


@dataclass
class PPOPhaseConfig:
    name: str = ""
    type: str = "ppo"
    timesteps: int = 100_000
    n_envs: int = 8
    checkpoint_freq: int | None = None
    freeze_policy: bool = False  # Only train value head, freeze actor
    env: dict | None = None
    reward: dict | None = None
    ppo: dict | None = None


PhaseConfig = Union[BCPhaseConfig, PPOPhaseConfig]


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    run: str = "default"
    resume_from: str | None = None  # path to model.zip to resume from
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    phases: list[PhaseConfig] = field(default_factory=list)
    device: str = "auto"  # "auto", "cpu", "mps", "cuda"
    checkpoint_freq: int = 50_000
    eval_episodes: int = 50
    log_window: int = 100  # episodes per TB data point for custom metrics


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _parse_phase(raw: dict) -> PhaseConfig:
    """Parse a phase dict into the appropriate PhaseConfig type."""
    phase_type = raw.get("type", "ppo")
    if phase_type == "bc":
        return _make_config(BCPhaseConfig, raw)
    elif phase_type == "ppo":
        return _make_config(PPOPhaseConfig, raw)
    else:
        raise ValueError(f"Unknown phase type: {phase_type}")


def load_config(path: str | Path) -> TrainConfig:
    """Load a YAML config file and return a TrainConfig."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    phases_raw = raw.pop("phases", [])
    config = _make_config(TrainConfig, raw)
    config.phases = [_parse_phase(p) for p in phases_raw]
    return config


# ---------------------------------------------------------------------------
# Resolution — get effective config for a phase
# ---------------------------------------------------------------------------

def resolve_env(phase: PhaseConfig, config: TrainConfig) -> EnvConfig:
    """Get effective EnvConfig for a phase (top-level merged with phase override)."""
    base = _asdict_clean(config.env)
    override = phase.env or {}
    return _make_config(EnvConfig, _deep_merge(base, override))


def resolve_reward(phase: PhaseConfig, config: TrainConfig) -> RewardConfig:
    """Get effective RewardConfig for a phase."""
    base = _asdict_clean(config.reward)
    override = phase.reward or {}
    return _make_config(RewardConfig, _deep_merge(base, override))


def resolve_ppo(phase: PPOPhaseConfig, config: TrainConfig) -> PPOConfig:
    """Get effective PPOConfig for a phase."""
    base = _asdict_clean(config.ppo)
    override = phase.ppo or {}
    return _make_config(PPOConfig, _deep_merge(base, override))
