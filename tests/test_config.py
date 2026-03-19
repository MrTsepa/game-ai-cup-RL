"""Tests for YAML config loading, deep merge, and phase resolution."""

import pytest
from gaic_rl.training.config import (
    ApproachAsteroidConfig,
    BasewardSpeedConfig,
    BCPhaseConfig,
    EnvConfig,
    ModelConfig,
    PPOConfig,
    PPOPhaseConfig,
    RewardConfig,
    ShapingConfig,
    TrainConfig,
    _deep_merge,
    load_config,
    resolve_env,
    resolve_ppo,
    resolve_reward,
)


def test_load_config_roundtrip(tmp_path):
    yaml_content = """\
run: test_run
model:
  net_arch: [128, 128]
env:
  opponent: random
  max_ticks: 200
reward:
  score_weight: 2.0
  win_bonus: 5.0
  lose_penalty: 8.0
  shaping:
    approach_asteroid:
      enabled: false
      scale: 3.0
ppo:
  lr: 1.0e-4
phases:
  - name: bc_phase
    type: bc
    replay_dir: replays/test
    epochs: 5
  - name: ppo_phase
    type: ppo
    timesteps: 1000
    n_envs: 2
checkpoint_freq: 10000
eval_episodes: 5
"""
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml_content)

    config = load_config(config_path)

    assert config.run == "test_run"
    assert config.model.net_arch == [128, 128]
    assert config.env.opponent == "random"
    assert config.env.max_ticks == 200
    assert config.reward.score_weight == 2.0
    assert config.reward.win_bonus == 5.0
    assert config.reward.lose_penalty == 8.0
    assert config.reward.shaping.approach_asteroid.enabled is False
    assert config.reward.shaping.approach_asteroid.scale == 3.0
    # Unspecified fields keep defaults
    assert config.reward.shaping.approach_asteroid.push_range_padding == 20.0
    assert config.reward.shaping.baseward_speed.enabled is True
    assert config.ppo.lr == 1e-4
    assert config.ppo.n_steps == 2048  # default
    assert len(config.phases) == 2
    assert isinstance(config.phases[0], BCPhaseConfig)
    assert isinstance(config.phases[1], PPOPhaseConfig)
    assert config.phases[0].name == "bc_phase"
    assert config.phases[0].epochs == 5
    assert config.phases[1].timesteps == 1000
    assert config.phases[1].n_envs == 2
    assert config.checkpoint_freq == 10000
    assert config.eval_episodes == 5


def test_load_config_minimal(tmp_path):
    """A minimal config with just run + one phase works."""
    yaml_content = "run: minimal\nphases:\n  - name: go\n    type: ppo\n    timesteps: 500\n"
    config_path = tmp_path / "minimal.yaml"
    config_path.write_text(yaml_content)

    config = load_config(config_path)

    assert config.run == "minimal"
    assert config.model.net_arch == [256, 256]  # default
    assert config.env.opponent == "idle"  # default
    assert len(config.phases) == 1
    assert config.phases[0].timesteps == 500


def test_deep_merge_nested():
    base = {"a": 1, "b": {"c": 2, "d": 3}, "e": 5}
    override = {"b": {"c": 10}, "f": 6}
    result = _deep_merge(base, override)
    assert result == {"a": 1, "b": {"c": 10, "d": 3}, "e": 5, "f": 6}
    # Original unchanged
    assert base["b"]["c"] == 2


def test_deep_merge_replace_non_dict():
    base = {"a": {"b": 1}}
    override = {"a": 42}
    result = _deep_merge(base, override)
    assert result == {"a": 42}


def test_defaults_match_hardcoded_constants():
    """Default RewardConfig values match the original hardcoded constants in the env."""
    rc = RewardConfig()
    assert rc.score_weight == 1.0
    assert rc.win_bonus == 10.0
    assert rc.lose_penalty == 10.0
    aa = rc.shaping.approach_asteroid
    assert aa.enabled is True
    assert aa.push_range_padding == 20.0
    assert aa.scale == 5.0
    assert aa.clip == (-0.05, 0.05)
    bs = rc.shaping.baseward_speed
    assert bs.enabled is True
    assert bs.scale == 0.05
    assert bs.clip == (-0.1, 0.1)


def test_phase_override_resolution():
    config = TrainConfig(
        run="test",
        reward=RewardConfig(
            score_weight=1.0,
            shaping=ShapingConfig(
                approach_asteroid=ApproachAsteroidConfig(scale=5.0),
            ),
        ),
        ppo=PPOConfig(lr=3e-4),
        env=EnvConfig(opponent="idle", max_ticks=500),
    )

    phase = PPOPhaseConfig(
        name="override_test",
        timesteps=1000,
        reward={"shaping": {"approach_asteroid": {"scale": 10.0}}},
        ppo={"lr": 1e-4},
        env={"opponent": "random"},
    )

    resolved_reward = resolve_reward(phase, config)
    assert resolved_reward.shaping.approach_asteroid.scale == 10.0
    assert resolved_reward.score_weight == 1.0  # inherited

    resolved_ppo = resolve_ppo(phase, config)
    assert resolved_ppo.lr == 1e-4
    assert resolved_ppo.n_steps == 2048  # inherited

    resolved_env = resolve_env(phase, config)
    assert resolved_env.opponent == "random"
    assert resolved_env.max_ticks == 500  # inherited


def test_phase_no_override_uses_toplevel():
    config = TrainConfig(
        run="test",
        reward=RewardConfig(win_bonus=15.0),
        ppo=PPOConfig(ent_coef=0.05),
    )
    phase = PPOPhaseConfig(name="plain", timesteps=1000)

    assert resolve_reward(phase, config).win_bonus == 15.0
    assert resolve_ppo(phase, config).ent_coef == 0.05


def test_clip_tuple_from_yaml(tmp_path):
    """YAML lists for clip are converted to tuples."""
    yaml_content = """\
run: clip_test
reward:
  shaping:
    approach_asteroid:
      clip: [-0.1, 0.1]
phases: []
"""
    (tmp_path / "clip.yaml").write_text(yaml_content)
    config = load_config(tmp_path / "clip.yaml")
    assert config.reward.shaping.approach_asteroid.clip == (-0.1, 0.1)
    assert isinstance(config.reward.shaping.approach_asteroid.clip, tuple)
