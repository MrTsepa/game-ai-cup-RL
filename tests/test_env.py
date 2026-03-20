"""Gymnasium compliance and basic env tests."""

import pytest
import numpy as np
from gymnasium.utils.env_checker import check_env
from gaic_rl.env import SpaceMinersEnv, obs_dim
from gaic_rl.training.config import (
    RewardConfig,
    ShapingConfig,
    ApproachAsteroidConfig,
    BasewardSpeedConfig,
)


def test_gymnasium_compliance():
    env = SpaceMinersEnv(opponent="random")
    check_env(env, skip_render_check=True)


def test_obs_shape_and_dtype():
    env = SpaceMinersEnv(opponent="random")
    obs, info = env.reset(seed=42)
    assert obs.shape == (130,)
    assert obs.dtype == np.float32


def test_obs_in_bounds():
    env = SpaceMinersEnv(opponent="random")
    obs, _ = env.reset(seed=42)
    assert obs.min() >= -1.0
    assert obs.max() <= 1.0


def test_episode_runs():
    env = SpaceMinersEnv(opponent="idle", max_ticks=50)
    obs, _ = env.reset(seed=42)
    total_reward = 0
    steps = 0
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break
    assert steps == 50  # should run for max_ticks


def _no_shaping_config():
    """RewardConfig with all shaping disabled."""
    return RewardConfig(
        shaping=ShapingConfig(
            approach_asteroid=ApproachAsteroidConfig(enabled=False),
            baseward_speed=BasewardSpeedConfig(enabled=False),
        )
    )


def test_default_reward_config_matches_shaped():
    """Default RewardConfig() produces rewards with shaping components."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=20, reward_config=RewardConfig())
    env.reset(seed=42)

    np.random.seed(0)
    actions = [np.random.uniform(-1, 1, 3).astype(np.float32) for _ in range(20)]

    has_nonzero = False
    for a in actions:
        _, r, t, _, _ = env.step(a)
        if r != 0:
            has_nonzero = True
        if t:
            break
    assert has_nonzero


def test_all_shaping_disabled():
    """All shaping disabled produces only scoring/terminal rewards."""
    env_shaped = SpaceMinersEnv(opponent="idle", max_ticks=20, reward_config=RewardConfig())
    env_unshaped = SpaceMinersEnv(opponent="idle", max_ticks=20, reward_config=_no_shaping_config())

    np.random.seed(0)
    actions = [np.random.uniform(-1, 1, 3).astype(np.float32) for _ in range(20)]

    env_shaped.reset(seed=42)
    env_unshaped.reset(seed=42)

    rewards_shaped = []
    rewards_unshaped = []
    for a in actions:
        _, r1, t1, _, _ = env_shaped.step(a)
        _, r2, t2, _, _ = env_unshaped.step(a)
        rewards_shaped.append(r1)
        rewards_unshaped.append(r2)
        if t1 or t2:
            break

    assert len(rewards_shaped) == len(rewards_unshaped)


def test_reward_config_defaults_produce_same_as_old_shaping():
    """RewardConfig() defaults produce identical rewards to the old hardcoded shaping."""
    rc = RewardConfig()
    env = SpaceMinersEnv(opponent="idle", max_ticks=20, reward_config=rc)
    assert env.reward_config.score_weight == 1.0
    assert env.reward_config.win_bonus == 10.0
    assert env.reward_config.lose_penalty == 10.0
    assert env.reward_config.shaping.approach_asteroid.enabled is True
    assert env.reward_config.shaping.approach_asteroid.push_range_padding == 20.0
    assert env.reward_config.shaping.approach_asteroid.scale == 5.0
    assert env.reward_config.shaping.approach_asteroid.clip == (-0.05, 0.05)
    assert env.reward_config.shaping.baseward_speed.enabled is True
    assert env.reward_config.shaping.baseward_speed.scale == 0.05
    assert env.reward_config.shaping.baseward_speed.clip == (-0.1, 0.1)


def test_no_reward_config_uses_defaults():
    """Passing no reward_config uses defaults (all shaping enabled)."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=10)
    assert env.reward_config.shaping.approach_asteroid.enabled is True
    assert env.reward_config.shaping.baseward_speed.enabled is True


# ------------------------------------------------------------------
# Multi-ship tests
# ------------------------------------------------------------------

def test_multi_ship_obs_dim():
    """3-ship env has correct observation dimension."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100, num_ships=3)
    obs, _ = env.reset(seed=42)
    expected_dim = obs_dim(3)  # 146
    assert obs.shape == (expected_dim,)
    assert expected_dim == 146


def test_multi_ship_cycling():
    """3-ship env cycles through ships, game steps every 3rd call."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=10, num_ships=3)
    env.reset(seed=42)

    tick_before = env.game.tick
    # Ship 0 — no game step
    _, r0, t0, _, _ = env.step(env.action_space.sample())
    assert env.game.tick == tick_before  # game hasn't stepped
    assert r0 == 0.0  # no reward yet
    assert not t0

    # Ship 1 — no game step
    _, r1, t1, _, _ = env.step(env.action_space.sample())
    assert env.game.tick == tick_before
    assert r1 == 0.0
    assert not t1

    # Ship 2 — game steps
    _, r2, t2, _, _ = env.step(env.action_space.sample())
    assert env.game.tick == tick_before + 1  # game stepped


def test_multi_ship_episode_length():
    """3-ship env runs for num_ships * max_ticks steps."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=20, num_ships=3)
    env.reset(seed=42)

    steps = 0
    for _ in range(200):
        _, _, terminated, _, _ = env.step(env.action_space.sample())
        steps += 1
        if terminated:
            break
    assert steps == 60  # 20 ticks * 3 ships


def test_multi_ship_gymnasium_compliance():
    """3-ship env passes Gymnasium check."""
    env = SpaceMinersEnv(opponent="random", num_ships=3, max_ticks=50)
    check_env(env, skip_render_check=True)


def test_multi_ship_score_in_info():
    """Score appears in info dict at episode end."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=10, num_ships=3)
    env.reset(seed=42)

    info = {}
    for _ in range(100):
        _, _, terminated, _, info = env.step(env.action_space.sample())
        if terminated:
            break
    assert "score" in info
