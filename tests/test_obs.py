"""Tests verifying observation consistency between live env and dict-based builder."""

import numpy as np
import pytest
from gaic_rl.env import SpaceMinersEnv, build_obs_from_dict, obs_dim


def test_obs_matches_dict_builder():
    """The env's _get_obs() (from Box2D) must match build_obs_from_dict() (from dict)."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100)
    obs_live, _ = env.reset(seed=42)

    state_dict = env.game.to_dict()
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=0, num_ships=1)

    np.testing.assert_allclose(obs_live, obs_dict, atol=1e-5,
        err_msg="Live obs and dict-based obs diverged after reset")


def test_obs_matches_after_steps():
    """Consistency holds after several steps too."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100)
    obs_live, _ = env.reset(seed=123)

    for _ in range(10):
        action = env.action_space.sample()
        obs_live, _, terminated, _, _ = env.step(action)
        if terminated:
            break

    state_dict = env.game.to_dict()
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=0, num_ships=1)

    np.testing.assert_allclose(obs_live, obs_dict, atol=1e-5,
        err_msg="Live obs and dict-based obs diverged after steps")


def test_obs_dim():
    """Observation dimension is correct."""
    assert obs_dim(1) == 130
    assert obs_dim(3) == 146

    env = SpaceMinersEnv(opponent="idle", max_ticks=100)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (obs_dim(1),)


def test_obs_matches_dict_builder_3ship():
    """3-ship obs consistency between live env and dict builder."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100, num_ships=3)
    obs_live, _ = env.reset(seed=42)

    state_dict = env.game.to_dict()
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=0, num_ships=3)

    np.testing.assert_allclose(obs_live, obs_dict, atol=1e-5,
        err_msg="3-ship live obs and dict-based obs diverged after reset")


def test_obs_matches_3ship_after_steps():
    """3-ship obs consistency after gameplay."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100, num_ships=3)
    env.reset(seed=123)

    # Step all 3 ships through a few ticks
    for _ in range(30):  # 10 ticks * 3 ships
        obs_live, _, terminated, _, _ = env.step(env.action_space.sample())
        if terminated:
            break

    # After the last step, _current_ship has advanced
    ship_idx = env._current_ship
    state_dict = env.game.to_dict()
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=ship_idx, num_ships=3)

    np.testing.assert_allclose(obs_live, obs_dict, atol=1e-5,
        err_msg="3-ship live obs and dict-based obs diverged after steps")
