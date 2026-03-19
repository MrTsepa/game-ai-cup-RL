"""Tests verifying observation consistency between live env and dict-based builder."""

import numpy as np
import pytest
from gaic_rl.env import SpaceMinersEnv, build_obs_from_dict


def test_obs_matches_dict_builder():
    """The env's _get_obs() (from Box2D) must match build_obs_from_dict() (from dict)."""
    env = SpaceMinersEnv(opponent="idle", max_ticks=100)
    obs_live, _ = env.reset(seed=42)

    # Get the dict representation of the same state
    state_dict = env.game.to_dict()
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=0)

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
    obs_dict = build_obs_from_dict(state_dict, env.player_id, env.max_ticks, ship_idx=0)

    np.testing.assert_allclose(obs_live, obs_dict, atol=1e-5,
        err_msg="Live obs and dict-based obs diverged after steps")


def test_obs_dim():
    """Observation dimension is correct."""
    from gaic_rl.env.observation import OBS_DIM
    env = SpaceMinersEnv(opponent="idle", max_ticks=100)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert OBS_DIM == 130
