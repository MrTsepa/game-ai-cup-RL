"""Shared observation building from serialized game state dicts.

This module is the single source of truth for how game states are encoded
into observation vectors.  SpaceMinersEnv._get_obs() reads live Box2D bodies
for performance but must produce identical output to build_obs_from_dict()
for the same logical state.  The test suite (tests/test_obs.py) verifies this.
"""

import math

import numpy as np

from gaic_rl.game.space_miners import GAME_WIDTH, GAME_HEIGHT, MAX_VELOCITY

MAX_ASTEROIDS = 20

SIZE_MAP = {"small": -1.0, "medium": 0.0, "large": 1.0}


def obs_dim(num_ships: int = 1) -> int:
    """Observation vector size for a given number of ships per player.

    Layout: turn_frac(1) + score_diff(1) + my_ship(4)
            + friendly_ships((num_ships-1)*4) + opp_ships(num_ships*4)
            + asteroids(MAX_ASTEROIDS*6)
    """
    return 1 + 1 + 4 + (num_ships - 1) * 4 + num_ships * 4 + MAX_ASTEROIDS * 6


# Backward compat constant for 1-ship case
OBS_DIM = obs_dim(1)  # 130


def _ship_features_from_dict(ship):
    """Normalize ship pos/vel from a state dict to [-1, 1]."""
    return [
        ship["position"]["x"] / GAME_WIDTH * 2 - 1,
        ship["position"]["y"] / GAME_HEIGHT * 2 - 1,
        np.clip(ship["velocity"]["x"] / MAX_VELOCITY, -1, 1),
        np.clip(ship["velocity"]["y"] / MAX_VELOCITY, -1, 1),
    ]


def build_obs_from_dict(state, player_id, max_ticks, ship_idx=0, num_ships=1):
    """Build observation vector from a serialized game state dict.

    Args:
        state: Game state dict (as produced by SpaceMinersHardGameState.to_dict()).
        player_id: Which player's perspective to build the obs for.
        max_ticks: Maximum ticks in the episode (for turn fraction).
        ship_idx: Which of the player's ships to observe (default 0).
        num_ships: Number of ships per player (affects obs layout).

    Returns:
        np.ndarray of shape (obs_dim(num_ships),) or None if ship_idx is out of range.
    """
    opp_id = 1 - player_id
    my_ships = state["players"][player_id]["ships"]
    opp_ships = state["players"][opp_id]["ships"]

    if ship_idx >= len(my_ships):
        return None

    ship = my_ships[ship_idx]
    dim = obs_dim(num_ships)
    obs = np.zeros(dim, dtype=np.float32)
    idx = 0

    # Turn fraction
    obs[idx] = state["tick"] / max_ticks
    idx += 1

    # Score diff
    my_score = state["players"][player_id]["score"]
    opp_score = state["players"][opp_id]["score"]
    obs[idx] = np.clip((my_score - opp_score) / 100.0, -1, 1)
    idx += 1

    # My ship
    my_x = ship["position"]["x"]
    my_y = ship["position"]["y"]
    obs[idx : idx + 4] = _ship_features_from_dict(ship)
    idx += 4

    # Friendly ships (sorted by distance to my ship)
    friendly = [s for i, s in enumerate(my_ships) if i != ship_idx]
    friendly.sort(
        key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y)
    )
    for i in range(num_ships - 1):
        if i < len(friendly):
            obs[idx : idx + 4] = _ship_features_from_dict(friendly[i])
        idx += 4

    # Opponent ships (sorted by distance to my ship)
    opp_sorted = sorted(
        opp_ships,
        key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y),
    )
    for i in range(num_ships):
        if i < len(opp_sorted):
            obs[idx : idx + 4] = _ship_features_from_dict(opp_sorted[i])
        idx += 4

    # Asteroids sorted by distance to this ship
    asteroids = sorted(
        state["asteroids"],
        key=lambda a: math.hypot(
            a["position"]["x"] - my_x, a["position"]["y"] - my_y
        ),
    )
    for i in range(MAX_ASTEROIDS):
        base = idx + i * 6
        if i < len(asteroids):
            a = asteroids[i]
            obs[base] = 1.0
            obs[base + 1] = a["position"]["x"] / GAME_WIDTH * 2 - 1
            obs[base + 2] = a["position"]["y"] / GAME_HEIGHT * 2 - 1
            obs[base + 3] = np.clip(a["velocity"]["x"] / MAX_VELOCITY, -1, 1)
            obs[base + 4] = np.clip(a["velocity"]["y"] / MAX_VELOCITY, -1, 1)
            obs[base + 5] = SIZE_MAP[a["size"]]

    return obs
