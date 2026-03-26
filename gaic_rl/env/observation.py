"""Shared observation building from serialized game state dicts.

This module is the single source of truth for how game states are encoded
into observation vectors.  SpaceMinersEnv._get_obs() reads live Box2D bodies
for performance but must produce identical output to build_obs_from_dict()
for the same logical state.  The test suite (tests/test_obs.py) verifies this.

Observation modes:
  "default"  — absolute positions, 6 features per asteroid (original)
  "enriched" — default + 3 extra per asteroid (am_closest, dist_to_base, baseward_speed)
               Appended AFTER default features for easy warm-start weight remapping.
  "ego"      — ego-centric relative coords, 9 features per asteroid, train from scratch
"""

import math

import numpy as np

from gaic_rl.game.space_miners import GAME_WIDTH, GAME_HEIGHT, MAX_VELOCITY

MAX_ASTEROIDS = 20

SIZE_MAP = {"small": -1.0, "medium": 0.0, "large": 1.0}
SCORE_MAP = {"small": 5, "medium": 10, "large": 20}
N_AGGREGATE_FEATURES = 6
NEAR_BASE_THRESHOLD = 200  # game units — roughly 2x collection radius


def obs_dim(num_ships: int = 1, obs_mode: str = "default") -> int:
    """Observation vector size."""
    if obs_mode == "default":
        # turn(1) + score(1) + my_ship(4) + friendly((n-1)*4) + opp(n*4) + asteroids(20*6)
        return 1 + 1 + 4 + (num_ships - 1) * 4 + num_ships * 4 + MAX_ASTEROIDS * 6
    elif obs_mode == "enriched":
        # default + 3 extra per asteroid + 6 global aggregate features
        return obs_dim(num_ships, "default") + MAX_ASTEROIDS * 3 + N_AGGREGATE_FEATURES
    elif obs_mode == "ego":
        # turn(1) + score(1) + base_dir(2) + my_vel(2)
        # + friendly((n-1)*4) + opp(n*4) + asteroids(20*9)
        return 1 + 1 + 2 + 2 + (num_ships - 1) * 4 + num_ships * 4 + MAX_ASTEROIDS * 9
    else:
        raise ValueError(f"Unknown obs_mode: {obs_mode}")


# Backward compat
OBS_DIM = obs_dim(1, "default")  # 130


def _ship_features_from_dict(ship):
    """Absolute normalized ship features."""
    return [
        ship["position"]["x"] / GAME_WIDTH * 2 - 1,
        ship["position"]["y"] / GAME_HEIGHT * 2 - 1,
        np.clip(ship["velocity"]["x"] / MAX_VELOCITY, -1, 1),
        np.clip(ship["velocity"]["y"] / MAX_VELOCITY, -1, 1),
    ]


def _relative_ship_features(ship, my_x, my_y, my_vx, my_vy):
    """Ego-centric ship features: dx, dy, dvx, dvy."""
    return [
        np.clip((ship["position"]["x"] - my_x) / GAME_WIDTH, -1, 1),
        np.clip((ship["position"]["y"] - my_y) / GAME_HEIGHT, -1, 1),
        np.clip((ship["velocity"]["x"] - my_vx) / MAX_VELOCITY, -1, 1),
        np.clip((ship["velocity"]["y"] - my_vy) / MAX_VELOCITY, -1, 1),
    ]


def build_obs_from_dict(state, player_id, max_ticks, ship_idx=0, num_ships=1, obs_mode="default"):
    """Build observation vector from a serialized game state dict."""
    opp_id = 1 - player_id
    my_ships = state["players"][player_id]["ships"]
    opp_ships = state["players"][opp_id]["ships"]

    if ship_idx >= len(my_ships):
        return None

    ship = my_ships[ship_idx]
    my_x = ship["position"]["x"]
    my_y = ship["position"]["y"]
    my_vx = ship["velocity"]["x"]
    my_vy = ship["velocity"]["y"]

    base_x = 0 if player_id == 0 else GAME_WIDTH
    base_y = GAME_HEIGHT / 2

    # Sort helpers
    friendly = [s for i, s in enumerate(my_ships) if i != ship_idx]
    friendly.sort(key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y))
    opp_sorted = sorted(opp_ships, key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y))
    asteroids = sorted(state["asteroids"], key=lambda a: math.hypot(a["position"]["x"] - my_x, a["position"]["y"] - my_y))

    if obs_mode == "ego":
        return _build_ego_obs(state, player_id, max_ticks, ship, my_x, my_y, my_vx, my_vy,
                              base_x, base_y, friendly, opp_sorted, asteroids, num_ships)

    # --- default / enriched ---
    dim = obs_dim(num_ships, obs_mode)
    obs = np.zeros(dim, dtype=np.float32)
    idx = 0

    obs[idx] = state["tick"] / max_ticks; idx += 1
    obs[idx] = np.clip((state["players"][player_id]["score"] - state["players"][opp_id]["score"]) / 100.0, -1, 1); idx += 1

    obs[idx:idx+4] = _ship_features_from_dict(ship); idx += 4

    for i in range(num_ships - 1):
        if i < len(friendly):
            obs[idx:idx+4] = _ship_features_from_dict(friendly[i])
        idx += 4

    for i in range(num_ships):
        if i < len(opp_sorted):
            obs[idx:idx+4] = _ship_features_from_dict(opp_sorted[i])
        idx += 4

    for i in range(MAX_ASTEROIDS):
        base = idx + i * 6
        if i < len(asteroids):
            a = asteroids[i]
            obs[base] = 1.0
            obs[base+1] = a["position"]["x"] / GAME_WIDTH * 2 - 1
            obs[base+2] = a["position"]["y"] / GAME_HEIGHT * 2 - 1
            obs[base+3] = np.clip(a["velocity"]["x"] / MAX_VELOCITY, -1, 1)
            obs[base+4] = np.clip(a["velocity"]["y"] / MAX_VELOCITY, -1, 1)
            obs[base+5] = SIZE_MAP[a["size"]]

    if obs_mode == "enriched":
        opp_base_x = GAME_WIDTH if player_id == 0 else 0
        opp_base_y = GAME_HEIGHT / 2
        enriched_start = idx + MAX_ASTEROIDS * 6
        _append_enriched(obs, enriched_start, asteroids, my_x, my_y,
                         base_x, base_y, friendly, player_id)
        agg_start = enriched_start + MAX_ASTEROIDS * 3
        _append_aggregates(obs, agg_start, asteroids, base_x, base_y,
                           opp_base_x, opp_base_y, player_id)

    return obs


def _append_enriched(obs, start_idx, asteroids, my_x, my_y, base_x, base_y, friendly, player_id):
    """Append 3 enriched features per asteroid after the default block."""
    for i in range(MAX_ASTEROIDS):
        base = start_idx + i * 3
        if i < len(asteroids):
            a = asteroids[i]
            ax, ay = a["position"]["x"], a["position"]["y"]
            avx = a["velocity"]["x"]

            # am_closest_friendly: 1.0 if I'm the closest friendly ship
            my_dist = math.hypot(ax - my_x, ay - my_y)
            closest = True
            for f in friendly:
                if math.hypot(ax - f["position"]["x"], ay - f["position"]["y"]) < my_dist:
                    closest = False
                    break
            obs[base] = 1.0 if closest else 0.0

            # dist_to_my_base (normalized)
            obs[base+1] = np.clip(math.hypot(ax - base_x, ay - base_y) / GAME_WIDTH, 0, 1)

            # baseward_speed (positive = heading toward our base)
            if base_x == 0:
                bw = -avx  # leftward = toward base at x=0
            else:
                bw = avx
            obs[base+2] = np.clip(bw / MAX_VELOCITY, -1, 1)


def _append_aggregates(obs, start_idx, asteroids, base_x, base_y,
                       opp_base_x, opp_base_y, player_id):
    """Append 6 global aggregate features after enriched per-asteroid block."""
    min_dist_ours = GAME_WIDTH
    min_dist_theirs = GAME_WIDTH
    best_bw_ours = 0.0
    best_bw_theirs = 0.0
    n_near_ours = 0
    n_near_theirs = 0

    for a in asteroids:
        ax, ay = a["position"]["x"], a["position"]["y"]
        avx = a["velocity"]["x"]

        d_ours = math.hypot(ax - base_x, ay - base_y)
        d_theirs = math.hypot(ax - opp_base_x, ay - opp_base_y)

        min_dist_ours = min(min_dist_ours, d_ours)
        min_dist_theirs = min(min_dist_theirs, d_theirs)

        # Baseward speed toward our base
        bw_ours = -avx if base_x == 0 else avx
        if bw_ours > 0:
            best_bw_ours = max(best_bw_ours, bw_ours)

        # Baseward speed toward opponent base
        bw_theirs = avx if base_x == 0 else -avx
        if bw_theirs > 0:
            best_bw_theirs = max(best_bw_theirs, bw_theirs)

        if d_ours < NEAR_BASE_THRESHOLD:
            n_near_ours += 1
        if d_theirs < NEAR_BASE_THRESHOLD:
            n_near_theirs += 1

    obs[start_idx]     = np.clip(min_dist_ours / GAME_WIDTH, 0, 1)
    obs[start_idx + 1] = np.clip(min_dist_theirs / GAME_WIDTH, 0, 1)
    obs[start_idx + 2] = np.clip(best_bw_ours / MAX_VELOCITY, 0, 1)
    obs[start_idx + 3] = np.clip(best_bw_theirs / MAX_VELOCITY, 0, 1)
    obs[start_idx + 4] = np.clip(n_near_ours / 5.0, 0, 1)
    obs[start_idx + 5] = np.clip(n_near_theirs / 5.0, 0, 1)


def _build_ego_obs(state, player_id, max_ticks, ship, my_x, my_y, my_vx, my_vy,
                   base_x, base_y, friendly, opp_sorted, asteroids, num_ships):
    """Ego-centric observation: everything relative to controlled ship."""
    dim = obs_dim(num_ships, "ego")
    obs = np.zeros(dim, dtype=np.float32)
    idx = 0

    opp_id = 1 - player_id

    # Global
    obs[idx] = state["tick"] / max_ticks; idx += 1
    obs[idx] = np.clip((state["players"][player_id]["score"] - state["players"][opp_id]["score"]) / 100.0, -1, 1); idx += 1

    # Base direction (relative, normalized)
    obs[idx] = np.clip((base_x - my_x) / GAME_WIDTH, -1, 1); idx += 1
    obs[idx] = np.clip((base_y - my_y) / GAME_HEIGHT, -1, 1); idx += 1

    # My velocity
    obs[idx] = np.clip(my_vx / MAX_VELOCITY, -1, 1); idx += 1
    obs[idx] = np.clip(my_vy / MAX_VELOCITY, -1, 1); idx += 1

    # Friendly ships (relative)
    for i in range(num_ships - 1):
        if i < len(friendly):
            obs[idx:idx+4] = _relative_ship_features(friendly[i], my_x, my_y, my_vx, my_vy)
        idx += 4

    # Opponent ships (relative)
    for i in range(num_ships):
        if i < len(opp_sorted):
            obs[idx:idx+4] = _relative_ship_features(opp_sorted[i], my_x, my_y, my_vx, my_vy)
        idx += 4

    # Asteroids: ego-centric with enriched features
    for i in range(MAX_ASTEROIDS):
        base_i = idx + i * 9
        if i < len(asteroids):
            a = asteroids[i]
            ax, ay = a["position"]["x"], a["position"]["y"]
            avx, avy = a["velocity"]["x"], a["velocity"]["y"]

            dx = ax - my_x
            dy = ay - my_y
            dist = math.hypot(dx, dy)

            obs[base_i] = 1.0  # exists flag
            obs[base_i+1] = np.clip(dx / GAME_WIDTH, -1, 1)
            obs[base_i+2] = np.clip(dy / GAME_HEIGHT, -1, 1)
            obs[base_i+3] = np.clip(avx / MAX_VELOCITY, -1, 1)  # absolute velocity
            obs[base_i+4] = np.clip(avy / MAX_VELOCITY, -1, 1)
            obs[base_i+5] = SIZE_MAP[a["size"]]

            # dist_to_my_base
            obs[base_i+6] = np.clip(math.hypot(ax - base_x, ay - base_y) / GAME_WIDTH, 0, 1)

            # baseward_speed (absolute, consistent with vx/vy above)
            bw = -avx if base_x == 0 else avx
            obs[base_i+7] = np.clip(bw / MAX_VELOCITY, -1, 1)

            # am_closest_friendly
            closest = True
            for f in friendly:
                if math.hypot(ax - f["position"]["x"], ay - f["position"]["y"]) < dist:
                    closest = False
                    break
            obs[base_i+8] = 1.0 if closest else 0.0

    return obs
