"""Gymnasium wrapper for the Space Miners Hard game engine."""

import math
import logging
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gaic_rl.game.space_miners import (
    SpaceMinersHardGameState,
    BASE_COLLECTION_RADIUS_UNITS,
    GAME_WIDTH,
    GAME_HEIGHT,
    MAX_ACCELERATION,
    MAX_VELOCITY,
    PPM,
    SHIP_RADIUS_UNITS,
    PUSH_RADIUS_UNITS,
)
from gaic_rl.env.observation import MAX_ASTEROIDS, OBS_DIM
from gaic_rl.training.config import RewardConfig
from Box2D import b2Vec2


class SpaceMinersEnv(gym.Env):
    """
    Single-ship Space Miners environment.

    Observation (normalized to ~[-1, 1]):
        - turn_frac:          1   (tick / max_ticks)
        - score_diff:         1   ((my - opp) / 100)
        - my_ship:            4   (x, y, vx, vy)
        - opp_ship:           4   (x, y, vx, vy)
        - asteroids:          MAX_ASTEROIDS * 6  (exists, x, y, vx, vy, size)
        Total = 130
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        opponent: str = "random",
        max_ticks: int = 1000,
        player_id: int = 0,
        render_mode: Optional[str] = None,
        reward_config: RewardConfig | None = None,
        spawn_behind_asteroid: bool = False,
    ):
        super().__init__()
        self.player_id = player_id
        self.opp_id = 1 - player_id
        self.max_ticks = max_ticks
        self.opponent = opponent
        self.render_mode = render_mode
        self.reward_config = reward_config or RewardConfig()
        self.spawn_behind_asteroid = spawn_behind_asteroid

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        # ax, ay, push — all in [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self._logger = logging.getLogger("SpaceMinersEnv")
        self._logger.setLevel(logging.ERROR)
        self.game: Optional[SpaceMinersHardGameState] = None
        self._prev_score_diff = 0.0

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = self.np_random.integers(0, 2**31)
        self.game = SpaceMinersHardGameState(
            game_options={
                "preset": "Round 1",
                "max_ticks": self.max_ticks,
                "seed": int(game_seed),
                "p0_ships": 1,
                "p1_ships": 1,
            },
            logger=self._logger,
        )
        self._prev_score_diff = 0.0
        self._prev_nearest_dist = None
        self._prev_best_baseward = None
        self._prev_closest_to_base_dist = None

        if self.spawn_behind_asteroid:
            self._teleport_behind_asteroid()

        obs = self._get_obs()
        # Initialize shaping baselines
        self._prev_nearest_dist = self._nearest_asteroid_dist()
        self._prev_best_baseward = self._best_baseward_speed()
        self._prev_closest_to_base_dist = self._closest_asteroid_to_base_dist()
        return obs, {}

    def step(self, action):
        ax = float(np.clip(action[0], -1, 1)) * MAX_ACCELERATION
        ay = float(np.clip(action[1], -1, 1)) * MAX_ACCELERATION
        push = bool(action[2] > 0)

        my_action = self._make_action(self.player_id, ax, ay, push)
        opp_action = self._get_opponent_action()

        actions = [None, None]
        actions[self.player_id] = my_action
        actions[self.opp_id] = opp_action

        self.game.update(actions)

        obs = self._get_obs()
        terminated = self.game.is_game_over()
        truncated = False

        # Reward
        my_score = self.game.players[self.player_id].score
        opp_score = self.game.players[self.opp_id].score
        score_diff = my_score - opp_score

        rc = self.reward_config
        reward = 0.0

        # Scoring reward — big, this is the real objective
        score_delta = score_diff - self._prev_score_diff
        if score_delta != 0:
            reward += score_delta * rc.score_weight

        if terminated:
            if my_score > opp_score:
                reward += rc.win_bonus
            elif my_score < opp_score:
                reward -= rc.lose_penalty

        # Shaping rewards (small breadcrumbs, per-component enable guards)
        if not terminated:
            aa = rc.shaping.approach_asteroid
            if aa.enabled:
                if aa.target == "nearest_to_base":
                    curr_dist = self._dist_to_closest_base_asteroid()
                else:
                    curr_dist = self._nearest_asteroid_dist()
                if self._prev_nearest_dist is not None and curr_dist is not None:
                    push_range = PUSH_RADIUS_UNITS + SHIP_RADIUS_UNITS + aa.push_range_padding
                    if curr_dist > push_range:
                        dist_delta = self._prev_nearest_dist - curr_dist
                        reward += np.clip(dist_delta / GAME_WIDTH * aa.scale, *aa.clip)
                self._prev_nearest_dist = curr_dist

            bs = rc.shaping.baseward_speed
            if bs.enabled:
                curr_baseward = self._best_baseward_speed()
                if self._prev_best_baseward is not None and curr_baseward is not None:
                    baseward_delta = curr_baseward - self._prev_best_baseward
                    reward += np.clip(baseward_delta * bs.scale, *bs.clip)
                self._prev_best_baseward = curr_baseward

            sp = rc.shaping.score_proximity
            if sp.enabled:
                curr_base_dist = self._closest_asteroid_to_base_dist()
                if self._prev_closest_to_base_dist is not None and curr_base_dist is not None:
                    # positive = asteroid got closer to base
                    dist_delta = self._prev_closest_to_base_dist - curr_base_dist
                    reward += np.clip(dist_delta / GAME_WIDTH * sp.scale, *sp.clip)
                self._prev_closest_to_base_dist = curr_base_dist

        self._prev_score_diff = score_diff

        info = {}
        if terminated:
            info["score"] = my_score

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation (reads live Box2D bodies for performance;
    # must stay consistent with gaic_rl.env.observation.build_obs_from_dict)
    # ------------------------------------------------------------------

    def _get_obs(self):
        g = self.game
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        idx = 0

        # Turn fraction
        obs[idx] = g.tick / self.max_ticks
        idx += 1

        # Score difference (normalized)
        my_score = g.players[self.player_id].score
        opp_score = g.players[self.opp_id].score
        obs[idx] = np.clip((my_score - opp_score) / 100.0, -1, 1)
        idx += 1

        # My ship
        ship = g.players[self.player_id].ships[0]
        obs[idx : idx + 4] = self._ship_features(ship)
        idx += 4

        # Opponent ship
        opp_ship = g.players[self.opp_id].ships[0]
        obs[idx : idx + 4] = self._ship_features(opp_ship)
        idx += 4

        # Asteroids (sorted by distance to my ship for consistency)
        my_pos = self._body_pos(ship)
        asteroids_sorted = sorted(
            g.asteroids,
            key=lambda a: math.hypot(
                a.body.position.x * 10 - my_pos[0],
                a.body.position.y * 10 - my_pos[1],
            ),
        )

        for i in range(MAX_ASTEROIDS):
            base = idx + i * 6
            if i < len(asteroids_sorted):
                a = asteroids_sorted[i]
                obs[base] = 1.0  # exists
                obs[base + 1] = a.body.position.x * 10 / GAME_WIDTH * 2 - 1
                obs[base + 2] = a.body.position.y * 10 / GAME_HEIGHT * 2 - 1
                obs[base + 3] = np.clip(a.body.linearVelocity.x * 10 * 0.1 / MAX_VELOCITY, -1, 1)
                obs[base + 4] = np.clip(a.body.linearVelocity.y * 10 * 0.1 / MAX_VELOCITY, -1, 1)
                size_map = {"small": -1.0, "medium": 0.0, "large": 1.0}
                obs[base + 5] = size_map[a.size]

        return obs

    def _ship_features(self, ship):
        """Normalize ship pos/vel relative to game bounds."""
        pos = self._body_pos(ship)
        vel = self._body_vel(ship)
        return np.array(
            [
                pos[0] / GAME_WIDTH * 2 - 1,
                pos[1] / GAME_HEIGHT * 2 - 1,
                np.clip(vel[0] / MAX_VELOCITY, -1, 1),
                np.clip(vel[1] / MAX_VELOCITY, -1, 1),
            ],
            dtype=np.float32,
        )

    def _body_pos(self, ship):
        """Get ship position in game units."""
        return (ship.body.position.x * 10, ship.body.position.y * 10)

    def _body_vel(self, ship):
        """Get ship velocity in game units/tick."""
        return (
            ship.body.linearVelocity.x * 10 * 0.1,
            ship.body.linearVelocity.y * 10 * 0.1,
        )

    # ------------------------------------------------------------------
    # Shaping helpers
    # ------------------------------------------------------------------

    def _nearest_asteroid_dist(self):
        """Distance from our ship to nearest asteroid in game units."""
        g = self.game
        if not g.asteroids:
            return None
        ship = g.players[self.player_id].ships[0]
        sp = ship.body.position
        return min(
            math.hypot((a.body.position.x - sp.x) * PPM, (a.body.position.y - sp.y) * PPM)
            for a in g.asteroids
        )

    def _dist_to_closest_base_asteroid(self):
        """Distance from our ship to the asteroid closest to our base."""
        g = self.game
        if not g.asteroids:
            return None
        base_x = g.players[self.player_id].base_x * PPM
        base_y = GAME_HEIGHT / 2
        # Find asteroid closest to base
        target = min(
            g.asteroids,
            key=lambda a: math.hypot(a.body.position.x * PPM - base_x, a.body.position.y * PPM - base_y),
        )
        # Return distance from ship to that asteroid
        ship = g.players[self.player_id].ships[0]
        sp = ship.body.position
        return math.hypot((target.body.position.x - sp.x) * PPM, (target.body.position.y - sp.y) * PPM)

    def _closest_asteroid_to_base_dist(self):
        """Distance from our base to the nearest asteroid (game units)."""
        g = self.game
        if not g.asteroids:
            return None
        base_x = g.players[self.player_id].base_x * PPM  # game units
        base_y = GAME_HEIGHT / 2
        return min(
            math.hypot(a.body.position.x * PPM - base_x, a.body.position.y * PPM - base_y)
            for a in g.asteroids
        )

    def _best_baseward_speed(self):
        """Best baseward velocity of any asteroid toward our base."""
        g = self.game
        if not g.asteroids:
            return None
        base_x = g.players[self.player_id].base_x  # 0 or GAME_WIDTH
        best = -999.0
        for a in g.asteroids:
            ax = a.body.position.x * PPM
            avx = a.body.linearVelocity.x * PPM * 0.1  # game units/tick
            # baseward speed: positive means moving toward our base
            if base_x == 0:
                baseward = -avx  # moving left = toward base at x=0
            else:
                baseward = avx   # moving right = toward base at x=1280
            best = max(best, baseward)
        return best

    # ------------------------------------------------------------------
    # Spawn helpers
    # ------------------------------------------------------------------

    def _teleport_behind_asteroid(self):
        """Place our ship behind the nearest asteroid (opposite side from our base)."""
        g = self.game
        ship = g.players[self.player_id].ships[0]
        base_x = g.players[self.player_id].base_x  # 0 for p0, GAME_WIDTH/PPM for p1

        if not g.asteroids:
            return

        # Find nearest asteroid to base (easiest to score)
        base_pos = b2Vec2(base_x / PPM, g.height / 2)
        nearest = min(g.asteroids, key=lambda a: (a.body.position - base_pos).length)

        # Place ship on the far side of asteroid from base (push range)
        ast_pos = nearest.body.position
        direction = ast_pos - base_pos
        if direction.length > 0:
            direction.Normalize()
        else:
            direction = b2Vec2(1, 0)

        # Position at push distance behind the asteroid
        offset = (SHIP_RADIUS_UNITS + PUSH_RADIUS_UNITS * 0.3) / PPM
        new_pos = ast_pos + direction * offset
        ship.body.position = new_pos
        ship.body.linearVelocity = b2Vec2(0, 0)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _make_action(self, player_id, ax, ay, push):
        return {
            "commands": [
                {
                    "ship_id": 0,
                    "acceleration": {"x": ax, "y": ay},
                    "push": push,
                }
            ]
        }

    def _get_opponent_action(self):
        if self.opponent == "random":
            ax = self.np_random.uniform(-MAX_ACCELERATION, MAX_ACCELERATION)
            ay = self.np_random.uniform(-MAX_ACCELERATION, MAX_ACCELERATION)
            push = bool(self.np_random.random() > 0.5)
            return self._make_action(self.opp_id, float(ax), float(ay), push)
        elif self.opponent == "idle":
            return self._make_action(self.opp_id, 0, 0, False)
        else:
            raise ValueError(f"Unknown opponent: {self.opponent}")
