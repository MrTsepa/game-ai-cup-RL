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
from gaic_rl.env.observation import MAX_ASTEROIDS, obs_dim, build_obs_from_dict
from gaic_rl.training.config import RewardConfig
from Box2D import b2Vec2


class SpaceMinersEnv(gym.Env):
    """
    Multi-ship Space Miners environment with per-ship cycling.

    With num_ships=3, the env cycles through ships on each step():
      step(action_ship0) → obs for ship 1, reward=0
      step(action_ship1) → obs for ship 2, reward=0
      step(action_ship2) → game steps, obs for ship 0, reward=full

    This gives 3x training data per game tick with a shared policy.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        opponent: str | dict = "random",
        max_ticks: int = 1000,
        num_ships: int = 1,
        obs_mode: str = "default",
        player_id: int = 0,
        render_mode: Optional[str] = None,
        reward_config: RewardConfig | None = None,
        spawn_behind_asteroid: bool = False,
        push_threshold: float = 0.0,
        random_asteroid_velocity: float = 0.0,
        random_ship_positions: bool = False,
        random_side: bool = False,
    ):
        super().__init__()
        self.player_id = player_id
        self.opp_id = 1 - player_id
        self.max_ticks = max_ticks
        self.num_ships = num_ships
        self.obs_mode = obs_mode
        self.opponent_config = opponent  # str or dict
        self.opponent = opponent if isinstance(opponent, str) else None  # resolved per episode
        self.render_mode = render_mode
        self.reward_config = reward_config or RewardConfig()
        self.spawn_behind_asteroid = spawn_behind_asteroid
        self.push_threshold = push_threshold
        self.random_asteroid_velocity = random_asteroid_velocity
        self.random_ship_positions = random_ship_positions
        self.random_side = random_side

        # Parse opponent mix
        if isinstance(opponent, dict):
            self._opp_names = list(opponent.keys())
            self._opp_weights = [opponent[k] for k in self._opp_names]
        else:
            self._opp_names = [opponent]
            self._opp_weights = [1.0]

        # Pre-create C++ opponents (shared lib or subprocess)
        self._cpp_opponents = {}
        self._sub_opponents = {}
        from gaic_rl.opponents import CppOpponent, SubprocessOpponent
        for name in self._opp_names:
            if name.startswith("cpp:"):
                cpp_name = name.split(":")[1]
                if cpp_name not in self._cpp_opponents:
                    self._cpp_opponents[cpp_name] = CppOpponent(cpp_name)
            elif name.startswith("sub:"):
                sub_name = name.split(":")[1]
                if sub_name not in self._sub_opponents:
                    self._sub_opponents[sub_name] = SubprocessOpponent(sub_name)

        self._obs_dim = obs_dim(num_ships, obs_mode)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._obs_dim,), dtype=np.float32
        )

        # ax, ay, push — all in [-1, 1], per ship
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self._logger = logging.getLogger("SpaceMinersEnv")
        self._logger.setLevel(logging.ERROR)
        self.game: Optional[SpaceMinersHardGameState] = None
        self._prev_score_diff = 0.0

        # Multi-ship cycling state
        self._current_ship = 0
        self._pending_actions: list = [None] * num_ships

        # Per-ship shaping baselines
        self._prev_nearest_dist: list = [None] * num_ships
        self._prev_best_baseward: list = [None] * num_ships
        self._prev_closest_to_base_dist: list = [None] * num_ships

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Pick opponent for this episode
        self.opponent = self.np_random.choice(self._opp_names, p=self._opp_weights)
        if self.random_side:
            self.player_id = int(self.np_random.integers(0, 2))
            self.opp_id = 1 - self.player_id
        game_seed = self.np_random.integers(0, 2**31)
        self.game = SpaceMinersHardGameState(
            game_options={
                "preset": "Round 1",
                "max_ticks": self.max_ticks,
                "seed": int(game_seed),
                "p0_ships": self.num_ships,
                "p1_ships": self.num_ships,
            },
            logger=self._logger,
        )
        self._prev_score_diff = 0.0
        self._current_ship = 0
        self._pending_actions = [None] * self.num_ships

        if self.opponent.startswith("cpp:"):
            cpp_name = self.opponent.split(":")[1]
            self._cpp_opponents[cpp_name].init(self.opp_id, GAME_WIDTH, GAME_HEIGHT)
            self._cpp_opponents[cpp_name].reset()
        elif self.opponent.startswith("sub:"):
            sub_name = self.opponent.split(":")[1]
            self._sub_opponents[sub_name].reset()
            self._sub_opponents[sub_name].init(self.opp_id, GAME_WIDTH, GAME_HEIGHT)

        if self.random_asteroid_velocity > 0:
            self._randomize_asteroid_velocities()

        if self.random_ship_positions:
            self._randomize_ship_positions()

        if self.spawn_behind_asteroid:
            for i in range(self.num_ships):
                self._teleport_behind_asteroid(i)

        obs = self._get_obs(0)

        # Initialize per-ship shaping baselines
        for i in range(self.num_ships):
            self._prev_nearest_dist[i] = self._nearest_asteroid_dist(i)
            self._prev_best_baseward[i] = self._best_baseward_speed()
            self._prev_closest_to_base_dist[i] = self._closest_asteroid_to_base_dist()

        return obs, {}

    def step(self, action):
        ax = float(np.clip(action[0], -1, 1)) * MAX_ACCELERATION
        ay = float(np.clip(action[1], -1, 1)) * MAX_ACCELERATION
        push = bool(action[2] > self.push_threshold)

        # Store action for current ship
        self._pending_actions[self._current_ship] = (ax, ay, push)
        self._current_ship += 1

        game_stepped = False
        if self._current_ship >= self.num_ships:
            # All ships have acted — step the game
            my_action = self._make_multi_action(self.player_id, self._pending_actions)
            opp_action = self._get_opponent_action()

            actions = [None, None]
            actions[self.player_id] = my_action
            actions[self.opp_id] = opp_action

            self.game.update(actions)
            self._current_ship = 0
            self._pending_actions = [None] * self.num_ships
            game_stepped = True

        terminated = self.game.is_game_over() if game_stepped else False
        obs = self._get_obs(self._current_ship)

        # Reward — only computed when game actually steps
        reward = 0.0
        if game_stepped:
            reward = self._compute_reward(terminated)

        info = {}
        if terminated:
            my = self.game.players[self.player_id].score
            opp = self.game.players[self.opp_id].score
            info["score"] = my
            info["opp_score"] = opp
            info["score_margin"] = my - opp

        return obs, reward, terminated, False, info

    def _compute_reward(self, terminated):
        """Compute reward after a game step. Includes scoring + shaping for all ships."""
        my_score = self.game.players[self.player_id].score
        opp_score = self.game.players[self.opp_id].score
        score_diff = my_score - opp_score

        rc = self.reward_config
        reward = 0.0

        # Scoring reward
        score_delta = score_diff - self._prev_score_diff
        if score_delta != 0:
            reward += score_delta * rc.score_weight

        if terminated:
            if my_score > opp_score:
                reward += rc.win_bonus
            elif my_score < opp_score:
                reward -= rc.lose_penalty

        # Shaping rewards — summed across all ships
        if not terminated:
            for i in range(self.num_ships):
                reward += self._compute_ship_shaping(i)

        self._prev_score_diff = score_diff
        return reward

    def _compute_ship_shaping(self, ship_idx):
        """Compute shaping reward for a single ship."""
        rc = self.reward_config
        reward = 0.0

        aa = rc.shaping.approach_asteroid
        if aa.enabled:
            curr_dist = self._nearest_asteroid_dist(ship_idx)
            prev_dist = self._prev_nearest_dist[ship_idx]
            if prev_dist is not None and curr_dist is not None:
                push_range = PUSH_RADIUS_UNITS + SHIP_RADIUS_UNITS + aa.push_range_padding
                if curr_dist > push_range:
                    dist_delta = prev_dist - curr_dist
                    reward += np.clip(dist_delta / GAME_WIDTH * aa.scale, *aa.clip)
            self._prev_nearest_dist[ship_idx] = curr_dist

        bs = rc.shaping.baseward_speed
        if bs.enabled:
            curr_baseward = self._best_baseward_speed()
            prev_baseward = self._prev_best_baseward[ship_idx]
            if prev_baseward is not None and curr_baseward is not None:
                baseward_delta = curr_baseward - prev_baseward
                reward += np.clip(baseward_delta * bs.scale, *bs.clip)
            self._prev_best_baseward[ship_idx] = curr_baseward

        sp = rc.shaping.score_proximity
        if sp.enabled:
            curr_base_dist = self._closest_asteroid_to_base_dist()
            prev_base_dist = self._prev_closest_to_base_dist[ship_idx]
            if prev_base_dist is not None and curr_base_dist is not None:
                dist_delta = prev_base_dist - curr_base_dist
                reward += np.clip(dist_delta / GAME_WIDTH * sp.scale, *sp.clip)
            self._prev_closest_to_base_dist[ship_idx] = curr_base_dist

        return reward

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self, ship_idx):
        if self.obs_mode != "default":
            # Use dict-based builder for enriched/ego modes
            state_dict = self.game.to_dict()
            return build_obs_from_dict(
                state_dict, self.player_id, self.max_ticks,
                ship_idx=ship_idx, num_ships=self.num_ships, obs_mode=self.obs_mode,
            )

        # Fast Box2D path for default mode
        g = self.game
        obs = np.zeros(self._obs_dim, dtype=np.float32)
        idx = 0

        obs[idx] = g.tick / self.max_ticks; idx += 1

        my_score = g.players[self.player_id].score
        opp_score = g.players[self.opp_id].score
        obs[idx] = np.clip((my_score - opp_score) / 100.0, -1, 1); idx += 1

        ship = g.players[self.player_id].ships[ship_idx]
        my_pos = self._body_pos(ship)
        obs[idx:idx+4] = self._ship_features(ship); idx += 4

        friendly = [s for i, s in enumerate(g.players[self.player_id].ships) if i != ship_idx]
        friendly.sort(key=lambda s: math.hypot(s.body.position.x*10 - my_pos[0], s.body.position.y*10 - my_pos[1]))
        for i in range(self.num_ships - 1):
            if i < len(friendly):
                obs[idx:idx+4] = self._ship_features(friendly[i])
            idx += 4

        opp_ships = sorted(g.players[self.opp_id].ships, key=lambda s: math.hypot(s.body.position.x*10 - my_pos[0], s.body.position.y*10 - my_pos[1]))
        for i in range(self.num_ships):
            if i < len(opp_ships):
                obs[idx:idx+4] = self._ship_features(opp_ships[i])
            idx += 4

        asteroids_sorted = sorted(g.asteroids, key=lambda a: math.hypot(a.body.position.x*10 - my_pos[0], a.body.position.y*10 - my_pos[1]))
        for i in range(MAX_ASTEROIDS):
            base = idx + i * 6
            if i < len(asteroids_sorted):
                a = asteroids_sorted[i]
                obs[base] = 1.0
                obs[base+1] = a.body.position.x * 10 / GAME_WIDTH * 2 - 1
                obs[base+2] = a.body.position.y * 10 / GAME_HEIGHT * 2 - 1
                obs[base+3] = np.clip(a.body.linearVelocity.x * 10 * 0.1 / MAX_VELOCITY, -1, 1)
                obs[base+4] = np.clip(a.body.linearVelocity.y * 10 * 0.1 / MAX_VELOCITY, -1, 1)
                obs[base+5] = {"small": -1.0, "medium": 0.0, "large": 1.0}[a.size]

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

    def _nearest_asteroid_dist(self, ship_idx=0):
        """Distance from a ship to nearest asteroid in game units."""
        g = self.game
        if not g.asteroids:
            return None
        ship = g.players[self.player_id].ships[ship_idx]
        sp = ship.body.position
        return min(
            math.hypot((a.body.position.x - sp.x) * PPM, (a.body.position.y - sp.y) * PPM)
            for a in g.asteroids
        )

    def _closest_asteroid_to_base_dist(self):
        """Distance from our base to the nearest asteroid (game units)."""
        g = self.game
        if not g.asteroids:
            return None
        base_x = g.players[self.player_id].base_x * PPM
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
        base_x = g.players[self.player_id].base_x
        best = -999.0
        for a in g.asteroids:
            avx = a.body.linearVelocity.x * PPM * 0.1
            if base_x == 0:
                baseward = -avx
            else:
                baseward = avx
            best = max(best, baseward)
        return best

    # ------------------------------------------------------------------
    # Spawn helpers
    # ------------------------------------------------------------------

    def _randomize_ship_positions(self):
        """Place ships at random positions on their own half of the field."""
        g = self.game
        margin = SHIP_RADIUS_UNITS / PPM + 1  # stay away from walls
        for player in g.players:
            # Player 0: left half, Player 1: right half
            if player.id == 0:
                x_lo, x_hi = margin, g.width / 2 - margin
            else:
                x_lo, x_hi = g.width / 2 + margin, g.width - margin
            y_lo, y_hi = margin, g.height - margin

            for ship in player.ships:
                x = self.np_random.uniform(x_lo, x_hi)
                y = self.np_random.uniform(y_lo, y_hi)
                ship.body.position = (x, y)
                ship.body.linearVelocity = (0, 0)

    def _randomize_asteroid_velocities(self):
        """Give each asteroid a random initial velocity (Gaussian, clamped to MAX_VELOCITY).

        random_asteroid_velocity is std in game units/tick. Convert to Box2D units
        by dividing by (PPM * 0.1) since game velocity = box2d_vel * PPM * 0.1.
        """
        scale = self.random_asteroid_velocity / (PPM * 0.1)
        for a in self.game.asteroids:
            vx = self.np_random.normal(0, scale)
            vy = self.np_random.normal(0, scale)
            a.body.linearVelocity = (vx, vy)

    def _teleport_behind_asteroid(self, ship_idx=0):
        """Place a ship behind the nearest asteroid (opposite side from our base)."""
        g = self.game
        ship = g.players[self.player_id].ships[ship_idx]
        base_x = g.players[self.player_id].base_x

        if not g.asteroids:
            return

        base_pos = b2Vec2(base_x / PPM, g.height / 2)
        nearest = min(g.asteroids, key=lambda a: (a.body.position - base_pos).length)

        ast_pos = nearest.body.position
        direction = ast_pos - base_pos
        if direction.length > 0:
            direction.Normalize()
        else:
            direction = b2Vec2(1, 0)

        offset = (SHIP_RADIUS_UNITS + PUSH_RADIUS_UNITS * 0.3) / PPM
        new_pos = ast_pos + direction * offset
        ship.body.position = new_pos
        ship.body.linearVelocity = b2Vec2(0, 0)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _make_multi_action(self, player_id, ship_actions):
        """Build action dict with commands for all ships."""
        commands = []
        for i, (ax, ay, push) in enumerate(ship_actions):
            commands.append({
                "ship_id": i,
                "acceleration": {"x": ax, "y": ay},
                "push": push,
            })
        return {"commands": commands}

    def _get_opponent_action(self):
        if self.opponent == "random":
            commands = []
            for i in range(self.num_ships):
                ax = self.np_random.uniform(-MAX_ACCELERATION, MAX_ACCELERATION)
                ay = self.np_random.uniform(-MAX_ACCELERATION, MAX_ACCELERATION)
                push = bool(self.np_random.random() > 0.5)
                commands.append({
                    "ship_id": i,
                    "acceleration": {"x": float(ax), "y": float(ay)},
                    "push": push,
                })
            return {"commands": commands}
        elif self.opponent == "idle":
            commands = [
                {"ship_id": i, "acceleration": {"x": 0, "y": 0}, "push": False}
                for i in range(self.num_ships)
            ]
            return {"commands": commands}
        elif self.opponent == "collector":
            return self._collector_action()
        elif self.opponent.startswith("cpp:"):
            return self._cpp_opponent_action()
        elif self.opponent.startswith("sub:"):
            return self._sub_opponent_action()
        else:
            raise ValueError(f"Unknown opponent: {self.opponent}")

    def _cpp_opponent_action(self):
        """Get action from C++ strategy opponent."""
        state = self.game.to_dict()
        cpp_state = {
            "player": state["players"][self.opp_id],
            "opponent": state["players"][self.player_id],
            "asteroids": state["asteroids"],
            "tick": state["tick"],
        }
        cpp_name = self.opponent.split(":")[1]
        return self._cpp_opponents[cpp_name].get_action(cpp_state)

    def _sub_opponent_action(self):
        """Get action from subprocess strategy opponent."""
        state = self.game.to_dict()
        sub_state = {
            "player": state["players"][self.opp_id],
            "opponent": state["players"][self.player_id],
            "asteroids": state["asteroids"],
            "tick": state["tick"],
        }
        sub_name = self.opponent.split(":")[1]
        return self._sub_opponents[sub_name].get_action(sub_state)

    def _collector_action(self):
        """Greedy collector bot: navigate to nearest asteroid, push toward base."""
        g = self.game
        opp = g.players[self.opp_id]
        base_x = opp.base_x * PPM  # opponent's base in game units
        base_y = GAME_HEIGHT / 2
        commands = []

        for ship in opp.ships:
            sx = ship.body.position.x * PPM
            sy = ship.body.position.y * PPM

            if not g.asteroids:
                commands.append({"ship_id": ship.id, "acceleration": {"x": 0, "y": 0}, "push": False})
                continue

            # Find closest asteroid
            closest = min(g.asteroids, key=lambda a: math.hypot(
                a.body.position.x * PPM - sx, a.body.position.y * PPM - sy))
            ax_pos = closest.body.position.x * PPM
            ay_pos = closest.body.position.y * PPM
            dist = math.hypot(ax_pos - sx, ay_pos - sy)

            if dist < PUSH_RADIUS_UNITS + SHIP_RADIUS_UNITS:
                # In push range: position behind asteroid (opposite side from base) and push
                vec_x = base_x - ax_pos
                vec_y = base_y - ay_pos
                mag = math.hypot(vec_x, vec_y) or 1.0
                # Target: slightly behind asteroid relative to base
                target_x = ax_pos - vec_x / mag * 20
                target_y = ay_pos - vec_y / mag * 20
                acc_x = (target_x - sx)
                acc_y = (target_y - sy)
                mag = math.hypot(acc_x, acc_y) or 1.0
                acc_x = acc_x / mag * MAX_ACCELERATION
                acc_y = acc_y / mag * MAX_ACCELERATION
                push = True
            else:
                # Navigate toward asteroid
                acc_x = (ax_pos - sx)
                acc_y = (ay_pos - sy)
                mag = math.hypot(acc_x, acc_y) or 1.0
                acc_x = acc_x / mag * MAX_ACCELERATION
                acc_y = acc_y / mag * MAX_ACCELERATION
                push = False

            commands.append({
                "ship_id": ship.id,
                "acceleration": {"x": float(acc_x), "y": float(acc_y)},
                "push": push,
            })

        return {"commands": commands}
