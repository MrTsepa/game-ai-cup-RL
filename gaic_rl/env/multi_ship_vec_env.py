"""Custom VecEnv that maps N games × K ships to N*K virtual environments.

Each game step collects actions from all K ships, steps the game once,
and returns per-ship observations and shared team rewards. This avoids
the cycling pattern where 2/3 of steps have zero reward.
"""

import math
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from gaic_rl.env.space_miners_env import SpaceMinersEnv


class MultiShipVecEnv(VecEnv):
    """VecEnv where each game contributes num_ships virtual environments.

    SB3 sees n_games * num_ships independent envs, each with 1000-step episodes.
    Internally, actions are grouped by game and all ships step simultaneously.
    """

    def __init__(self, env_fns, num_ships=3):
        self.num_ships = num_ships
        self.n_games = len(env_fns)
        n_envs = self.n_games * num_ships

        # Create one env per game
        self.games: list[SpaceMinersEnv] = [fn() for fn in env_fns]

        # All games must have same obs/action space
        obs_space = self.games[0].observation_space
        act_space = self.games[0].action_space

        super().__init__(n_envs, obs_space, act_space)

        # Storage for async step
        self._actions = np.zeros((n_envs, act_space.shape[0]), dtype=np.float32)

        # Per-ship observation cache (filled on reset and after each step)
        self._obs = np.zeros((n_envs, obs_space.shape[0]), dtype=np.float32)

        # Track done state for auto-reset
        self._dones = np.zeros(n_envs, dtype=bool)

        # Episode tracking (replaces Monitor wrapper)
        self._ep_rewards = np.zeros(n_envs, dtype=np.float32)
        self._ep_lengths = np.zeros(n_envs, dtype=np.int32)

    def reset(self):
        for game_idx, game in enumerate(self.games):
            game.reset()
            for ship_idx in range(self.num_ships):
                env_idx = game_idx * self.num_ships + ship_idx
                self._obs[env_idx] = game._get_obs(ship_idx)
        self._dones[:] = False
        self._ep_rewards[:] = 0
        self._ep_lengths[:] = 0
        return self._obs.copy()

    def step_async(self, actions):
        self._actions[:] = actions

    def step_wait(self):
        obs = np.zeros_like(self._obs)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]

        for game_idx, game in enumerate(self.games):
            base = game_idx * self.num_ships

            # Collect actions for all ships in this game
            ship_actions = []
            for ship_idx in range(self.num_ships):
                env_idx = base + ship_idx
                a = self._actions[env_idx]
                ax = float(np.clip(a[0], -1, 1)) * 5.0  # MAX_ACCELERATION
                ay = float(np.clip(a[1], -1, 1)) * 5.0
                push = bool(a[2] > 0)
                ship_actions.append((ax, ay, push))

            # Step the game with all ship actions at once
            my_action = game._make_multi_action(game.player_id, ship_actions)
            opp_action = game._get_opponent_action()

            actions_list = [None, None]
            actions_list[game.player_id] = my_action
            actions_list[game.opp_id] = opp_action

            game.game.update(actions_list)

            terminated = game.game.is_game_over()

            # Compute shared team reward
            reward = game._compute_reward(terminated)

            # Build per-ship observations and info
            for ship_idx in range(self.num_ships):
                env_idx = base + ship_idx
                obs[env_idx] = game._get_obs(ship_idx)
                rewards[env_idx] = reward
                dones[env_idx] = terminated
                self._ep_rewards[env_idx] += reward
                self._ep_lengths[env_idx] += 1

                if terminated:
                    my = game.game.players[game.player_id].score
                    opp = game.game.players[game.opp_id].score
                    infos[env_idx] = {
                        "score": my,
                        "opp_score": opp,
                        "score_margin": my - opp,
                        "terminal_observation": obs[env_idx].copy(),
                        "episode": {
                            "r": self._ep_rewards[env_idx],
                            "l": self._ep_lengths[env_idx],
                        },
                    }

            # Auto-reset if done
            if terminated:
                game.reset()
                for ship_idx in range(self.num_ships):
                    env_idx = base + ship_idx
                    obs[env_idx] = game._get_obs(ship_idx)
                    self._ep_rewards[env_idx] = 0
                    self._ep_lengths[env_idx] = 0

        self._obs[:] = obs
        self._dones[:] = dones
        return obs.copy(), rewards, dones, infos

    def close(self):
        pass

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if indices is None:
            indices = range(self.n_games)
        return [getattr(self.games[i // self.num_ships], method_name)(*method_args, **method_kwargs) for i in indices]

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        return [getattr(self.games[i // self.num_ships], attr_name) for i in indices]

    def set_attr(self, attr_name, value, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        for i in indices:
            setattr(self.games[i // self.num_ships], attr_name, value)

    def seed(self, seed=None):
        if seed is not None:
            for i, game in enumerate(self.games):
                game.reset(seed=seed + i)
