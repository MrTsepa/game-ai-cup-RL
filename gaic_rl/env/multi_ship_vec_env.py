"""Custom VecEnv that maps N games × K ships to N*K virtual environments.

Each game step collects actions from all K ships, steps the game once,
and returns per-ship observations and shared team rewards. This avoids
the cycling pattern where 2/3 of steps have zero reward.

Games are distributed across worker subprocesses for true parallel execution.
"""

import multiprocessing as mp
import os
import numpy as np
from stable_baselines3.common.vec_env import VecEnv


def _create_env(env_kwargs):
    """Create a SpaceMinersEnv from a kwargs dict (picklable)."""
    from gaic_rl.env.space_miners_env import SpaceMinersEnv
    return SpaceMinersEnv(**env_kwargs)


def _worker(pipe, n_games, env_kwargs, num_ships):
    """Worker process: creates and owns its chunk of games."""
    from gaic_rl.env.space_miners_env import SpaceMinersEnv
    games = [SpaceMinersEnv(**env_kwargs) for _ in range(n_games)]

    while True:
        try:
            cmd, data = pipe.recv()
        except (EOFError, OSError):
            break

        if cmd == "reset":
            results = []
            for game in games:
                game.reset()
                obs = np.array([game._get_obs(s) for s in range(num_ships)])
                results.append(obs)
            pipe.send(results)

        elif cmd == "step":
            actions = data  # list of (n_games) lists of (num_ships) arrays
            results = []
            for game_idx, game in enumerate(games):
                ship_actions = []
                pt = game.push_threshold
                for ship_idx in range(num_ships):
                    a = actions[game_idx][ship_idx]
                    ax = float(np.clip(a[0], -1, 1)) * 5.0
                    ay = float(np.clip(a[1], -1, 1)) * 5.0
                    push = bool(a[2] > pt)
                    ship_actions.append((ax, ay, push))

                my_action = game._make_multi_action(game.player_id, ship_actions)
                opp_action = game._get_opponent_action()
                actions_list = [None, None]
                actions_list[game.player_id] = my_action
                actions_list[game.opp_id] = opp_action
                game.game.update(actions_list)

                terminated = game.game.is_game_over()
                reward = game._compute_reward(terminated)

                ship_obs = np.array([game._get_obs(s) for s in range(num_ships)])

                term_info = None
                reset_obs = None
                if terminated:
                    my = game.game.players[game.player_id].score
                    opp = game.game.players[game.opp_id].score
                    term_info = (my, opp)
                    game.reset()
                    reset_obs = np.array([game._get_obs(s) for s in range(num_ships)])

                results.append((ship_obs, reward, terminated, term_info, reset_obs))
            pipe.send(results)

        elif cmd == "close":
            pipe.close()
            break


class MultiShipVecEnv(VecEnv):
    """VecEnv where each game contributes num_ships virtual environments.

    SB3 sees n_games * num_ships independent envs, each with 1000-step episodes.
    Internally, actions are grouped by game and all ships step simultaneously.
    Games are distributed across worker subprocesses for true parallelism.

    Args:
        env_fns: List of callables that create SpaceMinersEnv instances.
                 Used only to probe obs/action space if env_kwargs not given.
        num_ships: Number of ships per team.
        n_workers: Number of subprocess workers (default: cpu_count).
        env_kwargs: Dict of kwargs for SpaceMinersEnv (picklable, used by workers).
                    If None, falls back to single-process mode using env_fns.
    """

    def __init__(self, env_fns, num_ships=3, n_workers=None, env_kwargs=None):
        self.num_ships = num_ships
        self.n_games = len(env_fns)
        n_envs = self.n_games * num_ships

        # Probe obs/action space
        probe = env_fns[0]()
        obs_space = probe.observation_space
        act_space = probe.action_space
        del probe

        super().__init__(n_envs, obs_space, act_space)

        self._use_subproc = env_kwargs is not None
        self._n_workers = n_workers or min(self.n_games, os.cpu_count() or 4)

        if self._use_subproc:
            self._init_subproc(env_kwargs)
        else:
            # Fallback: single-process (for tests, small runs, non-picklable envs)
            from gaic_rl.env.space_miners_env import SpaceMinersEnv
            self.games: list[SpaceMinersEnv] = [fn() for fn in env_fns]

        # Storage
        self._actions = np.zeros((n_envs, act_space.shape[0]), dtype=np.float32)
        self._obs = np.zeros((n_envs, obs_space.shape[0]), dtype=np.float32)
        self._dones = np.zeros(n_envs, dtype=bool)
        self._ep_rewards = np.zeros(n_envs, dtype=np.float32)
        self._ep_lengths = np.zeros(n_envs, dtype=np.int32)

    def _init_subproc(self, env_kwargs):
        """Spawn worker subprocesses."""
        chunk_size = self.n_games // self._n_workers
        remainder = self.n_games % self._n_workers

        self._pipes = []
        self._workers = []
        self._worker_game_counts = []

        ctx = mp.get_context("forkserver")
        for i in range(self._n_workers):
            n = chunk_size + (1 if i < remainder else 0)
            self._worker_game_counts.append(n)
            parent_pipe, child_pipe = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child_pipe, n, env_kwargs, self.num_ships), daemon=True)
            p.start()
            child_pipe.close()
            self._pipes.append(parent_pipe)
            self._workers.append(p)

    def reset(self):
        if self._use_subproc:
            return self._reset_subproc()
        return self._reset_local()

    def _reset_local(self):
        for game_idx, game in enumerate(self.games):
            game.reset()
            for ship_idx in range(self.num_ships):
                env_idx = game_idx * self.num_ships + ship_idx
                self._obs[env_idx] = game._get_obs(ship_idx)
        self._dones[:] = False
        self._ep_rewards[:] = 0
        self._ep_lengths[:] = 0
        return self._obs.copy()

    def _reset_subproc(self):
        for pipe in self._pipes:
            pipe.send(("reset", None))

        env_idx = 0
        for pipe, n_games in zip(self._pipes, self._worker_game_counts):
            results = pipe.recv()
            for game_obs in results:
                for ship_idx in range(self.num_ships):
                    self._obs[env_idx] = game_obs[ship_idx]
                    env_idx += 1

        self._dones[:] = False
        self._ep_rewards[:] = 0
        self._ep_lengths[:] = 0
        return self._obs.copy()

    def step_async(self, actions):
        self._actions[:] = actions

    def step_wait(self):
        if self._use_subproc:
            return self._step_subproc()
        return self._step_local()

    def _step_local(self):
        obs = np.zeros_like(self._obs)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]

        for game_idx, game in enumerate(self.games):
            base = game_idx * self.num_ships
            ship_actions = []
            pt = game.push_threshold
            for ship_idx in range(self.num_ships):
                a = self._actions[base + ship_idx]
                ax = float(np.clip(a[0], -1, 1)) * 5.0
                ay = float(np.clip(a[1], -1, 1)) * 5.0
                push = bool(a[2] > pt)
                ship_actions.append((ax, ay, push))

            my_action = game._make_multi_action(game.player_id, ship_actions)
            opp_action = game._get_opponent_action()
            actions_list = [None, None]
            actions_list[game.player_id] = my_action
            actions_list[game.opp_id] = opp_action
            game.game.update(actions_list)

            terminated = game.game.is_game_over()
            reward = game._compute_reward(terminated)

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

    def _step_subproc(self):
        obs = np.zeros_like(self._obs)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]

        # Send actions to workers
        env_idx = 0
        for pipe, n_games in zip(self._pipes, self._worker_game_counts):
            worker_actions = []
            for g in range(n_games):
                game_acts = []
                for s in range(self.num_ships):
                    game_acts.append(self._actions[env_idx])
                    env_idx += 1
                worker_actions.append(game_acts)
            pipe.send(("step", worker_actions))

        # Collect results
        env_idx = 0
        for pipe, n_games in zip(self._pipes, self._worker_game_counts):
            results = pipe.recv()
            for ship_obs, reward, terminated, term_info, reset_obs in results:
                for ship_idx in range(self.num_ships):
                    eidx = env_idx + ship_idx
                    obs[eidx] = ship_obs[ship_idx]
                    rewards[eidx] = reward
                    dones[eidx] = terminated
                    self._ep_rewards[eidx] += reward
                    self._ep_lengths[eidx] += 1

                    if terminated:
                        my, opp = term_info
                        infos[eidx] = {
                            "score": my,
                            "opp_score": opp,
                            "score_margin": my - opp,
                            "terminal_observation": obs[eidx].copy(),
                            "episode": {
                                "r": self._ep_rewards[eidx],
                                "l": self._ep_lengths[eidx],
                            },
                        }

                if reset_obs is not None:
                    for ship_idx in range(self.num_ships):
                        eidx = env_idx + ship_idx
                        obs[eidx] = reset_obs[ship_idx]
                        self._ep_rewards[eidx] = 0
                        self._ep_lengths[eidx] = 0

                env_idx += self.num_ships

        self._obs[:] = obs
        self._dones[:] = dones
        return obs.copy(), rewards, dones, infos

    def close(self):
        if self._use_subproc:
            for pipe in self._pipes:
                try:
                    pipe.send(("close", None))
                    pipe.close()
                except (BrokenPipeError, OSError):
                    pass
            for w in self._workers:
                w.join(timeout=5)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * (self.num_envs if indices is None else len(indices))

    def get_attr(self, attr_name, indices=None):
        return [None] * (self.num_envs if indices is None else len(indices))

    def set_attr(self, attr_name, value, indices=None):
        pass

    def seed(self, seed=None):
        pass
