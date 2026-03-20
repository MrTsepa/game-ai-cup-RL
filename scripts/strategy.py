#!/usr/bin/env python3
"""RL agent as a GAIC-compatible strategy (stdin/stdout JSON protocol)."""

import json
import sys

import numpy as np
from stable_baselines3 import PPO

from gaic_rl.env.observation import build_obs_from_dict, obs_dim
from gaic_rl.game.space_miners import MAX_ACCELERATION


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "runs/best_3v3_v1/model"
    model = PPO.load(model_path)

    # Read initial config
    init_line = input()
    init_config = json.loads(init_line)
    player_id = init_config["player_index"]
    num_ships = 3

    print("READY", flush=True)

    max_ticks = 1000

    while True:
        try:
            line = input()
        except EOFError:
            break

        state = json.loads(line)

        # Build per-ship observations and predict actions
        commands = []
        my_ships = state["player"]["ships"]

        # Remap state to the format build_obs_from_dict expects
        # (it expects state["players"][player_id] format)
        obs_state = {
            "tick": state["turn"],
            "players": [None, None],
            "asteroids": state["asteroids"],
        }
        obs_state["players"][player_id] = state["player"]
        obs_state["players"][1 - player_id] = state["opponent"]

        for ship_idx in range(min(len(my_ships), num_ships)):
            obs = build_obs_from_dict(
                obs_state, player_id, max_ticks,
                ship_idx=ship_idx, num_ships=num_ships,
            )
            if obs is None:
                continue

            action, _ = model.predict(obs, deterministic=True)

            ax = float(np.clip(action[0], -1, 1)) * MAX_ACCELERATION
            ay = float(np.clip(action[1], -1, 1)) * MAX_ACCELERATION
            push = bool(action[2] > 0)

            commands.append({
                "ship_id": my_ships[ship_idx]["id"],
                "acceleration": {"x": round(ax, 4), "y": round(ay, 4)},
                "push": push,
            })

        output = json.dumps({"commands": commands})
        print(output, flush=True)


if __name__ == "__main__":
    main()
