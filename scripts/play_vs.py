"""Run two trained models against each other and save a replay."""

import json
import logging
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from gaic_rl.env.observation import build_obs_from_dict
from gaic_rl.game.space_miners import (
    SpaceMinersHardGameState,
    MAX_ACCELERATION,
    GAME_WIDTH,
    GAME_HEIGHT,
)
from gaic_rl.utils import round_floats


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pit two models against each other")
    parser.add_argument("--model0", required=True, help="Player 0 model (path or run name)")
    parser.add_argument("--model1", required=True, help="Player 1 model (path or run name)")
    parser.add_argument("--max-ticks", type=int, default=250)
    parser.add_argument("--num-ships", type=int, default=3)
    parser.add_argument("--obs-mode", default="enriched")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-threshold", type=float, default=0.5)
    parser.add_argument("--replay", default="replays/model_vs_model.replay")
    args = parser.parse_args()

    def load_model(name):
        p = Path(f"runs/{name}/model.zip")
        if p.exists():
            return PPO.load(str(p))
        return PPO.load(name)

    model0 = load_model(args.model0)
    model1 = load_model(args.model1)

    logger = logging.getLogger("game")
    logger.setLevel(logging.ERROR)

    rng = np.random.default_rng(args.seed)
    game = SpaceMinersHardGameState(
        game_options={
            "preset": "Round 1",
            "max_ticks": args.max_ticks,
            "seed": int(rng.integers(0, 2**31)),
            "p0_ships": args.num_ships,
            "p1_ships": args.num_ships,
        },
        logger=logger,
    )

    initial_state = game.to_dict()

    def get_actions(model, player_id, game, num_ships, obs_mode, max_ticks, push_threshold):
        actions = []
        for ship_idx in range(num_ships):
            state_dict = game.to_dict()
            obs = build_obs_from_dict(
                state_dict, player_id, max_ticks,
                ship_idx=ship_idx, num_ships=num_ships, obs_mode=obs_mode,
            )
            action, _ = model.predict(obs, deterministic=True)
            ax = float(np.clip(action[0], -1, 1)) * MAX_ACCELERATION
            ay = float(np.clip(action[1], -1, 1)) * MAX_ACCELERATION
            push = bool(action[2] > push_threshold)
            actions.append((ax, ay, push))
        return actions

    while not game.is_game_over():
        a0 = get_actions(model0, 0, game, args.num_ships, args.obs_mode, args.max_ticks, args.push_threshold)
        a1 = get_actions(model1, 1, game, args.num_ships, args.obs_mode, args.max_ticks, args.push_threshold)

        def make_action(ship_actions):
            commands = []
            for i, (ax, ay, push) in enumerate(ship_actions):
                commands.append({"ship_id": i, "acceleration": {"x": ax, "y": ay}, "push": push})
            return {"commands": commands}

        game.update([make_action(a0), make_action(a1)])

    s0 = game.players[0].score
    s1 = game.players[1].score
    winner = game.get_winner_index()
    print(f"Game over: P0({args.model0})={s0}, P1({args.model1})={s1}, winner=P{winner}")

    replay = {
        "gameName": "space_miners_hard",
        "initialState": initial_state,
        "replayData": game.replay_data,
        "winnerIndex": winner,
        "timeInfo": {"gameDuration": 0, "ticks": game.tick},
    }
    replay = round_floats(replay, decimals=6)

    Path(args.replay).parent.mkdir(parents=True, exist_ok=True)
    with open(args.replay, "w") as f:
        json.dump(replay, f)
    print(f"Replay saved to {args.replay}")


if __name__ == "__main__":
    main()
