"""Run a game with a trained PPO agent and save a replay."""

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO
from gaic_rl.env import SpaceMinersEnv
from gaic_rl.utils import round_floats


def main():
    parser = argparse.ArgumentParser(description="Run a trained agent and save replay")
    parser.add_argument("--model", default="ppo_space_miners.zip", help="Model .zip path, or run name (loads runs/<name>/model.zip)")
    parser.add_argument("--opponent", default="idle", choices=["idle", "random", "collector"])
    parser.add_argument("--max-ticks", type=int, default=500)
    parser.add_argument("--replay", default="replays/rl_agent.replay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of deterministic")
    parser.add_argument("--spawn-behind", action="store_true", help="Spawn ship behind nearest asteroid")
    parser.add_argument("--num-ships", type=int, default=1, help="Ships per player")
    parser.add_argument("--obs-mode", default="default", choices=["default", "enriched", "ego"])
    parser.add_argument("--push-threshold", type=float, default=0.0)
    parser.add_argument("--random-asteroid-velocity", type=float, default=0.0)
    parser.add_argument("--random-ship-positions", action="store_true")
    args = parser.parse_args()

    model_path = args.model
    # Support run names: play.py --model spawn_behind -> runs/spawn_behind/model.zip
    run_model = Path(f"runs/{model_path}/model.zip")
    if run_model.exists():
        model_path = str(run_model)
    model = PPO.load(model_path)
    env = SpaceMinersEnv(
        opponent=args.opponent, max_ticks=args.max_ticks, num_ships=args.num_ships,
        obs_mode=args.obs_mode, spawn_behind_asteroid=args.spawn_behind,
        push_threshold=args.push_threshold, random_asteroid_velocity=args.random_asteroid_velocity,
        random_ship_positions=args.random_ship_positions,
    )
    obs, _ = env.reset(seed=args.seed)

    initial_state = env.game.to_dict()

    total_reward = 0
    while True:
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    my = env.game.players[env.player_id].score
    opp = env.game.players[env.opp_id].score
    winner = env.game.get_winner_index()
    print(f"Game over: player={my}, opponent={opp}, reward={total_reward:.2f}, winner=P{winner}")

    # Save replay
    replay = {
        "gameName": "space_miners_hard",
        "initialState": initial_state,
        "replayData": env.game.replay_data,
        "winnerIndex": winner,
        "timeInfo": {"gameDuration": 0, "ticks": env.game.tick},
    }
    replay = round_floats(replay, decimals=6)

    Path(args.replay).parent.mkdir(parents=True, exist_ok=True)
    with open(args.replay, "w") as f:
        json.dump(replay, f)
    print(f"Replay saved to {args.replay}")
    print(f"Visualize with: uv run python -m scripts.visualize {args.replay}")


if __name__ == "__main__":
    main()
