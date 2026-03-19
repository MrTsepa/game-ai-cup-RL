"""Evaluate a trained model's actual game scores."""

import sys
from stable_baselines3 import PPO
from gaic_rl.env import SpaceMinersEnv


def check_scores(model_path, n_games=50, max_ticks=128):
    model = PPO.load(model_path)
    env = SpaceMinersEnv(opponent="idle", max_ticks=max_ticks)

    scores = []
    for i in range(n_games):
        obs, _ = env.reset(seed=i)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, t, tr, _ = env.step(action)
            if t or tr:
                break
        scores.append(env.game.players[0].score)

    scored = sum(1 for s in scores if s > 0)
    avg = sum(scores) / len(scores)
    print(f"Scored in {scored}/{n_games} games | Avg: {avg:.1f} | Max: {max(scores)} | Scores: {sorted(set(scores), reverse=True)[:5]}")
    return avg


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "runs/default/model"
    check_scores(path)


if __name__ == "__main__":
    main()
