"""Evaluate a trained model's actual game scores."""

import sys
from stable_baselines3 import PPO
from gaic_rl.env import SpaceMinersEnv


def check_scores(model_path, n_games=50, max_ticks=128, num_ships=1, opponent="idle", obs_mode="default"):
    model = PPO.load(model_path)
    env = SpaceMinersEnv(opponent=opponent, max_ticks=max_ticks, num_ships=num_ships, obs_mode=obs_mode)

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


def check_winrate(model_path, n_games=50, max_ticks=1000, num_ships=3, opponent="random", obs_mode="default"):
    """Evaluate win rate in full games (3v3 vs random opponent)."""
    model = PPO.load(model_path)
    env = SpaceMinersEnv(opponent=opponent, max_ticks=max_ticks, num_ships=num_ships, obs_mode=obs_mode)

    wins, losses, draws = 0, 0, 0
    my_scores, opp_scores = [], []
    for i in range(n_games):
        obs, _ = env.reset(seed=i)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, t, tr, _ = env.step(action)
            if t or tr:
                break
        my = env.game.players[env.player_id].score
        opp = env.game.players[env.opp_id].score
        my_scores.append(my)
        opp_scores.append(opp)
        if my > opp:
            wins += 1
        elif my < opp:
            losses += 1
        else:
            draws += 1

    avg_my = sum(my_scores) / len(my_scores)
    avg_opp = sum(opp_scores) / len(opp_scores)
    print(f"Win: {wins}/{n_games} ({100*wins/n_games:.0f}%) | Loss: {losses} | Draw: {draws} | Avg score: {avg_my:.1f} vs {avg_opp:.1f}")
    return wins / n_games


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "runs/default/model"
    check_scores(path)


if __name__ == "__main__":
    main()
