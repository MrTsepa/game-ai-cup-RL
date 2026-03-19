"""Behavior cloning from replay data — pretrain a policy to imitate heuristic strategies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from gaic_rl.env import SpaceMinersEnv, build_obs_from_dict
from gaic_rl.game.space_miners import MAX_ACCELERATION
from gaic_rl.training.monitor import check_scores


def parse_replay(replay_path, player_id=None, all_ships=True):
    """Extract (obs, action) pairs from a replay file.

    If player_id is None, uses the winner.
    If all_ships=True, extracts from all ships (3x data).
    """
    with open(replay_path) as f:
        data = json.load(f)

    if player_id is None:
        player_id = data.get("winnerIndex", 0)
        if player_id == -1:
            player_id = 0

    max_ticks = len(data["replayData"])
    ship_ids = range(3) if all_ships else [0]

    observations = []
    actions = []

    for tick_data in data["replayData"]:
        state = tick_data["state"]
        tick_actions = tick_data["actions"]

        if tick_actions[player_id] is None:
            continue

        commands = tick_actions[player_id]["commands"]
        cmd_by_ship = {cmd["ship_id"]: cmd for cmd in commands}

        for sid in ship_ids:
            obs = build_obs_from_dict(state, player_id, max_ticks, ship_idx=sid)
            if obs is None:
                continue

            cmd = cmd_by_ship.get(sid)
            if cmd is None:
                act = np.array([0, 0, -1], dtype=np.float32)
            else:
                ax = np.clip(cmd["acceleration"]["x"] / MAX_ACCELERATION, -1, 1)
                ay = np.clip(cmd["acceleration"]["y"] / MAX_ACCELERATION, -1, 1)
                push = 1.0 if cmd["push"] else -1.0
                act = np.array([ax, ay, push], dtype=np.float32)

            observations.append(obs)
            actions.append(act)

    return np.array(observations), np.array(actions)


def parse_all_replays(replay_dir, max_replays=None):
    """Parse all replays in a directory."""
    replay_files = sorted(Path(replay_dir).glob("*.replay"))
    if max_replays:
        replay_files = replay_files[:max_replays]

    all_obs = []
    all_acts = []
    for rp in replay_files:
        try:
            obs, acts = parse_replay(rp)
            all_obs.append(obs)
            all_acts.append(acts)
        except Exception as e:
            print(f"Skipping {rp.name}: {e}")

    print(f"Parsed {len(all_obs)} replays")
    obs = np.concatenate(all_obs)
    acts = np.concatenate(all_acts)
    print(f"Total samples: {len(obs)}")
    return obs, acts


def behavior_clone(model, obs, acts, epochs=10, batch_size=256, lr=1e-3):
    """Train the policy network to imitate the given actions."""
    device = next(model.policy.parameters()).device

    dataset = TensorDataset(
        torch.FloatTensor(obs).to(device),
        torch.FloatTensor(acts).to(device),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Get the policy's action net + action distribution
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=lr)
    mse = nn.MSELoss()

    for epoch in range(epochs):
        total_loss = 0
        n = 0
        for batch_obs, batch_acts in loader:
            # Forward through policy to get mean actions
            features = model.policy.extract_features(batch_obs, model.policy.features_extractor)
            latent_pi = model.policy.mlp_extractor.forward_actor(features)
            mean_actions = model.policy.action_net(latent_pi)

            loss = mse(mean_actions, batch_acts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_obs)
            n += len(batch_obs)

        print(f"Epoch {epoch + 1}/{epochs}: loss={total_loss / n:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Behavior cloning from replay data")
    parser.add_argument("--replay-dir", required=True, help="Path to directory containing .replay files")
    parser.add_argument("--max-replays", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--run", default="imitate_v1", help="Run name to save model")
    parser.add_argument("--net", type=int, nargs="+", default=[256, 256])
    args = parser.parse_args()

    print(f"Parsing replays from {args.replay_dir}...")
    obs, acts = parse_all_replays(args.replay_dir, args.max_replays)

    # Create a dummy env + PPO model with the right architecture
    def make_env():
        return SpaceMinersEnv(opponent="idle", max_ticks=128)

    vec_env = make_vec_env(make_env, n_envs=1)
    policy_kwargs = dict(net_arch=dict(pi=args.net, vf=args.net))
    model = PPO(
        "MlpPolicy", vec_env,
        policy_kwargs=policy_kwargs,
        n_steps=2048, batch_size=128, verbose=0,
    )

    print(f"Behavior cloning: {args.epochs} epochs, lr={args.lr}")
    behavior_clone(model, obs, acts, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    # Save
    run_dir = Path("runs") / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    model.save(run_dir / "model")
    print(f"Model saved to {run_dir / 'model.zip'}")

    # Quick eval
    eval_env = Monitor(SpaceMinersEnv(opponent="idle", max_ticks=128))
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=20)
    print(f"Eval: mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")

    # Check actual scores
    check_scores(str(run_dir / "model"))


if __name__ == "__main__":
    main()
