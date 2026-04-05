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


def parse_replay(replay_path, player_id=None, all_ships=True, num_ships=3, obs_mode="enriched"):
    """Extract (obs, action) pairs from a replay file (fast vectorized version).

    If player_id is None, uses the winner.
    If all_ships=True, extracts from all ships (num_ships x data).
    """
    with open(replay_path) as f:
        data = json.load(f)

    if player_id is None:
        player_id = data.get("winnerIndex", 0)
        if player_id == -1:
            player_id = 0

    opp_id = 1 - player_id
    replay = data["replayData"]
    max_ticks = len(replay)
    ship_ids = list(range(num_ships) if all_ships else [0])

    from gaic_rl.env.observation import (
        obs_dim, MAX_ASTEROIDS, SIZE_MAP, NEAR_BASE_THRESHOLD,
        N_AGGREGATE_FEATURES,
    )
    from gaic_rl.game.space_miners import GAME_WIDTH, GAME_HEIGHT, MAX_VELOCITY
    import math

    def clp(v, lo, hi):
        return lo if v < lo else hi if v > hi else v

    dim = obs_dim(num_ships, obs_mode)
    base_x = 0.0 if player_id == 0 else GAME_WIDTH
    base_y = GAME_HEIGHT / 2
    opp_base_x = GAME_WIDTH if player_id == 0 else 0.0
    opp_base_y = GAME_HEIGHT / 2

    # Pre-allocate output arrays
    n_ticks = len(replay)
    n_ships = len(ship_ids)
    obs_all = np.zeros((n_ticks * n_ships, dim), dtype=np.float32)
    act_all = np.zeros((n_ticks * n_ships, 3), dtype=np.float32)
    valid = np.ones(n_ticks * n_ships, dtype=bool)

    idx = 0
    for t, tick_data in enumerate(replay):
        state = tick_data["state"]
        tick_actions = tick_data["actions"]

        if tick_actions[player_id] is None:
            valid[idx:idx + n_ships] = False
            idx += n_ships
            continue

        commands = tick_actions[player_id]["commands"]
        cmd_by_ship = {cmd["ship_id"]: cmd for cmd in commands}

        my_ships = state["players"][player_id]["ships"]
        opp_ships = state["players"][opp_id]["ships"]
        asteroids = state["asteroids"]
        my_score = state["players"][player_id]["score"]
        opp_score = state["players"][opp_id]["score"]
        tick = state["tick"]

        # Pre-extract asteroid data once per tick
        n_ast = len(asteroids)
        ast_x = np.array([a["position"]["x"] for a in asteroids], dtype=np.float64)
        ast_y = np.array([a["position"]["y"] for a in asteroids], dtype=np.float64)
        ast_vx = np.array([a["velocity"]["x"] for a in asteroids], dtype=np.float64)
        ast_vy = np.array([a["velocity"]["y"] for a in asteroids], dtype=np.float64)
        ast_size = np.array([SIZE_MAP[a["size"]] for a in asteroids], dtype=np.float32)

        # Asteroid distances to bases (computed once per tick)
        ast_dist_our = np.sqrt((ast_x - base_x)**2 + (ast_y - base_y)**2)
        ast_dist_opp = np.sqrt((ast_x - opp_base_x)**2 + (ast_y - opp_base_y)**2)
        ast_bw_ours = -ast_vx if base_x == 0 else ast_vx.copy()
        ast_bw_theirs = ast_vx if base_x == 0 else -ast_vx.copy()

        # Aggregates (once per tick)
        if obs_mode == "enriched" and n_ast > 0:
            agg_min_dist_ours = float(np.min(ast_dist_our))
            agg_min_dist_theirs = float(np.min(ast_dist_opp))
            agg_best_bw_ours = float(np.max(np.where(ast_bw_ours > 0, ast_bw_ours, 0)))
            agg_best_bw_theirs = float(np.max(np.where(ast_bw_theirs > 0, ast_bw_theirs, 0)))
            agg_n_near_ours = int(np.sum(ast_dist_our < NEAR_BASE_THRESHOLD))
            agg_n_near_theirs = int(np.sum(ast_dist_opp < NEAR_BASE_THRESHOLD))
        else:
            agg_min_dist_ours = GAME_WIDTH
            agg_min_dist_theirs = GAME_WIDTH
            agg_best_bw_ours = agg_best_bw_theirs = 0.0
            agg_n_near_ours = agg_n_near_theirs = 0

        for si, sid in enumerate(ship_ids):
            out_idx = idx + si

            if sid >= len(my_ships):
                valid[out_idx] = False
                continue

            ship = my_ships[sid]
            my_x = ship["position"]["x"]
            my_y = ship["position"]["y"]

            # Sort asteroids by distance to this ship
            if n_ast > 0:
                dists = np.sqrt((ast_x - my_x)**2 + (ast_y - my_y)**2)
                order = np.argsort(dists)
            else:
                order = np.array([], dtype=int)

            # Sort ships
            friendly = [s for i, s in enumerate(my_ships) if i != sid]
            friendly.sort(key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y))
            opp_sorted = sorted(opp_ships, key=lambda s: math.hypot(s["position"]["x"] - my_x, s["position"]["y"] - my_y))

            obs = obs_all[out_idx]
            oi = 0

            # Global
            obs[oi] = tick / max_ticks; oi += 1
            obs[oi] = clp((my_score - opp_score) / 100.0, -1, 1); oi += 1

            # My ship
            obs[oi] = ship["position"]["x"] / GAME_WIDTH * 2 - 1; oi += 1
            obs[oi] = ship["position"]["y"] / GAME_HEIGHT * 2 - 1; oi += 1
            obs[oi] = clp(ship["velocity"]["x"] / MAX_VELOCITY, -1, 1); oi += 1
            obs[oi] = clp(ship["velocity"]["y"] / MAX_VELOCITY, -1, 1); oi += 1

            # Friendly
            for i in range(num_ships - 1):
                if i < len(friendly):
                    f = friendly[i]
                    obs[oi] = f["position"]["x"] / GAME_WIDTH * 2 - 1
                    obs[oi+1] = f["position"]["y"] / GAME_HEIGHT * 2 - 1
                    obs[oi+2] = clp(f["velocity"]["x"] / MAX_VELOCITY, -1, 1)
                    obs[oi+3] = clp(f["velocity"]["y"] / MAX_VELOCITY, -1, 1)
                oi += 4

            # Opponents
            for i in range(num_ships):
                if i < len(opp_sorted):
                    o = opp_sorted[i]
                    obs[oi] = o["position"]["x"] / GAME_WIDTH * 2 - 1
                    obs[oi+1] = o["position"]["y"] / GAME_HEIGHT * 2 - 1
                    obs[oi+2] = clp(o["velocity"]["x"] / MAX_VELOCITY, -1, 1)
                    obs[oi+3] = clp(o["velocity"]["y"] / MAX_VELOCITY, -1, 1)
                oi += 4

            # Asteroids (sorted by distance)
            for i in range(MAX_ASTEROIDS):
                b = oi + i * 6
                if i < len(order):
                    j = order[i]
                    obs[b] = 1.0
                    obs[b+1] = ast_x[j] / GAME_WIDTH * 2 - 1
                    obs[b+2] = ast_y[j] / GAME_HEIGHT * 2 - 1
                    obs[b+3] = clp(ast_vx[j] / MAX_VELOCITY, -1, 1)
                    obs[b+4] = clp(ast_vy[j] / MAX_VELOCITY, -1, 1)
                    obs[b+5] = ast_size[j]

            if obs_mode == "enriched":
                enriched_start = oi + MAX_ASTEROIDS * 6
                # Per-asteroid enriched features
                for i in range(MAX_ASTEROIDS):
                    b = enriched_start + i * 3
                    if i < len(order):
                        j = order[i]
                        # am_closest
                        my_dist = dists[j]
                        closest = True
                        for f in friendly:
                            if math.hypot(ast_x[j] - f["position"]["x"], ast_y[j] - f["position"]["y"]) < my_dist:
                                closest = False
                                break
                        obs[b] = 1.0 if closest else 0.0
                        obs[b+1] = clp(ast_dist_our[j] / GAME_WIDTH, 0, 1)
                        obs[b+2] = clp(ast_bw_ours[j] / MAX_VELOCITY, -1, 1)

                # Aggregates
                agg_start = enriched_start + MAX_ASTEROIDS * 3
                obs[agg_start] = clp(agg_min_dist_ours / GAME_WIDTH, 0, 1)
                obs[agg_start+1] = clp(agg_min_dist_theirs / GAME_WIDTH, 0, 1)
                obs[agg_start+2] = clp(agg_best_bw_ours / MAX_VELOCITY, 0, 1)
                obs[agg_start+3] = clp(agg_best_bw_theirs / MAX_VELOCITY, 0, 1)
                obs[agg_start+4] = clp(agg_n_near_ours / 5.0, 0, 1)
                obs[agg_start+5] = clp(agg_n_near_theirs / 5.0, 0, 1)

            # Action
            cmd = cmd_by_ship.get(sid)
            if cmd is None:
                act_all[out_idx] = [0, 0, -1]
            else:
                act_all[out_idx, 0] = clp(cmd["acceleration"]["x"] / MAX_ACCELERATION, -1, 1)
                act_all[out_idx, 1] = clp(cmd["acceleration"]["y"] / MAX_ACCELERATION, -1, 1)
                act_all[out_idx, 2] = 1.0 if cmd["push"] else -1.0

        idx += n_ships

    mask = valid[:idx]
    return obs_all[:idx][mask], act_all[:idx][mask]


def parse_all_replays(replay_dir, max_replays=None, num_ships=3, obs_mode="enriched",
                      both_sides=False):
    """Parse all replays in a directory (.replay and .json), with disk caching.

    If both_sides=True, extracts obs/actions from both players (2x data).
    Otherwise, only the winner.
    """
    replay_dir = Path(replay_dir)
    replay_files = sorted(replay_dir.glob("*.replay")) + sorted(replay_dir.glob("*.json"))
    if max_replays:
        replay_files = replay_files[:max_replays]

    # Cache key: hash of file list + params
    import hashlib
    cache_key = hashlib.md5(
        f"{[f.name for f in replay_files]}:{num_ships}:{obs_mode}:{both_sides}".encode()
    ).hexdigest()[:12]
    cache_path = replay_dir / f".cache_{cache_key}.npz"

    if cache_path.exists():
        cached = np.load(cache_path)
        obs, acts = cached["obs"], cached["acts"]
        print(f"Loaded {len(obs)} cached samples from {cache_path.name}")
        return obs, acts

    all_obs = []
    all_acts = []
    for rp in replay_files:
        try:
            if both_sides:
                for pid in [0, 1]:
                    obs, acts = parse_replay(rp, player_id=pid, num_ships=num_ships, obs_mode=obs_mode)
                    all_obs.append(obs)
                    all_acts.append(acts)
            else:
                obs, acts = parse_replay(rp, num_ships=num_ships, obs_mode=obs_mode)
                all_obs.append(obs)
                all_acts.append(acts)
        except Exception as e:
            print(f"Skipping {rp.name}: {e}")

    print(f"Parsed {len(all_obs)} replays")
    obs = np.concatenate(all_obs)
    acts = np.concatenate(all_acts)
    print(f"Total samples: {len(obs)}")

    np.savez_compressed(cache_path, obs=obs, acts=acts)
    print(f"Cached to {cache_path.name}")
    return obs, acts


def behavior_clone(model, obs, acts, epochs=10, batch_size=256, lr=1e-3, tb_dir=None,
                    checkpoint_dir=None, checkpoint_freq=50, val_split=0.1):
    """Train the policy network to imitate the given actions."""
    from torch.utils.tensorboard import SummaryWriter

    device = next(model.policy.parameters()).device
    writer = SummaryWriter(tb_dir) if tb_dir else None
    if checkpoint_dir:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Train/val split
    n_total = len(obs)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    indices = np.random.permutation(n_total)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    # Keep data on CPU, move batches to device in training loop
    train_obs = torch.FloatTensor(obs[train_idx])
    train_acts = torch.FloatTensor(acts[train_idx])
    val_obs = torch.FloatTensor(obs[val_idx])
    val_acts = torch.FloatTensor(acts[val_idx])

    train_loader = DataLoader(TensorDataset(train_obs, train_acts), batch_size=batch_size, shuffle=True,
                              pin_memory=(str(device) != "cpu"))

    print(f"Train: {n_train}, Val: {n_val}")

    optimizer = torch.optim.Adam(model.policy.parameters(), lr=lr)
    mse = nn.MSELoss()

    global_step = 0
    best_val_loss = float("inf")
    for epoch in range(epochs):
        # Train
        model.policy.set_training_mode(True)
        total_loss = 0
        n = 0
        for batch_obs, batch_acts in train_loader:
            batch_obs, batch_acts = batch_obs.to(device), batch_acts.to(device)
            features = model.policy.extract_features(batch_obs, model.policy.features_extractor)
            latent_pi = model.policy.mlp_extractor.forward_actor(features)
            mean_actions = model.policy.action_net(latent_pi)

            loss = mse(mean_actions, batch_acts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_obs)
            n += len(batch_obs)
            global_step += 1

            if writer and global_step % 50 == 0:
                writer.add_scalar("bc/batch_loss", loss.item(), global_step)

        train_loss = total_loss / n

        # Validation (batched to avoid OOM on GPU)
        model.policy.set_training_mode(False)
        val_loader = DataLoader(TensorDataset(val_obs, val_acts), batch_size=batch_size, shuffle=False,
                                pin_memory=(str(device) != "cpu"))
        val_total, val_n = 0.0, 0
        val_per_dim = [0.0, 0.0, 0.0]
        with torch.no_grad():
            for vb_obs, vb_acts in val_loader:
                vb_obs, vb_acts = vb_obs.to(device), vb_acts.to(device)
                features = model.policy.extract_features(vb_obs, model.policy.features_extractor)
                latent_pi = model.policy.mlp_extractor.forward_actor(features)
                pred = model.policy.action_net(latent_pi)
                val_total += mse(pred, vb_acts).item() * len(vb_obs)
                for i in range(3):
                    val_per_dim[i] += nn.functional.mse_loss(pred[:, i], vb_acts[:, i]).item() * len(vb_obs)
                val_n += len(vb_obs)
        val_loss = val_total / val_n

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            marker = " *best*"

        print(f"Epoch {epoch + 1}/{epochs}: train={train_loss:.4f} val={val_loss:.4f}{marker}")

        if writer:
            writer.add_scalar("bc/train_loss", train_loss, global_step)
            writer.add_scalar("bc/val_loss", val_loss, global_step)
            for i, name in enumerate(["ax", "ay", "push"]):
                writer.add_scalar(f"bc/val_loss_{name}", val_per_dim[i] / val_n, global_step)
            writer.flush()

        if checkpoint_dir and (epoch + 1) % checkpoint_freq == 0:
            ckpt_path = Path(checkpoint_dir) / f"bc_epoch_{epoch + 1}"
            model.save(ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}.zip")

    if writer:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description="Behavior cloning from replay data")
    parser.add_argument("--replay-dir", required=True, help="Path to directory containing .replay files")
    parser.add_argument("--max-replays", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--run", default="imitate_v1", help="Run name to save model")
    parser.add_argument("--net", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--num-ships", type=int, default=3)
    parser.add_argument("--obs-mode", default="enriched", choices=["default", "enriched", "ego"])
    parser.add_argument("--both-sides", action="store_true", help="Clone both players, not just winner")
    parser.add_argument("--checkpoint-freq", type=int, default=50, help="Save checkpoint every N epochs")
    parser.add_argument("--arch", default="mlp", choices=["mlp", "transformer"], help="Model architecture")
    parser.add_argument("--embed-dim", type=int, default=192, help="Transformer embed dim")
    parser.add_argument("--device", default="auto", help="Device: cpu, mps, cuda, auto")
    args = parser.parse_args()

    print(f"Parsing replays from {args.replay_dir}...")
    obs, acts = parse_all_replays(args.replay_dir, args.max_replays,
                                   num_ships=args.num_ships, obs_mode=args.obs_mode,
                                   both_sides=args.both_sides)

    # Create a dummy env + PPO model with the right architecture
    def make_env():
        return SpaceMinersEnv(opponent="idle", max_ticks=1000,
                              num_ships=args.num_ships, obs_mode=args.obs_mode)

    vec_env = make_vec_env(make_env, n_envs=1)

    if args.arch == "transformer":
        from gaic_rl.training.transformer import TransformerFeatureExtractor
        policy_kwargs = dict(
            features_extractor_class=TransformerFeatureExtractor,
            features_extractor_kwargs=dict(embed_dim=args.embed_dim, n_heads=4, n_layers=2, features_dim=args.embed_dim),
            net_arch=dict(pi=[args.embed_dim], vf=[args.embed_dim]),
        )
    else:
        policy_kwargs = dict(net_arch=dict(pi=args.net, vf=args.net))

    # Resolve device
    if args.device == "auto":
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    model = PPO(
        "MlpPolicy", vec_env,
        policy_kwargs=policy_kwargs,
        n_steps=2048, batch_size=128, verbose=0,
        device=device,
    )
    print(f"Device: {device}")

    run_dir = Path("runs") / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = str(run_dir / "tb")

    print(f"Behavior cloning: {args.epochs} epochs, lr={args.lr}")
    checkpoint_dir = str(run_dir / "checkpoints")
    behavior_clone(model, obs, acts, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   tb_dir=tb_dir, checkpoint_dir=checkpoint_dir, checkpoint_freq=args.checkpoint_freq)

    # Save
    model.save(run_dir / "model")
    print(f"Model saved to {run_dir / 'model.zip'}")

    # Quick eval
    eval_env = Monitor(SpaceMinersEnv(opponent="idle", max_ticks=1000,
                                       num_ships=args.num_ships, obs_mode=args.obs_mode))
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
    print(f"Eval: mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")


if __name__ == "__main__":
    main()
