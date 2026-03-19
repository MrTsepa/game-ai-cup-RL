"""Train a PPO agent on Space Miners (1 ship, Round 1)."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from gaic_rl.env import SpaceMinersEnv
from gaic_rl.training.config import RewardConfig

RUNS_DIR = Path("runs")


def make_env(opponent="idle", max_ticks=500, spawn_behind=False, reward_config=None):
    def _init():
        return SpaceMinersEnv(opponent=opponent, max_ticks=max_ticks, spawn_behind_asteroid=spawn_behind, reward_config=reward_config)
    return _init


def get_run_dir(name: str) -> Path:
    """Get or create a named run directory."""
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_config(run_dir: Path, args):
    """Save run configuration for reproducibility."""
    config = vars(args).copy()
    config["timestamp"] = datetime.now().isoformat()
    config_path = run_dir / "config.json"
    # Append to history
    history = []
    if config_path.exists():
        history = json.loads(config_path.read_text())
        if not isinstance(history, list):
            history = [history]
    history.append(config)
    config_path.write_text(json.dumps(history, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train a PPO agent on Space Miners")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--opponent", default="idle", choices=["idle", "random"])
    parser.add_argument("--max-ticks", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--run", default="default", help="Run name (creates runs/<name>/)")
    parser.add_argument("--fresh", action="store_true", help="Start fresh instead of resuming")
    parser.add_argument("--spawn-behind", action="store_true", help="Spawn ship behind nearest asteroid")
    parser.add_argument("--no-shaping", action="store_true", help="Disable reward shaping, use only scoring reward")
    parser.add_argument("--checkpoint-freq", type=int, default=50_000, help="Save checkpoint every N steps")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--net", type=int, nargs="+", default=[64, 64], help="Hidden layer sizes (e.g. --net 256 256)")
    args = parser.parse_args()

    run_dir = get_run_dir(args.run)
    tb_dir = run_dir / "tb"
    checkpoints_dir = run_dir / "checkpoints"
    model_path = run_dir / "model"
    checkpoint_file = Path(f"{model_path}.zip")

    save_run_config(run_dir, args)

    reward_config = RewardConfig()
    if args.no_shaping:
        reward_config.shaping.approach_asteroid.enabled = False
        reward_config.shaping.baseward_speed.enabled = False

    vec_env = make_vec_env(make_env(args.opponent, args.max_ticks, args.spawn_behind, reward_config), n_envs=args.n_envs, vec_env_cls=SubprocVecEnv)

    if checkpoint_file.exists() and not args.fresh:
        print(f"Resuming from {checkpoint_file}")
        model = PPO.load(model_path, env=vec_env, tensorboard_log=str(tb_dir))
        # Allow overriding hyperparams on resume
        model.ent_coef = args.ent_coef
        model.learning_rate = args.lr
    else:
        print(f"Starting fresh run '{args.run}', net={args.net}")
        policy_kwargs = dict(net_arch=dict(pi=args.net, vf=args.net))
        model = PPO(
            "MlpPolicy",
            vec_env,
            policy_kwargs=policy_kwargs,
            n_steps=2048,
            batch_size=128,
            n_epochs=4,
            gamma=0.995,
            gae_lambda=0.95,
            ent_coef=args.ent_coef,
            learning_rate=args.lr,
            verbose=1,
            tensorboard_log=str(tb_dir),
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, args.checkpoint_freq // args.n_envs),
        save_path=str(checkpoints_dir),
        name_prefix="ppo",
    )

    print(f"Training PPO for {args.timesteps} steps, {args.n_envs} envs, opponent={args.opponent}")
    print(f"TensorBoard: tensorboard --logdir {tb_dir}")
    reset_steps = args.fresh or not checkpoint_file.exists()
    model.learn(total_timesteps=args.timesteps, callback=checkpoint_cb, tb_log_name="PPO", reset_num_timesteps=reset_steps)

    model.save(model_path)
    print(f"Model saved to {checkpoint_file}")

    # Evaluate
    eval_env = Monitor(SpaceMinersEnv(opponent=args.opponent, max_ticks=args.max_ticks, spawn_behind_asteroid=args.spawn_behind, reward_config=reward_config))
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=args.eval_episodes)
    print(f"Eval: mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")


if __name__ == "__main__":
    main()
