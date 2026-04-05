"""Phase-based training orchestrator — runs BC and PPO phases from YAML config."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv


class ScoreLoggingCallback(BaseCallback):
    """Log actual game scores to TensorBoard (independent of reward shaping)."""

    def __init__(self, log_window: int = 100, verbose=0):
        super().__init__(verbose)
        self._log_window = log_window
        self._episode_scores = []
        self._episode_margins = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "score" in info:
                self._episode_scores.append(info["score"])
            if "score_margin" in info:
                self._episode_margins.append(info["score_margin"])
        if len(self._episode_scores) >= self._log_window:
            self.logger.record("rollout/ep_score_mean", np.mean(self._episode_scores))
            self.logger.record("rollout/ep_scored_frac", np.mean([s > 0 for s in self._episode_scores]))
            self._episode_scores = []
        if len(self._episode_margins) >= self._log_window:
            self.logger.record("rollout/ep_score_margin", np.mean(self._episode_margins))
            self.logger.record("rollout/ep_win_frac", np.mean([m > 0 for m in self._episode_margins]))
            self._episode_margins = []
        return True

from gaic_rl.env import SpaceMinersEnv
from gaic_rl.training.config import (
    BCPhaseConfig,
    PPOPhaseConfig,
    TrainConfig,
    load_config,
    resolve_env,
    resolve_ppo,
    resolve_reward,
    _asdict_clean,
)
from gaic_rl.env.multi_ship_vec_env import MultiShipVecEnv
from gaic_rl.training.imitate import behavior_clone, parse_all_replays


def _make_env(env_cfg, reward_cfg):
    """Return a factory that creates a SpaceMinersEnv with the given configs."""
    def _init():
        return SpaceMinersEnv(
            opponent=env_cfg.opponent,
            max_ticks=env_cfg.max_ticks,
            num_ships=env_cfg.num_ships,
            obs_mode=env_cfg.obs_mode,
            spawn_behind_asteroid=env_cfg.spawn_behind_asteroid,
            reward_config=reward_cfg,
            push_threshold=env_cfg.push_threshold,
            random_asteroid_velocity=env_cfg.random_asteroid_velocity,
            random_ship_positions=env_cfg.random_ship_positions,
            random_side=env_cfg.random_side,
        )
    return _init


def _build_policy_kwargs(model_cfg):
    """Build policy_kwargs from model config, supporting MLP and transformer."""
    if model_cfg.arch == "transformer":
        from gaic_rl.training.transformer import TransformerFeatureExtractor
        return dict(
            features_extractor_class=TransformerFeatureExtractor,
            features_extractor_kwargs=dict(
                embed_dim=model_cfg.embed_dim, n_heads=4, n_layers=2,
                features_dim=model_cfg.embed_dim,
            ),
            net_arch=dict(pi=[model_cfg.embed_dim], vf=[model_cfg.embed_dim]),
        )
    return dict(net_arch=dict(pi=model_cfg.net_arch, vf=model_cfg.net_arch))


def run_bc_phase(phase: BCPhaseConfig, model, config: TrainConfig, run_dir: Path):
    """Run a behavior-cloning phase."""
    env_cfg = resolve_env(phase, config)
    reward_cfg = resolve_reward(phase, config)

    if model is None:
        vec_env = make_vec_env(_make_env(env_cfg, reward_cfg), n_envs=1)
        policy_kwargs = _build_policy_kwargs(config.model)
        model = PPO(
            "MlpPolicy", vec_env,
            policy_kwargs=policy_kwargs,
            n_steps=2048, batch_size=128, verbose=0,
        )

    obs, acts = parse_all_replays(phase.replay_dir, phase.max_replays)
    print(f"[{phase.name}] Behavior cloning: {phase.epochs} epochs, lr={phase.lr}")
    behavior_clone(model, obs, acts, epochs=phase.epochs, batch_size=phase.batch_size, lr=phase.lr)
    return model


def run_ppo_phase(phase: PPOPhaseConfig, model, config: TrainConfig, run_dir: Path):
    """Run a PPO training phase."""
    env_cfg = resolve_env(phase, config)
    reward_cfg = resolve_reward(phase, config)
    ppo_cfg = resolve_ppo(phase, config)

    if env_cfg.multi_ship_vec and env_cfg.num_ships > 1:
        env_fns = [_make_env(env_cfg, reward_cfg) for _ in range(phase.n_envs)]
        env_kwargs = dict(
            opponent=env_cfg.opponent,
            max_ticks=env_cfg.max_ticks,
            num_ships=env_cfg.num_ships,
            obs_mode=env_cfg.obs_mode,
            spawn_behind_asteroid=env_cfg.spawn_behind_asteroid,
            reward_config=reward_cfg,
            push_threshold=env_cfg.push_threshold,
            random_asteroid_velocity=env_cfg.random_asteroid_velocity,
            random_ship_positions=env_cfg.random_ship_positions,
            random_side=env_cfg.random_side,
        )
        vec_env = MultiShipVecEnv(env_fns, num_ships=env_cfg.num_ships, env_kwargs=env_kwargs)
        effective_n_envs = phase.n_envs * env_cfg.num_ships
        n_workers = vec_env._n_workers if vec_env._use_subproc else 1
        print(f"  MultiShipVecEnv: {phase.n_envs} games × {env_cfg.num_ships} ships = {effective_n_envs} virtual envs, {n_workers} workers")
    else:
        vec_env = make_vec_env(_make_env(env_cfg, reward_cfg), n_envs=phase.n_envs, vec_env_cls=SubprocVecEnv)

    policy_kwargs = _build_policy_kwargs(config.model)
    old_policy_state = model.policy.state_dict() if model is not None else None

    device = config.device
    if device == "auto":
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"  Device: {device}")

    model = PPO(
        "MlpPolicy", vec_env,
        policy_kwargs=policy_kwargs,
        n_steps=ppo_cfg.n_steps,
        batch_size=ppo_cfg.batch_size,
        n_epochs=ppo_cfg.n_epochs,
        gamma=ppo_cfg.gamma,
        gae_lambda=ppo_cfg.gae_lambda,
        ent_coef=ppo_cfg.ent_coef,
        vf_coef=ppo_cfg.vf_coef,
        learning_rate=ppo_cfg.lr,
        target_kl=ppo_cfg.target_kl,
        verbose=1,
        tensorboard_log=str(run_dir / "tb"),
        device=device,
    )

    if old_policy_state is not None:
        model.policy.load_state_dict(old_policy_state)
        print(f"  Loaded policy weights from previous phase/model")

    # Freeze policy network (actor), only train value head
    if phase.freeze_policy:
        frozen = []
        for name, param in model.policy.named_parameters():
            # Keep value net trainable, freeze everything else
            if "value" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
                frozen.append(name)
        print(f"  Frozen {len(frozen)} policy params, training value head only")

    checkpoint_freq = phase.checkpoint_freq or config.checkpoint_freq
    actual_n_envs = vec_env.num_envs  # accounts for multi-ship virtual envs
    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, checkpoint_freq // actual_n_envs),
        save_path=str(run_dir / "checkpoints"),
        name_prefix=phase.name,
    )

    score_cb = ScoreLoggingCallback(log_window=config.log_window)
    callbacks = [checkpoint_cb, score_cb]

    print(f"[{phase.name}] PPO training: {phase.timesteps} steps, {phase.n_envs} envs")
    model.learn(
        total_timesteps=phase.timesteps,
        callback=callbacks,
        tb_log_name=phase.name,
        reset_num_timesteps=True,
    )
    return model


def _init_wandb(config: TrainConfig, run_dir: Path):
    """Initialize wandb if WANDB_PROJECT env var is set."""
    import os
    project = os.environ.get("WANDB_PROJECT")
    if not project:
        return None
    try:
        import wandb
        wandb.init(
            project=project,
            name=config.run,
            config=_asdict_clean(config),
            dir=str(run_dir),
            sync_tensorboard=True,
        )
        wandb.define_metric("*", step_metric="global_step")
        print(f"Wandb: {wandb.run.url}")
        return True
    except Exception as e:
        print(f"Wandb init failed: {e}")
        return None


def run_training(config: TrainConfig):
    """Execute all phases in order, carrying the model forward."""
    run_dir = Path("runs") / config.run
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config for reproducibility
    config_json = run_dir / "config.json"
    config_json.write_text(json.dumps(_asdict_clean(config), indent=2))

    wb_cb = _init_wandb(config, run_dir)

    if not config.phases:
        print("No phases defined — nothing to do.")
        return

    model = None
    if config.resume_from:
        print(f"Resuming from {config.resume_from}")
        model = PPO.load(config.resume_from)

    for phase in config.phases:
        if isinstance(phase, BCPhaseConfig):
            model = run_bc_phase(phase, model, config, run_dir)
        elif isinstance(phase, PPOPhaseConfig):
            model = run_ppo_phase(phase, model, config, run_dir)

        # Per-phase checkpoint
        model.save(run_dir / f"phase_{phase.name}")
        print(f"[{phase.name}] Saved to {run_dir / f'phase_{phase.name}.zip'}")

    # Save final model
    model.save(run_dir / "model")
    print(f"Final model saved to {run_dir / 'model.zip'}")

    # Evaluate
    if config.eval_episodes > 0:
        eval_env = Monitor(SpaceMinersEnv(
            opponent=config.env.opponent,
            max_ticks=config.env.max_ticks,
            num_ships=config.env.num_ships,
            obs_mode=config.env.obs_mode,
        ))
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=config.eval_episodes)
        print(f"Eval: mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")

    if wb_cb:
        import wandb
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description="Run multi-phase training from YAML config")
    parser.add_argument("config", help="Path to YAML config file")
    args = parser.parse_args()

    config = load_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
