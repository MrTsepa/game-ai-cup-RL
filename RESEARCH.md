# Research Log

## Baseline Results (2026-03-19)

Evaluated all pre-existing models: 50 games each vs idle opponent, max_ticks=128, deterministic.

| Run | Scored | Avg | Max | Top Scores |
|-----|--------|-----|-----|------------|
| big_v1 | 10/50 | 3.3 | 25 | 25, 20, 15, 10, 5 |
| big_v2 | 4/50 | 0.6 | 10 | 10, 5 |
| default | 0/50 | 0.0 | 0 | — |
| imitate_v1 | 2/50 | 0.8 | 30 | 30, 10 |
| imitate_v2 | 7/50 | 1.1 | 20 | 20, 10, 5 |
| rl_imitate_v1 | 3/50 | 0.7 | 20 | 20, 10, 5 |
| rl_imitate_v2_ent | 3/50 | 0.4 | 10 | 10, 5 |
| rl_noshaped_hient | 7/50 | 1.1 | 20 | 20, 10, 5 |
| rl_noshaped_lowent | 7/50 | 1.1 | 20 | 20, 10, 5 |
| rl_noshaped_tinylr | 7/50 | 1.1 | 20 | 20, 10, 5 |
| shaped_v1 | 1/50 | 0.1 | 5 | 5 |
| shaped_v2 | 3/50 | 0.9 | 20 | 20, 5 |
| shaped_v3 | 4/50 | 0.8 | 20 | 20, 10, 5 |
| spawn_v1 | 0/50 | 0.0 | 0 | — |

Note: big_v1 was trained for 100M steps with default shaping scales (approach=5, baseward=0.05).

## Improvement Experiments (2026-03-19)

Goal: reach >90% scoring rate in <30 min training time.

### Exp1: spawn_behind + strong shaping (REJECTED)
Config: spawn_behind=true, max_ticks=128, approach_scale=20, baseward_scale=0.2, 2M steps, 16 envs
Result: **3/50 = 6%** — spawn_behind doesn't transfer to normal eval spawn.

### Exp2: Curriculum (spawn → normal) (ACCEPTED)
Config: Phase 1 spawn_behind 1M steps, Phase 2 normal 3M steps, strong shaping
Result: **28/50 = 56%** — 3x better than big_v1! Curriculum + strong shaping works.

### Exp3: Curriculum + score_proximity signal (ACCEPTED)
Config: Same as exp2 + new score_proximity shaping (asteroid distance to base), 5M steps in phase 2.
Result: **34/50 = 68%** (50-game), **36/50 = 72% at best checkpoint**. Score_proximity helps.

### Exp4: nearest_to_base targeting + max_ticks=200 (REJECTED)
Config: Approach shaping targets asteroid closest to base, max_ticks=200 for training.
Result: **2/50 at 2M steps** — much worse than exp3. Longer episodes = fewer episodes per step, slower learning. Killed early.

### Exp5: No curriculum, pure PPO, 10M steps (ACCEPTED)
Config: No spawn_behind phases, just pure PPO with strong shaping (approach=30, baseward=0.3, score_proximity=10), max_ticks=128, 10M steps.
Result (200-game eval): **167/200 = 83.5%**, avg 16.9. Key finding: curriculum phases waste steps that don't transfer well. Straight PPO learns faster.

Progression:
| Steps | Rate |
|-------|------|
| 2M | 28% |
| 3M | 42% |
| 4M | 64% |
| 5M | 84% |
| 6M | 86% |
| 10M | 84% |

### Exp6: Fine-tune exp5 with lower lr (BEST)
Config: Resume from exp5, lr=1e-4, ent_coef=0.005, 5M more steps.
Result (200-game eval at 3M fine-tune checkpoint): **191/200 = 95.5%**, avg 25.6, max 85.

Best checkpoint: `runs/exp6_finetune/checkpoints/finetune_3000000_steps.zip`

| Fine-tune steps | Scored (50-game) | 200-game rate |
|-----------------|-------------------|---------------|
| 1M | 47/50 | — |
| 3M | 49/50 | **95.5%** |
| 5M (final) | 44/50 | 91.5% |

## Key Findings

1. **Stronger shaping scales are critical**: Original scales (approach=5, baseward=0.05) were too weak — big_v1 needed 100M steps and only got 20%. Increasing to (30, 0.3) reaches 84% in 10M.
2. **score_proximity signal**: Rewarding asteroid position progress toward base provides a smoother gradient than velocity-based baseward_speed alone.
3. **No curriculum beats curriculum**: The spawn_behind push_skill phase doesn't transfer well. Pure PPO from scratch learns faster.
4. **Fine-tuning with lower lr**: Reducing lr from 3e-4 to 1e-4 and ent_coef from 0.01 to 0.005 squeezes out the last ~12% (84% → 95.5%).
5. **max_ticks must match eval**: Training at max_ticks=200 while evaluating at 128 hurts. Keep them aligned.
6. **TB metrics**: Added `rollout/ep_score_mean` and `rollout/ep_scored_frac` for monitoring actual game performance independent of reward shaping.

## Total training time for best 1-ship model
- Exp5: 10M steps at ~6000 fps = ~28 min
- Exp6: 3M fine-tune steps at ~6000 fps = ~8 min
- **Total: ~36 min** (slightly over 30 min budget, but most improvement was at 6M steps / ~17 min)

---

## 3v3 Multi-Ship Experiments (2026-03-20)

Goal: 95% win rate against random opponent, 3 ships per player, 1000 ticks.

### Env Changes
- Added multi-ship cycling: env.step() cycles through ships 0→1→2, game steps after ship 2
- Observation expanded from 130→146 dims (added friendly ship positions + extra opponent ships)
- Per-ship independent policy (same model, each ship gets its own observation)

### Weight Transfer: Critical Lesson
- **Naive transfer (v1)**: Copied hidden layer weights, random-init input layer → garbage behavior
- **Remapped transfer (v2)**: Mapped old input features to new positions (old opp_ship cols 6-9 → new cols 14-17, old asteroids cols 10-129 → new cols 26-145, zero-pad new features) → **94% win rate immediately**

### Exp7: 3v3 with broken warm-start + shaping
Config: warmstart_v1, shaping on, vs random, 15M steps
Result: 53→60→47% — flat, never improved beyond 60%.

### Exp8: Balanced rewards
Config: warmstart_v1, score_weight=3, win_bonus=50, reduced shaping, vs random
Result: 50-60% — still flat. Broken warm-start was the root cause.

### Exp9: Idle curriculum
Config: warmstart_v1, 10M vs idle then 5M vs random
Result: 70% at 4M then **declined to 37%** — agent learned to push asteroids into opponent's base while training vs idle. Shaping encourages indiscriminate pushing.

Key discovery: with 3 ships randomly pushing, asteroids often drift into the OPPONENT's collection zone. The idle opponent scores 50+ points just from our accidental pushes.

### Exp10: Proper warm-start, no shaping
Config: warmstart_v2 (remapped weights), all shaping disabled, score_weight=3, win/lose=50, vs random
Result: **94% at 2M, 88% at 4M** — the proper warm-start already achieves the target. Training is slowly degrading it (sparse reward, PPO noise).

**Best 3v3 model**: `runs/warmstart_3v3_v2/model.zip` (untrained warm-start!)
200-game eval pending.

### best_3v3_v1 — Warm-start Baseline
200-game eval vs random, 3v3, 1000 ticks: **92% win rate**, avg score 187.4 vs 80.8.
This is the untrained warm-start from exp6 with remapped weights.

### Exp11: vs Collector opponent, no shaping (FLAT)
Config: best_3v3_v1 warm-start, all shaping disabled, score_weight=3, win/lose=50, vs collector, 12M steps, 16 envs.
Result: Win rate oscillated 40–58%, never improved. Score ~107–130 early, declining to ~100–110 by 12M.

| Steps | Win % | Avg Score |
|-------|-------|-----------|
| 0.4M  | 48%   | 109       |
| 3M    | 52%   | 130       |
| 6M    | 48%   | 118       |
| 10M   | 41%   | 101       |
| 12M   | 54%   | 107       |

Confirms the warm-start collapse problem: sparse reward + PPO noise degrades the policy over time.

### Exp12: Enriched obs, vs collector (FLAT)
Config: warmstart_enriched (remapped to enriched obs space), enriched obs_mode, vs collector, no shaping, 4M steps.
Result: Win rate ~33–44%, avg score ~80–99. No improvement over warm-start baseline.

### Exp13: Ego obs, from scratch (POOR)
Config: No warm-start, ego obs_mode, vs collector, no shaping, ent_coef=0.02, 3.4M steps.
Result: Win rate 7–17%, avg score ~40–45. Learning from scratch with sparse reward is very slow.

### Exp14: MultiShipVecEnv + enriched obs, 100M steps (NO IMPROVEMENT)
Config: warmstart_enriched, enriched obs, MultiShipVecEnv, vs collector, no shaping, ent_coef=0.005, 100M steps.
Result: Started at 46% win rate (warm-start), briefly hit 60% at 12M, then **degraded to 27% by 100M**. Score declined from 114 to 71.

| Steps | Win % | Avg Score |
|-------|-------|-----------|
| 0.2M  | 46%   | 114       |
| 12M   | 60%   | 112       |
| 25M   | 23%   | 77        |
| 50M   | 44%   | 99        |
| 75M   | 50%   | 88        |
| 100M  | 27%   | 71        |

Even 100M steps with MultiShipVecEnv cannot overcome the sparse reward problem.

### Exp15: MultiShipVecEnv + ego obs, from scratch, 100M steps (POOR)
Config: No warm-start, ego obs, MultiShipVecEnv, vs collector, no shaping, ent_coef=0.01, 100M steps.
Result: Win rate 2–21%, avg score 12–58. Never learned to compete with collector opponent.

| Steps | Win % | Avg Score |
|-------|-------|-----------|
| 0.2M  | 21%   | 58        |
| 12M   | 4%    | 21        |
| 25M   | 13%   | 14        |
| 50M   | 15%   | 13        |
| 75M   | 2%    | 24        |
| 100M  | 15%   | 46        |

### Key Findings (3v3 — Warm-start Era)
1. **Weight remapping is critical**: Zero-padding new input features while preserving old feature positions maintains learned behavior perfectly.
2. **Shaping hurts in 3v3**: Approach/baseward shaping encourages pushing ANY asteroid in ANY direction. In 3v3, this feeds the opponent.
3. **Random opponent is too weak**: 92% win rate achieved from warm-start alone with no 3v3-specific training.
4. **Sparse reward cannot improve beyond warm-start**: Exp11/12/14 all show the same pattern — warm-start gives a decent starting point (~46–60% win rate vs collector), but PPO with sparse reward only degrades from there. Even 100M steps is not enough.
5. **MultiShipVecEnv doesn't help with sparse reward**: Exp14 (100M steps) performed no better than exp11 (12M steps). More data doesn't fix the signal-to-noise problem.
6. **Ego obs from scratch fails**: Without warm-start, ego obs + sparse reward learns almost nothing in 100M steps (exp15).

---

## Training Infrastructure Improvements (2026-03-24)

### MultiShipVecEnv Subprocess Workers
Replaced single-threaded game stepping with multiprocessing (forkserver). Each worker owns a chunk of games.
- 8 workers, 64 games: **3.4x speedup** (2,336 → 11,608 fps)
- Thread-based approach only gave 1.5x due to GIL

### Observation Improvements
- **Ego obs bug fixes**: Added missing `exists` flag (empty slots looked like asteroids at distance 0), replaced redundant `dist` with it, switched to absolute asteroid velocity (consistent with baseward_speed)
- **Enriched obs aggregate features** (6 new): `min_dist_to_our_base`, `min_dist_to_opp_base`, `best_baseward_speed_ours/theirs`, `n_asteroids_near_our/opp_base`. Gives value function direct access to "is scoring imminent" without learning min() over 20 asteroid slots.
- Enriched obs dim: 206 → 212

### Configurable Env Features
- `push_threshold`: action[2] > threshold to push (default 0.0 = 50% rate with untrained policy). 0.5 gives ~31%, reduces accidental feeding to opponent.
- `random_asteroid_velocity`: std of initial asteroid velocity in game units/tick. Creates natural scoring events from drift.
- `random_ship_positions`: randomize ship starting positions on own half.
- `random_side`: randomly assign agent to player 0 or 1 each episode.

---

## Entropy & Sparse Reward Experiments (2026-03-25)

### Exp18: Big model vs idle, no shaping (DIVERGED)
Config: 512×4 (1.8M params), enriched obs with aggregates, vs idle, no shaping, ent_coef=0.01, 30M steps.
Result: std exploded 1.0 → 8.0, entropy dominated reward signal. Policy became pure noise. Won 20-37% vs idle.
**Root cause**: ent_coef=0.01 gives entropy bonus of 0.043/step, larger than per-step reward of ~0.03. Entropy bonus overwhelmed sparse scoring signal.

### Entropy Sweep
Tested ent_coef = {0.01, 0.001, 0.0003, 0.0} for 5M steps each.
- 0.01: std explodes (confirmed)
- 0.001: std stable at ~0.93 (good)
- 0.0003: stable
- 0.0: stable
**Conclusion**: ent_coef must be < reward_per_step / entropy. For sparse reward, 0.001 is safe.

### Exp19: Long run with random asteroid velocity (DIVERGED)
Config: 512×4, ent_coef=0.01 (pre-fix), random_asteroid_velocity=3.0, push_threshold=0.5, no win/lose bonus, vs idle, 128 envs, 225M steps.
Result: std 1.0 → 8.0 again. Same entropy explosion. Asteroid velocity unit conversion was also broken (10x too slow).
**Bug fix**: velocity conversion was dividing by PPM when it should divide by PPM×0.1.

### Exp20: Fixed ent_coef + random setup (PARTIAL SUCCESS)
Config: 512×4, ent_coef=0.001, random_asteroid_velocity=3.0, random_ship_positions, push_threshold=0.5, vs idle, 128 envs (384 virtual), 360M steps.
Result: std stable (1.0 → 0.54). Win rate peaked at **65% at 70M steps**, then degraded to 40-50% due to high clip_fraction (0.34) / approx_kl (0.05).

| Steps | Win % | Avg Score | Std |
|-------|-------|-----------|-----|
| 0.8M  | 38%   | 57        | 1.0 |
| 46M   | 52%   | 39        | 0.80 |
| 70M   | 65%   | 50        | 0.65 |
| 136M  | 52%   | 42        | 0.59 |
| 225M  | 38%   | 38        | 0.55 |
| 360M  | 41%   | 30        | 0.54 |

**Key insight**: PPO from scratch learns to score (65% vs idle) but clip_fraction too high — lr too aggressive after initial learning.

### Exp21: Fine-tune exp20 best checkpoint (FLAT)
Config: Resume from exp20@70M, lr halved to 1.5e-4, 34M more steps.
Result: Win rate oscillated 44–65%, avg ~52%. Lower lr prevented degradation but couldn't improve further. Sparse reward signal insufficient.

### PPO Rollout Analysis
Detailed analysis of reward/value/advantage data from exp20@70M:
- **99.3% of steps have zero reward**. Only ~7 scoring events per 1000-step episode.
- Value function correctly anticipates scoring (V climbs before asteroid reaches base).
- But V(s) errors of ±10-20 create noisy advantages that drown out the sparse signal.
- `ent_coef=0.01` was fatal: entropy bonus > per-step reward signal.

---

## Behavioral Cloning + PPO (2026-03-26)

### BC Infrastructure
- Fast replay parser: vectorized obs building with caching (74x speedup on reload)
- Train/val split (90/10) with per-epoch logging
- TB logging: train/val loss, per-action-dim loss (ax, ay, push)
- Checkpoint saving every N epochs

### BC Data Collection
Organized 424 replays from competition and local games:
- `round1/top`: 70 competition replays (leader-vs-leader + us-vs-leaders)
- `round1/high`: 207 games (winner > 200 points)
- `round1/all`: 309 games
Both-sides extraction doubles data by cloning both players.

### BC Training: bc_r1_all_both_v2
Config: 309 replays × both sides = 1.8M samples, 512×4 network, lr=1e-3, 100 epochs, 90/10 val split.
Result: Train loss 0.40 → 0.25, val loss 0.37 → 0.28. **No overfitting** — val tracked train throughout. Best val at epoch 83 (0.2772).
Eval: mean_reward=72.58 vs idle.
Deterministic gameplay at epoch 15: 90 vs 45.

### Exp22: BC warm-start + PPO fine-tune (BEST — 100% WIN RATE)
Config: Resume from BC epoch 15, 512×4, enriched obs, ent_coef=0.001, lr=1.5e-4, random asteroids/ships/sides, vs idle, 128 envs, 100M steps.

| Steps | Win % | Avg Score | Std |
|-------|-------|-----------|-----|
| 0.8M  | 68%   | 90        | 1.0 |
| 10M   | 70%   | 96        | 0.94 |
| 20M   | 86%   | 124       | 0.87 |
| 29M   | 95%   | 166       | 0.81 |
| 38M   | **100%** | 203    | 0.75 |
| 57M   | 100%  | 255       | 0.64 |
| 76M   | 100%  | 288       | 0.54 |
| 96M   | 100%  | 320       | 0.47 |
| 100M  | 100%  | 306       | 0.45 |

### Exp23: vs Collector opponent (STRONG → COLLAPSED)
Config: Resume from exp22, vs collector, same env setup, lr=1.5e-4, ent_coef=0.001, 100M steps.
Result: **97-99% win rate for 85M steps**, scoring 270-310 vs collector. Then sudden collapse at ~90M — win rate crashed to 9%.

| Steps | Win % | Avg Score | Std | Clip Frac |
|-------|-------|-----------|-----|-----------|
| 0.8M  | 98%   | 270       | 0.45 | 0.14 |
| 29M   | 98%   | 293       | 0.37 | 0.16 |
| 57M   | 98%   | 284       | 0.31 | 0.22 |
| 76M   | 99%   | 293       | 0.28 | 0.25 |
| 85M   | 98%   | 310       | 0.27 | 0.23 |
| 95M   | **13%** | 42      | 0.27 | 0.27 |
| 100M  | 9%    | 39        | 0.27 | 0.29 |

**Collapse analysis**: std dropped to 0.27 (near-deterministic) while clip_fraction climbed to 0.29. The policy became too rigid to recover from bad updates. Self-reinforcing: slight degradation → bad data → worse updates → collapse.

**Best model**: `runs/exp23_vs_collector/checkpoints/train_84994560_steps.zip` — 98% win rate vs collector, det score 210 vs 30.

### Exp24: vs cpp:s3, MLP baseline (FLAT)
Config: Resume from exp23 best checkpoint (84M), net_arch [512,512,512,512], mixed opponents (80% cpp:s3, 10% idle, 10% collector), 128 envs, batch_size=2048, lr=1.5e-4, ent_coef=0.002, target_kl=0.015, 100M steps.

Result: **~55-64% win rate throughout**, no meaningful improvement over 100M steps. Scores ~415-517, oscillating without trend. Policy already competitive vs s3 from exp23 warmstart but PPO couldn't push further.

| Steps | Win % | Avg Score | Std   | Clip Frac |
|-------|-------|-----------|-------|-----------|
| 0.8M  | 59%   | 517       | 0.27  | 0.16      |
| 29M   | 55%   | 466       | 0.25  | 0.14      |
| 57M   | 57%   | 473       | 0.23  | 0.14      |
| 85M   | 59%   | 451       | 0.22  | 0.14      |
| 100M  | 54%   | 419       | 0.22  | 0.14      |

**Analysis**: std steadily decayed (0.27→0.22) with no win rate gain — policy collapsed toward a fixed strategy without improving. target_kl kept clip_fraction stable but couldn't drive exploration.

### Exp25: vs cpp:s3 with big model (NO TB LOGS)
Config: Resume from exp23 best checkpoint (84M), net_arch [512,512,512,512], same opponents as exp24, 512 envs, batch_size=8192, lr=7.5e-5, ent_coef=0.002, target_kl=0.015, 100M steps.

Result: Ran on cloud, no TensorBoard logs saved locally. Checkpoint exists at 100M steps (`runs/exp25_vs_s3_big/checkpoints/train_99993600_steps.zip`).

### Exp26: Continue exp25 training (NOT RUN)
Config: Resume from exp25@100M, same opponents and env setup, ent_coef bumped to 0.004, lr doubled to 1.5e-4, 200M more steps.

Rationale: Continue training with higher entropy and learning rate to push past any plateau from exp25's conservative hyperparameters. No run directory found.

### Exp27: Transformer architecture + PPO (FLAT — 10-20% WIN RATE)
Config: Transformer feature extractor (embed_dim=128, 2 layers, 4 heads), BC warmstart from bc_transformer_v2, mixed opponents (80% collector, 20% cpp:s3), 128 envs, lr=1.5e-4, ent_coef=0.002, target_kl=0.015, 100M steps. Ran ~49M steps.

Result: **Win rate stuck at 10-20%** across 49M steps. Score oscillated 56-150 with no upward trend. Reward stayed deeply negative. Transformer failed to learn beyond BC initialization.

| Steps | Win % | Avg Score | Std   | Clip Frac |
|-------|-------|-----------|-------|-----------|
| 0.8M  | 27%   | 150       | 1.00  | 0.07      |
| 10M   | 11%   | 88        | 1.00  | 0.07      |
| 20M   | 15%   | 84        | 0.99  | 0.12      |
| 30M   | 12%   | 76        | 0.98  | 0.04      |
| 40M   | 14%   | 65        | 0.96  | 0.02      |
| 49M   | 20%   | 96        | 0.94  | 0.02      |

**Analysis**: std started at ~1.0 (very high — BC warmstart didn't transfer well to transformer) and clip_fraction collapsed to 0.02 by 30M, meaning updates became negligibly small. The transformer architecture with CLS-token pooling couldn't effectively learn from PPO signal. Possible causes: (1) BC warmstart incompatible with transformer (trained separately), (2) entity tokenization loses spatial relationships the MLP captures, (3) CLS token bottleneck.

### Exp28: Transformer vs collector (FLAT — 7-16% WIN RATE)
Config: Same transformer setup as exp27, but vs pure collector opponent (no cpp:s3 mixing). BC warmstart from bc_transformer_v2, 128 envs, 100M steps. Ran ~38M steps.

Result: **Win rate 7-16%**, worse than exp27. Score drifted down from 94 to 55 over training. No learning signal.

| Steps | Win % | Avg Score | Std   | Clip Frac |
|-------|-------|-----------|-------|-----------|
| 0.8M  | 22%   | 94        | 1.00  | 0.08      |
| 10M   | 14%   | 62        | 1.00  | 0.07      |
| 20M   | 13%   | 59        | 1.00  | 0.10      |
| 30M   | 9%    | 48        | 1.00  | 0.08      |
| 38M   | 7%    | 55        | 0.99  | 0.04      |

**Analysis**: Even against pure collector (where MLP achieved 98% in exp23), the transformer couldn't learn. std stayed ~1.0 the entire run — the policy barely moved from random. Confirms transformer architecture needs fundamental changes: better BC pretraining, different pooling, or architectural modifications before PPO can build on it.

### Exp29: Transformer + reward scaling (BEST TRANSFORMER — 86% WIN RATE)
Config: Transformer (embed_dim=128), BC warmstart from bc_transformer_v2, vs collector, max_ticks=250, **score_weight=0.03** (100x reduction from 3.0), batch_size=512, 128 envs, 100M steps.

Result: **Reward scaling fixed transformer training.** Win rate climbed from 19% to 86%. Score reached 97. std finally dropped (1.0→0.87).

| Steps | Win % | Avg Score | Std   | Clip Frac | PG Loss |
|-------|-------|-----------|-------|-----------|---------|
| 0.8M  | 19%   | 27        | 1.00  | 0.10      | +0.003  |
| 25M   | 50%   | 55        | 0.97  | 0.07      | +0.004  |
| 50M   | 75%   | 77        | 0.93  | 0.05      | +0.001  |
| 75M   | 87%   | 92        | 0.89  | 0.04      | +0.002  |
| 100M  | 86%   | 97        | 0.87  | 0.06      | +0.004  |

**Key insight**: With score_weight=3.0, value_loss (57–329) dominated policy_gradient_loss (0.001–0.01) by ~10,000x. The value head's gradient drowned out the policy signal. Reducing score_weight to 0.03 brought value_loss to ~0.04–0.11, same order as policy loss. Also reduced max_ticks from 1000→250 and batch_size from 2048→512 (4 minibatches per epoch instead of 1).

### Exp30: Transformer + lower vf_coef (WEAKER)
Config: Same as exp29 but vf_coef=0.1 (default 0.5). 100M steps.

Result: **60% win rate** — worse than exp29's 86%. Lower vf_coef let the value head fall behind, producing noisier advantages.

| Steps | Win % | Avg Score | Std   | Clip Frac |
|-------|-------|-----------|-------|-----------|
| 0.8M  | 18%   | 29        | 1.00  | 0.11      |
| 50M   | 42%   | 48        | 0.92  | 0.04      |
| 100M  | 60%   | 66        | 0.86  | 0.02      |

### Exp31: Transformer vs easy opponents (98% WIN RATE)
Config: Same as exp29 but opponents = 90% idle / 10% collector. 100M steps.

Result: **98–100% win rate** against easy mix. Confirms transformer can learn with sufficient reward signal.

| Steps | Win % | Avg Score | Std   | Clip Frac |
|-------|-------|-----------|-------|-----------|
| 0.8M  | 35%   | 19        | 1.00  | 0.11      |
| 25M   | 90%   | 68        | 0.94  | 0.07      |
| 50M   | 97%   | 88        | 0.90  | 0.05      |
| 75M   | 98%   | 93        | 0.88  | 0.05      |
| 100M  | 98%   | 90        | 0.87  | 0.05      |

### Exp32: Transformer harder opponents from exp29 (79% WIN RATE)
Config: Resume from exp29, opponents = 70% collector / 30% cpp:s3, vf_coef=0.5. 100M steps.

Result: **79% win rate**, score ~100. Policy gradient stayed positive — policy not actively improving. Eval reward 78.21.

| Steps | Win % | Avg Score | Std   | VF Loss | PG Loss |
|-------|-------|-----------|-------|---------|---------|
| 0.8M  | 79%   | 95        | 0.87  | 0.049   | +0.001  |
| 25M   | 73%   | 102       | 0.86  | 0.085   | +0.004  |
| 50M   | 82%   | 114       | 0.84  | 0.087   | +0.003  |
| 75M   | 75%   | 100       | 0.82  | 0.082   | +0.004  |
| 100M  | 79%   | 100       | 0.81  | 0.079   | +0.003  |

### Exp33: Transformer harder opponents from exp31 (71% WIN RATE)
Config: Resume from exp31 (easy opponents), opponents = 70% collector / 30% cpp:s3, device=auto (MPS). 100M steps.

Result: **71% win rate** — weaker than exp32. Easy-opponent warmstart (exp31) transferred worse than collector-trained warmstart (exp29). Eval reward 27.87.

| Steps | Win % | Avg Score | Std   | VF Loss | PG Loss |
|-------|-------|-----------|-------|---------|---------|
| 0.8M  | 63%   | 105       | 0.87  | 0.068   | +0.005  |
| 25M   | 80%   | 117       | 0.85  | 0.092   | +0.002  |
| 50M   | 73%   | 108       | 0.84  | 0.098   | +0.002  |
| 75M   | 67%   | 99        | 0.82  | 0.100   | +0.003  |
| 100M  | 71%   | 101       | 0.81  | 0.089   | +0.005  |

### Exp34: Transformer with value warmup (80% WIN RATE — BEST vs HARDER)
Config: Resume from exp29, opponents = 70% collector / 30% cpp:s3, device=auto (MPS). **Phase 1**: 10M steps with frozen policy (value head only). **Phase 2**: 100M steps full PPO.

Result: **80% win rate** with policy gradient going **negative** (improving). Value warmup helped the critic adapt to harder opponents before policy updates began. Eval reward 52.91.

Phase 1 (value warmup, 10M steps): Win rate held at ~70% (frozen policy), value_loss 0.048→0.063, std constant at 0.87.

Phase 2 (full PPO, 100M steps):

| Steps | Win % | Avg Score | Std   | VF Loss | PG Loss |
|-------|-------|-----------|-------|---------|---------|
| 0.8M  | 72%   | 106       | 0.87  | 0.063   | +0.004  |
| 25M   | 77%   | 108       | 0.85  | 0.074   | +0.002  |
| 50M   | 79%   | 105       | 0.83  | 0.073   | +0.001  |
| 75M   | 78%   | 101       | 0.81  | 0.074   | +0.000  |
| 100M  | 80%   | 106       | 0.80  | 0.074   | **-0.001** |

**Analysis**: Only experiment where PG loss went negative vs harder opponents. The 10M value warmup gave the critic a head start, producing better advantage estimates. Exp32 (no warmup) had PG loss stuck at +0.003.

### Exp35: Transformer long value warmup (STOPPED — SLOW CONVERGENCE)
Config: Same as exp34 but longer: **Phase 1**: 50M steps frozen policy. **Phase 2**: 500M steps full PPO. lr=1.5e-4.

Result: Stopped at 363M into phase 2. **80% win rate**, score 115. PG loss stayed positive (+0.003) throughout — lr too high for batch_size=512, causing noisy updates that prevented stable improvement.

| Phase | Steps | Win % | Avg Score | Std   | VF Loss | PG Loss |
|-------|-------|-------|-----------|-------|---------|---------|
| warmup | 50M  | 66%   | 100       | 0.87  | 0.068   | 0.000   |
| train  | 33M  | 78%   | 105       | 0.85  | 0.080   | +0.004  |
| train  | 100M | 71%   | 92        | 0.81  | 0.081   | +0.004  |
| train  | 200M | 81%   | 116       | 0.77  | 0.070   | +0.005  |
| train  | 300M | 90%   | 115       | 0.75  | 0.072   | +0.002  |
| train  | 363M | 80%   | 115       | 0.74  | 0.068   | +0.003  |

### Exp36: Transformer low lr (BEST POLICY — 89% vs mixed, stopped at 134M)
Config: Same as exp35 but **lr=3.75e-5** (4x lower, matching linear scaling for batch_size=512). 50M value warmup + 500M train. Stopped at 134M into phase 2.

Result: **89% win rate** vs 70% collector / 30% s3, score 126. Best checkpoint at 130M steps.

| Phase | Steps | Win % | Avg Score | Std   | VF Loss | PG Loss | Clip Frac |
|-------|-------|-------|-----------|-------|---------|---------|-----------|
| warmup | 50M  | 75%   | 103       | 0.87  | 0.067   | 0.000   | —         |
| train  | 11M  | 78%   | 104       | 0.86  | 0.070   | +0.001  | 0.031     |
| train  | 32M  | 88%   | 121       | 0.84  | 0.076   | +0.001  | 0.030     |
| train  | 65M  | 83%   | 125       | 0.81  | 0.071   | +0.001  | 0.023     |
| train  | 97M  | 87%   | 132       | 0.80  | 0.067   | +0.002  | 0.042     |
| train  | 119M | 93%   | 133       | 0.79  | 0.062   | +0.001  | 0.046     |
| train  | 134M | 89%   | 126       | 0.78  | 0.062   | +0.002  | 0.046     |

**Benchmark** (10 games each, checkpoint at 110M):

| Opponent | Description | Wins | Avg Score |
|----------|-------------|------|-----------|
| idle | No-op | **10/10** | 160 vs 11 |
| collector | Greedy bot | **10/10** | 136 vs 35 |
| cpp:s1 | Basic greedy | **8/10** | 167 vs 127 |
| cpp:s2 | Close push | **9/10** | 171 vs 130 |
| cpp:s3 | Opponent tracking | **4/10** | 157 vs 152 |
| cpp:s5 | Optimized 3-collector | **6/10** | 136 vs 137 |
| cpp:s10 | MPC + CEM + camper | **8/10** | 116 vs 89 |
| cpp:s18 | Swept MPC (4th place R1) | **3/10** | 96 vs 120 |

**Analysis**: The 4x lr reduction was the key improvement. With lr=1.5e-4, PG loss hovered at +0.003–0.005 (policy degrading). With lr=3.75e-5, PG loss stays at +0.001 (near-neutral to slightly improving). Beats MPC opponents (s10: 80%) but struggles against heuristic tricks (s3: steal detection, s5: anti-disruptor) and loses to s18 (camper + swept MPC). Next step: train against harder opponent mix.

### Key Findings (BC + PPO Era)
1. **BC provides the critical bootstrap**: PPO from scratch plateaus at ~65% vs idle. BC warm-start gives 68% from the start, and PPO improves it to 100%.
2. **Both-sides data works**: Training on both player perspectives (1.8M samples) generalizes well.
3. **No overfitting in BC**: With 1.8M samples and 1.8M model params, val loss tracks train loss for 100 epochs.
4. **ent_coef=0.001 is essential**: 0.01 causes entropy explosion with sparse reward. 0.001 keeps std stable.
5. **Low lr after BC**: 1.5e-4 prevents destroying BC-learned behavior while allowing gradual improvement.
6. **Random env setup helps**: Random asteroid velocity, ship positions, and sides increase diversity and prevent overfitting to specific initial conditions.
7. **Late-training collapse**: When std drops below ~0.3 and clip_fraction exceeds ~0.25, the policy becomes fragile. Need target_kl, higher ent_coef, or lr decay for long runs.

### Key Findings (Transformer Era)
1. **Reward scaling is critical**: With score_weight=3.0, value_loss dominated by ~10,000x, drowning policy gradient signal. score_weight=0.03 balanced the loss components and enabled learning.
2. **Shorter episodes help**: max_ticks=250 (vs 1000) reduces return variance and makes value estimation easier.
3. **Minibatch diversity matters**: batch_size=512 with n_steps=2048 gives 4 minibatches per epoch vs 1 with batch_size=2048.
4. **vf_coef=0.5 > 0.1**: Lower vf_coef hurt — the value head needs sufficient gradient to keep up.
5. **Transformer BC warmstart is weak**: std starts at ~1.0 (near-random). MLP BC warmstart gives std ~0.3 immediately. Transformer needs PPO to do more work.
6. **Value warmup helps**: Freezing policy for 10–50M steps while training only the value head gives the critic a head start on new opponents, producing better advantages for subsequent policy updates.
7. **Collector-trained warmstart > easy warmstart**: exp29 (vs collector) transferred better to harder opponents than exp31 (vs 90% idle).
8. **lr must scale with batch_size**: lr=1.5e-4 with batch_size=512 was too high — PG loss stayed positive. lr=3.75e-5 (4x lower, matching linear scaling rule) converged to 93% in 119M steps where the higher lr took 300M for 90%.
9. **Beats MPC but not heuristics**: The transformer beats s10 (MPC+CEM) 80% but loses to s3 (steal detection) and s18 (camper+swept MPC). Training against harder opponent mixes is needed.
10. **Next**: Train against weighted mix of s18/s3/s5/s10/collector from exp36 best checkpoint.
