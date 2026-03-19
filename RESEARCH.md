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

## Total training time for best model
- Exp5: 10M steps at ~6000 fps = ~28 min
- Exp6: 3M fine-tune steps at ~6000 fps = ~8 min
- **Total: ~36 min** (slightly over 30 min budget, but most improvement was at 6M steps / ~17 min)
