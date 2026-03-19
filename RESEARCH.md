# Research Log

## Experiment Results (2026-03-19)

Evaluated all models: 50 games each vs idle opponent, max_ticks=128, deterministic.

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

### Observations

- **big_v1** is the best so far (net=[256,256], longer training). Scores in 20% of games.
- The three `rl_noshaped_*` runs (hient/lowent/tinylr) perform identically — suggests the no-shaping PPO variants converged to a similar policy regardless of entropy/lr tuning.
- Behavior cloning alone (`imitate_v1/v2`) is competitive with RL-finetuned versions (`rl_imitate_*`), hinting BC provides a decent starting policy but RL fine-tuning isn't adding much yet.
- `shaped_v1/v2/v3` underperform the unshaped variants — reward shaping may need tuning (scales too small, or shaping signal conflicts with scoring objective at these training durations).
- `spawn_v1` and `default` (100k steps, net=[64,64]) score 0 — too little training or too small network.

### Next steps

- Try the multi-phase pipeline: BC pretrain → PPO with strong shaping → PPO without shaping (`configs/bc_then_ppo.yaml`).
- Increase training budget for shaped runs to see if they eventually overtake unshaped.
- Experiment with `spawn_behind_asteroid` + shaping to accelerate early learning.
