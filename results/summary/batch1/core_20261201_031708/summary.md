# Results: batch batch1

Test evaluation: 20 deterministic episodes per model, reset seeds from 10000, original Walker2d-v5.

**± is the standard deviation across training seeds** (not shown for one seed). Three seeds give only a rough idea of variability.

## Equal budget: about 500k environment steps

| Algorithm | Seeds | Steps | Reward | Length | Distance (m) | Velocity (m/s) | Control cost | Fall rate | Mean curve reward to 500k | Reached 1000 (seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| SAC | 3 | 500,000 | 3069.7 ± 473.7 | 787.3 ± 38.8 | 18.28 ± 3.53 | 2.66 ± 0.47 | 2.50 ± 0.11 | 0.33 ± 0.15 | 1714.4 ± 482.7 | 3/3 |
| PPO | 3 | 501,760 | 1454.4 ± 343.2 | 557.9 ± 156.3 | 7.20 ± 1.51 | 1.60 ± 0.16 | 2.40 ± 0.66 | 0.88 ± 0.16 | 745.5 ± 229.4 | 3/3 |
| PPO + VecNormalize | 3 | 501,760 | 1076.7 ± 107.6 | 295.8 ± 33.9 | 6.26 ± 0.60 | 2.56 ± 0.23 | 0.98 ± 0.14 | 1.00 ± 0.00 | 777.8 ± 263.1 | 3/3 |
| REINFORCE + baseline | 3 | 500,117 | 248.8 ± 4.1 | 134.6 ± 5.2 | 0.92 ± 0.01 | 0.86 ± 0.04 | 0.17 ± 0.07 | 1.00 ± 0.00 | 244.5 ± 3.7 | 0/3 |
| Q-learning (reduced) | 3 | 500,170 | 241.8 ± 139.1 | 207.2 ± 43.7 | 0.29 ± 0.77 | 0.11 ± 0.47 | 0.82 ± 0.27 | 1.00 ± 0.00 | 229.9 ± 30.7 | 0/3 |
| REINFORCE | 3 | 500,110 | 237.4 ± 19.6 | 129.5 ± 5.9 | 0.87 ± 0.11 | 0.84 ± 0.07 | 0.21 ± 0.12 | 1.00 ± 0.00 | 229.9 ± 24.3 | 0/3 |
| SARSA (reduced) | 3 | 500,073 | 188.0 ± 101.3 | 205.6 ± 49.3 | -0.13 ± 0.42 | -0.14 ± 0.27 | 0.89 ± 0.28 | 1.00 ± 0.00 | 173.2 ± 8.2 | 0/3 |
| One-step actor-critic | 3 | 500,115 | 144.8 ± 185.8 | 170.8 ± 76.7 | -0.19 ± 1.03 | -0.33 ± 0.78 | 1.00 ± 0.47 | 1.00 ± 0.00 | 127.6 ± 40.8 | 0/3 |
| Double DQN (729 actions) | 3 | 500,000 | 48.8 ± 3.0 | 95.8 ± 45.0 | -0.36 ± 0.38 | -0.36 ± 0.33 | 0.39 ± 0.18 | 1.00 ± 0.00 | 27.3 ± 7.9 | 0/3 |
| DQN (729 actions) | 3 | 500,000 | 13.9 ± 23.4 | 67.2 ± 61.7 | -0.42 ± 0.31 | -1.03 ± 0.43 | 0.31 ± 0.31 | 1.00 ± 0.00 | 31.9 ± 10.6 | 0/3 |

## Final models (budgets differ: see Steps)

| Algorithm | Seeds | Steps | Reward | Length | Distance (m) | Velocity (m/s) | Control cost | Fall rate | Mean curve reward to 500k | Reached 1000 (seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| SAC | 3 | 500,000 | 3069.7 ± 473.7 | 787.3 ± 38.8 | 18.28 ± 3.53 | 2.66 ± 0.47 | 2.50 ± 0.11 | 0.33 ± 0.15 | 1714.4 ± 482.7 | 3/3 |
| PPO + VecNormalize | 3 | 1,001,472 | 2842.7 ± 1173.3 | 713.3 ± 229.3 | 17.06 ± 7.56 | 2.89 ± 0.34 | 2.69 ± 1.29 | 0.57 ± 0.48 | 777.8 ± 263.1 | 3/3 |
| PPO | 3 | 1,001,472 | 2282.4 ± 1365.1 | 629.6 ± 321.2 | 13.25 ± 8.36 | 2.45 ± 0.38 | 2.71 ± 1.55 | 0.62 ± 0.50 | 745.5 ± 229.4 | 3/3 |
| REINFORCE + baseline | 3 | 500,117 | 248.8 ± 4.1 | 134.6 ± 5.2 | 0.92 ± 0.01 | 0.86 ± 0.04 | 0.17 ± 0.07 | 1.00 ± 0.00 | 244.5 ± 3.7 | 0/3 |
| Q-learning (reduced) | 3 | 500,170 | 241.8 ± 139.1 | 207.2 ± 43.7 | 0.29 ± 0.77 | 0.11 ± 0.47 | 0.82 ± 0.27 | 1.00 ± 0.00 | 229.9 ± 30.7 | 0/3 |
| REINFORCE | 3 | 500,110 | 237.4 ± 19.6 | 129.5 ± 5.9 | 0.87 ± 0.11 | 0.84 ± 0.07 | 0.21 ± 0.12 | 1.00 ± 0.00 | 229.9 ± 24.3 | 0/3 |
| SARSA (reduced) | 3 | 500,073 | 188.0 ± 101.3 | 205.6 ± 49.3 | -0.13 ± 0.42 | -0.14 ± 0.27 | 0.89 ± 0.28 | 1.00 ± 0.00 | 173.2 ± 8.2 | 0/3 |
| One-step actor-critic | 3 | 500,115 | 144.8 ± 185.8 | 170.8 ± 76.7 | -0.19 ± 1.03 | -0.33 ± 0.78 | 1.00 ± 0.47 | 1.00 ± 0.00 | 127.6 ± 40.8 | 0/3 |
| Double DQN (729 actions) | 3 | 500,000 | 48.8 ± 3.0 | 95.8 ± 45.0 | -0.36 ± 0.38 | -0.36 ± 0.33 | 0.39 ± 0.18 | 1.00 ± 0.00 | 27.3 ± 7.9 | 0/3 |
| DQN (729 actions) | 3 | 500,000 | 13.9 ± 23.4 | 67.2 ± 61.7 | -0.42 ± 0.31 | -1.03 ± 0.43 | 0.31 ± 0.31 | 1.00 ± 0.00 | 31.9 ± 10.6 | 0/3 |

## Runs without a test evaluation

a2c_seed42, a2c_seed43, a2c_seed44, td3_seed42, td3_seed43, td3_seed44

Training times include periodic evaluation and were measured while other jobs shared the CPU, so they are not a fair speed comparison. 'Reached 1000' uses the development-seed training curve.
