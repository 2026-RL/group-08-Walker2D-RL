# Before and after (test seeds 10000-10019, original environment)

± across 3 training seeds. 'Original' is batch1. Rows whose step counts differ are not equal-budget comparisons.

| Algorithm | Variant | Steps (orig → new) | Reward orig | Reward new | Falls % orig | Falls % new | Speed orig | Speed new |
|---|---|---|---|---|---|---|---|---|
| PPO | ppo_decay | 501,760 → 501,760 | 1454.4 ± 343.2 | 3861.8 ± 2128.7 | 88.3 ± 16.1 | 33.3 ± 57.7 | 1.6 ± 0.2 | 3.6 ± 0.8 |
| A2C | a2c_norm8 | 500,000 → 500,000 | 202.7 ± 175.7 | 1656.6 ± 408.1 | 100.0 ± 0.0 | 40.0 ± 52.9 | 0.2 ± 1.0 | 1.2 ± 0.5 |
| REINFORCE | r_batch_nodisc | 500,193 → 502,629 | 237.4 ± 19.6 | 385.7 ± 40.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.8 ± 0.1 | 0.7 ± 0.3 |
| REINFORCE + baseline | rb_batch_nodisc | 500,198 → 502,812 | 248.8 ± 4.1 | 505.6 ± 43.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.9 ± 0.0 | 1.3 ± 0.2 |
| Actor-critic | ac_bounded | 500,001 → 500,074 | 144.8 ± 185.8 | 343.3 ± 250.7 | 100.0 ± 0.0 | 96.7 ± 5.8 | -0.3 ± 0.8 | 0.1 ± 0.6 |
| DQN | dqn_a64_norm_nstep3 | 500,000 → 500,000 | 13.9 ± 23.4 | 1148.9 ± 356.5 | 100.0 ± 0.0 | 71.7 ± 16.1 | -1.0 ± 0.4 | 0.7 ± 0.5 |
| Double DQN | ddqn_a64_norm_nstep3 | 500,000 → 500,000 | 48.8 ± 3.0 | 1222.2 ± 644.8 | 100.0 ± 0.0 | 81.7 ± 16.1 | -0.4 ± 0.3 | 1.2 ± 0.5 |
| SARSA | sarsa_long | 500,064 → 2,000,266 | 188.0 ± 101.3 | 201.9 ± 100.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | -0.1 ± 0.3 | -0.1 ± 0.3 |
