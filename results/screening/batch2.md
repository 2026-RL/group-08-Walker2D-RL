# Screening results: batch2 (one seed each; development seeds)

Rule: experiments/README.md.

## Round 1 (reference: first-batch run of the same algorithm)

| Algorithm | Variant | Steps | Score | Mean length | Falls at last point | Reference (step) | Ratio | Promising | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| a2c | a2c_norm8 | 500,000 | 867 | 534 | 0/10 | 278 (500,000) | 3.12 | yes | 4.1 |
| a2c | a2c_smallstd | 500,000 | 833 | 316 | 10/10 | 278 (500,000) | 3.00 | no | 3.8 |
| a2c | a2c_long_rollout | 500,000 | 376 | 197 | 10/10 | 278 (500,000) | 1.35 | no | 3.6 |
| actor_critic | ac_bounded | 200,000 | 615 | 491 | 10/10 | 119 (200,067) | 5.18 | yes | 10.8 |
| actor_critic | ac_bounded_slow | 200,000 | 411 | 254 | 10/10 | 119 (200,067) | 3.46 | no | 10.6 |
| actor_critic | ac_scaled | 200,000 | 337 | 202 | 10/10 | 119 (200,067) | 2.84 | no | 11.0 |
| ddqn | ddqn_a64_norm | 200,000 | 295 | 238 | 10/10 | 5 (200,000) | 54.88 | yes | 5.6 |
| ddqn | ddqn_a64 | 200,000 | 123 | 86 | 10/10 | 5 (200,000) | 22.81 | no | 5.0 |
| ddqn | ddqn_a729_norm | 200,000 | 84 | 91 | 10/10 | 5 (200,000) | 15.64 | no | 9.4 |
| dqn | dqn_a64_norm | 200,000 | 138 | 109 | 10/10 | 18 (200,000) | 7.66 | yes | 5.2 |
| dqn | dqn_a64 | 200,000 | 63 | 69 | 10/10 | 18 (200,000) | 3.47 | no | 4.8 |
| dqn | dqn_a729_norm | 200,000 | 12 | 33 | 10/10 | 18 (200,000) | 0.64 | no | 8.2 |
| ppo | ppo_decay | 500,000 | 5215 | 1000 | 0/10 | 1225 (501,760) | 4.26 | yes | 12.4 |
| ppo | ppo_lowstd | 500,000 | 4052 | 1000 | 0/10 | 1225 (501,760) | 3.31 | no | 12.7 |
| ppo | ppo_gamma995 | 500,000 | 2956 | 1000 | 0/10 | 1225 (501,760) | 2.41 | no | 12.7 |
| ppo | ppo_8env | 500,000 | 2343 | 820 | 6/10 | 1225 (501,760) | 1.91 | no | 4.3 |
| ppo | ppo_smallstep | 500,000 | 1732 | 551 | 10/10 | 1225 (501,760) | 1.41 | no | 16.4 |
| q_learning | q_visit | 2,000,000 | 82 | 187 | 10/10 | 219 (500,037) | 0.37 | no | 10.5 |
| q_learning | q_long | 2,000,000 | 77 | 151 | 10/10 | 219 (500,037) | 0.35 | no | 10.3 |
| reinforce | r_batch_nodisc | 500,000 | 348 | 176 | 10/10 | 248 (500,193) | 1.40 | yes | 3.9 |
| reinforce | r_batch | 500,000 | 340 | 238 | 10/10 | 248 (500,193) | 1.37 | no | 3.6 |
| reinforce_baseline | rb_batch_nodisc | 500,000 | 545 | 233 | 10/10 | 245 (500,198) | 2.23 | yes | 5.3 |
| reinforce_baseline | rb_batch_small | 500,000 | 426 | 190 | 10/10 | 245 (500,198) | 1.74 | no | 5.3 |
| reinforce_baseline | rb_batch | 500,000 | 396 | 185 | 10/10 | 245 (500,198) | 1.62 | no | 5.7 |
| reinforce_baseline | rb_critic | 500,000 | 280 | 162 | 10/10 | 245 (500,198) | 1.14 | no | 5.8 |
| sarsa | sarsa_long | 2,000,000 | 228 | 221 | 10/10 | 110 (500,064) | 2.07 | yes | 9.9 |
| sarsa | sarsa_visit | 2,000,000 | 103 | 164 | 10/10 | 110 (500,064) | 0.94 | no | 9.8 |

## Round 2, DQN and Double DQN (reference: round-1 retrained run)

| Algorithm | Variant | Steps | Score | Mean length | Falls at last point | Reference (step) | Ratio | Promising | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| ddqn | ddqn_a64_norm_nstep3 | 500,000 | 1632 | 633 | 7/10 | 46 (500,000) | 35.53 | yes | 18.4 |
| ddqn | ddqn_a64_norm_stable | 500,000 | 360 | 150 | 10/10 | 46 (500,000) | 7.85 | no | 18.4 |
| ddqn | ddqn_a64_norm_soft | 500,000 | -10 | 17 | 10/10 | 46 (500,000) | -0.23 | no | 19.9 |
| dqn | dqn_a64_norm_nstep3 | 500,000 | 1141 | 587 | 9/10 | 62 (500,000) | 18.46 | yes | 15.9 |
| dqn | dqn_a64_norm_stable | 500,000 | 278 | 122 | 10/10 | 62 (500,000) | 4.50 | no | 17.6 |
| dqn | dqn_a64_norm_soft | 500,000 | -10 | 17 | 10/10 | 62 (500,000) | -0.17 | no | 18.8 |
