# Sample efficiency (development seeds, evaluations about every 25k-50k steps)

'First' means the first evaluation point at or above the level; a later point can be lower. Wall-clock minutes depend on how many runs shared the CPU.

| Batch | Group | Budget | Mean reward, first 500k | Seeds reaching 1000 (median steps) | Seeds reaching 3000 (median steps) | Train min / seed |
|---|---|---|---|---|---|---|
| batch1 | td3 | 500,000 | 2454 | 3/3 (125k) | 3/3 (250k) | 146 |
| batch2 | shape_probe_healthy3 | 1,000,000 | 2253 | 3/3 (127k) | 3/3 (276k) | 32 |
| batch2 | improved_ppo | 500,000 | 1851 | 3/3 (201k) | 2/3 (313k) | 16 |
| batch1 | sac | 500,000 | 1715 | 3/3 (250k) | 3/3 (350k) | 154 |
| batch2 | shape_walk | 1,000,000 | 1604 | 2/3 (152k) | 1/3 (201k) | 27 |
| batch2 | shape_noflight | 1,000,000 | 1565 | 3/3 (201k) | 0/3 | 28 |
| batch2 | shape_effort | 1,000,000 | 1320 | 3/3 (252k) | 3/3 (451k) | 30 |
| batch2 | shape_none | 1,000,000 | 1272 | 3/3 (301k) | 3/3 (451k) | 30 |
| batch1 | ppo_vecnorm | 1,000,000 | 778 | 3/3 (475k) | 1/3 (526k) | 30 |
| batch1 | ppo | 1,000,000 | 745 | 3/3 (377k) | 3/3 (676k) | 27 |
| batch2 | improved_a2c | 500,000 | 609 | 3/3 (100k) | 0/3 | 5 |
| batch2 | improved2_ddqn | 500,000 | 506 | 2/3 (400k) | 0/3 | 20 |
| batch2 | improved2_dqn | 500,000 | 434 | 2/3 (475k) | 0/3 | 19 |
| batch2 | improved_reinforce | 500,000 | 365 | 1/3 (204k) | 0/3 | 5 |
| batch2 | improved_reinforce_baseline | 500,000 | 362 | 0/3 | 0/3 | 6 |
| batch2 | improved_actor_critic | 500,000 | 340 | 2/3 (200k) | 0/3 | 33 |
| batch1 | reinforce_baseline | 500,000 | 245 | 0/3 | 0/3 | 4 |
| batch1 | q_learning | 500,000 | 230 | 0/3 | 0/3 | 2 |
| batch1 | reinforce | 500,000 | 230 | 0/3 | 0/3 | 4 |
| batch2 | improved_sarsa | 2,000,000 | 227 | 1/3 (325k) | 0/3 | 9 |
| batch1 | a2c | 500,000 | 191 | 0/3 | 0/3 | 15 |
| batch1 | sarsa | 500,000 | 173 | 0/3 | 0/3 | 2 |
| batch1 | actor_critic | 500,000 | 128 | 0/3 | 0/3 | 30 |
| batch2 | improved_ddqn | 500,000 | 92 | 0/3 | 0/3 | 19 |
| batch2 | improved_dqn | 500,000 | 54 | 0/3 | 0/3 | 18 |
| batch1 | dqn | 500,000 | 32 | 0/3 | 0/3 | 26 |
| batch1 | ddqn | 500,000 | 27 | 0/3 | 0/3 | 31 |
