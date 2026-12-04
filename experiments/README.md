# Experiment job files

Job files are read by [`run_experiments.py`](../run_experiments.py) with `--spec`. Named settings are defined in [`variants.py`](../variants.py).

| File | Contents |
|---|---|
| `batch2.json` | Screening trials (group names start with `screen_`), then the retraining runs chosen from them |

## Selection rule (written on 1 Dec 2026, before any screening result)
1. Screening uses training seed 42 only and **development** evaluation seeds. Screening runs are never scored on the test seeds.
2. Score = mean development reward over the **last three** evaluation points.
3. Reference = the batch1 run of the same algorithm, seed 42, scored the same way at the same step. For Q-learning and SARSA the screening budget is 2M steps and the reference is the 500k batch1 run, so the budgets differ.
4. Per algorithm, the variant with the highest score is "promising" if it beats the reference by at least 20%. Only promising variants are retrained with seeds 42, 43 and 44.
5. DQN and Double DQN must use the **same** variant: the one with the highest average of their two scores. This keeps the comparison between the two targets fair.
6. Retrained runs are scored once on the test seeds (10000–10019).

Limits: one screening seed is a noisy basis for a choice. Seed 42 is reused in retraining, so seeds 43 and 44 are the cleaner evidence.

## Second DQN / Double DQN round (written on 1 Dec 2026, before its results)
**Why:** the first-round setting screened well at 200k steps, but at 500k its development reward rose and then fell back, and 4 of the 6 retrained models have very large Q-values ([check](../results/analysis/improved_dqn_q/q_values.json)). *Correction, added after the round: three models had mean max-Q above 5,000, two more were at 161 and 336, and one was at 27. The rule below was not changed.*

- Group names start with `screen2_`. The variants keep the first-round setting and add: slow target updates (`soft`), 3-step returns (`nstep3`), or both with gamma 0.98 (`stable`).
- Budget: the full **500k** steps, because the 200k screening missed the later fall.
- Same score and the same shared-variant rule. Reference = the first-round retrained run (`batch2_improved_<algo>`, seed 42).
- Retrain with three seeds (`improved2_dqn`, `improved2_ddqn`) only if the shared variant's average score is at least 20% above the references' average. First-round results are kept either way.
