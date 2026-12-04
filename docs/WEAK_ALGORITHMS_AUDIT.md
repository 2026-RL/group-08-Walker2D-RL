# Weak algorithms: audit and proposed fixes

Date: 2026-12-01. Sections 1–4 are the audit of batch1 **as written before any retraining**. What happened when the fixes were run is in section 5.

Method: review of the update code, plus read-only checks of the saved final models on development seeds. Script and raw output: [`results/analysis/weak_algorithm_audit/`](../results/analysis/weak_algorithm_audit/output.txt). Each rollout check is small (1–5 episodes per model).

## 1. Code review
No error was found in the reviewed update rules: returns-to-go, the REINFORCE and actor-critic updates, the tabular TD update, and the Double DQN target. Some of these also have unit tests. The problems found are **design and setting weaknesses**.

## 2. Findings
| Method | Measured | Likely reason (interpretation) |
|---|---|---|
| REINFORCE with baseline | The critic's average prediction matches the average return (about 100), but its explained variance is −0.03 to 0.00. It does not tell states apart, so it acts like a constant baseline. | The code gives the critic **one gradient step per episode**. This probably explains why the baseline changed so little. |
| REINFORCE | Noise stayed at 0.59–0.60 (start 0.61); about 2,700–3,100 updates per run | Too few, noisy updates; discount factor `γ^t` also down-weights later steps; no observation normalization |
| One-step actor-critic | 83–100% of mean action values at or beyond the limit (earlier diagnostic); critic explained variance 0.23–0.39 | Per-step updates on correlated data push an unbounded mean far outside the action range |
| A2C | 96–100% of mean action values at or beyond the limit | Same saturation pattern. Run with library defaults: one environment, 5-step updates, no normalization |
| DQN | First-state Q-value **740,000 to 4,760,000**. The greedy episodes' actual discounted returns were −8 to 2. Only 3–9 different actions used. | **Q-value divergence.** Taking a maximum over 729 noisy estimates and bootstrapping from it can cause it |
| Double DQN | First-state Q-value 276–299; actual returns 26–57. 25–52 different actions used. | Still overestimates about 5–11 times, but did not blow up. Matches the purpose of Double DQN (L04 p46) |
| Q-learning, SARSA | 42–53% of states ever visited; 92–95% of visits fall in 100 states; only 35–47 states have at least 900 visits (100 per action on average) | Little data for most states, on top of the information lost by the state reduction |

The DQN against Double DQN contrast is the clearest academic finding here: the two share all settings and differ in the target. It was seen in all 3 seeds of each. It does not mean Double DQN learned to walk: both fell in every test episode.

## 3. Targeted fixes
Change as little as possible, so each result stays explainable.

| Priority | Method | Change | Pilot passes if (development seeds, 150k steps) |
|---|---|---|---|
| 1 | REINFORCE with baseline (and REINFORCE) | Several critic minibatch steps per update; running observation normalization; update from a batch of about 10 episodes with normalized advantages (plain REINFORCE: normalization and batching only) | Critic explained variance above 0.5; reward above 300 (current plateau about 250) |
| 2 | Actor-critic | Bound the mean with tanh; running observation normalization; actor learning rate 1e-4. Keep the one-step TD update from L05 | Mean at the limit under 20% of values; reward above 300 |
| 3 | DQN and Double DQN | Same change for both: 64 actions (each joint −0.5 or +0.5) and observation normalization | Q-values stay below 1,000; reward above 250 |
| 4 | A2C | Observation and reward normalization and 8 environments (needs a small code change) | Reward above 500 |
| 5 (optional) | Q-learning, SARSA | 2M steps and a step size that shrinks with visit count | No pilot (cheap); gains expected to be limited |
| Optional | PPO (unstable, not weak) | 2M steps with learning-rate decay | Fewer falls on development seeds |

The thresholds are our proposed stop rules, not established standards. Reducing DQN to 64 actions changes the problem, so report it as a new variant.

## 4. Efficient retraining plan and budgets
Rules: new batch name (batch1 stays unchanged); choose using development seeds only; run the test seeds once per final variant; report original and improved results side by side, and say that only these methods received extra tuning.

Times use throughput measured in batch1 while several runs shared the CPU. Times for changed code are **estimates**. "Process time" is the sum over runs; "wall time" assumes up to 6 runs at once.

| Step | Runs | Process time | Wall time |
|---|---|---|---|
| 0. Code, unit tests, smoke runs | none | — | 2–3 h of work |
| 1. Pilot: seed 42, 150k steps, priorities 1–4 | 6 (both REINFORCE versions, actor-critic, DQN, DDQN, A2C) | about 35 min | **10–15 min** |
| 2. Passing variants only: 3 seeds × 500k | up to 18 | up to about 6 h | **1–1.5 h** |
| 3a. Optional: tabular, 2M steps | 6 | about 1 h | 10–15 min |
| 3b. Optional: PPO, 2M steps | 3 | about 3 h | about 1 h |

| Method | Minutes per 500k run (batch1) |
|---|---|
| REINFORCE (both) | about 4 (allow 8 with extra critic steps) |
| Actor-critic | about 30 |
| A2C | about 15 |
| DQN / Double DQN | about 26 / 31 |
| Q-learning, SARSA | about 2 |

**Recommendation:** run steps 0–2. Stop a method after its pilot if it misses its threshold, and report that as a negative result. Skip step 3 unless the report and slides are already on track.

## 5. Outcome (added after retraining, 1 Dec 2026)
The team approved autonomous screening and retraining. Screening used the rule in [`experiments/README.md`](../experiments/README.md) (at least 20% above the batch1 run), **not** the pilot thresholds proposed above, with longer pilots and more variants. Test results use three seeds. Full numbers: [`RESEARCH_FINDINGS.md`](RESEARCH_FINDINGS.md).

| Method | Test reward, batch1 → retrained | Was the audit's explanation supported? |
|---|---|---|
| REINFORCE with baseline | 249 → 506 | **Only partly.** More critic steps raised explained variance from about 0 to 0.87, but alone barely raised the score (280 against 245, one seed). Batching and removing γ^t mattered more |
| REINFORCE | 237 → 386 | Batching and normalization helped; still falls |
| Actor-critic | 145 → 343 | Tanh keeps the mean in range, but 82% of test action values are still at the limit; unstable |
| A2C | 203 → 1657 | Normalization and 8 environments helped a lot; 83% of action values still at the limit |
| DQN | 14 → 1149 | Q-value growth confirmed. 64 actions plus normalization were **not enough** (135); 3-step returns fixed the growth |
| Double DQN | 49 → 1222 | Same as DQN (152 with 1-step targets) |
| Q-learning | not retrained | Longer training and visit-count step sizes did not help in screening |
| SARSA | 188 → 202 (2M steps) | No real gain |
| PPO | 1454 → 3862 | Normalization with a falling learning rate; one of three seeds still falls |
