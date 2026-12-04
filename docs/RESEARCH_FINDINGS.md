# Research findings

Last updated: 1 December 2026. Walker2d-v5; original runs = **batch1**, retraining and reward shaping = **batch2**.

**How to read this file**
- **Verified:** measured, and saved in this repository.
- **Interpretation:** our explanation of a measurement. It was not tested on its own.
- **Hypothesis:** an untested idea.

**Common protocol (unless stated).** Three training seeds (42, 43, 44). Final test: 20 deterministic episodes per model, reset seeds 10000–10019, original environment and reward. **± is the standard deviation across training seeds.** Screening uses one seed and development seeds only, with rules written before the results ([`experiments/README.md`](../experiments/README.md)). Three seeds give only a rough idea of variability, and we ran no significance tests.

**Main data**

| What | Where |
|---|---|
| Common benchmark: 105 saved evaluations (including 500k checkpoints) with gait measures | [`results/benchmark/final_corrected_20261203/`](../results/benchmark/final_corrected_20261203/summary.md) |
| Before/after, shaping and sample-efficiency tables, and plots | [`results/comparison/final_corrected_20261203/`](../results/comparison/final_corrected_20261203/) |
| Robustness | [`results/robustness/final/`](../results/robustness/final/summary.csv) |
| Screening trials | [`results/screening/batch2.md`](../results/screening/batch2.md) |

All 2,100 benchmark episodes reproduced their saved test evaluations exactly.

## 1. Before and after

![Original and improved settings](../results/comparison/final_corrected_20261203/before_after.png)

| Algorithm | Reward before → after | Fall rate before → after | Steps | What changed |
|---|---|---|---|---|
| PPO | 1454 ± 343 → **3862 ± 2129** | 88% → 33% | 500k | observation and reward normalization, learning rate falling to 0 |
| DQN | 14 ± 23 → **1149 ± 357** | 100% → 72% | 500k | 64 actions, normalization, learning rate 1e-4, 3-step returns |
| Double DQN | 49 ± 3 → **1222 ± 645** | 100% → 82% | 500k | same as DQN |
| A2C | 203 ± 176 → **1657 ± 408** | 100% → 40% | 500k | normalization, 8 environment copies |
| REINFORCE + baseline | 249 ± 4 → **506 ± 44** | 100% → 100% | 500k | normalization, 4,000-step batches, several critic steps, higher learning rates, no γ^t weight |
| REINFORCE | 237 ± 20 → **386 ± 40** | 100% → 100% | 500k | normalization, batches, higher actor learning rate, no γ^t weight |
| Actor-critic | 145 ± 186 → **343 ± 251** | 100% → 97% | 500k | tanh-bounded mean, observation normalization, actor learning rate 1e-4 |
| SARSA | 188 ± 101 → 202 ± 100 | 100% → 100% | 500k → **2M** | longer training only: **no real gain** |
| Q-learning | not retrained | — | — | both screening variants scored below the original |

**Fairness.** Only these methods received a second round of tuning. SAC, TD3 and the original runs were not tuned. The table shows what tuning changed; it is not a ranking of equally tuned algorithms. In each retrained group, seed 42 was also the screening seed, so seeds 43 and 44 are the cleaner evidence.

**Departure from the lecture.** The retrained REINFORCE versions drop the γ^t factor of the lecture's update (L05). The original lecture form is the batch1 setting. The retrained actor-critic keeps γ^t and the one-step TD update.

![Learning curves before and after](../results/comparison/final_corrected_20261203/curves_before_after.png)

## 2. PPO: the falling learning rate mattered most

**Verified** (three seeds each, about 500k steps):

| PPO setting | Test reward | Fall rate |
|---|---|---|
| Original | 1454 ± 343 | 88% |
| + normalization, constant learning rate | 1077 ± 108 | 100% |
| + normalization, **learning rate falling linearly to 0** | **3862 ± 2129** | 33% |

- The last two rows differ only in the learning-rate schedule. The constant-rate row is the 500k checkpoint of a 1M run.
- The spread is large: seeds 42 and 43 scored 5229 and 4948 with no falls; seed 44 scored 1409 and fell in all 20 episodes.
- With 1M steps, the same setting (`shape_none`) gave 4242 ± 605 with 22% falls; constant-rate normalized PPO at 1M gave 2843 ± 1173 with 57% falls.
- Screening (one seed, development score): falling rate 5215; lower initial noise 4052; γ = 0.995 2956; 8 environments 2343; small constant step 1732; original 1225.

**Interpretation:** smaller late updates stop the policy from moving away from good behaviour. **Not tested:** how much of the gain comes only from the final checkpoint being taken when updates are tiny. The improved development curve is already higher from about 150k steps, so the end point is not the whole effect.

## 3. DQN and Double DQN: Q-value growth and 3-step returns

This is the clearest controlled result. **The 1-step and 3-step retrained settings differ only in `n_steps`.**

| Setting (64 actions, normalized, 500k) | DQN reward | DDQN reward | Mean max-Q in the final models |
|---|---|---|---|
| 1-step targets | 135 ± 145 | 152 ± 163 | 27 to 48,006: three models above 5,000, two at 161 and 336, one at 27 |
| **3-step targets** | **1149 ± 357** | **1222 ± 645** | **3.4 to 5.1** in all 6 models |

Q is in units of the normalized training reward; the check uses 3 greedy episodes on development seeds ([1-step](../results/analysis/improved_dqn_q/q_values.json), [3-step](../results/analysis/improved2_dqn_q/q_values.json)).

**Verified**
- The 1-step setting looked good at 200k steps (development score 295 for DDQN), then often collapsed before 500k. Short screening missed this, so the second round was screened at 500k.
- 3-step models used 55–62 of the 64 actions. The collapsed 1-step models used as few as 3.
- The one 1-step model with a modest Q (DDQN seed 44, about 27) also gave that setting's best reward in the check.
- Slow (Polyak) target updates **alone** failed completely for both algorithms (development score −10). Combining them with 3 steps and γ = 0.98 scored 278 (DQN) and 360 (DDQN), well below 3 steps alone (1141 and 1632). One seed each.
- **Original batch (729 actions, 1-step):** DQN's first-state Q was 0.74–4.8 million against discounted returns of −8 to 2. Double DQN's was 276–299 against 26–57. Both fell every time ([check](../results/analysis/weak_algorithm_audit/output.txt)).
- **DQN against Double DQN:** with 1-step targets in batch1, Double DQN limited the growth far better. With 3-step targets, we cannot detect a reward difference (1149 ± 357 against 1222 ± 645). In the retrained 1-step setting, Double DQN did **not** prevent large Q-values (seed 43: 8,575).
- Even the best discretized setting stayed far below TD3 and PPO, and fell in 72–82% of test episodes.

**Interpretation:** a 3-step target takes more of its value from real rewards and less from the network's own estimate, so errors feed back more slowly. **Not explained:** why soft target updates alone failed. We also did not separate the effect of 64 actions from normalization at 500k; the 200k single-seed screen suggests both helped (729 actions, normalized: 84 DDQN, 12 DQN).

## 4. From-scratch policy gradients

**Verified: the weak critic was a real fault but not the main cause of the plateau.** The audit found that the REINFORCE baseline was no better than a constant (explained variance −0.03 to 0.00) and suspected this caused the stall.

| REINFORCE + baseline (screening, seed 42) | Development score | Critic explained variance* |
|---|---|---|
| Original | 245 | about 0 |
| Several critic steps only | 280 | 0.87 |
| + 4,000-step batches, normalized advantages | 396 | 0.90 |
| + no γ^t weight | **545** | 0.65 |

\* 5 sampled episodes on development seeds; final models ([check](../results/analysis/improved_critics/output.txt)). Rows also differ in normalization and learning rates as listed in [`variants.py`](../variants.py).

Fixing the critic alone barely moved the score. Larger batches helped, and so did dropping γ^t when a baseline was present. Without a baseline, dropping γ^t made little difference (340 against 348).

**Verified: the baseline helps once updates are batched.** The retrained REINFORCE settings differ only in the learned baseline (which also allows advantage centring):

| | Original settings | Retrained settings |
|---|---|---|
| REINFORCE | 237 ± 20 | 386 ± 40 |
| REINFORCE + baseline | 249 ± 4 | 506 ± 44 |

In the retrained setting, all three baseline seeds (457–541) scored above all three no-baseline seeds (343–423). With the original settings the two could not be told apart. **All six retrained models still fell in every test episode.**

**Monte Carlo against TD.** The retrained one-step actor-critic (343 ± 251) averaged below REINFORCE with baseline (506 ± 44) and varied much more. Its critic improved (explained variance 0.23–0.39 → 0.76–0.85). Tanh keeps its mean inside the limits, but 82% of action values in test episodes were still at the limit (95% originally). **Interpretation:** per-step updates on correlated data remain unstable. The two methods also differ in other settings, so this is not a pure Monte Carlo against TD test.

**A2C** improved from 203 to 1657 with normalization and 8 environments, but 83% of its action values were at the limit, and one seed fell in all test episodes.

## 5. Tabular methods: a negative result

**Verified.** Four times the steps and a visit-count step size did not help Q-learning (screening 77 and 82 against 219). SARSA with 2M steps passed the screening rule (228 against 110), but on three test seeds gave 202 ± 100 against 188 ± 101. Every model fell in every episode.

This shows that **one screening seed can mislead**. In batch1 only 42–53% of the 3,456 states were ever visited. **Interpretation:** the 7-variable state and one-command-per-leg actions discard too much information for balance. We did not test finer discretizations.

## 6. Reward shaping: stable walking

Shaping changes **only the training reward** ([`shaping.py`](../shaping.py)). All scores below use the original environment. PPO, falling learning rate, 1M steps. Each condition adds terms to the one above it (the probe is separate).

![Reward-shaping ablation](../results/comparison/final_corrected_20261203/shaping_ablation.png)

| Condition | Added terms | Original reward | Falls | Speed m/s | Flight (no foot down) | Alternating touchdowns | Torques at limit | Walking-like episodes |
|---|---|---|---|---|---|---|---|---|
| none | — | 4242 ± 605 | 22% | 3.62 | 61% | 80% | 39% | 0% |
| effort | effort 0.05, upright 0.5 | 3902 ± 721 | 37% | 3.59 | 59% | 70% | 39% | 0% |
| **noflight** | + flight penalty 1.0, speed reward capped at 1.5 | 2830 ± 46 | **0%** | 1.83 | **1.5%** | **97%** | **4.6%** | **100%** |
| walk | + one-foot bonus 0.25, alternation bonus 5 | 2124 ± 1262 | 33% | 1.64 | 11% | 74% | 9% | 37% |
| probe | only: healthy reward tripled | 4396 ± 490 | 13% | 3.58 | 49% | 81% | 44% | 0% |

**"Walking-like"** is our definition, fixed before any shaping run finished ([`gait.py`](../gait.py)): no fall, flight ≤ 10% of steps, ≥ 80% alternating touchdowns, ≥ 5 touchdowns per foot, ≥ 3 m travelled, and thighs not moving together.

**Verified**
- `noflight` met the criteria in **all 60 test episodes** (3 seeds), with no falls and little spread between seeds.
- It costs speed: about half that of unshaped PPO, and one third less original reward.
- The effort and posture terms alone did not change the gait.
- Adding the alternation bonus made results **less** reliable: one seed failed completely (682) and another was walking-like in only 10% of episodes.
- At the 500k checkpoint, `noflight` was walking-like in 67 ± 58% of episodes (about two of three seeds), so the longer budget mattered.
- **The feet really pass each other.** Our walking criteria could also be met by a split-stance shuffle in which one foot always stays in front, so we checked this separately (added after the results). The three `noflight` seeds changed the leading foot 2.3–2.6 times per second, and the right foot led 47–60% of the time ([check](../results/analysis/leg_passing/leg_passing.json): foot-centre positions, 20 test seeds, first second skipped, 0.1 m margin). Consecutive video frames over one stride show the same.

**Caveats**
- The flight limit in our criteria overlaps with the flight penalty, so a low flight share is partly what was trained for. Alternation and thigh movement were **not** directly rewarded in `noflight`, so they are independent evidence.
- Meeting these measures does not prove a human-like gait. Check the [walking video](../media/improved_walking.mp4).
- The speed cap and flight penalty were introduced together; their separate effects are unknown.
- **Interpretation:** the alternation bonus depends on contact history, which the policy cannot observe. This may make learning harder.

## 7. Reward specification and "reward hacking"

The agents did not exploit a simulator bug. They optimized the stated reward, and that reward does not ask for walking.

**Verified**
- **Nothing penalizes being airborne.** The strongest policies without shaping spend most steps with neither foot down: TD3 66%, unshaped PPO (1M) 61%, SAC 56%. None met the walking criteria in any episode.
- Their gaits differ by seed. TD3 seed 44 almost never changes the leading foot (0.24 times per second): a hop. TD3 seeds 42 and 43 and unshaped PPO change it 2.6–3.8 times per second while mostly airborne, which is closer to running ([check](../results/analysis/leg_passing/leg_passing.json)).
- **The effort penalty is tiny.** TD3's control cost was about 4 per episode against a reward of about 4,200 (about 0.1%). Torques at the limit: TD3 37%, unshaped PPO 39% (SAC only 6%; its objective also rewards randomness).
- **A higher reward does not mean better walking.** The walking policy scores about 1,400 less on the original reward than hopping or running policies.
- **Negative probe result:** we expected that tripling the healthy reward might make the agent just stand. **It did not.** It still ran at 3.6 m/s, with the highest mean original reward of the 1M groups (within the seed spread of `none`).
- The weakest methods plateau near 240 reward with falls after about 130 steps. **Hypothesis:** this reward level comes mostly from the +1 per healthy step plus a short forward lunge.

## 8. Robustness

No training. One perturbation at a time, reset seeds 30000–30019, deterministic policies, 3 seeds per group. Friction and mass are multiplied by the factor shown. Pushes last 0.1 s, once per second.

![Falls under perturbations](../results/comparison/final_corrected_20261203/robustness_falls.png)
![Reward under perturbations](../results/comparison/final_corrected_20261203/robustness_reward.png)

**Fall rate (%)**

| Condition | TD3 (500k) | SAC (500k) | Improved PPO (500k) | Unshaped PPO (1M) | **Walking PPO, `noflight` (1M)** |
|---|---|---|---|---|---|
| none | 0 | 32 | 37 | 18 | **0** |
| observation noise 0.05 | **5** | 33 | 90 | 67 | 48 |
| observation noise 0.1 | **40** | 58 | 100 | 100 | 88 |
| action noise 0.2 | **5** | 37 | 68 | 68 | **5** |
| push 50 N | 13 | 28 | 72 | 57 | **8** |
| push 100 N | **45** | 53 | 97 | 90 | 68 |
| friction × 0.5 | 38 | 48 | 78 | 95 | **0** |
| friction × 1.5 | 53 | 75 | 62 | 52 | **33** |
| mass × 0.8 | 28 | 33 | 77 | 52 | **0** |
| mass × 1.2 | 18 | 83 | 87 | 97 | **10** |

All 14 perturbation levels are in [`summary.csv`](../results/robustness/final/summary.csv).

**Verified**
- **Walking PPO fell less than unshaped PPO in all 14 perturbed conditions**, at the same training budget. The largest gaps were under friction and mass changes.
- It was **not** best everywhere: TD3 fell less under observation noise 0.05 and 0.1 and under 100 N pushes.
- Its reward stays lower than TD3's in most conditions because it is slower. At friction × 0.5, where falls matter most, it is about level with TD3 and above unshaped PPO.
- The three PPO groups, all with observation normalization, degraded much faster with observation noise than TD3 and SAC, which use raw observations.

**Interpretation / hypothesis:** keeping a foot on the ground gives more chances to correct balance; the lower speed alone may also explain part of the advantage. For observation noise, normalization may enlarge noise in observations that vary little during training. Neither idea was tested. No policy was trained with perturbations.

## 9. Sample efficiency and compute

Full table: [`sample_efficiency.md`](../results/comparison/final_corrected_20261203/sample_efficiency.md). Development seeds; "first reaches" is the first evaluation point at or above the level.

| Setup | Mean development reward, first 500k steps | Seeds reaching 3000 (median steps) | Wall minutes per run* |
|---|---|---|---|
| TD3 | 2454 | 3/3 (250k) | 146 (500k) |
| Improved PPO | 1851 | 2/3 (313k) | 16 (500k) |
| SAC | 1715 | 3/3 (350k) | 154 (500k) |
| Original PPO | 745 | 3/3 (676k) | 27 (1M) |

\* Several runs shared one laptop CPU, so these are rough.

TD3 made the best use of environment steps. Improved PPO came second on the curve average, with much less wall time per run than TD3 or SAC, which update their networks after every step.

**SAC and TD3 were not retrained.** TD3 already had no test falls; its weakness is gait, which section 6 studies with PPO. SAC's development reward swung late in training (seed 44: no falls at 475k, 5 of 10 at 500k). Fixing that would need a longer budget or untested tuning at about 2.5 hours per seed. Shaping was **not** tested with TD3 or SAC.

## 10. Failure cases and videos

HD, 0.5× speed, live telemetry. Each video has a `.json` file with models, seeds and results. Models are chosen with development seeds by the rules in [`final_videos.py`](../final_videos.py); failure clips are deliberately chosen to show problems.

| Video | Shows |
|---|---|
| [`improved_walking.mp4`](../media/improved_walking.mp4) | Walking PPO (`noflight`) |
| [`improved_ppo.mp4`](../media/improved_ppo.mp4) | Improved PPO at 500k |
| [`before_after.mp4`](../media/before_after.mp4) | A2C, actor-critic, REINFORCE with baseline and DQN: original, then retrained |
| [`failure_cases.mp4`](../media/failure_cases.mp4) | Falls (original PPO, SAC, improved PPO, 1-step Double DQN), TD3's airborne gait, and the healthy-reward probe |

## 11. Reproducibility

**Verified**
- All 105 benchmarked evaluations replayed exactly on the same machine.
- With default settings, the changed code reproduced batch1 training episodes exactly in short checks (all from-scratch and tabular methods, PPO, A2C, DQN and Double DQN).
- Screening and retrained runs with the same setting and seed 42 gave identical critic-check numbers.
- **Not reproduced:** the 30 November PPO seed-42 run and the batch1 seed-42 run matched for 402 training episodes, then diverged. The cause is not confirmed.
- Not tested: another machine, or a clean installation.

## 12. Limitations
- Three seeds, no significance tests. Several spreads are large and overlap.
- One-seed screening chose the settings; it was wrong for SARSA and optimistic for the 1-step DQN setting.
- Retrained methods got more tuning than SAC and TD3.
- One environment. Robustness covers one perturbation at a time with no retraining.
- Gait measures use foot contact sampled every 8 ms, and the walking definition is our own.
- Videos show one seed and a few episodes; the tables use all episodes.

## 13. Open hypotheses (not tested)
1. A flight penalty would also make TD3 or SAC walk.
2. The speed cap alone, without the flight penalty, removes most hopping.
3. Training with observation noise or randomized friction and mass would improve robustness.
4. Double DQN's smaller advantage under 3-step targets would reappear with more seeds or longer training.
