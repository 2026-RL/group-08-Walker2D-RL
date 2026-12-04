# Algorithms, course links and design choices

All methods are trained on `Walker2d-v5` and **evaluated on the original environment** (default reward and termination). The original runs (batch1) never change the environment's physics or reward; only the action or state representation is adapted where a method cannot use continuous values. The later reward-shaping runs change the **training** reward only (section 8). Physics are changed only in the robustness tests, which involve no training.

| Algorithm | On/off policy | Learns | Implementation | Course link |
|---|---|---|---|---|
| REINFORCE | on | policy (Monte Carlo) | from scratch, [`policy_gradient.py`](../policy_gradient.py) | L05 p27 |
| REINFORCE with baseline | on | policy and value (Monte Carlo) | from scratch | L05 p28–29 |
| One-step actor-critic | on | policy and value (TD) | from scratch | L05 p30–31 |
| PPO (with and without observation normalization) | on | policy and value | Stable-Baselines3 | extension of the policy gradient |
| A2C (optional) | on | policy and value | Stable-Baselines3 | extension of actor-critic |
| SAC | off | stochastic policy and two Q-functions | Stable-Baselines3 | off-policy comparison; replay and target networks |
| TD3 (optional) | off | deterministic policy and two Q-functions | Stable-Baselines3 | off-policy comparison |
| DQN | off | Q-function | Stable-Baselines3 + [action wrapper](../discrete.py) | L04 p34–45 |
| Double DQN | off | Q-function | custom target in [`discrete.py`](../discrete.py) | L04 p46 |
| Q-learning | off | Q-table | from scratch, [`tabular.py`](../tabular.py) | L04 p19–28 |
| SARSA | on | Q-table | from scratch | L04 p29–31 |

PPO, SAC, TD3 and A2C were not found in the searched text of the course lectures. The figure on L05 p2 was not viewed.

## 1. Policy-gradient methods (our own code)
Gaussian policy (L05 p9): a 2 × 64 tanh network gives the mean; the log standard deviation is a learned parameter that does not depend on the state.

- **REINFORCE:** after each episode, `θ ← θ + α Σ γ^t G_t ∇ln π(a_t|s_t)`, with `G_t` the discounted reward-to-go.
- **With baseline:** `G_t` is replaced by `G_t − V_w(s_t)`. The value network is regressed toward `G_t`. The baseline used for the policy step is the value **before** that update.
- **One-step actor-critic:** after every step, `δ = r + γV_w(s') − V_w(s)`. The critic moves along `δ∇V`; the actor along `d·δ∇ln π`, with `d ← γd`. `V(s') = 0` at termination; a time limit still bootstraps.

Choices the lecture does not prescribe, identical across the three: Adam (actor 3e-4, critic 1e-3), initial log standard deviation −0.5 kept in [−2.5, 0.5], small output-layer initialization, γ = 0.99, and **no** observation or reward normalization.

**Correctness checks.** Unit tests compare the Gaussian gradient with the L05 p9 formula, the returns with a hand calculation, the TD error with its definition, and the direction of each update. A learning check on the simpler `InvertedPendulum-v5` task (150k steps, seed 42, maximum reward 1000), saved in [`results/learning_checks/`](../results/learning_checks/), showed:

| Method | Development-seed evaluation reward |
|---|---|
| REINFORCE | rose from 25, but stayed noisy (see `eval_curve.csv`) |
| REINFORCE with baseline | 1000 from the 60k evaluation shown in the log |
| One-step actor-critic | 1000 from the 30k evaluation shown in the log |

This is one seed on an easy task. It shows the code can learn, not how the methods rank on Walker2d.

## 2. Value-based methods on an adapted problem
**Why adaptation is needed.** Q-learning's `max_a Q(s,a)` needs a finite set of actions (L05 p10), and a table needs a finite set of states.

**DQN and Double DQN.** Each joint takes one of {−1, 0, +1}, giving 3^6 = 729 actions. Observations stay continuous. Stable-Baselines3's DQN already has replay and a target network; its target is `r + γ max_a Q_target(s',a)`. Our Double DQN picks the action with the online network and scores it with the target network: `r + γ Q_target(s', argmax_a Q_online(s',a))`. L04 p46 describes the use of two networks briefly; we use this standard decoupled form. A unit test checks the target numerically.

Settings: replay 100k, learning starts at 10k, batch 128, one update every 4 steps, target update every 1000 steps, ε from 1 to 0.05 over the first 20% of training, learning rate 3e-4, 2 × 256 network.

**Q-learning and SARSA (reduced problem).** A table over the full state is impossible. We keep torso height, torso angle, torso angular velocity, forward velocity, the thigh-angle difference and both knee angles, in coarse bins (3,456 states). Each leg gets one command in {−1, 0, +1} applied to all its joints (9 actions). α = 0.1, γ = 0.99, ε from 1 to 0.05 over the first 30% of training. This **discards information**, so the reduced problem is not Markov. Weak results are expected and are reported as they are.

## 3. Library methods
- **PPO:** same settings as the original seed-42 run (see the README table). The normalization variant adds `VecNormalize` for observations and training rewards. Evaluation always reports unmodified rewards.
- **SAC:** Stable-Baselines3 defaults, with learning starting at 10k steps and a replay buffer as large as the training budget.
- **TD3 (optional):** the same buffer and warm-up as SAC, with Normal(0, 0.1) action noise.
- **A2C (optional):** Stable-Baselines3 defaults.

## 4. Methods not applied
- **Dynamic programming** (L03) needs the transition probabilities. MuJoCo gives only a simulator, and the state space is continuous.
- **LQR** (L03 p24–35) assumes linear dynamics and quadratic cost. Walking involves nonlinear dynamics and foot contacts.
- **Tabular methods on the full state:** with 17 observations, even 10 bins each give 10^17 states. This is why only the reduced experiment above exists.

## 5. Fair-comparison rules
- Common budget of **500k environment steps**, seeds 42, 43 and 44. PPO also trains to 1M; its first checkpoint past 500k is scored for the equal-budget table.
- Final test: 20 deterministic episodes per model, reset seeds 10000–10019, never used for training or choosing models.
- Learning curves use development seeds 20000–20009 every 25k steps.
- Settings were fixed before the batch; there was no per-algorithm tuning on Walker2d. Library defaults and our untuned settings therefore do not show each method's best possible result.
- Equal environment steps does not mean equal computation: SAC and TD3 do far more gradient updates per step.

## 6. Outcome of batch1
All 36 runs finished. Results, plots and takeaways are in the [README](../README.md#3-training-and-evaluation); full tables are in [`results/summary/batch1/final_20261201_054349/`](../results/summary/batch1/final_20261201_054349/summary.md).

A follow-up check of the from-scratch policy-gradient models (one deterministic episode per model, development seed 20000) is saved in [`policy_gradient_diagnostic_batch1`](../results/analysis/policy_gradient_diagnostic_batch1/output.txt):

| Method | Observation | Possible explanation (**untested**) |
|---|---|---|
| REINFORCE (both versions) | Standard deviation ended at 0.59–0.60, from 0.607 at the start | About 2,700–3,100 updates per run, one per episode, may be too few; Monte Carlo gradients are noisy |
| One-step actor-critic | 83–100% of mean action values at or beyond the limit of 1 (average size 5–10) | Correlated per-step updates without normalization let the mean grow; clipping then hides the difference between large actions |

These ideas were then tested in batch2 (section 7).

## 7. Retrained settings (batch2)
Named settings live in [`variants.py`](../variants.py); each run saves its resolved settings in `config.json`. One-seed screening on development seeds chose them, by rules written before the results ([`experiments/README.md`](../experiments/README.md)). Results and explanations: [`RESEARCH_FINDINGS.md`](RESEARCH_FINDINGS.md). Defaults are unchanged, so the batch1 settings can still be run.

| Algorithm | Retrained setting (differences from batch1) |
|---|---|
| REINFORCE | running observation normalization; one update per batch of whole episodes of at least 4,000 steps; advantages divided by their standard deviation (mean **not** removed, which would act as a baseline); actor learning rate 3e-3; no γ^t weight |
| REINFORCE with baseline | the same, plus: advantages centred and scaled; 10 critic epochs in minibatches of 64; critic learning rate 3e-3. The baseline for the actor step is still computed before the critic update |
| One-step actor-critic | mean bounded with tanh; observation normalization; actor learning rate 1e-4. One-step TD update and γ^t weight kept |
| PPO | `VecNormalize` (observations and training reward); learning rate falls linearly from 3e-4 to 0 |
| A2C | `VecNormalize`; 8 environment copies |
| DQN and Double DQN (final) | 64 actions (each joint −0.5 or +0.5); `VecNormalize`; learning rate 1e-4; **3-step returns**. An intermediate 1-step version is kept as a result |
| SARSA | 2M steps instead of 500k (no clear gain) |
| Q-learning | not retrained: neither screening variant beat batch1 |
| SAC, TD3 | not retrained (reasons in the findings, section 9) |

**Departure from the lecture:** dropping γ^t differs from the L05 REINFORCE update. batch1 keeps the lecture form.

**Double DQN with n-step returns.** Stable-Baselines3's n-step buffer returns the summed n-step reward and a discount of γ^n (shorter at episode ends). Our Double DQN target uses that discount.

**Checks.** Unit tests cover observation normalization, batched updates, the bounded mean, saved and loaded models, variant definitions and shaping terms ([`tests/test_improvements.py`](../tests/test_improvements.py)). In short runs with default settings, all from-scratch and tabular methods, PPO, A2C, DQN and Double DQN reproduced batch1's training episodes exactly.

## 8. Reward shaping (training only)
[`shaping.py`](../shaping.py) wraps the training environment and adds terms to the reward the learner sees. Training logs and every evaluation use the original reward.

| Term | Per-step change to the training reward |
|---|---|
| effort | − w · ‖action‖² |
| upright | − w · torso angle² |
| flight | − w while neither foot touches the floor |
| speed cap | forward reward counts min(velocity, cap) |
| single support | + w while exactly one foot is down |
| alternate | + w when a foot lands (after ≥ 5 steps in the air) and it is not the one that landed last |
| healthy bonus (probe) | + w per healthy step |

The weights per condition are in `variants.py`. Contact and touchdown history are not observed by the policy, so the alternation term makes training slightly partially observable.
