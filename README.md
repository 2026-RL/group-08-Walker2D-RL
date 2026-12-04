# Reinforcement Learning Course Project (Autumn 2026)

**Group 08: learning to walk with Walker2d-v5.** We compare reinforcement learning algorithms for 2D bipedal locomotion in Gymnasium/MuJoCo. This README reports only results that are saved in this repository.

> ### Final deliverables
> - **Final presentation video (about 6 min 10 s, 1080p):** [`media/PPT/Group08_Walker2D_Final_Presentation.mp4`](media/PPT/Group08_Walker2D_Final_Presentation.mp4)
> - **Presentation slides:** [PowerPoint](media/PPT/Group08_Walker2D_Presentation_r2.pptx) · [PDF](media/PPT/Group08_Walker2D_Presentation_r2.pdf)
> - **Two-page report:** [`report/Group08_Walker2D_Report_r2.pdf`](report/Group08_Walker2D_Report_r2.pdf)
> - **GitHub Release v1.0** (report, slides, final video and simulation videos as downloads): [2026-RL/group-08-Walker2D-RL/releases/tag/v1.0](https://github.com/2026-RL/group-08-Walker2D-RL/releases/tag/v1.0)
> - **Evidence and limits:** [`docs/RESEARCH_FINDINGS.md`](docs/RESEARCH_FINDINGS.md) · **Reproduction notes:** [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

**Main findings.** 11 algorithms (plus a PPO normalization setting and a random baseline) were trained with 3 seeds each, and the weak ones were then retrained.
- **Walking:** with a training-only flight penalty and speed cap (plus small effort and posture terms), PPO met our walking criteria in **all 60 test episodes with no falls**. Without shaping, no policy ever met them: the high scorers run or hop, mostly airborne.
- **DQN:** switching to **3-step returns** stopped its Q-values from growing and raised test reward from about 140 to 1,150 (1-step against 3-step, nothing else changed).
- **PPO:** a falling learning rate with normalization gave 3862 ± 2129 at 500k steps (original: 1454 ± 343).
- **REINFORCE, actor-critic and tabular methods still fall** in nearly every or every test episode.

**Contents:** [1 Environment Setup](#1-environment-setup) · [2 Algorithm Implementation](#2-algorithm-implementation) · [3 Training and Evaluation](#3-training-and-evaluation) · [4 Comparative Analysis](#4-comparative-analysis) · [5 Reward Shaping and Ablation Studies](#5-reward-shaping-and-ablation-studies) · [6 Robustness Evaluation](#6-robustness-evaluation) · [7 Reproducibility](#7-reproducibility) · [8 Final Deliverables](#8-final-deliverables) · [Limitations](#limitations) · [References](#references)

## Team Identification & Environment Details
> **Mandatory:** Every team member must fill out their real name and institutional roll number below.

| Role | Full Name | Roll Number | GitHub Username | Key Algorithmic Contribution (confirmed by the team lead) |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1 (Lead)** | Metla Gowtham Venkata Mahesh | 24AI10037 | gowthamlaptop17-cloud | PPO, normalization, tuning, failure analysis |
| **Member 2** | Pareddi Sai Dinesh Reddy | 24AI10041 | saidinesh1904 | REINFORCE, REINFORCE with baseline, Actor-Critic |
| **Member 3** | Bokka Navadeep Pavan | 24AI10019 | navadeeppavan | SAC, TD3, automated training |
| **Member 4** | Sabavath Arun Singh | 24AI10005 | arunsinghsabavth | DQN, Double DQN, discretization, comparative evaluation |
| **Member 5** | Avinash Sappati | 24AI10001 | AvinashSappati | Environment, baseline, Q-learning, SARSA |
| **Member 6** | Bhukya Saidulu | 24AI10002 | sidhu321s | Robustness, visualization, demonstrations, reproducibility |

- **Assigned MuJoCo Environment:** `Walker2d-v5`
- **Algorithms Implemented:** our own code for REINFORCE, REINFORCE with baseline, one-step actor-critic, Q-learning and SARSA; Stable-Baselines3 for PPO, SAC, TD3, A2C and DQN; Double DQN (our target computation on Stable-Baselines3's DQN); and a random baseline.

---

## 1. Environment Setup
Taken from the Gymnasium `Walker2d-v5` source with default settings. **Performance is always evaluated on this unmodified environment and reward.** Only the robustness tests perturb physics or signals, and only the reward-shaping runs add training-reward terms.

| Item | Definition |
|---|---|
| Observation (17, continuous) | Torso height and angle, 6 joint angles, and 9 velocities (clipped to ±10). Horizontal position is excluded. |
| Action (6, continuous in [−1, 1]) | Torques for the thigh, leg and foot joint of each leg |
| Reward per step | forward velocity (m/s) + 1 while healthy − 0.001 × ‖action‖² |
| Termination | Torso height outside (0.8, 2.0) m, or torso angle outside (−1, 1) rad |
| Time limit | 1000 steps (8 s at 0.008 s per step) |

States and actions are continuous, so tabular methods cannot be applied directly, and DQN needs the actions to be discretized.

**Software.** Windows 11, Python 3.13.2; exact package versions are pinned in [`requirements.txt`](requirements.txt) (Gymnasium 1.4.0 with MuJoCo 4.0.1, Stable-Baselines3 2.9.2, PyTorch 2.11.0, NumPy 2.5.5). Setup commands are in [section 7](#7-reproducibility). The environment was installed from `requirements.txt` into new virtual environments and passed the unit tests and the quick reproduction.

### Troubleshooting
- **"Refusing to write into existing output":** choose a new `--run-name` or `--out-dir`. This protects earlier results.
- **Video recording fails:** MuJoCo needs a working OpenGL driver.
- **GPU:** PPO was trained on CPU. In our short SAC and DQN timing runs, this laptop's CPU was also faster than its GPU.

---

## 2. Algorithm Implementation
### PPO (implemented, Stable-Baselines3)
An on-policy actor-critic method that limits each policy update by clipping the probability ratio between new and old policies. Advantages use generalized advantage estimation. We use the Stable-Baselines3 implementation; our code covers training setup, logging, evaluation and analysis.

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| Rollout steps | 2048 | Discount γ | 0.99 |
| Minibatch size | 64 | GAE λ | 0.95 |
| Epochs per update | 10 | Clip range | 0.2 |
| Learning rate | 3e-4 | Entropy coefficient | 0.0 |
| Value coefficient | 0.5 | Max gradient norm | 0.5 |
| Actor and critic | separate, 2 × 64, tanh | Observation normalization | off |
| Parallel environments | 1 | Device | CPU |

These are the original settings. Saved configuration: [`models/ppo/seed_42/config.json`](models/ppo/seed_42/config.json). Retrained settings for all algorithms are in [`variants.py`](variants.py) and [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md#7-retrained-settings-batch2).

### All algorithms
Design choices, course page references, the action and state reductions, and the methods we did not apply (dynamic programming, LQR, full tabular) are in [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

| Algorithm | Implementation |
|---|---|
| REINFORCE, REINFORCE with baseline, one-step actor-critic | our PyTorch code ([`policy_gradient.py`](policy_gradient.py)) |
| Q-learning, SARSA (reduced state and action sets) | our code ([`tabular.py`](tabular.py)) |
| Double DQN | our target computation on Stable-Baselines3's DQN ([`discrete.py`](discrete.py)) |
| DQN | Stable-Baselines3 with our action discretization |
| PPO, SAC, TD3, A2C | Stable-Baselines3 ([`sb3_learner.py`](sb3_learner.py)) |

Each batch run saves its exact settings in `models/<algorithm>/<batch>_<group>/seed_<n>/config.json`.

---

## 3. Training and Evaluation
There are two sets of runs. **batch1** uses settings fixed in advance, with no tuning on Walker2d. **batch2** retrains the weak methods and studies reward shaping. batch1 files and models were not changed. **± is the standard deviation across 3 training seeds**, except where stated. Each trained model is tested for 20 deterministic episodes (reset seeds 10000–10019); training-time curves use separate development seeds (20000 onward), so test seeds never guide training.

### Original settings (batch1): about 500k environment steps
Three seeds give only a rough idea of variability.

| Algorithm | Reward | Episode length (max 1000) | Distance (m) | Velocity (m/s) | Control cost | Fall rate | Training time per run* |
|---|---|---|---|---|---|---|---|
| **TD3** | **4202.6 ± 92.6** | 1000.0 ± 0.0 | 25.65 ± 0.74 | 3.21 ± 0.09 | 3.98 ± 0.35 | 0% | about 146 min |
| SAC | 3069.7 ± 473.7 | 787.3 ± 38.8 | 18.28 ± 3.53 | 2.66 ± 0.47 | 2.50 ± 0.11 | 33% | about 154 min |
| PPO | 1454.4 ± 343.2 | 557.9 ± 156.3 | 7.20 ± 1.51 | 1.60 ± 0.16 | 2.40 ± 0.66 | 88% | about 14 min† |
| PPO + VecNormalize | 1076.7 ± 107.6 | 295.8 ± 33.9 | 6.26 ± 0.60 | 2.56 ± 0.23 | 0.98 ± 0.14 | 100% | about 15 min† |
| REINFORCE + baseline | 248.8 ± 4.1 | 134.6 ± 5.2 | 0.92 ± 0.01 | 0.86 ± 0.04 | 0.17 ± 0.07 | 100% | about 4 min |
| Q-learning (reduced) | 241.8 ± 139.1 | 207.2 ± 43.7 | 0.29 ± 0.77 | 0.11 ± 0.47 | 0.82 ± 0.27 | 100% | about 2 min |
| REINFORCE | 237.4 ± 19.6 | 129.5 ± 5.9 | 0.87 ± 0.11 | 0.84 ± 0.07 | 0.21 ± 0.12 | 100% | about 4 min |
| A2C | 202.7 ± 175.7 | 144.8 ± 49.6 | 0.48 ± 1.02 | 0.22 ± 0.97 | 0.85 ± 0.30 | 100% | about 15 min |
| SARSA (reduced) | 188.0 ± 101.3 | 205.6 ± 49.3 | −0.13 ± 0.42 | −0.14 ± 0.27 | 0.89 ± 0.28 | 100% | about 2 min |
| One-step actor-critic | 144.8 ± 185.8 | 170.8 ± 76.7 | −0.19 ± 1.03 | −0.33 ± 0.78 | 1.00 ± 0.47 | 100% | about 30 min |
| Double DQN (729 actions) | 48.8 ± 3.0 | 95.8 ± 45.0 | −0.36 ± 0.38 | −0.36 ± 0.33 | 0.39 ± 0.18 | 100% | about 31 min |
| DQN (729 actions) | 13.9 ± 23.4 | 67.2 ± 61.7 | −0.42 ± 0.31 | −1.03 ± 0.43 | 0.31 ± 0.31 | 100% | about 26 min |
| Random (± across 20 episodes) | 0.86 ± 6.28 | 20.4 ± 7.7 | −0.15 ± 0.05 | −0.95 ± 0.27 | 0.04 ± 0.01 | 100% | none |

\* Includes periodic evaluation, with up to six runs sharing one laptop CPU, so it is **not** a fair speed comparison.
† Half of the measured time of the 1M-step run.

### PPO with twice the budget (about 1M steps)
These runs use twice the environment steps of the table above.

| Algorithm | Reward | Fall rate | Reward, seeds 42 / 43 / 44 | Falls out of 20, seeds 42 / 43 / 44 |
|---|---|---|---|---|
| PPO + VecNormalize | 2842.7 ± 1173.3 | 57% | 1850 / 4137 / 2541 | 20 / 1 / 13 |
| PPO | 2282.4 ± 1365.1 | 62% | 1323 / 1679 / 3845 | 16 / 20 / 1 |

Full tables and per-seed values: [`summary.md`](results/summary/batch1/final_20261201_054349/summary.md), [`per_seed.csv`](results/summary/batch1/final_20261201_054349/per_seed.csv). Raw test episodes: [`results/evaluation/batch1/`](results/evaluation/batch1/). Per-seed training curves: [`logs/`](logs/).

### Original PPO run (first trained run, seed 42, 501,760 steps)
This earlier run is kept unchanged. It scored 733.72 ± 97.03 (± across episodes) with deterministic actions and 663.83 ± 24.97 with stochastic actions, and fell in 20/20 test episodes in both. Its last 100 training episodes averaged 645.23 reward. Training took 21 min 14 s.

The batch's seed-42 PPO run is a **separate run** and scored 1284.1 at 501,760 steps. Its first 402 training episodes matched the original, then the two diverged. The cause is not confirmed; known differences include the CPU thread count (8 against 1) and the training script. The same seed therefore did not reproduce the same result across these two setups.

The original random baseline (10 episodes, seeds 42–51) scored 2.70 ± 5.92 ([`random_baseline_rewards.csv`](random_baseline_rewards.csv)).

### Why the original PPO policy falls
Full analysis: [`docs/PPO_FALL_ANALYSIS.md`](docs/PPO_FALL_ANALYSIS.md).

- All 20 deterministic episodes end because the torso drops below 0.8 m.
- The agent leans forward with both feet mostly planted, pushes off with the right foot, lands on the left, and collapses. The right foot touches down again in only 2 of 20 episodes.
- 65% of its reward is forward velocity. Between 300k and 501,760 steps (development seeds), velocity rose from 1.31 to 1.87 m/s, while episode length fell from 282 to 264 steps.
- batch1 tested two possible causes: more steps helped some seeds but not all, and normalization alone showed no clear effect.
- Later runs: a falling learning rate cut falls sharply, and shaping with a flight penalty and speed cap removed test falls ([follow-up](docs/PPO_FALL_ANALYSIS.md#7-follow-up-learning-rate-decay-and-reward-shaping-batch2)).

![PPO checkpoint progression](results/analysis/ppo_seed42_falls/checkpoint_progression.png)

---

## 4. Comparative Analysis
### Retrained weak methods (batch2)
Settings were chosen by one-seed screening on development seeds, using [rules written in advance](experiments/README.md). **Only these methods got extra tuning**, so this is not a ranking of equally tuned algorithms.

| Algorithm | Reward: original → retrained | Fall rate | Main change |
|---|---|---|---|
| PPO | 1454 ± 343 → **3862 ± 2129** | 88% → 33% | normalization, learning rate falling to 0 |
| A2C | 203 ± 176 → **1657 ± 408** | 100% → 40% | normalization, 8 environments |
| Double DQN | 49 ± 3 → **1222 ± 645** | 100% → 82% | 64 actions, normalization, lower learning rate, 3-step returns |
| DQN | 14 ± 23 → **1149 ± 357** | 100% → 72% | same as Double DQN |
| REINFORCE + baseline | 249 ± 4 → **506 ± 44** | 100% → 100% | normalization, batched updates, no γ^t weight |
| REINFORCE | 237 ± 20 → **386 ± 40** | 100% → 100% | normalization, batched updates, no γ^t weight |
| One-step actor-critic | 145 ± 186 → 343 ± 251 | 100% → 97% | bounded action mean, normalization |
| SARSA | 188 ± 101 → 202 ± 100 | 100% → 100% | 4× the steps (2M): no real gain |

All rows use 500k steps except retrained SARSA. Q-learning was not retrained because neither screening variant improved it. SAC and TD3 were not retrained ([reasons](docs/RESEARCH_FINDINGS.md#9-sample-efficiency-and-compute)).

![Original and improved settings](results/comparison/final_corrected_20261203/before_after.png)

![Learning curves before and after](results/comparison/final_corrected_20261203/curves_before_after.png)

### Sample efficiency (batch1)
Curves use development seeds (20000 onward), not the test seeds. The line is the mean over seeds; the band spans the lowest to the highest seed. The first three plots have different vertical scales.

![Learning curves of the library methods](results/summary/batch1/final_20261201_054349/curves_continuous_control.png)

![Learning curves of the from-scratch policy-gradient methods](results/summary/batch1/final_20261201_054349/curves_lecture_policy_gradient.png)

![Learning curves of the value-based methods](results/summary/batch1/final_20261201_054349/curves_value_based.png)

![Test reward distribution at about 500k steps](results/summary/batch1/final_20261201_054349/reward_distribution_500k.png)

### What the batch1 results show
These observations describe the original settings. Some explanations that were untested then have since been checked; see [`docs/RESEARCH_FINDINGS.md`](docs/RESEARCH_FINDINGS.md).

- **Off-policy continuous control used environment steps best.** At 500k steps, TD3 and SAC scored above both PPO variants. Every TD3 and SAC seed had reached 1000 development reward by 250k steps; plain PPO seeds needed about 377k–426k. This is not a wall-clock comparison: here a 500k SAC or TD3 run took about ten times as long as 500k PPO steps.
- **TD3 against SAC:** TD3 scored higher and varied less. We did not test why. SAC's models also varied strongly between test episodes. We tested each final model and did not pick the best checkpoint.
- **PPO improved with more steps, but unevenly.** At 1M steps, one plain seed (44) and one normalized seed (43) fell in only 1 of 20 episodes. The other four models fell in 13–20.
- **Observation and reward normalization:** no clear benefit with 3 seeds. It scored lower at 500k and higher on average at 1M, where the seed spreads overlap widely.
- **Our REINFORCE versions stalled.** Both ended near 240–250 reward and fell after about 130–135 steps. Their exploration noise stayed near its starting value (standard deviation 0.61 → 0.59–0.60 in the action units). They update once per episode (about 2,700–3,100 updates per run). Whether either fact caused the stall is untested.
- **Baseline effect:** similar mean reward, with less spread across seeds (± 4 against ± 20). Three seeds are too few to call it better. In a follow-up check the learned baseline did not tell states apart (explained variance about 0): it behaved like a constant. It gets only one gradient step per episode.
- **Monte Carlo against TD:** online one-step actor-critic scored lower on average and varied more than REINFORCE with baseline. In one checked episode per seed, 83–100% of its mean action values were at or beyond the torque limit (average size 5–10; limit 1). The same code reached the maximum score on the easier `InvertedPendulum-v5` task ([check](docs/ALGORITHMS.md)). Unnormalized per-step updates may be the reason; this is untested. Data: [diagnostic output](results/analysis/policy_gradient_diagnostic_batch1/output.txt).
- **Discretized and tabular methods did not learn to stay up.** DQN and Double DQN (729 actions), and Q-learning and SARSA (reduced states and actions), fell in every test episode. Double DQN's mean was higher than DQN's (48.8 against 13.9), but neither is a useful walking policy.
- **DQN's value estimates diverged; Double DQN's did not.** In one checked episode per model, DQN's first-state Q-value was 0.74–4.8 million while the actual discounted return was −8 to 2. Double DQN predicted 276–299 against returns of 26–57: still too high, but bounded. All 3 seeds of each showed this.
- **A2C**, with library defaults, also did not learn to stay up within 500k steps. 96–100% of its mean action values were at or beyond the torque limit in the checked episodes.
- Details and untested fixes: [`docs/WEAK_ALGORITHMS_AUDIT.md`](docs/WEAK_ALGORITHMS_AUDIT.md).
- **Fairness note:** batch1 settings were fixed before the batch, with no per-algorithm tuning on Walker2d. These are not each method's best possible results.
- **Sample efficiency across both batches** (steps to reach set development rewards, and run times): [`sample_efficiency.md`](results/comparison/final_corrected_20261203/sample_efficiency.md). TD3 made the best use of environment steps; retrained PPO needed far less wall time per run than TD3 or SAC.

### Comparative Performance Summary
In place of convergence timesteps we list the first development-seed check with reward of at least 1000 (checks about every 25k steps). Reaching it does not mean training has converged.

| Algorithm | Type (On/Off Policy) | First check ≥ 1000 (seeds 42 / 43 / 44) | Mean Eval Reward (3 Seeds, 500k) | Sample Efficiency Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Random Baseline** | N/A | none | 0.86 (no training seeds) | Baseline anchor |
| **Algorithm 1: PPO** | On-policy | about 377k / 426k / 377k | 1454.4 ± 343.2 | Mean curve reward to 500k: 745.5 |
| **Algorithm 2: SAC** | Off-policy | 100k / 250k / 250k | 3069.7 ± 473.7 | Mean curve reward to 500k: 1714.4 |
| **Algorithm 3 (Bonus): TD3** | Off-policy | 125k / 175k / 125k | 4202.6 ± 92.6 | Mean curve reward to 500k: 2452.8 |
| PPO, retrained | On-policy | about 276k / 201k / 152k | 3861.8 ± 2128.7 | Mean curve reward to 500k: 1851 |

All other algorithms are in the main comparison table above. The [cross-batch sample-efficiency table](results/comparison/final_corrected_20261203/sample_efficiency.md) computes the curve mean by a slightly different interpolation, so it differs a little (TD3: 2454 there, 2452.8 here).

---

## 5. Reward Shaping and Ablation Studies
PPO, 1M steps. Shaping changes **only the training reward**; every number below is measured on the original environment. "Walking-like" is [our definition](gait.py), fixed before any shaping run finished. Each of the first four rows adds terms to the row above.

| Training reward | Original reward | Fall rate | Flight (no foot down) | Torques at limit | Walking-like episodes |
|---|---|---|---|---|---|
| Original | 4242 ± 605 | 22% | 61% | 39% | 0% |
| + effort and posture terms | 3902 ± 721 | 37% | 59% | 39% | 0% |
| **+ flight penalty and speed cap** | 2830 ± 46 | **0%** | **1.5%** | **4.6%** | **100%** |
| + one-foot and alternation bonuses | 2124 ± 1262 | 33% | 11% | 9% | 37% |
| Probe: healthy reward tripled (separate) | 4396 ± 490 | 13% | 49% | 44% | 0% |

![Reward-shaping ablation](results/comparison/final_corrected_20261203/shaping_ablation.png)

- The walking policy trades about one third of the original reward, and about half the speed, for a stable walk. The flight limit in our criteria overlaps with the flight penalty; alternating steps (97%, corrected rule, see `docs/REPRODUCIBILITY.md` section 7) and feet passing each other were **not** directly rewarded.
- The original reward does not penalize being airborne, and TD3's effort cost is about 0.1% of its reward. The reward therefore does not discourage hopping, running or large torques much.
- The probe did **not** make the agent stand still.

---

## 6. Robustness Evaluation
At the same 1M budget, the walking policy fell less often than unshaped PPO in **all 14** perturbed conditions. At half friction it fell in 0% of episodes against 95%. TD3 (500k) fell less under stronger observation noise and the strongest pushes. [Table and limits](docs/RESEARCH_FINDINGS.md#8-robustness).

![Falls under perturbations](results/comparison/final_corrected_20261203/robustness_falls.png)

---

## 7. Reproducibility
Developed and tested on Windows 11 with Python 3.13.2. Full notes, including what has **not** been tested: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

```powershell
# Setup (see requirements.txt for the optional CUDA build of torch)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Tests (include very short smoke runs, a few minutes)
python -B -m unittest discover -s tests -t . -v

# One command for tests, training, evaluation, tables, plots and videos.
# Writes only into reproduction/<name>/; saved results are not touched.
python reproduce.py --quick          # tiny budgets, about 5 min: only checks that the steps run
python reproduce.py --name full1     # full rerun; repeat the same command to resume
# A full rerun takes many hours: on our laptop (i5-13420H, up to 6 processes)
# batch1 took about 5 h and batch2 about 3.5 h. Allow several GB of free disk.

# One training run, with default settings or a named setting from variants.py
python train.py --algo sac --seed 42 --timesteps 500000 --run-name my_sac
python train.py --algo dqn --variant dqn_a64_norm_nstep3 --seed 42 --timesteps 500000 --run-name my_dqn

# Evaluate a saved model (writes a new folder under results/evaluation/)
python evaluate.py --algo random
python evaluate.py --algo td3 --checkpoint models/td3/batch1_td3/seed_43/final_model.zip
# For models trained with normalization also pass: --vecnormalize <path to the saved .vecnormalize.pkl>

# Analyses of saved models (each needs a new --name)
python screening_report.py --batch batch2
python benchmark_policies.py --batches batch1 batch2 --name my_bench
python robustness.py --groups batch1:td3 batch2:shape_noflight --name my_robust
python compare_results.py --name my_compare --benchmark my_bench --robustness my_robust
python aggregate_results.py --batch batch1

# Two-page report (needs an installed Edge or Chrome; never overwrites a PDF)
python -B report/make_figures.py
python -B report/build_report.py --out report/rebuild.pdf

# Videos, fall analysis (original PPO run) and speed benchmark
python final_videos.py --video all --out-dir my_videos
python record_videos.py --video showcase --out-dir my_videos_batch1
python analyze_falls.py --out-dir results/analysis/my_analysis
python benchmark_speed.py
```

Resumed Stable-Baselines3 runs are not bit-for-bit identical to uninterrupted ones; our from-scratch and tabular code passes a bit-exact resume test. No batch1 run needed resuming.

### Verification status
- **Unit tests:** 75 of 75 pass.
- **Saved results:** all 105 saved test evaluations (2,100 episodes) replay exactly from the saved models; model and normalization-file hashes match the values recorded at evaluation.
- **Quick reproduction (`python reproduce.py --quick`):** passed in a new virtual environment and from a copy containing only the submitted files.
- **Fresh-clone quick reproduction:** an independent test (clone of this repository, new environment, `python reproduce.py --quick`) was reported successful by the team lead.
- **Not tested:** full-scale retraining as one command (many hours; the original runs were launched as separate batch steps), other operating systems, and other hardware. Do not expect identical training results elsewhere.
- Details, fixes found during verification and recovery limitations: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

### Repository layout
| Path | Purpose |
|---|---|
| `reproduce.py` | One-command rerun |
| `train.py`, `run_experiments.py`, `experiments/` | Resumable training, batch runner, job files and selection rules |
| `policy_gradient.py`, `tabular.py`, `discrete.py`, `sb3_learner.py` | Algorithms |
| `variants.py`, `shaping.py` | Retrained settings and reward shaping |
| `train_ppo.py` | Original PPO training script |
| `evaluate.py`, `model_index.py` | Evaluation for all policies; index of saved models |
| `gait.py`, `benchmark_policies.py`, `robustness.py` | Gait measures, common benchmark, robustness |
| `screening_report.py`, `compare_results.py`, `sample_efficiency.py`, `aggregate_results.py` | Tables and plots |
| `telemetry.py`, `record_videos.py`, `final_videos.py` | Step records and videos |
| `analyze_falls.py`, `benchmark_speed.py` | Fall analysis and speed measurements |
| `run_utils.py` | Safe output handling, versions, hashes |
| `tests/` | Unit tests |
| `report/` | Two-page PDF, its source, figures and build scripts |
| `models/`, `results/`, `logs/` | Final models (and 500k checkpoints used in evaluations), results, learning curves |
| `media/` | Simulation videos; slides in `media/PPT/` |
| `docs/` | Findings, algorithms, reproduction notes and analyses |
| `.github/` | Course grading-rubric template |

Any local `seed_999` folders are a 2,048-step pipeline smoke test, not a result.

---

## 8. Final Deliverables
| Deliverable | Location |
|---|---|
| Final presentation video (about 6 min 10 s, 1920×1080) | [`media/PPT/Group08_Walker2D_Final_Presentation.mp4`](media/PPT/Group08_Walker2D_Final_Presentation.mp4) |
| Presentation slides | [PowerPoint](media/PPT/Group08_Walker2D_Presentation_r2.pptx), [PDF](media/PPT/Group08_Walker2D_Presentation_r2.pdf) |
| Two-page report | [`report/Group08_Walker2D_Report_r2.pdf`](report/Group08_Walker2D_Report_r2.pdf) (source: [`report/report.html`](report/report.html)) |
| Algorithm implementations, run scripts, tests | repository root, [`tests/`](tests/) |
| Training curves (3 seeds) | [`logs/`](logs/) |
| Evaluations, benchmark, comparison tables and plots | [`results/`](results/) |
| Trained models and normalization files | [`models/`](models/) |
| GitHub Release `v1.0` (all deliverables above as downloads; the tag marks the submission commit `0c78bee`) | [releases/tag/v1.0](https://github.com/2026-RL/group-08-Walker2D-RL/releases/tag/v1.0) |
| Simulation videos (untrained, trained, failure cases and more) | [`media/`](media/), listed below |
| Research findings, algorithm notes, reproduction notes | [`docs/`](docs/) |

### Videos
All videos show live telemetry: speed, torso height and angle, reward components, foot contact and joint torques. A matching `.json` file lists models, seeds and results. All listed videos are HD (1440×720) at 0.5× speed.

| Video | Content | How the model was chosen |
|---|---|---|
| [`media/untrained_demo.mp4`](media/untrained_demo.mp4) | Random actions, 10 episodes | not trained |
| [`media/trained_algo1.mp4`](media/trained_algo1.mp4) | Algorithm 1: **original** PPO seed 42, 500k (unstable) | the first trained run |
| [`media/trained_algo2.mp4`](media/trained_algo2.mp4) | Algorithm 2: SAC seed 44, 500k; 6/20 test falls | median development seed |
| [`media/improved_walking.mp4`](media/improved_walking.mp4) | **Walking** PPO (flight penalty and speed cap), seed 42, 1M | best walking condition, then middle-ranked seed, on development seeds |
| [`media/improved_ppo.mp4`](media/improved_ppo.mp4) | Retrained PPO seed 43, 500k | median development seed |
| [`media/before_after.mp4`](media/before_after.mp4) | A2C, actor-critic, REINFORCE with baseline, DQN: original then retrained | median development seed of each |
| [`media/failure_cases.mp4`](media/failure_cases.mp4) | Falls, TD3's airborne hop, and the healthy-reward probe | **failures chosen on purpose** |
| [`media/trained_td3.mp4`](media/trained_td3.mp4) | TD3 seed 44: no falls, mostly airborne hop (75% flight) | median development seed |
| [`media/trained_ppo_representative.mp4`](media/trained_ppo_representative.mp4) | Original-setting PPO seed 42, 1M; 16/20 test falls | median development seed |

Test scores were not used to choose which model to show. A video shows only a few episodes; the tables use all of them.

Earlier lower-resolution versions of these videos are not part of this repository.

### Milestone tracker (course checklist)
A box is ticked only when the item exists in this repository and has been checked.

- [x] **Week 1: Environment Rigging & Baseline Rollout**
  - [x] Locked unique MuJoCo environment (Walker2d-v5, assigned to Group 08).
  - [x] Created working conda/venv environment with `requirements.txt` (reinstalled in new virtual environments; see section 7).
  - [x] Random policy rollout recorded and verified in `media/untrained_demo.mp4`.
- [x] **Week 2: First Continuous Control Policy**
  - [x] Implemented Algorithm 1 (PPO).
  - [x] Training curve over 3 seeds in `logs/`.
  - [x] Rollout video of trained policy 1 saved to `media/trained_algo1.mp4` (one seed, unstable).
- [x] **Week 3: Off-Policy Comparison**
  - [x] Implemented Algorithm 2 (SAC; also TD3).
  - [x] Comparative sample-efficiency plot (reward vs. timesteps) added to `README.md`.
  - [x] Rollout video saved to `media/trained_algo2.mp4` (SAC seed 44).
- [x] **Week 4: Benchmarking & Ablation Study**
  - [x] Evaluated third algorithm or conducted hyperparameter/reward shaping ablation (both done).
  - [x] Failure mode and reward hacking behaviors captured in `media/failure_cases.mp4` (falls, a gait the reward fails to rule out, and a healthy-reward probe; the probe produced no stand-still exploit).
  - [x] Two-page project report in `report/` ([`Group08_Walker2D_Report_r2.pdf`](report/Group08_Walker2D_Report_r2.pdf)).
- [ ] **Week 5: Code Freeze, Final Showcase & Report**
  - [x] Codebase reproducible via single CLI command (`reproduce.py`). Quick mode is verified; full-scale retraining as one command was not run, and no automatic code formatter was run.
  - [x] Final presentation slides and recorded presentation video in `media/PPT/` (see the links at the top).
  - [ ] **3-minute technical summary video on YouTube (unlisted) linked here: not submitted. This remains an outstanding course requirement.** No separate three-minute video was produced.
  - [x] Final PDF report and HD videos tagged as GitHub Release `v1.0`: [release page](https://github.com/2026-RL/group-08-Walker2D-RL/releases/tag/v1.0) (all 13 files checked against the repository).

---

## Limitations
- Three training seeds per setup and no significance tests; several spreads are large and overlap.
- batch2 settings were chosen from one-seed screening, and only the weak methods and PPO got this tuning. One screening pass (SARSA) did not hold up on three seeds.
- One environment. Robustness tests apply one perturbation at a time, with no retraining.
- "Walking-like" is our own definition, and it partly overlaps with the flight penalty used in training.
- Reward shaping was tested with PPO only.
- Many explanations are interpretations or untested hypotheses; [`docs/RESEARCH_FINDINGS.md`](docs/RESEARCH_FINDINGS.md) labels them.

## References
- R. J. Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 8, 1992.
- V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 518, 2015.
- H. van Hasselt, A. Guez, D. Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI, 2016.
- V. Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning*, ICML, 2016.
- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML, 2018.
- S. Fujimoto, H. van Hoof, D. Meger, *Addressing Function Approximation Error in Actor-Critic Methods*, ICML, 2018.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 22(268), 2021.
- R. Sutton and A. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
- Gymnasium Walker2d documentation: https://gymnasium.farama.org/environments/mujoco/walker2d/
- Course lecture notes (private; not redistributed in this repository).
