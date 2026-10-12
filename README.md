# Reinforcement Learning Course Project (Autumn 2026)

## Team Identification & Environment Details
> **Mandatory:** Every team member must fill out their real name and institutional roll number below.

| Role | Full Name | Roll Number | GitHub Username | Key Algorithmic Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1 (Lead)** |Metla Gowtham Venkata Mahesh |24AI10037 |Gowtham_Mahesh | |
| **Member 2** | Pareddi Sai Dinesh Reddy|24AI10041 | saidinesh1904| |
| **Member 3** |Bokka Navadeep Pavan |24AI10019 | navadeeppavan| |
| **Member 4** |Sabavath Arun Singh | 24AI10005| arunsinghsabavth| |
| **Member 5** |Avinash Sappati |24AI10001 |AvinashSappati | |

- **Assigned MuJoCo Environment:** `[e.g., Hopper-v5 / HalfCheetah-v5 / Ant-v5]`
- **Algorithms Implemented:** `[e.g., PPO, TD3, SAC]`
- **3-Minute YouTube Showcase Link:** `[Paste unlisted YouTube link here]`
- **GitHub Release (High-Res MP4 & PDF Report):** `[Link to v1.0 release]`

---

## 5-Week Milestone Deliverables & Progress Tracker

- [ ] **Week 1: Environment Rigging & Baseline Rollout**
  - [ ] Locked unique MuJoCo environment.
  - [ ] Created working conda/venv environment with `requirements.txt`.
  - [ ] Random policy rollout recorded and verified in `media/untrained_demo.mp4`.
- [ ] **Week 2: First Continuous Control Policy**
  - [ ] Implemented Algorithm 1 (e.g., PPO / A2C).
  - [ ] Training curve over 3 seeds committed to `logs/`.
  - [ ] Rollout video of trained policy 1 saved to `media/trained_algo1.mp4`.
- [ ] **Week 3: Off-Policy Comparison**
  - [ ] Implemented Algorithm 2 (e.g., TD3 / SAC / DDPG).
  - [ ] Comparative sample-efficiency plot (reward vs. timesteps) added to `README.md`.
  - [ ] Rollout video saved to `media/trained_algo2.mp4`.
- [ ] **Week 4: Benchmarking & Ablation Study**
  - [ ] Evaluated third algorithm or conducted hyperparameter/reward shaping ablation.
  - [ ] Failure mode and reward hacking behaviors captured in `media/failure_cases.mp4`.
  - [ ] Draft 2-page project report pushed to `report/`.
- [ ] **Week 5: Code Freeze, Final Showcase & Report**
  - [ ] Codebase cleaned, formatted, and fully reproducible via single CLI command.
  - [ ] 3-minute technical summary video uploaded to YouTube (unlisted) and linked above.
  - [ ] Final PDF report and HD videos tagged as GitHub Release `v1.0`.

---

## Comparative Performance Summary

| Algorithm | Type (On/Off Policy) | Convergence Timesteps | Mean Eval Reward (3 Seeds) | Sample Efficiency Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Random Baseline** | N/A | 0 | | Baseline anchor |
| **Algorithm 1** | | | | |
| **Algorithm 2** | | | | |
| **Algorithm 3 (Bonus)**| | | | |

---

## Quickstart Instructions

```bash
# Setup environment
pip install -r requirements.txt

# Run training
python train.py --algo ppo --env <ENV_NAME> --seed 42

# Evaluate and generate video
python evaluate.py --algo ppo --checkpoint checkpoints/best_model.pt --render
