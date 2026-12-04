"""Read-only checks of the weak batch1 models (no training).

Run from the repository root:  python -B results/analysis/weak_algorithm_audit/audit.py
Uses development reset seeds (20000 onward), never the test seeds.
"""
import json
import sys

sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import torch

import evaluate
from discrete import action_table
from policy_gradient import GaussianPolicy, mlp, returns_to_go

torch.set_num_threads(1)
SEEDS = (42, 43, 44)
env = gym.make("Walker2d-v5")


def final_model(algo, seed):
    path = f"results/{algo}/batch1_{algo}/seed_{seed}/training_summary.json"
    return json.load(open(path))


print("A. Critic check: V(s) against the discounted return actually collected")
print("   (5 episodes with sampled actions; explained variance 1 = perfect, <=0 = useless)")
for algo in ("reinforce_baseline", "actor_critic"):
    for seed in SEEDS:
        data = torch.load(final_model(algo, seed)["final_model"], map_location="cpu",
                          weights_only=True)
        net = GaussianPolicy(data["obs_dim"], data["act_dim"], data["hidden"],
                             log_std_bounds=data["log_std_bounds"])
        net.load_state_dict(data["policy"])
        critic = mlp(data["obs_dim"], 1, data["hidden"], output_gain=1.0)
        critic.load_state_dict(data["critic"])
        torch.manual_seed(0)
        values, returns = [], []
        for k in range(5):
            obs, _ = env.reset(seed=20000 + k)
            states, rewards, done = [], [], False
            while not done:
                x = torch.as_tensor(obs, dtype=torch.float32)
                states.append(x)
                with torch.no_grad():
                    action = net.distribution(x).sample().numpy()
                obs, r, term, trunc, _ = env.step(np.clip(action, -1, 1))
                rewards.append(float(r))
                done = term or trunc
            with torch.no_grad():
                values.extend(critic(torch.stack(states)).squeeze(-1).tolist())
            returns.extend(returns_to_go(rewards, 0.99))
        v, g = np.array(values), np.array(returns)
        print(f"   {algo:19s} {seed}: mean V {v.mean():7.1f}  mean return {g.mean():7.1f}  "
              f"explained variance {1 - np.var(g - v) / np.var(g):6.2f}")

print("B. DQN / Double DQN greedy policy (one episode)")
table = action_table()
for algo in ("dqn", "ddqn"):
    for seed in SEEDS:
        _, model = evaluate.make_sb3_policy(algo, final_model(algo, seed)["final_model"], True)
        obs, _ = env.reset(seed=20000)
        used, qmax, rewards, done = [], [], [], False
        while not done:
            with torch.no_grad():
                q = model.q_net(torch.as_tensor(obs[None], dtype=torch.float32))[0]
            index = int(q.argmax())
            used.append(index)
            qmax.append(float(q.max()))
            obs, r, term, trunc, _ = env.step(table[index])
            rewards.append(float(r))
            done = term or trunc
        counts = np.bincount(used)
        print(f"   {algo:5s} {seed}: steps {len(used):4d}  distinct actions {len(set(used)):3d}"
              f"  most used {100 * counts.max() / len(used):3.0f}%  first Q {qmax[0]:7.1f}  "
              f"first-state return {returns_to_go(rewards, 0.99)[0]:6.1f}")

print("C. A2C policy (one episode)")
for seed in SEEDS:
    _, model = evaluate.make_sb3_policy("a2c", final_model("a2c", seed)["final_model"], True)
    obs, _ = env.reset(seed=20000)
    means, done = [], False
    while not done:
        with torch.no_grad():
            tensor = torch.as_tensor(obs[None], dtype=torch.float32)
            mean = model.policy.get_distribution(tensor).distribution.mean[0].numpy()
        means.append(mean)
        obs, _, term, trunc, _ = env.step(np.clip(mean, -1, 1))
        done = term or trunc
    std = model.policy.log_std.exp().mean().item()
    print(f"   a2c {seed}: std {std:.2f}  mean values at/over limit "
          f"{100 * np.mean(np.abs(means) >= 1):5.1f}%  steps {len(means)}")

print("D. Tabular coverage over all of training")
for algo in ("q_learning", "sarsa"):
    for seed in SEEDS:
        with np.load(final_model(algo, seed)["final_model"]) as data:
            visits = data["visits"]
        order = np.sort(visits)[::-1]
        print(f"   {algo:10s} {seed}: states visited {(visits > 0).sum():4d}/{visits.size}  "
              f"with >=900 visits {(visits >= 900).sum():3d}  "
              f"share of visits in busiest 100 states {order[:100].sum() / visits.sum():.2f}")
