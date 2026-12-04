"""Read-only critic check for the retrained from-scratch models (no training).

Same measure as results/analysis/weak_algorithm_audit/audit.py, part A: V(s) against the
discounted return actually collected, 5 episodes with sampled actions, development reset
seeds 20000-20004. Explained variance 1 = perfect, 0 or less = no better than a constant.
Observations pass through the model's saved normalizer. For models trained with reward
scaling, the return is scaled in the same way.
"""
import json
import sys

sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import torch

import variants
from policy_gradient import GaussianPolicy, RunningNorm, mlp, returns_to_go

torch.set_num_threads(1)
env = gym.make("Walker2d-v5")
GROUPS = (("screen_rb_critic", "reinforce_baseline", (42,)),
          ("screen_rb_batch", "reinforce_baseline", (42,)),
          ("screen_rb_batch_nodisc", "reinforce_baseline", (42,)),
          ("improved_reinforce_baseline", "reinforce_baseline", (42, 43, 44)),
          ("improved_actor_critic", "actor_critic", (42, 43, 44)))
for group, algo, seeds in GROUPS:
    for seed in seeds:
        folder = f"results/{algo}/batch2_{group}/seed_{seed}"
        data = torch.load(json.load(open(f"{folder}/training_summary.json"))["final_model"],
                          map_location="cpu", weights_only=True)
        config = json.load(open(f"models/{algo}/batch2_{group}/seed_{seed}/config.json"))
        scale = variants.VARIANTS[config["variant"]].get("hparams", {}).get("reward_scale", 1.0)
        net = GaussianPolicy(data["obs_dim"], data["act_dim"], data["hidden"],
                             log_std_bounds=data["log_std_bounds"],
                             tanh_mean=data.get("tanh_mean", False))
        net.load_state_dict(data["policy"])
        critic = mlp(data["obs_dim"], 1, data["hidden"], output_gain=1.0)
        critic.load_state_dict(data["critic"])
        norm = None
        if data.get("obs_norm"):
            norm = RunningNorm(data["obs_dim"])
            norm.load(data["obs_norm"])
        torch.manual_seed(0)
        values, returns = [], []
        for k in range(5):
            obs, _ = env.reset(seed=20000 + k)
            states, rewards, done = [], [], False
            while not done:
                x = norm(obs) if norm is not None else obs
                x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
                states.append(x)
                with torch.no_grad():
                    action = net.distribution(x).sample().numpy()
                obs, r, term, trunc, _ = env.step(np.clip(action, -1, 1))
                rewards.append(float(r) * scale)
                done = term or trunc
            with torch.no_grad():
                values.extend(critic(torch.stack(states)).squeeze(-1).tolist())
            returns.extend(returns_to_go(rewards, 0.99))
        v, g = np.array(values), np.array(returns)
        print(f"{group:28s} seed {seed}: mean V {v.mean():7.1f}  mean return {g.mean():7.1f}  "
              f"explained variance {1 - np.var(g - v) / np.var(g):6.2f}", flush=True)
