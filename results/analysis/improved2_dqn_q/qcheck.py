"""Q-value size and action use of the second-round (3-step) DQN / Double DQN final models (dev seed)."""
import json
import os
import sys

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from discrete import DoubleDQN, action_table  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

torch.set_num_threads(1)
rows = []
for algo, cls in (("dqn", DQN), ("ddqn", DoubleDQN)):
    for seed in (42, 43, 44):
        folder = f"models/{algo}/batch2_improved2_{algo}/seed_{seed}"
        model = cls.load(f"{folder}/final_model.zip", device="cpu")
        venv = VecNormalize.load(f"{folder}/final_model.vecnormalize.pkl",
                                 DummyVecEnv([lambda: gym.make("Walker2d-v5")]))
        venv.training = False
        table = action_table(6, (-0.5, 0.5))
        env = gym.make("Walker2d-v5")
        qmax, used, total = [], set(), 0.0
        for episode in range(3):
            obs, _ = env.reset(seed=20000 + episode)
            while True:
                x = venv.normalize_obs(obs[None].astype(np.float32))
                with torch.no_grad():
                    q = model.q_net(torch.as_tensor(x, dtype=torch.float32))[0]
                a = int(q.argmax())
                qmax.append(float(q.max()))
                used.add(a)
                obs, r, term, trunc, _ = env.step(table[a])
                total += r
                if term or trunc:
                    break
        rows.append(dict(algo=algo, seed=seed, steps=len(qmax), mean_max_q=float(np.mean(qmax)),
                         max_max_q=float(np.max(qmax)), distinct_actions=len(used),
                         reward_per_episode=total / 3, ret_rms_std=float(np.sqrt(venv.ret_rms.var))))
        print(json.dumps(rows[-1]), flush=True)
os.makedirs("results/analysis/improved2_dqn_q", exist_ok=True)
with open("results/analysis/improved2_dqn_q/q_values.json", "x", encoding="utf-8") as f:
    json.dump({"note": "greedy policy, 3 episodes on development seeds 20000-20002; "
                       "Q is in units of the normalized training reward",
               "rows": rows}, f, indent=1)
