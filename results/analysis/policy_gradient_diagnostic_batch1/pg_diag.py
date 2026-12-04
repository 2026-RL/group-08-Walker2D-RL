import sys, glob
sys.path.insert(0, ".")
import numpy as np, torch, gymnasium as gym
from policy_gradient import GaussianPolicy
torch.set_num_threads(1)
env = gym.make("Walker2d-v5")
for algo in ("reinforce", "reinforce_baseline", "actor_critic"):
    for seed in (42, 43, 44):
        path = glob.glob(f"models/{algo}/batch1_{algo}/seed_{seed}/final_model.*")[0]
        d = torch.load(path, map_location="cpu", weights_only=True)
        net = GaussianPolicy(d["obs_dim"], d["act_dim"], d["hidden"], log_std_bounds=d["log_std_bounds"])
        net.load_state_dict(d["policy"])
        obs, _ = env.reset(seed=20000)
        means, done = [], False
        while not done:
            with torch.no_grad():
                m = net.mean(torch.as_tensor(obs, dtype=torch.float32)).numpy()
            means.append(m)
            obs, _, term, trunc, _ = env.step(np.clip(m, -1, 1))
            done = term or trunc
        std = net.log_std.clamp(*net.log_std_bounds).exp().detach().numpy()
        means = np.array(means)
        print(f"{algo:20s} {seed} std mean {std.mean():.3f}  |mean action|>=1: {100*np.mean(np.abs(means)>=1):5.1f}%  avg |mean| {np.abs(means).mean():.2f}  steps {len(means)}")
