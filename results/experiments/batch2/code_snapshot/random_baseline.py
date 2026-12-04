"""Original Week 1 random baseline. For new evaluations use: python evaluate.py --algo random"""
import os

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np

if os.path.exists("random_baseline_rewards.csv"):
    raise SystemExit("random_baseline_rewards.csv already exists and will not be overwritten. "
                     "Use: python evaluate.py --algo random")

env = gym.make("Walker2d-v5", render_mode="rgb_array")

env = RecordVideo(
    env,
    video_folder="media",
    episode_trigger=lambda ep: ep == 0,
    name_prefix="untrained_demo"
)

rewards = []

for episode in range(10):
    obs, _ = env.reset(seed=42 + episode)
    env.action_space.seed(42 + episode)
    total_reward = 0
    done = False

    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    rewards.append(total_reward)
    print(f"Episode {episode + 1}: {total_reward:.2f}")

env.close()

print("Mean reward:", np.mean(rewards))
print("Standard deviation:", np.std(rewards))
np.savetxt("random_baseline_rewards.csv", rewards,
           delimiter=",", header="episode_reward", comments="")
print("Baseline completed successfully!")


