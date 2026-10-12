import argparse
import os
import gymnasium as gym

def evaluate_and_record(env_name, video_dir="media", video_prefix="eval_run", episodes=3):
    os.makedirs(video_dir, exist_ok=True)
    
    # Gymnasium RecordVideo wrapper handles headless offscreen rendering cleanly
    env = gym.make(env_name, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=video_dir,
        name_prefix=video_prefix,
        episode_trigger=lambda ep_id: True,
    )

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0.0

        while not (done or truncated):
            # Baseline: random actions. Replace with trained agent policy inference:
            # action = agent.select_action(obs, evaluate=True)
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

        print(f"Episode {ep + 1}: Total Reward = {total_reward:.2f}")

    env.close()
    print(f"Rollout recordings saved to {video_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL policy and record rollouts.")
    parser.add_argument("--env", type=str, default="Hopper-v5", help="Gymnasium MuJoCo environment")
    parser.add_argument("--prefix", type=str, default="untrained_demo", help="Filename prefix for recorded mp4")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to record")
    args = parser.parse_args()

    evaluate_and_record(args.env, video_prefix=args.prefix, episodes=args.episodes)
