"""
evaluate.py - one evaluation entry point for every policy (random or trained).

All policies are scored the same way on the ORIGINAL environment (default reward and
termination). Episode k uses reset seed --seed + k, so every policy starts from the same
set of initial states.

Outputs (new folder per run, never overwritten):
  <out-dir>/episodes.csv    one row per episode
  <out-dir>/summary.json    settings, versions, checkpoint hash and aggregate statistics

Examples:
  python evaluate.py --algo random
  python evaluate.py --algo ppo --checkpoint models/ppo/seed_42/ppo_walker2d_final.zip
  python evaluate.py --algo ppo --checkpoint <model.zip> --stochastic
  python evaluate.py --algo ppo --checkpoint <model.zip> --vecnormalize <vecnormalize.pkl>
  python evaluate.py --algo reinforce --checkpoint <final_model.pt>
  python evaluate.py --algo q_learning --checkpoint <final_model.npz>
"""

import argparse
import csv
import json
import os
from datetime import datetime

import gymnasium as gym
import numpy as np

from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, git_info, is_occupied,
                       library_versions, portable_path, sha256_file, write_json_new)

DEFAULT_ENV = "Walker2d-v5"
DEFAULT_EVAL_SEED = 10_000
SB3_ALGOS = ("ppo", "a2c", "sac", "td3", "dqn", "ddqn")
POLICY_GRADIENT_ALGOS = ("reinforce", "reinforce_baseline", "actor_critic")
TABULAR_ALGOS = ("q_learning", "sarsa")
TRAINED_ALGOS = SB3_ALGOS + POLICY_GRADIENT_ALGOS + TABULAR_ALGOS

# Columns that are averaged in summary.json
METRICS = ("reward", "length", "duration_s", "distance_m", "avg_velocity_mps",
           "control_cost", "forward_reward", "survive_reward")


# ---------------------------------------------------------------------------
# Policies: each factory returns policy(obs) -> action
# ---------------------------------------------------------------------------
def make_random_policy(env):
    return lambda obs: env.action_space.sample()


def find_training_config(checkpoint: str):
    """Look for config.json beside the model, or one level up (for checkpoints/)."""
    folder = os.path.dirname(os.path.abspath(checkpoint))
    for candidate in (folder, os.path.dirname(folder)):
        path = os.path.join(candidate, "config.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def check_normalization(config, vecnormalize_path) -> None:
    """Stop if the normalization setting does not match how the model was trained."""
    if config is None:
        return
    trained_with = bool(config.get("normalize", False))
    if trained_with and not vecnormalize_path:
        raise SystemExit("[error] This model was trained with VecNormalize. "
                         "Pass its statistics with --vecnormalize.")
    if vecnormalize_path and not trained_with:
        raise SystemExit("[error] --vecnormalize given, but config.json says the model "
                         "was trained without normalization.")


def load_observation_normalizer(env_id: str, path: str):
    """Frozen observation statistics. Rewards are always reported unnormalized."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    stats = VecNormalize.load(path, DummyVecEnv([lambda: gym.make(env_id)]))
    stats.training = False
    stats.norm_reward = False
    return stats.normalize_obs


def make_sb3_policy(algo, checkpoint, deterministic, device="cpu", normalize_obs=None):
    from stable_baselines3 import A2C, DQN, PPO, SAC, TD3

    from discrete import DoubleDQN, action_table

    classes = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3, "dqn": DQN,
               "ddqn": DoubleDQN}
    model = classes[algo].load(checkpoint, device=device)
    # Discrete agents choose an index; the original environment receives torques.
    # The torque levels used in training are read from the saved configuration.
    table = None
    if algo in ("dqn", "ddqn"):
        config = find_training_config(checkpoint) or {}
        levels = config.get("learner", {}).get("action_levels")
        table = action_table(levels=tuple(levels)) if levels else action_table()
        if len(table) != model.action_space.n:
            raise SystemExit("[error] Action levels do not match the model's action count.")

    def policy(obs):
        if normalize_obs is not None:
            obs = normalize_obs(obs)
        action, _ = model.predict(obs, deterministic=deterministic)
        return action if table is None else table[int(action)]

    return policy, model


def load_trained_policy(algo, checkpoint, deterministic, device="cpu", normalize_obs=None):
    """Return (policy, {"training_seed", "training_timesteps"}) for any trained algorithm."""
    if algo in SB3_ALGOS:
        policy, model = make_sb3_policy(algo, checkpoint, deterministic, device,
                                        normalize_obs)
        return policy, {"training_seed": model.seed,
                        "training_timesteps": int(model.num_timesteps)}
    if algo in POLICY_GRADIENT_ALGOS:
        import policy_gradient
        return policy_gradient.load_policy(checkpoint, deterministic)
    import tabular
    return tabular.load_policy(checkpoint, deterministic)


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------
def fall_cause(env, terminated: bool, height: float, angle: float) -> str:
    """Which Walker2d health limit ended the episode."""
    base = env.unwrapped
    if not terminated or not hasattr(base, "_healthy_z_range"):
        return ""
    z_low, z_high = base._healthy_z_range
    angle_low, angle_high = base._healthy_angle_range
    causes = []
    if not z_low < height < z_high:
        causes.append("height_low" if height <= z_low else "height_high")
    if not angle_low < angle < angle_high:
        causes.append("torso_angle")
    return "+".join(causes) or "unknown"


def run_episode(env, policy, seed: int, stochastic_torch_seed: bool = False) -> dict:
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)  # makes the random policy repeatable per episode
    if stochastic_torch_seed:
        import torch
        torch.manual_seed(seed)  # makes sampled actions repeatable per episode

    # Simpler tasks (learning checks) report no position or reward components: use NaN
    start_x = float(info.get("x_position", np.nan))
    totals = {"reward": 0.0, "control_cost": 0.0, "forward_reward": 0.0, "survive_reward": 0.0}
    length, terminated, truncated = 0, False, False

    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        length += 1
        totals["reward"] += float(reward)
        totals["control_cost"] += -float(info.get("reward_ctrl", np.nan))  # positive cost
        totals["forward_reward"] += float(info.get("reward_forward", np.nan))
        totals["survive_reward"] += float(info.get("reward_survive", np.nan))

    base = env.unwrapped
    qpos = base.data.qpos
    height, angle = ((float(qpos[1]), float(qpos[2])) if len(qpos) > 2
                     else (np.nan, np.nan))
    duration = length * float(base.dt)
    distance = float(info.get("x_position", np.nan)) - start_x
    return {
        "reset_seed": seed,
        **totals,
        "length": length,
        "duration_s": duration,
        "distance_m": distance,
        "avg_velocity_mps": distance / duration,
        "fell": int(terminated),          # Walker2d terminates only when unhealthy
        "time_limit": int(truncated and not terminated),
        "final_height_m": height,
        "final_torso_angle_rad": angle,
        "fall_cause": fall_cause(env, terminated, height, angle),
    }


def evaluate_policy(env, policy, episodes: int, base_seed: int, stochastic: bool = False) -> list:
    rows = []
    for k in range(episodes):
        row = run_episode(env, policy, base_seed + k, stochastic)
        rows.append({"episode": k, **row})
    return rows


def summarize(rows: list) -> dict:
    """Aggregate across episodes. std is the sample standard deviation (ddof=1)."""
    stats = {}
    for name in METRICS:
        values = np.array([row[name] for row in rows], dtype=float)
        stats[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    causes = {}
    for row in rows:
        if row["fall_cause"]:
            causes[row["fall_cause"]] = causes.get(row["fall_cause"], 0) + 1
    return {
        "episodes": len(rows),
        "falls": sum(row["fell"] for row in rows),
        "fall_rate": sum(row["fell"] for row in rows) / len(rows),
        "time_limit_episodes": sum(row["time_limit"] for row in rows),
        "fall_causes": causes,
        "metrics": stats,
    }


def save_results(out_dir: str, rows: list, report: dict) -> None:
    create_run_dirs(out_dir)
    with open(os.path.join(out_dir, "episodes.csv"), "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json_new(os.path.join(out_dir, "summary.json"), report)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a random or trained policy.")
    p.add_argument("--algo", choices=("random",) + TRAINED_ALGOS, default="random")
    p.add_argument("--checkpoint",
                   help="Saved model (.zip, .pt or .npz). Required except for random.")
    p.add_argument("--vecnormalize", help="VecNormalize statistics, if used in training.")
    p.add_argument("--env", default=DEFAULT_ENV, help="Gymnasium environment id.")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED,
                   help="Reset seed of episode 0; episode k uses seed + k.")
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions from a trained policy instead of using the mean action.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", help="New output folder (default: results/evaluation/<auto>).")
    p.add_argument("--video-dir", help="Also record every episode as MP4 into this folder.")
    p.add_argument("--video-prefix", default="rollout", help="Video file name prefix.")
    args = p.parse_args(argv)
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    if args.algo == "random":
        if args.checkpoint or args.vecnormalize or args.stochastic:
            p.error("--checkpoint, --vecnormalize and --stochastic do not apply to --algo random")
    elif not args.checkpoint:
        p.error(f"--checkpoint is required for --algo {args.algo}")
    return args


def check_video_target(video_dir: str, prefix: str) -> None:
    if is_occupied(video_dir):
        clashes = [n for n in os.listdir(video_dir) if n.startswith(prefix + "-")]
        if clashes:
            raise SystemExit(f"[error] Videos with prefix '{prefix}' already exist in "
                             f"'{video_dir}'. Choose another --video-prefix.")


def main(argv=None):
    args = parse_args(argv)
    mode = "random" if args.algo == "random" else (
        "stochastic" if args.stochastic else "deterministic")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(
        REPO_ROOT, "results", "evaluation",
        f"{args.algo}_{mode}_seed{args.seed}_n{args.episodes}_{stamp}")

    # Check everything before spending time on rollouts
    if is_occupied(out_dir):
        raise SystemExit(f"[error] '{out_dir}' already has output. Choose another --out-dir.")
    if args.video_dir:
        check_video_target(args.video_dir, args.video_prefix)
    for path in (args.checkpoint, args.vecnormalize):
        if path and not os.path.isfile(path):
            raise SystemExit(f"[error] File not found: '{path}'")

    config = find_training_config(args.checkpoint) if args.checkpoint else None
    if args.checkpoint:
        check_normalization(config, args.vecnormalize)

    env = gym.make(args.env, render_mode="rgb_array" if args.video_dir else None)
    if args.video_dir:
        env = gym.wrappers.RecordVideo(env, video_folder=args.video_dir,
                                       name_prefix=args.video_prefix,
                                       episode_trigger=lambda episode: True)

    model_info = None
    if args.algo == "random":
        policy = make_random_policy(env)
    else:
        normalizer = (load_observation_normalizer(args.env, args.vecnormalize)
                      if args.vecnormalize else None)
        policy, trained = load_trained_policy(args.algo, args.checkpoint,
                                              not args.stochastic, args.device, normalizer)
        model_info = {
            "checkpoint": portable_path(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            **trained,
            "training_config_found": config is not None,
            "vecnormalize": portable_path(args.vecnormalize) if args.vecnormalize else None,
            "vecnormalize_sha256": sha256_file(args.vecnormalize) if args.vecnormalize else None,
        }

    rows = evaluate_policy(env, policy, args.episodes, args.seed, args.stochastic)
    env.close()

    summary = summarize(rows)
    report = {
        "kind": "evaluation",  # separate from training-episode statistics
        "algo": args.algo,
        "action_mode": mode,
        "env_id": args.env,
        "eval_seed_first": args.seed,
        "eval_seed_last": args.seed + args.episodes - 1,
        "device": args.device,
        "model": model_info,
        "versions": library_versions(),
        "git": git_info(),
        "evaluate_py_sha256": sha256_file(os.path.abspath(__file__)),
        "created": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
    }
    try:
        save_results(out_dir, rows, report)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")

    for row in rows:
        print(f"episode {row['episode']:>3} | seed {row['reset_seed']} | "
              f"reward {row['reward']:8.2f} | length {row['length']:4d} | "
              f"distance {row['distance_m']:6.2f} m | fell {row['fell']}")
    m = summary["metrics"]
    print(f"\n{args.algo} ({mode}), {summary['episodes']} episodes")
    for name in METRICS:
        print(f"  {name:<17} {m[name]['mean']:9.3f} +/- {m[name]['std']:.3f}")
    print(f"  falls             {summary['falls']}/{summary['episodes']}  "
          f"causes {summary['fall_causes']}")
    print(f"[done] saved to {out_dir}")
    return report


if __name__ == "__main__":
    main()
