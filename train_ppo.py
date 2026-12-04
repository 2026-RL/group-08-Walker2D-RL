"""
train_ppo.py - PPO (Stable-Baselines3) on Walker2d-v5
Group 08 - Walker2D RL

Outputs:
  models/ppo/[<run-name>/]seed_<seed>/    final model, config, checkpoints/
  results/ppo/[<run-name>/]seed_<seed>/   train.monitor.csv, progress.csv, TensorBoard
                                           events, summary

Existing output is never deleted or overwritten. If a folder is already in use,
the script stops before training; pick a new --run-name.

Examples:
  python train_ppo.py --seed 43                                    # 500k steps, CPU
  python train_ppo.py --run-name ppo_1m --seed 42 --timesteps 1000000
  python train_ppo.py --run-name ppo_vecnorm --seed 42 --normalize
"""

import argparse
import os
import time
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, git_info,
                       library_versions, portable_path, validate_run_name, write_json_new)

ENV_ID = "Walker2d-v5"

# ---------------------------------------------------------------------------
# PPO hyperparameters
# ---------------------------------------------------------------------------
PPO_HPARAMS = dict(
    # Env steps collected per policy update (rollout buffer size).
    # Larger -> lower-variance gradient, fewer updates per timestep.
    n_steps=2048,
    # Minibatch size for SGD over the rollout buffer (must divide n_steps * n_envs).
    batch_size=64,
    # Passes (epochs) over each rollout buffer. More epochs = more sample reuse,
    # but higher risk of policy drifting too far from the data-collecting policy.
    n_epochs=10,
    # Adam step size for both actor and critic.
    learning_rate=3e-4,
    # Discount factor: weight of future rewards. 0.99 ~ effective horizon of 100 steps.
    gamma=0.99,
    # GAE lambda: bias/variance trade-off of advantage estimates.
    # 1.0 = Monte Carlo (high variance), 0.0 = one-step TD (high bias).
    gae_lambda=0.95,
    # PPO clip epsilon: probability ratio pi_new/pi_old clipped to [1-eps, 1+eps].
    # Core PPO mechanism that keeps each update conservative (trust-region-like).
    clip_range=0.2,
    # Entropy bonus coefficient. 0.0 = rely on Gaussian policy noise for exploration.
    ent_coef=0.0,
    # Weight of value-function (critic) loss in the combined loss.
    vf_coef=0.5,
    # Global gradient-norm clipping for stability.
    max_grad_norm=0.5,
    # Separate actor (pi) and critic (vf) MLPs, 2x64 hidden units, tanh activations.
    policy_kwargs=dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        activation_fn=torch.nn.Tanh,
    ),
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train PPO on Walker2d-v5 (Stable-Baselines3).")
    p.add_argument("--timesteps", type=int, default=500_000, help="Total environment steps.")
    p.add_argument("--seed", type=int, default=42, help="Random seed (one run per seed).")
    p.add_argument("--device", type=str, default="cpu", help="cpu | cuda | auto")
    p.add_argument("--checkpoint-freq", type=int, default=50_000, help="Steps between checkpoints.")
    p.add_argument("--print-freq", type=int, default=10_000, help="Steps between progress prints.")
    p.add_argument("--normalize", action="store_true",
                   help="Use VecNormalize (obs + reward scaling for learning only). "
                         "Off by default.")
    p.add_argument("--run-name", type=str, default=None,
                   help="Experiment name, used as a folder level above seed_<seed>.")
    p.add_argument("--output-root", type=str, default=REPO_ROOT,
                   help="Folder that receives models/ and results/ (default: repository root).")
    p.add_argument("--verbose", type=int, default=1, help="SB3 verbosity (0 = silent, 1 = info).")
    args = p.parse_args(argv)
    if args.timesteps <= 0:
        p.error("--timesteps must be positive")
    if args.run_name is not None:
        try:
            validate_run_name(args.run_name)
        except ValueError as error:
            p.error(str(error))
    return args


def run_dirs(output_root: str, run_name, seed: int):
    """Return (model_dir, results_dir) for one training run."""
    parts = ["ppo"] + ([run_name] if run_name else []) + [f"seed_{seed}"]
    return (os.path.join(output_root, "models", *parts),
            os.path.join(output_root, "results", *parts))


class ProgressCallback(BaseCallback):
    """Prints timesteps, % done, elapsed time, ETA and mean raw episode reward."""

    def __init__(self, total_timesteps: int, print_freq: int):
        super().__init__()
        self.total = total_timesteps
        self.print_freq = max(1, print_freq)
        self.next_print = self.print_freq
        self.t0 = None

    def _on_training_start(self) -> None:
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_print:
            elapsed = time.time() - self.t0
            frac = min(self.num_timesteps / self.total, 1.0)
            eta = elapsed / frac - elapsed if frac > 0 else float("nan")
            buf = self.model.ep_info_buffer  # filled by Monitor -> raw env rewards
            mean_r = np.mean([e["r"] for e in buf]) if len(buf) else float("nan")
            mean_l = np.mean([e["l"] for e in buf]) if len(buf) else float("nan")
            print(f"[progress] {self.num_timesteps:>9,}/{self.total:,} ({100 * frac:5.1f}%) | "
                  f"elapsed {fmt_time(elapsed)} | ETA {fmt_time(eta)} | "
                  f"mean ep reward (last 100) {mean_r:8.2f} | mean ep len {mean_l:6.1f}")
            while self.next_print <= self.num_timesteps:
                self.next_print += self.print_freq
        return True


def fmt_time(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "--:--:--"
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def make_env(seed: int, monitor_prefix: str):
    """Standard Walker2d-v5: default reward and termination, no rendering."""
    def _init():
        env = gym.make(ENV_ID)  # render_mode=None -> no rendering during training
        env = Monitor(env, filename=monitor_prefix)  # writes <prefix>.monitor.csv
        env.action_space.seed(seed)
        return env
    return _init


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; falling back to CPU.")
        return "cpu"
    return requested


def main(argv=None):    
    args = parse_args(argv)
    device = resolve_device(args.device)

    output_root = os.path.abspath(args.output_root)
    model_dir, results_dir = run_dirs(output_root, args.run_name, args.seed)
    ckpt_dir = os.path.join(model_dir, "checkpoints")
    try:
        create_run_dirs(model_dir, results_dir)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Global seeding: Python, NumPy, PyTorch
    set_random_seed(args.seed)

    # Single environment, wrapped in Monitor for episode reward/length logging
    venv = DummyVecEnv([make_env(args.seed, os.path.join(results_dir, "train"))])
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True,
                            clip_obs=10.0, gamma=PPO_HPARAMS["gamma"])

    model = PPO(
        "MlpPolicy",
        venv,
        seed=args.seed,  # also seeds env resets via venv.seed()
        device=device,
        verbose=args.verbose,
        **PPO_HPARAMS,
    )
    # Logs: stdout + progress.csv + TensorBoard events in results_dir
    model.set_logger(configure(results_dir, ["stdout", "csv", "tensorboard"]))

    # Save config for reproducibility
    config = {
        "algo": "PPO",
        "env_id": ENV_ID,
        "seed": args.seed,
        "total_timesteps": args.timesteps,
        "device": device,
        "normalize": args.normalize,
        "checkpoint_freq": args.checkpoint_freq,
        "hyperparameters": {k: (v if k != "policy_kwargs" else
                                {"net_arch": v["net_arch"],
                                  "activation_fn": v["activation_fn"].__name__})
                            for k, v in PPO_HPARAMS.items()},
        "run_name": args.run_name,
        "n_envs": venv.num_envs,
        "torch_num_threads": torch.get_num_threads(),
        "versions": library_versions(),
        "git": git_info(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    write_json_new(os.path.join(model_dir, "config.json"), config)

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq),  # in env steps (n_envs = 1)
            save_path=ckpt_dir,
            name_prefix="ppo_walker2d",
            save_vecnormalize=args.normalize,
        ),
        ProgressCallback(args.timesteps, args.print_freq),
    ])

    print(f"[info] PPO | {ENV_ID} | seed {args.seed} | {args.timesteps:,} steps | device {device}")
    print(f"[info] models  -> {model_dir}")
    print(f"[info] results -> {results_dir}")

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    final_path = os.path.join(model_dir, "ppo_walker2d_final")
    model.save(final_path)
    if args.normalize:
        venv.save(os.path.join(model_dir, "vecnormalize.pkl"))
    venv.close()

    summary = {
        "seed": args.seed,
        "timesteps_completed": int(model.num_timesteps),
        "training_time_sec": round(elapsed, 2),
        "training_time_hms": fmt_time(elapsed),
        "final_model": portable_path(final_path + ".zip", output_root),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    write_json_new(os.path.join(results_dir, "training_summary.json"), summary)

    print(f"[done] {model.num_timesteps:,} steps in {fmt_time(elapsed)} ({elapsed:.1f} s)")
    print(f"[done] final model: {final_path}.zip")


if __name__ == "__main__":
    main()