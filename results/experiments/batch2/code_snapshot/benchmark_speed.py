"""
benchmark_speed.py - measure training throughput on this machine, to choose budgets.

These are short timing runs, not training: no model is kept and the reward is not a result.
Each measurement excludes start-up and, for off-policy methods, the warm-up phase.

Example:
  python benchmark_speed.py
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch

from discrete import DiscreteTorques as DiscretizedActions
from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, git_info,
                       library_versions, write_json_new)

ENV_ID = "Walker2d-v5"
WARMUP = 1_000


def env_only(steps):
    env = gym.make(ENV_ID)
    env.reset(seed=0)
    env.action_space.seed(0)
    start = time.perf_counter()
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
    return steps / (time.perf_counter() - start)


def actor_critic_proxy(steps):
    """Cost of a one-step actor-critic loop: act, step, one actor and one critic update."""
    torch.manual_seed(0)
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=0)

    def mlp(out):
        return torch.nn.Sequential(torch.nn.Linear(17, 64), torch.nn.Tanh(),
                                   torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                   torch.nn.Linear(64, out))
    actor, critic, log_std = mlp(6), mlp(1), torch.nn.Parameter(torch.zeros(6))
    opt_actor = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=3e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=1e-3)
    start = time.perf_counter()
    for _ in range(steps):
        state = torch.as_tensor(obs, dtype=torch.float32)
        dist = torch.distributions.Normal(actor(state), log_std.exp())
        action = dist.sample()
        obs, reward, terminated, truncated, _ = env.step(action.clamp(-1, 1).numpy())
        with torch.no_grad():
            target = reward + (0.0 if terminated else
                               0.99 * critic(torch.as_tensor(obs, dtype=torch.float32)).item())
        delta = target - critic(state).squeeze()
        opt_critic.zero_grad()
        delta.pow(2).backward()
        opt_critic.step()
        opt_actor.zero_grad()
        (-delta.detach() * dist.log_prob(action).sum()).backward()
        opt_actor.step()
        if terminated or truncated:
            obs, _ = env.reset()
    return steps / (time.perf_counter() - start)


def timed_learn(model, warmup, measured):
    """Steps per second over `measured` steps, after `warmup` steps."""
    model.learn(warmup, log_interval=10 ** 9)
    start, before = time.perf_counter(), model.num_timesteps
    model.learn(measured, reset_num_timesteps=False, log_interval=10 ** 9)
    return (model.num_timesteps - before) / (time.perf_counter() - start)


def ppo(steps):
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", ENV_ID, seed=0, device="cpu")
    return timed_learn(model, 2048, steps)


def sac(steps, device):
    from stable_baselines3 import SAC
    model = SAC("MlpPolicy", ENV_ID, seed=0, device=device, buffer_size=20_000,
                learning_starts=WARMUP)
    return timed_learn(model, WARMUP + 200, steps)


def dqn(steps, device):
    from stable_baselines3 import DQN
    model = DQN("MlpPolicy", DiscretizedActions(gym.make(ENV_ID)), seed=0, device=device,
                buffer_size=20_000, learning_starts=WARMUP, batch_size=128,
                train_freq=4, gradient_steps=1, target_update_interval=1_000,
                policy_kwargs=dict(net_arch=[256, 256]))
    return timed_learn(model, WARMUP + 200, steps)


def parallel_runs(algo, workers, steps, threads):
    """Total steps/s when several independent CPU runs execute at once."""
    command = [sys.executable, "-B", os.path.abspath(__file__), "--worker", str(steps),
               "--worker-algo", algo, "--worker-threads", str(threads)]
    processes = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "OMP_NUM_THREADS": str(threads)})
                 for _ in range(workers)]
    rates = []
    for process in processes:
        output, _ = process.communicate(timeout=600)
        if process.returncode:
            raise RuntimeError("benchmark worker failed")
        rates.append(json.loads(output.strip().splitlines()[-1])["steps_per_s"])
    return float(sum(rates)), [float(r) for r in rates]


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark training throughput.")
    p.add_argument("--out-dir")
    p.add_argument("--sac-parallel", action="store_true",
                   help="Only measure SAC with 3 concurrent CPU runs.")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    p.add_argument("--worker-algo", default="ppo", help=argparse.SUPPRESS)
    p.add_argument("--worker-threads", type=int, default=1, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker:
        torch.set_num_threads(args.worker_threads)
        rate = ppo(args.worker) if args.worker_algo == "ppo" else sac(args.worker, "cpu")
        print(json.dumps({"steps_per_s": rate}))
        return

    out_dir = args.out_dir or os.path.join(
        REPO_ROOT, "results", "benchmarks", datetime.now().strftime("speed_%Y%m%d_%H%M%S"))
    try:
        create_run_dirs(out_dir)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")

    def write_report(single, parallel):
        write_json_new(os.path.join(out_dir, "benchmark.json"), {
            "kind": "speed benchmark (not training results)",
            "logical_cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "single_process": single, "parallel": parallel,
            "versions": library_versions(), "git": git_info(),
            "created": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"[done] saved to {out_dir}")

    def measure_parallel(algo, workers, steps, threads):
        total, each = parallel_runs(algo, workers, steps, threads)
        print(f"{algo} x{workers} parallel ({threads} thread each)   total {total:9.1f} steps/s",
              flush=True)
        return {"algo": algo, "workers": workers, "torch_threads": threads,
                "total_steps_per_s": round(total, 1),
                "per_run_steps_per_s": [round(r, 1) for r in each]}

    if args.sac_parallel:
        write_report([], [measure_parallel("sac", 3, 2_000, t) for t in (2, 4)])
        return

    results = []

    def record(name, device, threads, steps, rate):
        results.append({"name": name, "device": device, "torch_threads": threads,
                        "measured_steps": steps, "steps_per_s": round(rate, 1)})
        print(f"{name:<34} {device:<5} threads={threads}  {rate:9.1f} steps/s", flush=True)

    default_threads = torch.get_num_threads()
    record("environment only", "cpu", default_threads, 20_000, env_only(20_000))
    for threads in (1, default_threads):
        torch.set_num_threads(threads)
        record("PPO (SB3 defaults)", "cpu", threads, 10_240, ppo(10_240))
        record("one-step actor-critic proxy", "cpu", threads, 3_000, actor_critic_proxy(3_000))
    torch.set_num_threads(default_threads)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        record("SAC (SB3 defaults)", device, default_threads, 2_000, sac(2_000, device))
        record("DQN, 729 actions", device, default_threads, 4_000, dqn(4_000, device))

    write_report(results, [measure_parallel("ppo", n, 10_240, 1) for n in (2, 4, 6)])


if __name__ == "__main__":
    main()
