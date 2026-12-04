"""
robustness.py - how much do trained policies degrade under controlled perturbations?

No training. Each model runs deterministically on Walker2d-v5 with ONE perturbation at a
time, using reset seeds 30000 onward (separate from training, development and test seeds).
Rewards are the original environment reward.

  obs_noise     Gaussian noise added to every observation the policy receives
  action_noise  Gaussian noise added to every action (then clipped to [-1, 1])
  push          horizontal force on the torso for 0.1 s once per second, random direction
  friction      sliding friction of all geometry multiplied by a factor
  mass          mass and inertia of all bodies multiplied by a factor

  python robustness.py --batches batch1 batch2 --groups batch1:td3 batch1:sac --name run1
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import model_index
from benchmark_policies import write_csv
from run_utils import REPO_ROOT, OutputExistsError, create_run_dirs, write_json_new

SEED = 30_000
PUSH_STEPS, PUSH_PERIOD = 12, 125          # about 0.1 s every 1 s (dt = 0.008 s)
CONDITIONS = (("nominal", 0.0),
              ("obs_noise", 0.01), ("obs_noise", 0.05), ("obs_noise", 0.1),
              ("action_noise", 0.05), ("action_noise", 0.1), ("action_noise", 0.2),
              ("push", 25.0), ("push", 50.0), ("push", 100.0),
              ("friction", 0.5), ("friction", 0.75), ("friction", 1.5),
              ("mass", 0.8), ("mass", 1.2))


def make_env(kind: str, level: float):
    import gymnasium as gym
    import mujoco
    env = gym.make("Walker2d-v5")
    model, data = env.unwrapped.model, env.unwrapped.data
    if kind == "friction":
        model.geom_friction[:, 0] *= level
    if kind == "mass":
        model.body_mass[:] *= level
        model.body_inertia[:] *= level
        mujoco.mj_setConst(model, data)
    return env


def episode(env, policy, seed: int, kind: str, level: float) -> dict:
    rng = np.random.default_rng(seed)   # same perturbation for every model
    obs, info = env.reset(seed=seed)
    start = float(info["x_position"])
    torso = env.unwrapped.model.body("torso").id
    total, length, direction = 0.0, 0, 1.0
    terminated = truncated = False
    while not (terminated or truncated):
        seen = obs + rng.normal(0.0, level, obs.shape) if kind == "obs_noise" else obs
        action = np.asarray(policy(seen), dtype=np.float32)
        if kind == "action_noise":
            action = np.clip(action + rng.normal(0.0, level, action.shape), -1.0, 1.0)
        if kind == "push":
            phase = length % PUSH_PERIOD
            if phase == 0:
                direction = rng.choice((-1.0, 1.0))
            pushing = length >= PUSH_PERIOD and phase < PUSH_STEPS
            env.unwrapped.data.xfrc_applied[torso, 0] = direction * level if pushing else 0.0
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        length += 1
    duration = length * float(env.unwrapped.dt)
    distance = float(info["x_position"]) - start
    return {"reset_seed": seed, "reward": total, "length": length, "distance_m": distance,
            "velocity_mps": distance / duration, "fell": int(terminated)}


def run_model(job) -> list:
    entry, episodes = job
    import torch
    torch.set_num_threads(1)
    policy = model_index.load_policy(entry)
    rows = []
    for kind, level in CONDITIONS:
        env = make_env(kind, level)
        for k in range(episodes):
            rows.append({"batch": entry["batch"], "group": entry["group"],
                         "seed": entry["seed"], "perturbation": kind, "level": level,
                         **episode(env, policy, SEED + k, kind, level)})
        env.close()
    return rows


def summarize(rows: list) -> list:
    """Per (group, condition): mean over seeds of each seed's episode mean."""
    cells = {}
    for r in rows:
        key = (r["batch"], r["group"], r["perturbation"], r["level"])
        cells.setdefault(key, {}).setdefault(r["seed"], []).append(r)
    table = []
    for (batch, group, kind, level), seeds in cells.items():
        entry = {"batch": batch, "group": group, "perturbation": kind, "level": level,
                 "seeds": len(seeds)}
        for metric in ("reward", "fell", "velocity_mps", "length"):
            values = [np.mean([r[metric] for r in rs]) for rs in seeds.values()]
            entry[f"{metric}_mean"] = float(np.mean(values))
            entry[f"{metric}_std"] = (float(np.std(values, ddof=1))
                                      if len(values) > 1 else float("nan"))
        table.append(entry)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description="Robustness under perturbations.")
    p.add_argument("--batches", nargs="+", default=["batch1", "batch2"])
    p.add_argument("--groups", nargs="+", required=True, help="batch:group pairs")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.join(root, "results", "robustness", args.name)
    try:
        create_run_dirs(out)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")
    wanted = set(args.groups)
    entries = [e for e in model_index.find_models(root, args.batches)
               if f"{e['batch']}:{e['group']}" in wanted]
    missing = wanted - {f"{e['batch']}:{e['group']}" for e in entries}
    if not entries:
        raise SystemExit("[error] None of the requested groups has evaluated models.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for part in pool.map(run_model, [(e, args.episodes) for e in entries])
                for r in part]
    write_csv(os.path.join(out, "per_episode.csv"), rows)
    write_csv(os.path.join(out, "summary.csv"), summarize(rows))
    write_json_new(os.path.join(out, "info.json"), {
        "models": [{k: e[k] for k in ("batch", "group", "seed", "checkpoint_sha256")}
                   for e in entries],
        "groups_without_models": sorted(missing), "episodes_per_condition": args.episodes,
        "first_reset_seed": SEED, "conditions": CONDITIONS,
        "push_steps": PUSH_STEPS, "push_period": PUSH_PERIOD})
    print(f"[done] {len(entries)} models, {len(rows)} episodes; {out}")
    return out


if __name__ == "__main__":
    main()
