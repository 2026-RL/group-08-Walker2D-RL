"""
sample_efficiency.py - how quickly each setup learns, from the saved development curves.

For every non-screening group:
  * mean development reward over the first 500k steps (area under the curve / 500k),
  * environment steps at which a seed's development reward FIRST reaches 1000 and 3000
    (median over the seeds that reach it, and how many do),
  * mean training time per seed (wall clock; runs shared the CPU, so this is rough).

  python sample_efficiency.py --name final      # adds files to results/comparison/final/
"""

import argparse
import csv
import os

import numpy as np

from run_utils import REPO_ROOT
from train import read_json, run_dirs

HORIZON = 500_000
THRESHOLDS = (1000, 3000)


def measures(steps, rewards) -> dict:
    """Area under one curve up to HORIZON and the first step at each threshold."""
    steps, rewards = np.asarray(steps, float), np.asarray(rewards, float)
    grid = np.linspace(0.0, min(HORIZON, steps[-1]), 501)
    values = np.interp(grid, steps, rewards)
    out = {"mean_reward_to_500k": float(((values[1:] + values[:-1]) / 2).mean())}
    for threshold in THRESHOLDS:
        reached = np.nonzero(rewards >= threshold)[0]
        out[f"first_{threshold}"] = float(steps[reached[0]]) if len(reached) else None
    return out


def rows_for(root, batches) -> list:
    rows = []
    for batch in batches:
        path = os.path.join(root, "results", "experiments", batch, "plan.json")
        if not os.path.isfile(path):
            continue
        groups = {}
        for job in read_json(path)["jobs"]:
            if not job["group"].startswith("screen"):
                groups.setdefault(job["group"], []).append(job)
        for group, jobs in groups.items():
            found, minutes, budget = [], [], []
            for job in jobs:
                dirs = run_dirs(root, job["algo"], job["run_name"], job["seed"])
                curve = os.path.join(dirs["logs"], "eval_curve.csv")
                summary = os.path.join(dirs["results"], "training_summary.json")
                if not (os.path.isfile(curve) and os.path.isfile(summary)):
                    continue
                with open(curve, newline="", encoding="utf-8") as f:
                    points = list(csv.DictReader(f))
                found.append(measures([p["step"] for p in points],
                                      [p["reward_mean"] for p in points]))
                minutes.append(read_json(summary)["training_time_sec"] / 60)
                budget.append(job["timesteps"])
            if not found:
                continue
            entry = {"batch": batch, "group": group, "seeds": len(found),
                     "budget_steps": int(np.mean(budget)),
                     "mean_reward_to_500k": float(np.mean(
                         [m["mean_reward_to_500k"] for m in found]))}
            for threshold in THRESHOLDS:
                hit = [m[f"first_{threshold}"] for m in found
                       if m[f"first_{threshold}"] is not None]
                entry[f"seeds_reaching_{threshold}"] = len(hit)
                entry[f"median_steps_to_{threshold}"] = (int(np.median(hit)) if hit
                                                         else "")
            entry["train_minutes_per_seed"] = float(np.mean(minutes))
            rows.append(entry)
    return sorted(rows, key=lambda r: -r["mean_reward_to_500k"])


def markdown(rows) -> str:
    lines = ["# Sample efficiency (development seeds, evaluations about every 25k-50k steps)",
             "",
             "'First' means the first evaluation point at or above the level; a later point "
             "can be lower. Wall-clock minutes depend on how many runs shared the CPU.", "",
             "| Batch | Group | Budget | Mean reward, first 500k | Seeds reaching 1000 "
             "(median steps) | Seeds reaching 3000 (median steps) | Train min / seed |",
             "|---" * 7 + "|"]
    for r in rows:
        def reach(t):
            count = r[f"seeds_reaching_{t}"]
            steps = r[f"median_steps_to_{t}"]
            return f"{count}/{r['seeds']}" + (f" ({steps / 1000:.0f}k)" if count else "")
        lines.append(f"| {r['batch']} | {r['group']} | {r['budget_steps']:,} | "
                     f"{r['mean_reward_to_500k']:.0f} | {reach(1000)} | {reach(3000)} | "
                     f"{r['train_minutes_per_seed']:.0f} |")
    return "\n".join(lines) + "\n"


def write(root, batches, out_dir) -> int:
    rows = rows_for(root, batches)
    if not rows:
        return 0
    with open(os.path.join(out_dir, "sample_efficiency.csv"), "x", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(out_dir, "sample_efficiency.md"), "x", encoding="utf-8") as f:
        f.write(markdown(rows))
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Sample-efficiency table.")
    p.add_argument("--batches", nargs="+", default=["batch1", "batch2"])
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--name", required=True, help="Folder under results/comparison/")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.join(root, "results", "comparison", args.name)
    os.makedirs(out, exist_ok=True)
    print(f"[done] {write(root, args.batches, out)} rows; {out}")


if __name__ == "__main__":
    main()
