"""
benchmark_policies.py - one common benchmark for original and improved policies.

Every model is replayed deterministically on the ORIGINAL Walker2d-v5 with the same 20 test
reset seeds (10000-10019). Each replay must reproduce the saved test evaluation, and gait
measures (gait.py) are added. No training and no model selection happens here.

  python benchmark_policies.py --batches batch1 batch2 --name final

Output (new folder): results/benchmark/<name>/ per_episode.csv, per_model.csv,
per_group.csv, summary.md
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import gait
import model_index
import telemetry
from run_utils import REPO_ROOT, OutputExistsError, create_run_dirs, write_json_new

OUTCOME = ("reward", "length", "distance_m", "fell")


def benchmark_model(entry: dict) -> list:
    import gymnasium as gym
    import torch
    torch.set_num_threads(1)
    env = gym.make("Walker2d-v5")
    policy = model_index.load_policy(entry)
    rows = []
    for seed, saved in sorted(model_index.saved_episodes(entry).items()):
        steps, outcome = telemetry.rollout(env, policy, seed)
        matches = (outcome["length"] == int(saved["length"])
                   and abs(outcome["reward"] - float(saved["reward"])) <= 1e-6)
        duration = steps[-1]["time_s"]
        rows.append({
            "batch": entry["batch"], "group": entry["group"], "algo": entry["algo"],
            "seed": entry["seed"], "label": entry["label"],
            "training_timesteps": entry["training_timesteps"], "reset_seed": seed,
            **{k: outcome[k] for k in OUTCOME},
            "velocity_mps": outcome["distance_m"] / duration,
            "control_cost": sum(s["control_cost"] for s in steps),
            **gait.metrics(steps, outcome),
            "matches_saved_evaluation": int(matches)})
    env.close()
    return rows


def mean_of(rows, key) -> float:
    values = np.array([r[key] for r in rows], float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else float("nan")


COLUMNS = ("reward", "length", "distance_m", "velocity_mps", "control_cost", "fell",
           "flight_fraction", "single_support_fraction", "double_support_fraction",
           "alternation_fraction", "thigh_correlation", "touchdowns_per_s",
           "mean_torso_angle_rad", "mean_squared_action", "saturated_action_fraction",
           "other_body_contact_fraction", "walking_like")


def aggregate(episodes: list):
    """Per model (mean over episodes) and per group (mean and SD across training seeds)."""
    models = {}
    for row in episodes:
        key = (row["batch"], row["group"], row["label"], row["seed"])
        models.setdefault(key, []).append(row)
    per_model = []
    for (batch, group, label, seed), rows in sorted(models.items()):
        per_model.append({"batch": batch, "group": group, "label": label, "seed": seed,
                          "training_timesteps": rows[0]["training_timesteps"],
                          "episodes": len(rows),
                          **{c: mean_of(rows, c) for c in COLUMNS},
                          "replay_matches": sum(r["matches_saved_evaluation"]
                                                for r in rows)})
    groups = {}
    for row in per_model:
        groups.setdefault((row["batch"], row["group"], row["label"]), []).append(row)
    per_group = []
    for (batch, group, label), rows in sorted(groups.items()):
        entry = {"batch": batch, "group": group, "label": label, "seeds": len(rows),
                 "training_timesteps": int(np.mean([r["training_timesteps"]
                                                    for r in rows]))}
        for c in COLUMNS:
            values = np.array([r[c] for r in rows], float)
            values = values[~np.isnan(values)]
            entry[f"{c}_mean"] = float(values.mean()) if len(values) else float("nan")
            entry[f"{c}_std"] = (float(values.std(ddof=1)) if len(values) > 1
                                 else float("nan"))
        per_group.append(entry)
    return per_model, per_group


def markdown(per_group: list) -> str:
    def cell(r, c, digits=2, percent=False):
        mean, std = r[f"{c}_mean"], r[f"{c}_std"]
        if np.isnan(mean):
            return "-"
        scale = 100 if percent else 1
        text = f"{mean * scale:.{digits}f}"
        if not np.isnan(std):
            text += f" ± {std * scale:.{digits}f}"
        return text

    lines = ["# Common benchmark: original environment, test reset seeds 10000-10019", "",
             "Mean ± standard deviation across training seeds. Percentages of steps unless "
             "stated. 'Walking-like' is the share of episodes meeting our criteria in "
             "gait.py. Steps differ between rows.", "",
             "| Batch | Group | Steps | Reward | Falls % | Speed m/s | Control cost | "
             "Flight % | Alternation % | Thigh corr. | Saturated % | Walking-like % |",
             "|---" * 12 + "|"]
    for r in sorted(per_group, key=lambda r: -r["reward_mean"]):
        name = r["group"] + ("" if r["label"] == "final" else f" ({r['label']})")
        lines.append(
            f"| {r['batch']} | {name} | {r['training_timesteps']:,} | "
            f"{cell(r, 'reward', 0)} | {cell(r, 'fell', 0, True)} | "
            f"{cell(r, 'velocity_mps')} | {cell(r, 'control_cost')} | "
            f"{cell(r, 'flight_fraction', 0, True)} | "
            f"{cell(r, 'alternation_fraction', 0, True)} | "
            f"{cell(r, 'thigh_correlation')} | "
            f"{cell(r, 'saturated_action_fraction', 0, True)} | "
            f"{cell(r, 'walking_like', 0, True)} |")
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Common benchmark with gait measures.")
    p.add_argument("--batches", nargs="+", default=["batch1", "batch2"])
    p.add_argument("--labels", nargs="+", default=["final", "at500k"])
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--allow-missing", action="store_true",
                   help="Continue although some planned jobs have no evaluation.")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.join(root, "results", "benchmark", args.name)
    try:
        create_run_dirs(out)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")
    entries = model_index.find_models(root, args.batches, args.labels)
    if not entries:
        raise SystemExit("[error] No evaluated models found.")
    missing = model_index.missing_evaluations(root, args.batches)
    if missing and not args.allow_missing:
        raise SystemExit(f"[error] {len(missing)} planned jobs have no saved evaluation "
                         f"(failed or skipped?): {', '.join(missing[:8])}. "
                         "Rerun with --allow-missing to benchmark the rest.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        episodes = [row for rows in pool.map(benchmark_model, entries) for row in rows]
    per_model, per_group = aggregate(episodes)
    write_csv(os.path.join(out, "per_episode.csv"), episodes)
    write_csv(os.path.join(out, "per_model.csv"), per_model)
    write_csv(os.path.join(out, "per_group.csv"), per_group)
    with open(os.path.join(out, "summary.md"), "x", encoding="utf-8") as f:
        f.write(markdown(per_group))
    mismatched = sum(1 - r["matches_saved_evaluation"] for r in episodes)
    write_json_new(os.path.join(out, "info.json"), {
        "models": len(entries), "episodes": len(episodes),
        "episodes_not_matching_saved_evaluation": mismatched,
        "walking_criteria": gait.WALKING, "min_air_steps": gait.MIN_AIR_STEPS})
    print(f"[done] {len(entries)} models, {len(episodes)} episodes, "
          f"{mismatched} replay mismatches; {out}")
    return out


if __name__ == "__main__":
    main()
