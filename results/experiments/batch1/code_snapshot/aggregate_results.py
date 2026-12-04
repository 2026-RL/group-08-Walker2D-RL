"""
aggregate_results.py - tables and plots for a training batch, from saved files only.

  python aggregate_results.py --batch batch1

Reads the test evaluations (results/evaluation/<batch>/) and the training-time evaluation
curves (logs/), and writes a NEW folder results/summary/<batch>/<name>/ containing
per_seed.csv, summary.csv, summary.md, learning-curve plots and a reward distribution.

Mean and standard deviation in the summary are ACROSS TRAINING SEEDS (of each seed's
mean over its test episodes). Equal-budget comparison: every method at about 500k steps
(PPO runs of 1M steps are also scored at their first checkpoint past 500k).
"""

import argparse
import csv
import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from run_utils import REPO_ROOT, OutputExistsError, create_run_dirs  # noqa: E402
from train import read_json, run_dirs  # noqa: E402

COMMON = 500_000
LABELS = {"sac": "SAC", "td3": "TD3", "ppo": "PPO", "ppo_vecnorm": "PPO + VecNormalize",
          "a2c": "A2C", "reinforce": "REINFORCE",
          "reinforce_baseline": "REINFORCE + baseline",
          "actor_critic": "One-step actor-critic", "dqn": "DQN (729 actions)",
          "ddqn": "Double DQN (729 actions)", "q_learning": "Q-learning (reduced)",
          "sarsa": "SARSA (reduced)"}
FAMILIES = {
    "continuous_control": ("Library methods", ("ppo", "ppo_vecnorm", "sac", "td3", "a2c")),
    "lecture_policy_gradient": ("Policy-gradient methods written from scratch",
                                ("reinforce", "reinforce_baseline", "actor_critic")),
    "value_based": ("Value-based methods on adapted problems",
                    ("dqn", "ddqn", "q_learning", "sarsa")),
}
# Reference palette, assigned in fixed order inside each figure
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TEST_METRICS = ("reward", "length", "distance_m", "avg_velocity_mps", "control_cost")


def read_curve(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["step"]) for r in rows], float),
            np.array([float(r["reward_mean"]) for r in rows]))


def area_under_curve(steps, rewards, budget=COMMON):
    """Average evaluation reward from step 0 to the budget (sample efficiency)."""
    if len(steps) < 2 or steps[-1] < 0.95 * budget:
        return None
    grid = np.linspace(0, budget, 501)
    return float(np.interp(grid, steps, rewards).mean())


def first_step_reaching(steps, rewards, threshold, budget=COMMON):
    for step, reward in zip(steps, rewards):
        if reward >= threshold and step <= budget * 1.01:
            return int(step)
    return None


def collect(root, batch):
    plan = read_json(os.path.join(root, "results", "experiments", batch, "plan.json"))
    seeds, curves, episodes = [], {}, {}
    for job in plan["jobs"]:
        dirs = run_dirs(root, job["algo"], job["run_name"], job["seed"])
        curve_path = os.path.join(dirs["logs"], "eval_curve.csv")
        summary_path = os.path.join(dirs["results"], "training_summary.json")
        curve = read_curve(curve_path) if os.path.isfile(curve_path) else None
        if curve is not None and len(curve[0]):
            curves.setdefault(job["group"], {})[job["seed"]] = curve
        base = os.path.join(root, "results", "evaluation", batch, job["id"])
        final = os.path.join(f"{base}_final", "summary.json")
        if not (os.path.isfile(final) and os.path.isfile(summary_path)):
            continue
        training = read_json(summary_path)
        at500 = os.path.join(f"{base}_at500k", "summary.json")
        for budget_label, path, folder in (("final", final, f"{base}_final"),
                                           ("500k", at500 if os.path.isfile(at500) else
                                            (final if job["timesteps"] <= COMMON * 1.05
                                             else None),
                                            f"{base}_at500k" if os.path.isfile(at500)
                                            else f"{base}_final")):
            if path is None:
                continue
            report = read_json(path)
            s = report["summary"]
            row = {"group": job["group"], "seed": job["seed"], "budget": budget_label,
                   "training_steps": report["model"]["training_timesteps"],
                   **{m: s["metrics"][m]["mean"] for m in TEST_METRICS},
                   "reward_std_across_episodes": s["metrics"]["reward"]["std"],
                   "fall_rate": s["fall_rate"],
                   "training_minutes_full_run": training["training_time_sec"] / 60,
                   "resumes": len(training["resumes"]),
                   "curve_mean_to_500k": None, "first_step_reward_500": None,
                   "first_step_reward_1000": None}
            if curve is not None:
                row["curve_mean_to_500k"] = area_under_curve(*curve)
                row["first_step_reward_500"] = first_step_reaching(*curve, 500)
                row["first_step_reward_1000"] = first_step_reaching(*curve, 1000)
            seeds.append(row)
            with open(os.path.join(folder, "episodes.csv"), newline="",
                      encoding="utf-8") as f:
                episodes.setdefault((job["group"], budget_label), []).extend(
                    float(r["reward"]) for r in csv.DictReader(f))
    return plan, seeds, curves, episodes


def summarize_groups(seed_rows):
    table = []
    for budget in ("500k", "final"):
        for group in LABELS:
            rows = [r for r in seed_rows if r["group"] == group and r["budget"] == budget]
            if not rows:
                continue
            entry = {"algorithm": LABELS[group], "group": group, "budget": budget,
                     "training_steps": int(np.mean([r["training_steps"] for r in rows])),
                     "seeds": len(rows)}
            for metric in TEST_METRICS + ("fall_rate", "curve_mean_to_500k",
                                          "training_minutes_full_run"):
                values = [r[metric] for r in rows if r[metric] is not None]
                entry[f"{metric}_mean"] = float(np.mean(values)) if values else None
                entry[f"{metric}_std"] = (float(np.std(values, ddof=1))
                                          if len(values) > 1 else None)
            for key in ("first_step_reward_500", "first_step_reward_1000"):
                values = [r[key] for r in rows if r[key] is not None]
                entry[f"{key}_seeds_reached"] = len(values)
                entry[f"{key}_median"] = int(np.median(values)) if values else None
            table.append(entry)
    return table


def fmt(mean, std, digits=1):
    if mean is None:
        return "-"
    return f"{mean:.{digits}f}" + ("" if std is None else f" ± {std:.{digits}f}")


def markdown(table, plan, seed_rows):
    lines = [f"# Results: batch {plan['batch']}", "",
             f"Test evaluation: {plan['test_episodes']} deterministic episodes per model, "
             f"reset seeds from {plan['test_seed_first']}, original Walker2d-v5.", "",
             "**± is the standard deviation across training seeds** (not shown for one "
             "seed). Three seeds give only a rough idea of variability.", ""]
    for budget, title in (("500k", "Equal budget: about 500k environment steps"),
                          ("final", "Final models (budgets differ: see Steps)")):
        rows = [r for r in table if r["budget"] == budget]
        rows.sort(key=lambda r: -r["reward_mean"])
        lines += [f"## {title}", "",
                  "| Algorithm | Seeds | Steps | Reward | Length | Distance (m) | "
                  "Velocity (m/s) | Control cost | Fall rate | Mean curve reward to 500k "
                  "| Reached 1000 (seeds) |", "|---" * 11 + "|"]
        for r in rows:
            lines.append(
                f"| {r['algorithm']} | {r['seeds']} | {r['training_steps']:,} | "
                f"{fmt(r['reward_mean'], r['reward_std'])} | "
                f"{fmt(r['length_mean'], r['length_std'])} | "
                f"{fmt(r['distance_m_mean'], r['distance_m_std'], 2)} | "
                f"{fmt(r['avg_velocity_mps_mean'], r['avg_velocity_mps_std'], 2)} | "
                f"{fmt(r['control_cost_mean'], r['control_cost_std'], 2)} | "
                f"{fmt(r['fall_rate_mean'], r['fall_rate_std'], 2)} | "
                f"{fmt(r['curve_mean_to_500k_mean'], r['curve_mean_to_500k_std'])} | "
                f"{r['first_step_reward_1000_seeds_reached']}/{r['seeds']} |")
        lines.append("")
    missing = sorted({j["id"] for j in plan["jobs"]}
                     - {f"{r['group']}_seed{r['seed']}" for r in seed_rows})
    lines += ["## Runs without a test evaluation", "",
              ", ".join(missing) if missing else "None.", "",
              "Training times include periodic evaluation and were measured while other "
              "jobs shared the CPU, so they are not a fair speed comparison. "
              "'Reached 1000' uses the development-seed training curve.", ""]
    return "\n".join(lines)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    with open(path, "xb") as f:
        fig.savefig(f, format="png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_curves(curves, title, groups, path, limit=None):
    present = [g for g in groups if g in curves]
    if not present:
        return
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    style(ax)
    for color, group in zip(PALETTE, groups):  # colour follows the algorithm
        if group not in curves:
            continue
        runs = list(curves[group].values())
        end = min(steps[-1] for steps, _ in runs)
        if limit:
            end = min(end, limit)
        grid = np.unique(np.concatenate([s[s <= end] for s, _ in runs]))
        if len(grid) < 2:
            continue
        values = np.array([np.interp(grid, s, r) for s, r in runs])
        ax.plot(grid / 1000, values.mean(0), color=color, linewidth=2,
                label=f"{LABELS[group]} (n={len(runs)})")
        if len(runs) > 1:
            ax.fill_between(grid / 1000, values.min(0), values.max(0), color=color,
                            alpha=0.15, linewidth=0)
    ax.set_xlabel("Environment steps (thousands)", color=INK)
    ax.set_ylabel("Evaluation reward (original environment)", color=INK)
    ax.set_title(f"{title}\nline: mean over seeds; band: min to max; development seeds",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9)
    save(fig, path)


def plot_distribution(episodes, path):
    keys = [(g, "500k") for g in LABELS if (g, "500k") in episodes]
    if not keys:
        return
    keys.sort(key=lambda k: np.median(episodes[k]))
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(keys) + 2), layout="constrained")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.boxplot([episodes[k] for k in keys], orientation="horizontal", widths=0.6,
               patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=PALETTE[0]),
               medianprops=dict(color=INK, linewidth=2),
               whiskerprops=dict(color=PALETTE[0]), capprops=dict(color=PALETTE[0]),
               flierprops=dict(marker=".", markeredgecolor=PALETTE[0], markersize=4))
    ax.set_yticks(range(1, len(keys) + 1), [LABELS[g] for g, _ in keys])
    ax.set_xlabel("Test episode reward (all seeds pooled)", color=INK)
    ax.set_title("Reward distribution at about 500k steps", fontsize=11, color=INK)
    save(fig, path)


def write_csv(path, rows):
    if rows:
        with open(path, "x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Summarize a training batch.")
    p.add_argument("--batch", default="batch1")
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--name", default=f"{datetime.now():%Y%m%d_%H%M%S}")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.join(root, "results", "summary", args.batch, args.name)
    try:
        create_run_dirs(out)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")
    plan, seed_rows, curves, episodes = collect(root, args.batch)
    table = summarize_groups(seed_rows)
    write_csv(os.path.join(out, "per_seed.csv"), seed_rows)
    write_csv(os.path.join(out, "summary.csv"), table)
    with open(os.path.join(out, "summary.md"), "x", encoding="utf-8") as f:
        f.write(markdown(table, plan, seed_rows))
    for name, (title, groups) in FAMILIES.items():
        plot_curves(curves, title, groups, os.path.join(out, f"curves_{name}.png"))
    plot_distribution(episodes, os.path.join(out, "reward_distribution_500k.png"))
    print(f"[done] {len(seed_rows)} evaluation rows; summary in {out}")
    return out


if __name__ == "__main__":
    main()
