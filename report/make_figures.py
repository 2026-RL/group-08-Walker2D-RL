"""
make_figures.py - compact figures for the two-page report, drawn only from saved CSVs.

  python -B report/make_figures.py        # rewrites report/figures/*.png
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, GREEN, GREY, GOLD = "#2478d4", "#e8702a", "#12a37f", "#8a8a8a", "#e0a100"

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2})


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curve(ax, algo, run, label, color, limit=500_000):
    """Mean development reward over seeds 42-44; band is the lowest to highest seed."""
    data = [rows(os.path.join(ROOT, "logs", algo, run, f"seed_{s}", "eval_curve.csv"))
            for s in (42, 43, 44)]
    grid = np.linspace(0, limit, 21)
    values = np.array([np.interp(grid, [float(r["step"]) for r in d],
                                 [float(r["reward_mean"]) for r in d]) for d in data])
    ax.plot(grid / 1000, values.mean(0), color=color, label=label)
    ax.fill_between(grid / 1000, values.min(0), values.max(0), color=color, alpha=0.13, lw=0)


def learning_figure():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.85), constrained_layout=True)
    ax = axes[0]
    curve(ax, "td3", "batch1_td3", "TD3", GOLD)
    curve(ax, "sac", "batch1_sac", "SAC", GREEN)
    curve(ax, "ppo", "batch2_improved_ppo", "PPO retrained", BLUE)
    curve(ax, "ppo", "batch1_ppo", "PPO original", GREY)
    ax.set_title("(a) PPO, SAC, TD3")
    for ax, algo, name, title in ((axes[1], "dqn", "dqn", "(b) DQN"),
                                  (axes[2], "ddqn", "ddqn", "(c) Double DQN")):
        curve(ax, algo, f"batch1_{name}", "729 actions, 1-step", GREY)
        curve(ax, algo, f"batch2_improved_{name}", "64 actions, 1-step", ORANGE)
        curve(ax, algo, f"batch2_improved2_{name}", "64 actions, 3-step", BLUE)
        ax.set_title(title)
    for ax in axes:
        ax.set_xlabel("environment steps (thousands)")
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("development reward")
    fig.savefig(os.path.join(OUT, "learning.png"), dpi=300)
    plt.close(fig)


def robustness_figure():
    data = rows(os.path.join(ROOT, "results", "robustness", "final", "summary.csv"))
    table = {(r["group"], r["perturbation"], float(r["level"])): 100 * float(r["fell_mean"])
             for r in data}
    conditions = [("nominal", 0.0, "none")]
    for kind, short in (("obs_noise", "obs"), ("action_noise", "act"), ("push", "push"),
                        ("friction", "fric ×"), ("mass", "mass ×")):
        levels = sorted({k[2] for k in table if k[1] == kind})
        conditions += [(kind, v, f"{short} {v:g}{' N' if kind == 'push' else ''}")
                       for v in levels]
    fig, ax = plt.subplots(figsize=(7.2, 1.75), constrained_layout=True)
    x = np.arange(len(conditions))
    for i, (group, label, color) in enumerate((
            ("shape_noflight", "walking PPO (1M)", BLUE),
            ("shape_none", "unshaped PPO (1M)", GREY),
            ("td3", "TD3 (500k)", GOLD))):
        ax.bar(x + (i - 1) * 0.27, [table[(group, k, v)] for k, v, _ in conditions],
               width=0.27, color=color, label=label)
    ax.set_xticks(x, [c[2] for c in conditions], rotation=30, ha="right")
    ax.set_ylabel("falls (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 25))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(os.path.join(OUT, "robustness.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    learning_figure()
    robustness_figure()
    print("figures written to", OUT)
