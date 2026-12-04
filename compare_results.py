"""
compare_results.py - original (batch1) against improved and reward-shaped runs.

Reads only saved files: the batch plans, test evaluations, training curves, the common
benchmark and (optionally) a robustness run. Writes tables and plots to a NEW folder
results/comparison/<name>/.

  python compare_results.py --name final --benchmark final --robustness final

Group names in the improved batch: improved_<algorithm> and shape_<term set>.
± is the standard deviation across training seeds.
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sample_efficiency  # noqa: E402

from run_utils import REPO_ROOT, OutputExistsError, create_run_dirs  # noqa: E402
from train import read_json, run_dirs  # noqa: E402

NAMES = {"ppo": "PPO", "ppo_vecnorm": "PPO + VecNormalize", "sac": "SAC", "td3": "TD3",
         "a2c": "A2C", "reinforce": "REINFORCE",
         "reinforce_baseline": "REINFORCE + baseline", "actor_critic": "Actor-critic",
         "dqn": "DQN", "ddqn": "Double DQN", "q_learning": "Q-learning",
         "sarsa": "SARSA"}
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    with open(path, "xb") as f:
        fig.savefig(f, format="png", dpi=150, facecolor="white")
    plt.close(fig)


def batch_groups(root, batch):
    """{group: [job, ...]} for one batch plan."""
    plan = read_json(os.path.join(root, "results", "experiments", batch, "plan.json"))
    groups = {}
    for job in plan["jobs"]:
        groups.setdefault(job["group"], []).append(job)
    return groups


def per_model_rows(root, benchmark):
    return read_csv(os.path.join(root, "results", "benchmark", benchmark, "per_model.csv"))


def seed_values(rows, batch, group, label, key):
    chosen = sorted((r for r in rows if (r["batch"], r["group"], r["label"])
                     == (batch, group, label)), key=lambda r: int(r["seed"]))
    return np.array([float(r[key]) for r in chosen]), chosen


def spread(values):
    if not len(values):
        return "-"
    text = f"{np.nanmean(values):.1f}"
    return text + (f" ± {np.nanstd(values, ddof=1):.1f}" if len(values) > 1 else "")


def pairs(root, original, improved):
    """(algorithm, original group, improved group). A second retraining round
    (improved2_<algorithm>) replaces the first one here; the first stays in the benchmark."""
    old, new = batch_groups(root, original), batch_groups(root, improved)
    latest = {}
    for prefix in ("improved_", "improved2_"):
        for group in new:
            if group.startswith(prefix) and new[group][0]["algo"] in old:
                latest[new[group][0]["algo"]] = group
    out = [(algo, algo, group) for algo, group in latest.items()]
    order = list(NAMES)
    return sorted(out, key=lambda p: order.index(p[0]))


def comparison_label(rows, original, improved, algo, new_group):
    """Which saved evaluation of each side gives the closest training budget."""
    _, new_rows = seed_values(rows, improved, new_group, "final", "reward")
    if not new_rows:
        return None
    new_steps = float(new_rows[0]["training_timesteps"])
    options = []
    for label in ("final", "at500k"):
        _, old_rows = seed_values(rows, original, algo, label, "reward")
        if old_rows:
            options.append((abs(float(old_rows[0]["training_timesteps"]) - new_steps),
                            label, float(old_rows[0]["training_timesteps"])))
    if not options:
        return None
    _, label, old_steps = min(options)
    return label, old_steps, new_steps


def before_after(root, rows, original, improved, out):
    table, plot = [], []
    for algo, old_group, new_group in pairs(root, original, improved):
        found = comparison_label(rows, original, improved, algo, new_group)
        if not found:
            continue
        label, old_steps, new_steps = found
        entry = {"algorithm": NAMES[algo], "original_steps": int(old_steps),
                 "improved_steps": int(new_steps),
                 "variant": batch_groups(root, improved)[new_group][0].get("variant")}
        values = {}
        for key, name, scale in (("reward", "reward", 1), ("fell", "falls_pct", 100),
                                 ("velocity_mps", "speed", 1),
                                 ("control_cost", "control_cost", 1),
                                 ("walking_like", "walking_like_pct", 100)):
            a, _ = seed_values(rows, original, old_group, label, key)
            b, _ = seed_values(rows, improved, new_group, "final", key)
            entry[f"original_{name}"] = spread(a * scale)
            entry[f"improved_{name}"] = spread(b * scale)
            values[key] = (a * scale, b * scale)
        table.append(entry)
        plot.append((NAMES[algo], values, old_steps, new_steps))
    if not table:
        return table
    with open(os.path.join(out, "before_after.csv"), "x", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = ["# Before and after (test seeds 10000-10019, original environment)", "",
             "± across 3 training seeds. 'Original' is batch1. Rows whose step counts "
             "differ are not equal-budget comparisons.", "",
             "| Algorithm | Variant | Steps (orig → new) | Reward orig | Reward new | "
             "Falls % orig | Falls % new | Speed orig | Speed new |", "|---" * 9 + "|"]
    for e in table:
        lines.append(f"| {e['algorithm']} | {e['variant']} | {e['original_steps']:,} → "
                     f"{e['improved_steps']:,} | {e['original_reward']} | "
                     f"{e['improved_reward']} | {e['original_falls_pct']} | "
                     f"{e['improved_falls_pct']} | {e['original_speed']} | "
                     f"{e['improved_speed']} |")
    with open(os.path.join(out, "before_after.md"), "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(plot) + 1.8), sharey=True,
                             layout="constrained")
    for ax, key, title in zip(axes, ("reward", "fell"),
                              ("Test reward", "Fall rate (% of test episodes)")):
        style(ax, "x")
        for i, (_, values, _, _) in enumerate(plot):
            for offset, data, color, name in ((-0.17, values[key][0], GREY, "original"),
                                              (0.17, values[key][1], BLUE, "improved")):
                ax.scatter(data, np.full(len(data), i + offset), s=18, color=color,
                           alpha=0.7, label=name if i == 0 else None, zorder=3)
                ax.plot([data.mean()] * 2, [i + offset - 0.13, i + offset + 0.13],
                        color=color, linewidth=3, zorder=3)
        ax.set_title(title, fontsize=10, color=INK)
    labels = [f"{n}" + ("" if abs(a - b) < 0.05 * b else
                        f"\n({a / 1e3:.0f}k → {b / 1e3:.0f}k steps)")
              for n, _, a, b in plot]
    axes[0].set_yticks(range(len(plot)), labels)
    axes[0].invert_yaxis()
    axes[1].set_xlim(-5, 105)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Original and improved settings (dots: seeds, bars: means)", fontsize=11,
                 color=INK)
    save(fig, os.path.join(out, "before_after.png"))
    return table


def load_curves(root, jobs):
    curves = []
    for job in jobs:
        path = os.path.join(run_dirs(root, job["algo"], job["run_name"],
                                     job["seed"])["logs"], "eval_curve.csv")
        if os.path.isfile(path):
            data = read_csv(path)
            curves.append((np.array([float(r["step"]) for r in data]),
                           np.array([float(r["reward_mean"]) for r in data])))
    return curves


def draw_band(ax, curves, color, label):
    if not curves:
        return
    end = min(s[-1] for s, _ in curves)
    grid = np.unique(np.concatenate([s[s <= end] for s, _ in curves]))
    values = np.array([np.interp(grid, s, r) for s, r in curves])
    ax.plot(grid / 1000, values.mean(0), color=color, linewidth=1.8, label=label)
    ax.fill_between(grid / 1000, values.min(0), values.max(0), color=color, alpha=0.15,
                    linewidth=0)


def curve_panels(root, original, improved, out):
    chosen = pairs(root, original, improved)
    if not chosen:
        return
    old, new = batch_groups(root, original), batch_groups(root, improved)
    columns = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.9 * rows),
                             squeeze=False, layout="constrained")
    for ax in axes.flat[len(chosen):]:
        ax.set_visible(False)
    for ax, (algo, old_group, new_group) in zip(axes.flat, chosen):
        style(ax)
        draw_band(ax, load_curves(root, old[old_group]), GREY, "original")
        draw_band(ax, load_curves(root, new[new_group]), BLUE, "improved")
        ax.set_title(NAMES[algo], fontsize=10, color=INK)
        ax.set_xlabel("Steps (thousands)", fontsize=8, color=INK)
        ax.set_ylabel("Development reward", fontsize=8, color=INK)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Sample efficiency: mean over 3 seeds, band min to max. Vertical scales "
                 "differ.", fontsize=10, color=INK)
    save(fig, os.path.join(out, "curves_before_after.png"))


SHAPE_PANELS = (("reward", "Original reward", 1), ("fell", "Falls (%)", 100),
                ("flight_fraction", "Flight, no foot down (%)", 100),
                ("alternation_fraction", "Alternating touchdowns (%)", 100),
                ("saturated_action_fraction", "Torques at limit (%)", 100),
                ("walking_like", "Walking-like episodes (%)", 100))


def shaping_plot(root, rows, improved, baseline, out):
    """baseline: list of (batch, group, name) shown beside the shape_* groups."""
    new = batch_groups(root, improved)
    baseline_shown = [b for b in baseline
                      if seed_values(rows, b[0], b[1], "final", "reward")[1]]
    items = list(baseline_shown)
    items += [(improved, g, g.replace("shape_", "")) for g in new
              if g.startswith("shape_") and (improved, g) not in {b[:2] for b in baseline}
              and seed_values(rows, improved, g, "final", "reward")[1]]
    if not any(i[1].startswith("shape_") for i in items):
        return []
    fig, axes = plt.subplots(2, 3, figsize=(12, 0.7 * len(items) + 3.6), sharey=True,
                             layout="constrained")
    table = []
    for ax, (key, title, scale) in zip(axes.flat, SHAPE_PANELS):
        style(ax, "x")
        for i, (batch, group, _) in enumerate(items):
            values, _ = seed_values(rows, batch, group, "final", key)
            values = values * scale
            color = GREY if i < len(baseline_shown) else BLUE
            ax.scatter(values, np.full(len(values), i), s=18, color=color, alpha=0.7)
            if np.isfinite(values).any():
                ax.plot([np.nanmean(values)] * 2, [i - 0.22, i + 0.22], color=color,
                        linewidth=3)
        ax.set_title(title, fontsize=10, color=INK)
        if scale == 100:
            ax.set_xlim(-5, 105)
    for batch, group, name in items:
        entry = {"condition": name}
        for key, _, scale in SHAPE_PANELS + (("thigh_correlation", "", 1),
                                             ("velocity_mps", "", 1),
                                             ("mean_torso_angle_rad", "", 1)):
            values, _ = seed_values(rows, batch, group, "final", key)
            entry[key] = spread(values * scale)
        table.append(entry)
    axes[0][0].set_yticks(range(len(items)), [i[2] for i in items])
    axes[0][0].invert_yaxis()
    fig.suptitle("Reward-shaping ablation, scored on the original environment (grey: no "
                 "shaping; dots: seeds)", fontsize=11, color=INK)
    save(fig, os.path.join(out, "shaping_ablation.png"))
    with open(os.path.join(out, "shaping_ablation.csv"), "x", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def robustness_plot(root, name, out):
    table = read_csv(os.path.join(root, "results", "robustness", name, "summary.csv"))
    groups = list(dict.fromkeys((r["batch"], r["group"]) for r in table))
    kinds = ("obs_noise", "action_noise", "push", "friction", "mass")
    titles = ("Observation noise (SD)", "Action noise (SD)", "Push force (N)",
              "Friction factor", "Mass factor")
    for metric, label, scale, filename in (("fell", "Falls (%)", 100, "falls"),
                                           ("reward", "Original reward", 1, "reward")):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), squeeze=False,
                                 layout="constrained")
        axes.flat[5].set_axis_off()
        for ax, kind, title in zip(axes.flat, kinds, titles):
            style(ax)
            nominal = 1.0 if kind in ("friction", "mass") else 0.0
            for color, (batch, group) in zip(PALETTE, groups):
                points = [(nominal if r["perturbation"] == "nominal" else float(r["level"]),
                           float(r[f"{metric}_mean"]) * scale) for r in table
                          if (r["batch"], r["group"]) == (batch, group)
                          and r["perturbation"] in (kind, "nominal")]
                points.sort()
                ax.plot(*zip(*points), color=color, linewidth=1.8, marker="o",
                        markersize=4, label=f"{group} ({batch})")
            ax.set_title(title, fontsize=10, color=INK)
            ax.set_ylabel(label, fontsize=8, color=INK)
            if metric == "fell":
                ax.set_ylim(-3, 103)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[5].legend(handles, labels, frameon=False, fontsize=9, loc="center")
        fig.suptitle(f"Robustness: {label.lower()} under one perturbation at a time "
                     "(mean over seeds)", fontsize=11, color=INK)
        save(fig, os.path.join(out, f"robustness_{filename}.png"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare original and improved runs.")
    p.add_argument("--original", default="batch1")
    p.add_argument("--improved", default="batch2")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--robustness")
    p.add_argument("--shaping-baseline", nargs="*", default=[],
                   help="batch:group:name entries shown beside the shaping runs")
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--name", required=True)
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.join(root, "results", "comparison", args.name)
    try:
        create_run_dirs(out)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")
    rows = per_model_rows(root, args.benchmark)
    table = before_after(root, rows, args.original, args.improved, out)
    curve_panels(root, args.original, args.improved, out)
    sample_efficiency.write(root, [args.original, args.improved], out)
    baseline = [tuple(item.split(":", 2)) for item in args.shaping_baseline]
    shaped = shaping_plot(root, rows, args.improved, baseline, out)
    if args.robustness:
        robustness_plot(root, args.robustness, out)
    print(f"[done] {len(table)} before/after rows, {len(shaped)} shaping rows; {out}")
    return out


if __name__ == "__main__":
    main()
