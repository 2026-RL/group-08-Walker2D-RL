"""
analyze_falls.py - why does PPO (seed 42) fall, and where does its reward come from?

1. Replays the saved 20-episode deterministic evaluation step by step (seeds 10000-10019)
   and checks that every replay matches the saved result.
2. Compares return, discounted return and reward components for the random policy, a
   zero-torque policy and PPO.
3. Evaluates every saved checkpoint on DEVELOPMENT seeds 20000-20019, so that the final
   test seeds are never used to compare models.

Writes CSV, JSON and figures to a new folder (default results/analysis/ppo_seed42_falls).

Example:
  python analyze_falls.py
"""

import argparse
import csv
import glob
import os
import re
from datetime import datetime

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import evaluate  # noqa: E402
import telemetry  # noqa: E402
from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, git_info,  # noqa: E402
                       library_versions, portable_path, sha256_file, write_json_new)

RUN_DIR = os.path.join(REPO_ROOT, "models", "ppo", "seed_42")
CHECKPOINT = os.path.join(RUN_DIR, "ppo_walker2d_final.zip")
OFFICIAL_CSV = os.path.join(REPO_ROOT, "results", "evaluation",
                            "ppo_seed42_final_deterministic_seed10000_n20", "episodes.csv")
TEST_SEEDS = range(10_000, 10_020)
DEV_SEED = 20_000
EPISODES = 20
GAMMA = 0.99                 # discount used in PPO training
SATURATED = 0.99             # |action| at or above this counts as saturated
HIP_LIMIT_MARGIN = 0.05      # rad from the 0 rad forward limit of the thigh joint

# Reference palette (light surface)
BLUE, ORANGE, AQUA, EMPTY = "#257de0", "#f47230", "#00b894", "#e8e8e8"
CRITICAL, INK, MUTED, GRID = "#dc3c3d", "#191919", "#666666", "#e4e4e4"


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def discounted(rewards, gamma=GAMMA) -> float:
    rewards = np.asarray(rewards, dtype=float)
    return float(np.sum(rewards * gamma ** np.arange(len(rewards))))


def first_step(values, predicate):
    for i, value in enumerate(values):
        if predicate(value):
            return i
    return None


def episode_gait(steps, outcome) -> dict:
    """Posture and foot-contact measures for one episode (reset state excluded)."""
    s = steps[1:]
    n = len(s)
    right = np.array([r["contact_r"] for r in s], bool)
    left = np.array([r["contact_l"] for r in s], bool)
    angle = np.array([r["torso_angle_rad"] for r in s])
    velocity = np.array([r["x_velocity_mps"] for r in s])
    actions = np.array([[r[f"a_{j}"] for j in telemetry.JOINTS] for r in s])
    # First time one foot is alone on the floor after both have been planted
    both_seen = first_step(right & left, bool)
    single = right ^ left
    lift_off = None
    if both_seen is not None:
        offset = first_step(single[both_seen:] & np.roll(single[both_seen:], -3), bool)
        lift_off = None if offset is None else both_seen + offset + 1
    lean = first_step(angle, lambda a: a > 0.5)
    return {
        "reset_seed": outcome["reset_seed"],
        "length": n,
        "reward": outcome["reward"],
        "distance_m": outcome["distance_m"],
        "fall_cause": outcome["fall_cause"],
        "first_step_angle_over_0p5": None if lean is None else lean + 1,
        "first_sustained_single_support_step": lift_off,
        "frac_both_feet": float(np.mean(right & left)),
        "frac_right_only": float(np.mean(right & ~left)),
        "frac_left_only": float(np.mean(~right & left)),
        "frac_no_foot": float(np.mean(~right & ~left)),
        "steps_with_other_body_contact": int(sum(r["other_body_contact"] for r in s)),
        "max_torso_angle_rad": float(angle.max()),
        "mean_torso_angle_last_100_rad": float(angle[-100:].mean()),
        "final_torso_angle_rad": float(angle[-1]),
        "mean_velocity_first_100_mps": float(velocity[:100].mean()),
        "mean_velocity_after_100_mps": float(velocity[100:].mean()) if n > 100 else None,
        "frac_actions_saturated": float(np.mean(np.abs(actions) >= SATURATED)),
        "frac_right_thigh_near_forward_limit": float(np.mean(
            [r["q_thigh_r_rad"] > -HIP_LIMIT_MARGIN for r in s])),
        "frac_left_thigh_near_forward_limit": float(np.mean(
            [r["q_thigh_l_rad"] > -HIP_LIMIT_MARGIN for r in s])),
    }


def return_breakdown(episodes) -> dict:
    """Mean return and reward components over a list of (steps, outcome)."""
    def mean_of(function):
        return float(np.mean([function(steps[1:]) for steps, _ in episodes]))

    result = {
        "episodes": len(episodes),
        "mean_length": mean_of(len),
        "falls": int(sum(o["fell"] for _, o in episodes)),
        "mean_return": mean_of(lambda s: sum(r["reward"] for r in s)),
        "mean_forward_reward": mean_of(lambda s: sum(r["forward_reward"] for r in s)),
        "mean_survive_reward": mean_of(lambda s: sum(r["survive_reward"] for r in s)),
        "mean_control_cost": mean_of(lambda s: sum(r["control_cost"] for r in s)),
        "mean_reward_per_step": mean_of(lambda s: np.mean([r["reward"] for r in s])),
        "mean_discounted_return": mean_of(lambda s: discounted([r["reward"] for r in s])),
    }
    return result


def checkpoint_list():
    paths = glob.glob(os.path.join(RUN_DIR, "checkpoints", "*_steps.zip"))
    paths.sort(key=lambda p: int(re.search(r"(\d+)_steps", p).group(1)))
    return paths + [CHECKPOINT]


def checkpoint_progression(env, episodes=EPISODES):
    table = []
    for path in checkpoint_list():
        policy, model = evaluate.make_sb3_policy("ppo", path, deterministic=True)
        rows = evaluate.evaluate_policy(env, policy, episodes, DEV_SEED)
        summary = evaluate.summarize(rows)
        m = summary["metrics"]
        table.append({
            "checkpoint": portable_path(path),
            "training_steps": int(model.num_timesteps),
            "reward_mean": m["reward"]["mean"], "reward_std": m["reward"]["std"],
            "length_mean": m["length"]["mean"], "length_std": m["length"]["std"],
            "velocity_mean_mps": m["avg_velocity_mps"]["mean"],
            "velocity_std_mps": m["avg_velocity_mps"]["std"],
            "distance_mean_m": m["distance_m"]["mean"],
            "falls": summary["falls"], "episodes": episodes,
            "fall_causes": ";".join(f"{k}:{v}" for k, v in sorted(summary["fall_causes"].items())),
            "final_torso_angle_mean_rad": float(np.mean(
                [r["final_torso_angle_rad"] for r in rows])),
        })
        print(f"  checkpoint {table[-1]['training_steps']:>7,} | reward "
              f"{table[-1]['reward_mean']:7.1f} | length {table[-1]['length_mean']:6.1f} | "
              f"velocity {table[-1]['velocity_mean_mps']:5.2f} | {table[-1]['fall_causes']}")
    return table


def verify_against_official(episodes) -> int:
    with open(OFFICIAL_CSV, newline="", encoding="utf-8") as f:
        saved = {int(r["reset_seed"]): r for r in csv.DictReader(f)}
    for _, outcome in episodes:
        row = saved[outcome["reset_seed"]]
        if (int(row["length"]) != outcome["length"]
                or abs(float(row["reward"]) - outcome["reward"]) > 1e-6):
            raise RuntimeError(f"Replay of seed {outcome['reset_seed']} differs from "
                               "the saved evaluation")
    return len(episodes)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_figure(fig, path):
    with open(path, "xb") as f:
        fig.savefig(f, format="png", dpi=150, facecolor="white")
    plt.close(fig)


def figure_timeline(episodes, dt, path):
    longest = max(len(s) for s, _ in episodes)
    panels = (("torso_angle_rad", "Torso angle (rad)\n+ = leaning forward", 1.0, "fall limit 1.0"),
              ("height_m", "Torso height (m)", 0.8, "fall limit 0.8"),
              ("x_velocity_mps", "Forward velocity (m/s)", None, None))
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for ax, (key, label, limit, limit_text) in zip(axes, panels):
        style(ax)
        grid = np.full((len(episodes), longest), np.nan)
        for i, (steps, _) in enumerate(episodes):
            values = [r[key] for r in steps]
            grid[i, :len(values)] = values
            ax.plot(np.arange(len(values)) * dt, values, color=BLUE, alpha=0.22, linewidth=0.8)
        alive = np.sum(~np.isnan(grid), axis=0)
        cut = int(np.sum(alive >= len(episodes) / 2))
        ax.plot(np.arange(cut) * dt, np.nanmedian(grid[:, :cut], axis=0), color=INK,
                linewidth=2)
        if limit is not None:
            ax.axhline(limit, color=CRITICAL, linestyle="--", linewidth=1.2)
            ax.annotate(limit_text, (0.01, limit), xycoords=("axes fraction", "data"),
                        xytext=(0, 3), textcoords="offset points", fontsize=9, color=INK)
        ax.set_ylabel(label, fontsize=9, color=INK)
    axes[-1].set_xlabel("Simulation time (s)", color=INK)
    fig.suptitle("PPO seed 42, 20 deterministic episodes: lean grows, then height drops\n"
                 "thin lines = episodes; black = median while at least half are running",
                 fontsize=11, color=INK)
    save_figure(fig, path)


def figure_contacts(episodes, dt, path):
    longest = max(len(s) - 1 for s, _ in episodes)
    raster = np.full((len(episodes), longest), np.nan)
    for i, (steps, _) in enumerate(episodes):
        for t, r in enumerate(steps[1:]):
            raster[i, t] = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}[
                (r["contact_r"], r["contact_l"])]
    colors = [EMPTY, BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.imshow(np.ma.masked_invalid(raster), aspect="auto", interpolation="nearest",
              cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5,
              extent=(0, longest * dt, len(episodes) - 0.5, -0.5))
    for i in range(len(episodes) + 1):
        ax.axhline(i - 0.5, color="white", linewidth=2)
    ax.set_yticks(range(len(episodes)), [str(o["reset_seed"]) for _, o in episodes])
    ax.set_ylabel("Reset seed", color=INK)
    ax.set_xlabel("Simulation time (s); each row ends when the robot falls", color=INK)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.spines[:].set_visible(False)
    labels = ("no foot on floor", "right foot only", "left foot only", "both feet")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               loc="outside upper center", ncols=4, frameon=False, fontsize=9)
    ax.set_title("Foot contact pattern, PPO seed 42 (deterministic)", fontsize=11, color=INK)
    save_figure(fig, path)


def figure_returns(comparison, path):
    names = list(comparison)
    labels = [f"{n}\n{comparison[n]['mean_length']:.0f} steps" for n in names]
    panels = (("mean_return", "Return (sum of rewards)"),
              ("mean_discounted_return", f"Discounted return from the start (gamma = {GAMMA})"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (key, title) in zip(axes, panels):
        style(ax)
        values = [comparison[n][key] for n in names]
        bars = ax.bar(labels, values, color=BLUE, width=0.55)
        ax.bar_label(bars, fmt="%.1f", fontsize=9, color=INK, padding=2)
        ax.set_title(title, fontsize=10, color=INK)
        ax.margins(y=0.12)
    fig.suptitle("Mean over 20 episodes, reset seeds 10000-10019", fontsize=11, color=INK)
    save_figure(fig, path)


def figure_checkpoints(table, path):
    x = [row["training_steps"] / 1000 for row in table]
    panels = (("reward_mean", "reward_std", "Evaluation reward"),
              ("length_mean", "length_std", "Episode length (steps, max 1000)"),
              ("velocity_mean_mps", "velocity_std_mps", "Average velocity (m/s)"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (mean, std, title) in zip(axes, panels):
        style(ax)
        ax.errorbar(x, [r[mean] for r in table], yerr=[r[std] for r in table], color=BLUE,
                    linewidth=2, marker="o", markersize=6, capsize=3, elinewidth=1)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Training steps (thousands)", fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
    fig.suptitle("PPO seed 42 checkpoints, deterministic, development seeds 20000-20019 "
                 "(bars: standard deviation across episodes)", fontsize=11, color=INK)
    save_figure(fig, path)


# ---------------------------------------------------------------------------
def write_csv_new(path, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_ignoring_none(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return {"mean": float(np.mean(values)), "min": float(min(values)),
            "max": float(max(values)), "episodes_with_value": len(values)}


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyse PPO falling behaviour.")
    p.add_argument("--out-dir", default=os.path.join(
        REPO_ROOT, "results", "analysis", "ppo_seed42_falls"))
    args = p.parse_args(argv)
    try:
        create_run_dirs(args.out_dir)
    except OutputExistsError as error:
        raise SystemExit(f"[error] {error}")

    def out(name):
        return os.path.join(args.out_dir, name)

    env = gym.make("Walker2d-v5")
    dt = float(env.unwrapped.dt)

    ppo_policy, _ = evaluate.make_sb3_policy("ppo", CHECKPOINT, deterministic=True)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    policies = {"Random": evaluate.make_random_policy(env),
                "Zero torque": lambda obs: zero,
                "PPO seed 42": ppo_policy}
    runs = {name: [telemetry.rollout(env, policy, seed) for seed in TEST_SEEDS]
            for name, policy in policies.items()}
    ppo = runs["PPO seed 42"]
    matched = verify_against_official(ppo)
    print(f"[ok] {matched}/{EPISODES} PPO replays match the saved evaluation")

    comparison = {name: return_breakdown(episodes) for name, episodes in runs.items()}
    gait = [episode_gait(steps, outcome) for steps, outcome in ppo]
    aggregate = {key: mean_ignoring_none(gait, key) for key in gait[0]
                 if key not in ("reset_seed", "fall_cause")}

    print("[info] evaluating checkpoints on development seeds")
    progression = checkpoint_progression(env)
    env.close()

    write_csv_new(out("steps_ppo_deterministic.csv"),
                  [{"reset_seed": o["reset_seed"], **r} for s, o in ppo for r in s])
    write_csv_new(out("gait_by_episode.csv"), gait)
    write_csv_new(out("checkpoint_progression.csv"), progression)
    figure_timeline(ppo, dt, out("fall_timeline.png"))
    figure_contacts(ppo, dt, out("foot_contacts.png"))
    figure_returns(comparison, out("return_comparison.png"))
    figure_checkpoints(progression, out("checkpoint_progression.png"))
    write_json_new(out("summary.json"), {
        "kind": "analysis", "gamma": GAMMA, "dt_s": dt,
        "checkpoint": portable_path(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "development_seeds": [DEV_SEED, DEV_SEED + EPISODES - 1],
        "replays_matching_saved_evaluation": matched,
        "return_comparison": comparison,
        "ppo_gait_across_episodes": aggregate,
        "checkpoint_progression": progression,
        "versions": library_versions(), "git": git_info(),
        "created": datetime.now().isoformat(timespec="seconds"),
    })

    for name, c in comparison.items():
        print(f"  {name:<12} length {c['mean_length']:6.1f} | return {c['mean_return']:7.1f} | "
              f"discounted {c['mean_discounted_return']:6.1f} | falls {c['falls']}/20")
    for key, value in aggregate.items():
        print(f"  {key:<38} mean {value['mean']:8.3f}  [{value['min']:.3f}, "
              f"{value['max']:.3f}]  n={value['episodes_with_value']}")
    print(f"[done] saved to {args.out_dir}")


if __name__ == "__main__":
    main()
