"""
final_videos.py - the final HD videos (1440x720, 0.5x speed) with telemetry.

Which model is shown is decided by rules written BEFORE the shaping results existed, using
DEVELOPMENT seeds (20000-20009), never test scores:
  * within a training setup: the seed with the median development reward;
  * improved_walking.mp4: the shaping condition with the largest share of walking-like
    development episodes (gait.py), then fewest falls, then least flight; within it, the
    seed ranked in the middle by the same three measures.
Episodes shown are fixed test reset seeds (10000 onward, the first ones). The failure
video is different on purpose: it picks the SHORTEST fall of each shown model.
Every shown episode with a saved evaluation must reproduce it exactly.

Existing videos that get an HD replacement are first RENAMED, never deleted.

  python final_videos.py --video all
"""

import argparse
import os
from datetime import datetime

import gymnasium as gym
import imageio_ffmpeg
import mujoco
import numpy as np

import evaluate
import gait
import model_index
import record_videos as rv
import telemetry
from run_utils import REPO_ROOT, library_versions, portable_path, write_json_new
from train import read_json

DEV_SEEDS = tuple(range(20_000, 20_010))
KEEP_AS = {"untrained_demo": "untrained_demo_sd",
           "trained_algo1": "trained_algo1_sd",
           "failure_cases": "failure_cases_original_ppo"}


# ---------------------------------------------------------------------------
# Models and selection
# ---------------------------------------------------------------------------
def group_models(root, batch, group):
    return [e for e in model_index.find_models(root, [batch]) if e["group"] == group]


def original_ppo(root):
    """The 30 Nov PPO seed-42 run, from its saved official evaluation (None if absent)."""
    folder = os.path.join(root, "results", "evaluation",
                          "ppo_seed42_final_deterministic_seed10000_n20")
    if not os.path.isfile(os.path.join(folder, "summary.json")):
        return None
    report = read_json(os.path.join(folder, "summary.json"))
    model = report["model"]
    return {"batch": "original", "group": "ppo", "algo": "ppo", "seed": 42,
            "label": "final", "checkpoint": os.path.join(REPO_ROOT, model["checkpoint"]),
            "checkpoint_sha256": model["checkpoint_sha256"], "vecnormalize": None,
            "training_timesteps": model["training_timesteps"], "evaluation": folder}


def development_measures(entry):
    env = gym.make("Walker2d-v5")
    policy = model_index.load_policy(entry)
    rows = []
    for seed in DEV_SEEDS:
        steps, outcome = telemetry.rollout(env, policy, seed)
        rows.append({**outcome, **gait.metrics(steps, outcome)})
    env.close()
    return {key: float(np.mean([r[key] for r in rows]))
            for key in ("reward", "fell", "walking_like", "flight_fraction")}


def walking_key(m):
    """Sort key: smaller is better."""
    return (-m["walking_like"], m["fell"], m["flight_fraction"])


def median_by_reward(entries):
    scored = sorted(((development_measures(e), e) for e in entries),
                    key=lambda pair: pair[0]["reward"])
    chosen = scored[len(scored) // 2]
    return chosen[1], {str(e["seed"]): m for m, e in scored}


def best_walking(root, batch):
    conditions = {}
    for entry in model_index.find_models(root, [batch]):
        if entry["group"].startswith("shape_") and "probe" not in entry["group"]:
            conditions.setdefault(entry["group"], []).append(entry)
    measured = {group: [(development_measures(e), e) for e in entries]
                for group, entries in conditions.items()}

    def condition_key(group):
        values = [m for m, _ in measured[group]]
        return walking_key({k: float(np.mean([v[k] for v in values])) for k in values[0]})

    best = min(measured, key=condition_key)
    ranked = sorted(measured[best], key=lambda pair: walking_key(pair[0]))
    record = {group: {str(e["seed"]): m for m, e in pairs}
              for group, pairs in measured.items()}
    return ranked[len(ranked) // 2][1], best, record


def shortest_fall(entry):
    """Reset seed of the shortest fall in the saved test evaluation, or None."""
    falls = [(int(r["length"]), seed) for seed, r
             in model_index.saved_episodes(entry).items() if int(r["fell"])]
    return min(falls)[1] if falls else None


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def segment(entry, title, seeds, note=""):
    return {"entry": entry, "title": title, "seeds": list(seeds), "note": note}


def build(out_path, card_lines, segments, extra=None):
    manifest_path = os.path.splitext(out_path)[0] + ".json"
    for path in (out_path, manifest_path):
        if os.path.exists(path):
            raise SystemExit(f"[error] '{path}' already exists and will not be overwritten.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    env = gym.make("Walker2d-v5")
    base = env.unwrapped
    base.model.vis.global_.offwidth = rv.HD_SIM_W
    base.model.vis.global_.offheight = rv.HD_HEIGHT
    limits = {"height": base._healthy_z_range, "angle": base._healthy_angle_range}

    # 1) simulate and check, keeping only joint states
    prepared, shown = [], []
    for part in segments:
        entry = part["entry"]
        policy = (evaluate.make_random_policy(env) if entry is None
                  else model_index.load_policy(entry))
        saved = model_index.saved_episodes(entry) if entry else {}
        for reset_seed in part["seeds"]:
            states = []
            steps, outcome = telemetry.rollout(
                env, policy, reset_seed, on_step=lambda _: states.append(
                    (base.data.qpos.copy(), base.data.qvel.copy())))
            row = saved.get(reset_seed)
            if row and (outcome["length"] != int(row["length"])
                        or abs(outcome["reward"] - float(row["reward"])) > 1e-6):
                raise RuntimeError(f"{part['title']} seed {reset_seed} does not match "
                                   "the saved evaluation")
            measures = gait.metrics(steps, outcome)
            prepared.append((part, reset_seed, steps, outcome, states))
            shown.append({
                "title": part["title"], "note": part["note"], **outcome,
                "matches_saved_evaluation": bool(row),
                "flight_fraction": measures["flight_fraction"],
                "alternation_fraction": measures["alternation_fraction"],
                "walking_like": measures["walking_like"],
                "model": None if entry is None else {
                    "checkpoint": portable_path(entry["checkpoint"]),
                    "checkpoint_sha256": entry["checkpoint_sha256"],
                    "batch": entry["batch"], "group": entry["group"],
                    "seed": entry["seed"],
                    "training_timesteps": entry["training_timesteps"]}})

    # 2) draw
    renderer = mujoco.Renderer(base.model, height=rv.HD_HEIGHT, width=rv.HD_SIM_W)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90.0, -10.0, 3.6

    def draw(state):
        base.data.qpos[:], base.data.qvel[:] = state
        mujoco.mj_forward(base.model, base.data)
        camera.lookat[:] = (base.data.qpos[0], 0.0, 0.85)
        renderer.update_scene(base.data, camera=camera)
        return renderer.render().copy()

    def frames():
        card = rv.hd_title_card(card_lines)
        for _ in range(int(rv.HD_FPS * 3)):
            yield card
        for part, reset_seed, steps, outcome, states in prepared:
            totals, sums = [], {"forward_reward": 0.0, "survive_reward": 0.0,
                                "control_cost": 0.0}
            for record in steps:
                sums = {key: sums[key] + record[key] for key in sums}
                totals.append(sums)
            banner = ((f"FELL: {rv.CAUSE_TEXT.get(outcome['fall_cause'], '')}", rv.CRITICAL)
                      if outcome["fell"] else ("Reached the time limit upright", rv.GOOD))
            last = len(steps) - 1
            subtitle = (part["note"] or f"reset seed {reset_seed}")

            def frame(i, message=None):
                header = {"title": part["title"], "subtitle": subtitle,
                          "speed": rv.HD_SPEED, "start_x": steps[0]["x_m"],
                          "sums": totals[i]}
                return rv.hd_compose(draw(states[i]), steps[i], header, limits, message)

            for i in range(0, last, rv.HD_STRIDE):
                yield frame(i)
            final = frame(last, banner)
            for _ in range(int(rv.HD_FPS * 1.5)):
                yield final

    writer = imageio_ffmpeg.write_frames(out_path, (rv.HD_WIDTH, rv.HD_HEIGHT),
                                         fps=rv.HD_FPS, codec="libx264", quality=7,
                                         pix_fmt_out="yuv420p")
    writer.send(None)
    count = 0
    try:
        for image in frames():
            writer.send(np.ascontiguousarray(image))
            count += 1
    finally:
        writer.close()
        renderer.close()
        env.close()
    write_json_new(manifest_path, {
        "video": portable_path(out_path), "env_id": "Walker2d-v5",
        "resolution": [rv.HD_WIDTH, rv.HD_HEIGHT], "playback_speed": rv.HD_SPEED,
        "fps": rv.HD_FPS, "frames": count, "duration_s": count / rv.HD_FPS,
        "title_card": card_lines, "episodes": shown, **(extra or {}),
        "versions": library_versions(),
        "created": datetime.now().isoformat(timespec="seconds")})
    print(f"[done] {os.path.basename(out_path)}  {count / rv.HD_FPS:.0f} s")
    for item in shown:
        print(f"   {item['title']:<38} seed {item['reset_seed']} reward {item['reward']:8.1f} "
              f"length {item['length']:4d} walking-like {item['walking_like']}")


def keep_old(out_dir, stem):
    """Rename an existing video and its manifest so an HD version can take the name."""
    new = KEEP_AS[stem]
    for extension in (".mp4", ".json"):
        source = os.path.join(out_dir, stem + extension)
        target = os.path.join(out_dir, new + extension)
        if os.path.exists(source) and not os.path.exists(target):
            os.rename(source, target)


# ---------------------------------------------------------------------------
# The videos
# ---------------------------------------------------------------------------
def video_improved_ppo(root, batch, out_dir):
    entry, record = median_by_reward(group_models(root, batch, "improved_ppo"))
    build(os.path.join(out_dir, "improved_ppo.mp4"),
          ["Improved PPO (normalization + falling learning rate)",
           f"Seed {entry['seed']}: median development reward of 3 seeds.",
           "500k steps. First two test seeds, 0.5x speed."],
          [segment(entry, f"Improved PPO seed {entry['seed']}", (10_000, 10_001))],
          {"development_measures": record})


def video_walking(root, batch, out_dir):
    entry, group, record = best_walking(root, batch)
    chosen = record[group][str(entry["seed"])]
    verdict = ("Meets our walking criteria in "
               f"{100 * chosen['walking_like']:.0f}% of development episodes."
               if chosen["walking_like"] > 0 else
               "Best attempt: it does NOT meet our walking criteria.")
    build(os.path.join(out_dir, "improved_walking.mp4"),
          [f"Reward shaping: {group.replace('shape_', '')}",
           verdict, f"Seed {entry['seed']}. First two test seeds, 0.5x speed."],
          [segment(entry, f"Shaped PPO ({group.replace('shape_', '')}) s{entry['seed']}",
                   (10_000, 10_001))],
          {"chosen_condition": group, "development_measures": record})


def video_before_after(root, batch, out_dir):
    segments, records = [], {}
    for algo, name in (("a2c", "A2C"), ("actor_critic", "Actor-critic"),
                       ("reinforce_baseline", "REINFORCE+baseline"), ("dqn", "DQN")):
        newest = (f"improved2_{algo}" if group_models(root, batch, f"improved2_{algo}")
                  else f"improved_{algo}")      # a second retraining round, if there is one
        for source, group, tag in (("batch1", algo, "original"),
                                   (batch, newest, "improved")):
            entry, record = median_by_reward(group_models(root, source, group))
            records[f"{tag}_{algo}"] = record
            segments.append(segment(entry, f"{name}: {tag}", (10_000,),
                                    f"seed {entry['seed']}  |  reset seed 10000"))
    build(os.path.join(out_dir, "before_after.mp4"),
          ["Before and after: four weak methods",
           "Original settings, then improved settings. 500k steps each.",
           "Median development seed; test seed 10000; 0.5x speed."],
          segments, {"development_measures": records})


def video_failures(root, batch, out_dir):
    segments = []
    first = original_ppo(root)
    if first is not None:
        segments.append(segment(first, "Failure: original PPO collapses",
                                (shortest_fall(first),),
                                "shortest fall of 20 test episodes"))
    wanted = (("batch1", "sac", "Failure: SAC median seed still falls"),
              (batch, "improved_ppo", "Failure: improved PPO, weakest seed"),
              (batch, "improved_ddqn", "Failure: Double DQN, 1-step targets"))
    for source, group, title in wanted:
        entries = group_models(root, source, group)
        if not entries:
            continue
        if group == "improved_ppo":     # shown on purpose: the seed that did worst on dev
            entry = min(entries, key=lambda e: development_measures(e)["reward"])
        else:
            entry, _ = median_by_reward(entries)
        reset = shortest_fall(entry)
        if reset is not None:
            segments.append(segment(entry, title, (reset,), "shortest fall of 20"))
    td3, _ = median_by_reward(group_models(root, "batch1", "td3"))
    segments.append(segment(td3, "Reward gap: TD3 hops", (10_000,),
                            "high reward, mostly airborne"))
    probe = group_models(root, batch, "shape_probe_healthy3")
    if probe:
        entry, _ = median_by_reward(probe)
        segments.append(segment(entry, "Probe: healthy reward tripled", (10_000,),
                                "training reward changed; scored as original"))
    keep_old(out_dir, "failure_cases")
    build(os.path.join(out_dir, "failure_cases.mp4"),
          ["Failure cases and reward-specification gaps",
           "Falls, and behaviour the reward does not rule out.",
           "Chosen on purpose to show problems. 0.5x speed."], segments,
          {"selection": "failures are deliberately selected (shortest falls)"})


def video_hd_originals(root, out_dir):
    keep_old(out_dir, "untrained_demo")
    build(os.path.join(out_dir, "untrained_demo.mp4"),
          ["Walker2d-v5: untrained baseline",
           "Actions sampled uniformly at random (no neural network).",
           "10 episodes, reset seeds 10000-10009, 0.5x speed."],
          [segment(None, "Untrained: random actions", range(10_000, 10_010))])
    keep_old(out_dir, "trained_algo1")
    build(os.path.join(out_dir, "trained_algo1.mp4"),
          ["Algorithm 1: original PPO, 501,760 steps",
           "One seed. It moves forward but is unstable: it falls.",
           "First 3 test seeds, 0.5x speed."],
          [segment(original_ppo(root), "Original PPO seed 42", (10_000, 10_001, 10_002))])


VIDEOS = ("improved_ppo", "walking", "before_after", "failures", "originals")


def main(argv=None):
    p = argparse.ArgumentParser(description="Record the final HD videos.")
    p.add_argument("--video", nargs="+", default=["all"], choices=("all",) + VIDEOS)
    p.add_argument("--improved", default="batch2")
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--out-dir")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out_dir = args.out_dir or os.path.join(root, "media")
    chosen = VIDEOS if "all" in args.video else args.video
    for name in chosen:
        if name == "originals":
            video_hd_originals(root, out_dir)
        else:
            {"improved_ppo": video_improved_ppo, "walking": video_walking,
             "before_after": video_before_after,
             "failures": video_failures}[name](root, args.improved, out_dir)


if __name__ == "__main__":
    main()
