"""
record_videos.py - slow-motion rollout videos with a telemetry panel.

Walker2d episodes are very short (random: about 0.16 s, PPO seed 42: about 2 s), so the
videos play in slow motion and label the playback speed. Every simulation step is shown.

Videos (existing files are never overwritten):
  untrained   random actions, reset seeds 10000-10009
  ppo         PPO seed 42, deterministic, reset seeds 10000-10002 (first three, not picked)
  failures    PPO seed 42: shortest, median-reward and highest-reward episodes of the saved
              20-episode evaluation, each followed by a slower replay of the fall

Each MP4 gets a .json file listing the seeds, results and checkpoint hash.

HD videos (1440x720, 0.5x speed) of batch1 models, recorded with --video showcase:
  sac     trained_algo2.mp4               (Algorithm 2)
  td3     trained_td3.mp4
  ppo_1m  trained_ppo_representative.mp4
The seed shown has the MEDIAN final reward on the development seeds (not the best one,
and chosen without test scores). Episodes are test reset seeds 10000-10002. All 20 test
episodes are replayed first and must match the saved evaluation.

Example:
  python record_videos.py --video all
"""

import argparse
import csv
import json
import os
from datetime import datetime

import gymnasium as gym
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import evaluate
import telemetry
from run_utils import (REPO_ROOT, library_versions, portable_path, sha256_file,
                       write_json_new)

CHECKPOINT = os.path.join(REPO_ROOT, "models", "ppo", "seed_42", "ppo_walker2d_final.zip")
PPO_EVAL_CSV = os.path.join(REPO_ROOT, "results", "evaluation",
                            "ppo_seed42_final_deterministic_seed10000_n20", "episodes.csv")
OUTPUT_NAMES = {"untrained": "untrained_demo.mp4", "ppo": "trained_algo1.mp4",
                "failures": "failure_cases.mp4"}

SIM_W, PANEL_W, HEIGHT = 640, 320, 480
SIM_FPS = 125            # 1 / env.dt
SPEED = 0.25             # main playback speed
REPLAY_SPEED = 0.125     # fall replay speed
REPLAY_STEPS = 60        # about the last 0.5 s of simulation
OUTPUT_FPS = SIM_FPS * SPEED
FRAMES_PER_STEP_REPLAY = int(round(SPEED / REPLAY_SPEED))

BG, INK, MUTED = (25, 25, 25), (239, 239, 239), (156, 156, 156)
BLUE, GOOD, CRITICAL, TRACK = (51, 140, 237), (10, 172, 35), (220, 60, 61), (62, 62, 62)
FONTS = {size: ImageFont.load_default(size=size) for size in (12, 14, 16, 20, 26)}

CAUSE_TEXT = {"height_low": "torso height below limit", "torso_angle": "torso angle past limit",
              "height_high": "torso height above limit"}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def text(draw, xy, value, size=14, fill=INK):
    draw.text(xy, value, font=FONTS[size], fill=fill)


def gauge(draw, x, y, width, value, low, high, healthy):
    """Horizontal bar: grey track, red outside the healthy range, white value marker."""
    def px(v):
        return x + int(width * (min(max(v, low), high) - low) / (high - low))

    draw.rectangle([x, y, x + width, y + 8], fill=TRACK)
    for a, b in ((low, healthy[0]), (healthy[1], high)):
        if b > a:
            draw.rectangle([px(a), y, px(b), y + 8], fill=CRITICAL)
    marker = px(value)
    draw.rectangle([marker - 2, y - 3, marker + 2, y + 11], fill=INK)


def telemetry_panel(record, header, limits):
    panel = Image.new("RGB", (PANEL_W, HEIGHT), BG)
    d = ImageDraw.Draw(panel)
    text(d, (14, 10), header["title"], 16)
    text(d, (14, 32), header["subtitle"], 12, MUTED)
    text(d, (14, 50), f"sim time {record['time_s']:5.2f} s    step {record['step']:4d}", 14)
    speed = header["speed"]
    text(d, (14, 68), f"playback {speed:g}x speed", 14, BLUE)

    text(d, (14, 96), f"distance  {record['x_m'] - header['start_x']:+6.2f} m", 14)
    text(d, (14, 114), f"velocity  {record['x_velocity_mps']:+6.2f} m/s", 14)

    z_low, z_high = limits["height"]
    text(d, (14, 140), f"torso height {record['height_m']:.2f} m   (falls below {z_low:g})", 12)
    gauge(d, 14, 160, 290, record["height_m"], 0.6, 1.6, (z_low, z_high))
    a_low, a_high = limits["angle"]
    text(d, (14, 178), f"torso angle {record['torso_angle_rad']:+.2f} rad   (+ = leaning forward)", 12)
    gauge(d, 14, 198, 290, record["torso_angle_rad"], -1.3, 1.3, (a_low, a_high))

    text(d, (14, 218), f"episode reward {record['return']:8.1f}", 16)
    rows = (("forward (velocity)", header["sums"]["forward_reward"], "+"),
            ("staying healthy", header["sums"]["survive_reward"], "+"),
            ("control cost", header["sums"]["control_cost"], "-"))
    for i, (label, value, sign) in enumerate(rows):
        y = 242 + 17 * i
        text(d, (24, y), label, 12, MUTED)
        text(d, (210, y), f"{sign if value >= 0 else ''}{value:8.1f}", 12)

    text(d, (14, 300), "foot on floor", 12, MUTED)
    for i, (label, key) in enumerate((("right", "contact_r"), ("left", "contact_l"))):
        x = 120 + 90 * i
        d.ellipse([x, 301, x + 12, 313], fill=BLUE if record[key] else TRACK)
        text(d, (x + 18, 300), label, 12)

    text(d, (14, 324), "joint torque command (-1 to +1)", 12, MUTED)
    for i, name in enumerate(telemetry.JOINTS):
        y = 342 + 17 * i
        text(d, (14, y), name, 12, MUTED)
        left, width = 90, 200
        mid = left + width // 2
        d.rectangle([left, y + 3, left + width, y + 11], fill=TRACK)
        end = mid + int(record[f"a_{name}"] * width / 2)
        d.rectangle([min(mid, end), y + 3, max(mid, end), y + 11], fill=BLUE)
        d.line([mid, y + 1, mid, y + 13], fill=MUTED)
    return panel


def compose(sim_frame, record, header, limits, banner=None):
    canvas = Image.new("RGB", (SIM_W + PANEL_W, HEIGHT), BG)
    canvas.paste(Image.fromarray(sim_frame), (0, 0))
    canvas.paste(telemetry_panel(record, header, limits), (SIM_W, 0))
    if banner:
        message, color = banner
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, SIM_W, 44], fill=color)
        text(d, (16, 10), message, 20, (255, 255, 255))
    return np.asarray(canvas)


def title_card(lines):
    canvas = Image.new("RGB", (SIM_W + PANEL_W, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    y = 150
    for i, line in enumerate(lines):
        text(d, (60, y), line, 26 if i == 0 else 16, INK if i == 0 else MUTED)
        y += 52 if i == 0 else 30
    return np.asarray(canvas)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
class FollowCamera:
    """Side view that follows the robot horizontally (+x, the goal direction, is right)."""

    def __init__(self, env):
        self.data = env.unwrapped.data
        self.renderer = mujoco.Renderer(env.unwrapped.model, height=HEIGHT, width=SIM_W)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 90.0, -10.0, 3.6

    def capture(self):
        self.camera.lookat[:] = (self.data.qpos[0], 0.0, 0.85)
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


def record_episode(env, camera, policy, seed):
    frames = []
    steps, outcome = telemetry.rollout(env, policy, seed,
                                       on_step=lambda _: frames.append(camera.capture()))
    return steps, outcome, frames


def episode_frames(env, steps, outcome, frames, title, subtitle, replay):
    """Yield composed video frames for one episode."""
    base = env.unwrapped
    limits = {"height": base._healthy_z_range, "angle": base._healthy_angle_range}
    totals = []
    running = {"forward_reward": 0.0, "survive_reward": 0.0, "control_cost": 0.0}
    for record in steps:
        running = {key: running[key] + record[key] for key in running}
        totals.append(running)

    def header(i, speed):
        return {"title": title, "subtitle": subtitle, "speed": speed,
                "start_x": steps[0]["x_m"], "sums": totals[i]}

    end_banner = (f"FELL: {CAUSE_TEXT.get(outcome['fall_cause'], outcome['fall_cause'])}",
                  CRITICAL) if outcome["fell"] else ("Reached the time limit upright", GOOD)

    for i in range(len(steps) - 1):
        yield compose(frames[i], steps[i], header(i, SPEED), limits)
    final = compose(frames[-1], steps[-1], header(-1, SPEED), limits, end_banner)
    for _ in range(int(OUTPUT_FPS * 1.2)):  # hold the final state
        yield final

    if replay:
        for i in range(max(0, len(steps) - REPLAY_STEPS), len(steps)):
            frame = compose(frames[i], steps[i], header(i, REPLAY_SPEED), limits,
                            ("REPLAY of the fall", TRACK))
            for _ in range(FRAMES_PER_STEP_REPLAY):
                yield frame
        for _ in range(int(OUTPUT_FPS * 1.2)):
            yield final


def write_video(path, frame_iterator) -> int:
    writer = imageio_ffmpeg.write_frames(path, (SIM_W + PANEL_W, HEIGHT), fps=OUTPUT_FPS,
                                         codec="libx264", quality=7, pix_fmt_out="yuv420p")
    writer.send(None)
    count = 0
    try:
        for frame in frame_iterator:
            writer.send(np.ascontiguousarray(frame))
            count += 1
    finally:
        writer.close()
    return count


def failure_selection(csv_path):
    """Pick episodes by a fixed rule from the saved evaluation, not by looking at them."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_reward = sorted(rows, key=lambda r: float(r["reward"]))
    shortest = min(rows, key=lambda r: (int(r["length"]), int(r["reset_seed"])))
    picks = [("Shortest episode", shortest),
             ("Median-reward episode", by_reward[(len(by_reward) - 1) // 2]),
             ("Highest-reward episode", by_reward[-1])]
    return [(label, int(r["reset_seed"]), float(r["reward"]), int(r["length"]))
            for label, r in picks]


def build_video(kind, out_path):
    manifest_path = os.path.splitext(out_path)[0] + ".json"
    for path in (out_path, manifest_path):
        if os.path.exists(path):
            raise SystemExit(f"[error] '{path}' already exists and will not be overwritten.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    env = gym.make("Walker2d-v5")
    camera = FollowCamera(env)
    model_info = None
    if kind == "untrained":
        policy = evaluate.make_random_policy(env)
        episodes = [(f"Episode {i + 1} of 10", 10_000 + i, None, None) for i in range(10)]
        title, replay = "Untrained: random actions", False
        card = ["Walker2d-v5: untrained baseline",
                "Actions are sampled uniformly at random (no neural network).",
                "10 episodes, reset seeds 10000-10009, shown at 0.25x speed."]
    else:
        policy, model = evaluate.make_sb3_policy("ppo", CHECKPOINT, deterministic=True)
        model_info = {"checkpoint": portable_path(CHECKPOINT),
                      "checkpoint_sha256": sha256_file(CHECKPOINT),
                      "training_seed": model.seed,
                      "training_timesteps": int(model.num_timesteps)}
        title = "PPO seed 42 (deterministic)"
        if kind == "ppo":
            replay = False
            episodes = [(f"Episode {i + 1} of 3", 10_000 + i, None, None) for i in range(3)]
            card = ["Walker2d-v5: PPO after 501,760 steps",
                    "One training seed. The policy moves forward but is unstable: it falls.",
                    "First 3 evaluation episodes (seeds 10000-10002), 0.25x speed."]
        else:
            replay = True
            episodes = failure_selection(PPO_EVAL_CSV)
            card = ["PPO failure cases",
                    "From 20 evaluation episodes (all 20 ended in a fall):",
                    "shortest, median reward and highest reward.",
                    "0.25x speed, then the last 0.5 s again at 0.125x."]

    results = []

    def all_frames():
        opening = title_card(card)
        for _ in range(int(OUTPUT_FPS * 3)):
            yield opening
        for label, seed, expected_reward, expected_length in episodes:
            steps, outcome, frames = record_episode(env, camera, policy, seed)
            if expected_reward is not None and (
                    outcome["length"] != expected_length
                    or abs(outcome["reward"] - expected_reward) > 1e-6):
                raise RuntimeError(f"Replay of seed {seed} does not match the saved evaluation")
            results.append({"label": label, **outcome})
            print(f"  {kind}: {label:<24} seed {seed} reward {outcome['reward']:8.2f} "
                  f"length {outcome['length']:4d} {outcome['fall_cause']}")
            yield from episode_frames(env, steps, outcome, frames, title,
                                      f"{label}  |  reset seed {seed}", replay)

    count = write_video(out_path, all_frames())
    camera.close()
    env.close()
    write_json_new(manifest_path, {
        "video": portable_path(out_path), "kind": kind, "env_id": "Walker2d-v5",
        "playback_speed": SPEED, "replay_speed": REPLAY_SPEED if replay else None,
        "fps": OUTPUT_FPS, "frames": count, "duration_s": count / OUTPUT_FPS,
        "model": model_info, "episodes": results, "versions": library_versions(),
        "created": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"[done] {out_path}  ({count} frames, {count / OUTPUT_FPS:.1f} s)")


# ---------------------------------------------------------------------------
# HD videos of the batch1 models
# ---------------------------------------------------------------------------
# kind: (algorithm and run group, file name, title, note)
SHOWCASE = {
    "sac": ("sac", "trained_algo2.mp4", "SAC", "500k steps"),
    "td3": ("td3", "trained_td3.mp4", "TD3", "500k steps"),
    "ppo_1m": ("ppo", "trained_ppo_representative.mp4", "PPO",
               "about 1M steps (twice the SAC/TD3 budget)"),
}
HD_SCALE = 1.5
HD_SIM_W, HD_HEIGHT = int(SIM_W * HD_SCALE), int(HEIGHT * HD_SCALE)
HD_WIDTH = HD_SIM_W + int(PANEL_W * HD_SCALE)
HD_SPEED, HD_STRIDE = 0.5, 2          # every 2nd simulation step is drawn
HD_FPS = SIM_FPS * HD_SPEED / HD_STRIDE
VIDEO_SEEDS = (10_000, 10_001, 10_002)
SELECTION_RULE = ("seed with the median final reward on development seeds "
                  "(last row of logs/.../eval_curve.csv); test scores not used")


def median_dev_seed(group, root=REPO_ROOT, seeds=(42, 43, 44)):
    scores = {}
    for seed in seeds:
        path = os.path.join(root, "logs", group, f"batch1_{group}", f"seed_{seed}",
                            "eval_curve.csv")
        with open(path, newline="", encoding="utf-8") as f:
            scores[seed] = float(list(csv.DictReader(f))[-1]["reward_mean"])
    return sorted(scores, key=scores.get)[len(scores) // 2], scores


def gait_metrics(steps, min_air_steps=5):
    """Simple foot-use measures. A touchdown needs at least min_air_steps off the floor."""
    body = steps[1:]
    right = np.array([s["contact_r"] for s in body])
    left = np.array([s["contact_l"] for s in body])
    touchdowns = []
    for name, contact in (("r", right), ("l", left)):
        air = 0
        for i, on in enumerate(contact):
            if on:
                if air >= min_air_steps:
                    touchdowns.append((i, name))
                air = 0
            else:
                air += 1
    order = [name for _, name in sorted(touchdowns)]
    switches = sum(a != b for a, b in zip(order, order[1:]))
    actions = np.array([[s[f"a_{n}"] for n in telemetry.JOINTS] for s in body])
    return {
        "right_contact_fraction": float(right.mean()),
        "left_contact_fraction": float(left.mean()),
        "flight_fraction": float(((right == 0) & (left == 0)).mean()),
        "double_support_fraction": float(((right == 1) & (left == 1)).mean()),
        "right_touchdowns": order.count("r"),
        "left_touchdowns": order.count("l"),
        "alternation_fraction": switches / (len(order) - 1) if len(order) > 1 else None,
        "mean_torso_angle_rad": float(np.mean([s["torso_angle_rad"] for s in body])),
        "saturated_action_fraction": float((np.abs(actions) >= 0.99).mean()),
    }


def hd_compose(sim_frame, record, header, limits, banner=None):
    canvas = Image.new("RGB", (HD_WIDTH, HD_HEIGHT), BG)
    canvas.paste(Image.fromarray(sim_frame), (0, 0))
    panel = telemetry_panel(record, header, limits)
    canvas.paste(panel.resize((HD_WIDTH - HD_SIM_W, HD_HEIGHT), Image.LANCZOS),
                 (HD_SIM_W, 0))
    if banner:
        message, color = banner
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, HD_SIM_W, 60], fill=color)
        d.text((24, 14), message, font=ImageFont.load_default(size=28),
               fill=(255, 255, 255))
    return np.asarray(canvas)


def hd_title_card(lines):
    small = Image.fromarray(title_card(lines))
    return np.asarray(small.resize((HD_WIDTH, HD_HEIGHT), Image.LANCZOS))


def build_showcase(kind, out_path):
    algo, _, name, note = SHOWCASE[kind]
    manifest_path = os.path.splitext(out_path)[0] + ".json"
    for path in (out_path, manifest_path):
        if os.path.exists(path):
            raise SystemExit(f"[error] '{path}' already exists and will not be overwritten.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    seed, scores = median_dev_seed(algo)
    evaluation = os.path.join(REPO_ROOT, "results", "evaluation", "batch1",
                              f"{algo}_seed{seed}_final")
    with open(os.path.join(evaluation, "episodes.csv"), newline="", encoding="utf-8") as f:
        saved = {int(r["reset_seed"]): r for r in csv.DictReader(f)}
    with open(os.path.join(evaluation, "summary.json"), encoding="utf-8") as f:
        report = json.load(f)
    checkpoint = os.path.join(REPO_ROOT, report["model"]["checkpoint"])
    if sha256_file(checkpoint) != report["model"]["checkpoint_sha256"]:
        raise RuntimeError("Model file differs from the evaluated one")
    policy, _ = evaluate.load_trained_policy(algo, checkpoint, True)

    env = gym.make("Walker2d-v5")
    base = env.unwrapped
    base.model.vis.global_.offwidth = HD_SIM_W
    base.model.vis.global_.offheight = HD_HEIGHT
    limits = {"height": base._healthy_z_range, "angle": base._healthy_angle_range}

    # 1) simulate, check against the saved evaluation, keep only the joint states
    episodes, gait = [], []
    for reset_seed, row in sorted(saved.items()):
        states = []
        steps, outcome = telemetry.rollout(
            env, policy, reset_seed,
            on_step=lambda _: states.append((base.data.qpos.copy(), base.data.qvel.copy())))
        if (outcome["length"] != int(row["length"])
                or abs(outcome["reward"] - float(row["reward"])) > 1e-6):
            raise RuntimeError(
                f"{kind} seed {reset_seed}: replay {outcome['reward']:.4f}/{outcome['length']}"
                f" does not match the saved {row['reward']}/{row['length']}")
        gait.append({"reset_seed": reset_seed, "fell": outcome["fell"],
                     **gait_metrics(steps)})
        if reset_seed in VIDEO_SEEDS:
            episodes.append((reset_seed, steps, outcome, states))

    # 2) draw the chosen episodes from the stored states
    renderer = mujoco.Renderer(base.model, height=HD_HEIGHT, width=HD_SIM_W)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90.0, -10.0, 3.6

    def draw(state):
        base.data.qpos[:], base.data.qvel[:] = state
        mujoco.mj_forward(base.model, base.data)
        camera.lookat[:] = (base.data.qpos[0], 0.0, 0.85)
        renderer.update_scene(base.data, camera=camera)
        return renderer.render().copy()

    title = f"{name} seed {seed} (deterministic)"

    def all_frames():
        card = hd_title_card([f"Walker2d-v5: {name}",
                              f"Trained for {note}.",
                              f"Seed {seed}: median of 3 seeds on development evaluation.",
                              "Test seeds 10000-10002 (first three, not picked), 0.5x speed."])
        for _ in range(int(HD_FPS * 3)):
            yield card
        for number, (reset_seed, steps, outcome, states) in enumerate(episodes, 1):
            sums = {"forward_reward": 0.0, "survive_reward": 0.0, "control_cost": 0.0}
            totals = []
            for record in steps:
                sums = {key: sums[key] + record[key] for key in sums}
                totals.append(sums)
            banner = ((f"FELL: {CAUSE_TEXT.get(outcome['fall_cause'], outcome['fall_cause'])}",
                       CRITICAL) if outcome["fell"]
                      else ("Reached the time limit upright", GOOD))
            last = len(steps) - 1

            def frame(i, shown=None):
                header = {"title": title, "speed": HD_SPEED, "start_x": steps[0]["x_m"],
                          "sums": totals[i],
                          "subtitle": f"Episode {number} of 3  |  reset seed {reset_seed}"}
                return hd_compose(draw(states[i]), steps[i], header, limits, shown)

            for i in range(0, last, HD_STRIDE):
                yield frame(i)
            final = frame(last, banner)
            for _ in range(int(HD_FPS * 1.5)):
                yield final

    writer = imageio_ffmpeg.write_frames(out_path, (HD_WIDTH, HD_HEIGHT), fps=HD_FPS,
                                         codec="libx264", quality=7, pix_fmt_out="yuv420p")
    writer.send(None)
    count = 0
    try:
        for image in all_frames():
            writer.send(np.ascontiguousarray(image))
            count += 1
    finally:
        writer.close()
        renderer.close()
        env.close()

    means = {}
    for key in (k for k in gait[0] if k not in ("reset_seed", "fell")):
        values = [g[key] for g in gait if g[key] is not None]
        means[key] = float(np.mean(values)) if values else None
    write_json_new(manifest_path, {
        "video": portable_path(out_path), "kind": kind, "env_id": "Walker2d-v5",
        "resolution": [HD_WIDTH, HD_HEIGHT], "playback_speed": HD_SPEED, "fps": HD_FPS,
        "frames": count, "duration_s": count / HD_FPS,
        "selection": {"rule": SELECTION_RULE, "dev_reward_by_seed": scores,
                      "chosen_seed": seed},
        "model": report["model"],
        "episodes": [outcome for _, _, outcome, _ in episodes],
        "replay_check": "all 20 test episodes matched the saved evaluation",
        "gait_mean_over_20_episodes": means, "gait_per_episode": gait,
        "versions": library_versions(),
        "created": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"[done] {out_path}  ({count} frames, {count / HD_FPS:.1f} s)  seed {seed} {scores}")
    for _, _, outcome, _ in episodes:
        print(f"  seed {outcome['reset_seed']} reward {outcome['reward']:8.2f} "
              f"length {outcome['length']:4d} {outcome['fall_cause']}")
    print("  gait:", {k: None if v is None else round(v, 2) for k, v in means.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description="Record telemetry videos.")
    p.add_argument("--video", default="all",
                   choices=("all", "showcase") + tuple(OUTPUT_NAMES) + tuple(SHOWCASE))
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "media"))
    args = p.parse_args(argv)
    if args.video == "all":
        kinds = list(OUTPUT_NAMES)
    elif args.video == "showcase":
        kinds = list(SHOWCASE)
    else:
        kinds = [args.video]
    for kind in kinds:
        if kind in SHOWCASE:
            build_showcase(kind, os.path.join(args.out_dir, SHOWCASE[kind][1]))
        else:
            build_video(kind, os.path.join(args.out_dir, OUTPUT_NAMES[kind]))


if __name__ == "__main__":
    main()
