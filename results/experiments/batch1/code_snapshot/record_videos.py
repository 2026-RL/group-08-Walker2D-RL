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

Example:
  python record_videos.py --video all
"""

import argparse
import csv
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


def main(argv=None):
    p = argparse.ArgumentParser(description="Record telemetry videos.")
    p.add_argument("--video", choices=("all",) + tuple(OUTPUT_NAMES), default="all")
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "media"))
    args = p.parse_args(argv)
    kinds = list(OUTPUT_NAMES) if args.video == "all" else [args.video]
    for kind in kinds:
        build_video(kind, os.path.join(args.out_dir, OUTPUT_NAMES[kind]))


if __name__ == "__main__":
    main()
