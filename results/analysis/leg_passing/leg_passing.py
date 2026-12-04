"""Do the feet pass each other?  Read-only; no training.

For each model: the 20 test reset seeds, deterministic. At every control step the x position
of each foot's centre is read. Steps in the first second are skipped (start from standing).
  right_ahead   share of steps with the right foot in front of the left
  passes_per_s  times per second the leading foot changes, counted only when the new leader
                gets at least MARGIN metres ahead (so small jitter does not count)
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import model_index  # noqa: E402
import telemetry  # noqa: E402

torch.set_num_threads(1)
MARGIN = 0.10
GROUPS = ("batch1:td3", "batch1:sac", "batch2:improved_ppo", "batch2:shape_none",
          "batch2:shape_noflight", "batch2:shape_walk")
env = gym.make("Walker2d-v5")
base = env.unwrapped
feet = [telemetry.FOOT_GEOMS[k] for k in ("contact_r", "contact_l")]
print("foot geoms:", feet)
entries = [e for e in model_index.find_models(os.getcwd(), ["batch1", "batch2"], ("final",))
           if f"{e['batch']}:{e['group']}" in GROUPS]
rows = []
for entry in entries:
    policy = model_index.load_policy(entry)
    ahead, rates = [], []
    for seed in sorted(model_index.saved_episodes(entry)):
        gaps = []

        def record(_):
            x = [base.data.geom(g).xpos[0] for g in feet]
            gaps.append(float(x[0] - x[1]))

        telemetry.rollout(env, policy, seed, on_step=record)
        gap = np.array(gaps[int(1.0 / base.dt):])
        if len(gap) < 50:
            continue
        leader, passes = 0, 0
        for g in gap:
            side = 1 if g >= MARGIN else -1 if g <= -MARGIN else 0
            if side and side != leader:
                passes += int(leader != 0)
                leader = side
        ahead.append(float((gap > 0).mean()))
        rates.append(passes / (len(gap) * base.dt))
    row = {"batch": entry["batch"], "group": entry["group"], "seed": entry["seed"],
           "episodes_used": len(ahead),
           "right_ahead": float(np.mean(ahead)) if ahead else None,
           "passes_per_s": float(np.mean(rates)) if rates else None}
    rows.append(row)
    print(json.dumps(row), flush=True)
os.makedirs("results/analysis/leg_passing", exist_ok=True)
with open("results/analysis/leg_passing/leg_passing.json", "x", encoding="utf-8") as f:
    json.dump({"margin_m": MARGIN, "skipped_seconds": 1.0, "rows": rows}, f, indent=1)
