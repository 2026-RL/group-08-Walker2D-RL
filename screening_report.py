"""
screening_report.py - score screening runs with the rule in experiments/README.md.

Score = mean development reward over the last three evaluation points. The reference is
the batch1 run of the same algorithm and seed, scored at the same step (or at its last
step when the screening budget is longer). Test seeds are never used.

  python screening_report.py --batch batch2 [--out results/screening/<name>.md]
"""

import argparse
import csv
import os

import numpy as np

from run_utils import REPO_ROOT
from train import read_json, run_dirs

SEED = 42
THRESHOLD = 1.2


def curve(root, algo, run_name, seed):
    path = os.path.join(run_dirs(root, algo, run_name, seed)["logs"], "eval_curve.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [(int(r["step"]), float(r["reward_mean"]), float(r["length_mean"]),
             int(r["falls"]), int(r["episodes"])) for r in rows]


def score(points, up_to=None):
    chosen = [p for p in points if up_to is None or p[0] <= up_to * 1.02][-3:]
    return (float(np.mean([p[1] for p in chosen])), float(np.mean([p[2] for p in chosen])),
            chosen[-1])


def report(root, batch, reference_batch="batch1", prefix="screen_"):
    plan = read_json(os.path.join(root, "results", "experiments", batch, "plan.json"))
    rows = []
    for job in plan["jobs"]:
        if not job["group"].startswith(prefix):
            continue
        results = run_dirs(root, job["algo"], job["run_name"], job["seed"])["results"]
        if not os.path.isfile(os.path.join(results, "training_summary.json")):
            continue
        points = curve(root, job["algo"], job["run_name"], job["seed"])
        mine, length, last = score(points)
        old = curve(root, job["algo"], f"{reference_batch}_{job['algo']}", SEED)
        base = score(old, job["timesteps"]) if old else None
        rows.append({"algo": job["algo"], "variant": job["variant"],
                     "steps": job["timesteps"], "score": mine, "length": length,
                     "falls": f"{last[3]}/{last[4]}",
                     "reference": base[0] if base else float("nan"),
                     "reference_steps": base[2][0] if base else 0,
                     "minutes": read_json(os.path.join(
                         results, "training_summary.json"))["training_time_sec"] / 60})
    return sorted(rows, key=lambda r: (r["algo"], -r["score"]))


def markdown(rows):
    lines = ["| Algorithm | Variant | Steps | Score | Mean length | Falls at last point | "
             "Reference (step) | Ratio | Promising | Minutes |", "|---" * 10 + "|"]
    best = {}
    for r in rows:
        best.setdefault(r["algo"], r["variant"])
    for r in rows:
        ratio = r["score"] / r["reference"] if r["reference"] > 0 else float("nan")
        promising = (best[r["algo"]] == r["variant"]
                     and r["score"] > THRESHOLD * max(r["reference"], 0.0))
        lines.append(f"| {r['algo']} | {r['variant']} | {r['steps']:,} | {r['score']:.0f} | "
                     f"{r['length']:.0f} | {r['falls']} | {r['reference']:.0f} "
                     f"({r['reference_steps']:,}) | {ratio:.2f} | "
                     f"{'yes' if promising else 'no'} | {r['minutes']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Score screening runs.")
    p.add_argument("--batch", default="batch2")
    p.add_argument("--reference-batch", default="batch1")
    p.add_argument("--root", default=REPO_ROOT)
    p.add_argument("--out")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    text = ("## Round 1 (reference: first-batch run of the same algorithm)\n\n"
            + markdown(report(root, args.batch, args.reference_batch)))
    second = report(root, args.batch, f"{args.batch}_improved", "screen2_")
    if second:
        text += ("\n## Round 2, DQN and Double DQN (reference: round-1 retrained run)\n\n"
                 + markdown(second))
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "x", encoding="utf-8") as f:
            f.write(f"# Screening results: {args.batch} (one seed each; development "
                    f"seeds)\n\nRule: experiments/README.md.\n\n{text}")


if __name__ == "__main__":
    main()
