"""
reproduce.py - one command that reruns the whole project into a NEW folder.

  python reproduce.py --quick     # checks every step with tiny budgets (about 5 min)
  python reproduce.py             # full rerun (many hours: see README)

Steps: unit tests, batch1 (original settings), batch2 (screening and improved/shaped runs),
screening report, common benchmark, robustness, comparison tables and plots, videos.

Nothing in the repository's saved results is touched: all outputs go to
reproduction/<name>/. To resume an interrupted full run, repeat the command with the same
--name. Quick-mode numbers are meaningless as results; they only show that steps run.
The one-off diagnostics under results/analysis/ and the 30 Nov original PPO run are not
repeated (train_ppo.py and analyze_falls.py do that).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

from run_utils import REPO_ROOT, validate_run_name

STEPS = ("tests", "batch1", "batch2", "screening", "benchmark", "robustness", "compare",
         "videos")
ROBUSTNESS_GROUPS = ["batch1:td3", "batch1:sac", "batch2:improved_ppo",
                     "batch2:shape_none", "batch2:shape_noflight"]
SHAPING_BASELINE = ["batch1:td3:TD3 (batch1)", "batch2:shape_none:PPO, no shaping"]
QUICK_STEPS = 4_000
QUICK_SCREEN = ("screen_ac_bounded", "screen_ppo_decay")


def quick_spec(source: str, target: str) -> None:
    """Shrink the batch2 job file: one seed, tiny budgets, two screening runs."""
    with open(source, encoding="utf-8") as f:
        spec = json.load(f)
    jobs = []
    for job in spec["jobs"]:
        if job["group"].startswith("screen") and job["group"] not in QUICK_SCREEN:
            continue
        jobs.append({**job, "seeds": [42], "timesteps": QUICK_STEPS, "extra": []})
    with open(target, "w", encoding="utf-8") as f:
        json.dump({"jobs": jobs}, f, indent=1)


def commands(args, root: str) -> dict:
    python = [sys.executable, "-B"]

    def script(name, *arguments):
        return python + [os.path.join(REPO_ROOT, name), *arguments]

    spec = os.path.join(REPO_ROOT, "experiments", "batch2.json")
    quick = []
    if args.quick:
        spec = os.path.join(root, "batch2_quick.json")
        quick = ["--test-episodes", "2", "--eval-freq", "100000", "--eval-episodes", "1",
                 "--poll-seconds", "2"]
    runner = ["--output-root", root, "--slots", str(args.slots),
              "--optional-deadline-hours", "1000", *quick]
    batch1 = ["--batch", "batch1", *runner]
    if args.quick:
        batch1 += ["--seeds", "42", "--scale", str(QUICK_STEPS / 500_000)]
    episodes = "1" if args.quick else "20"
    videos = ["improved_ppo"] if args.quick else ["improved_ppo", "walking",
                                                  "before_after", "failures"]
    return {
        "tests": python + ["-m", "unittest", "discover", "-s", "tests", "-t", "."],
        "batch1": script("run_experiments.py", *batch1),
        "batch2": script("run_experiments.py", "--batch", "batch2", "--spec", spec,
                         *runner),
        "screening": script("screening_report.py", "--root", root, "--out",
                            os.path.join(root, "results", "screening", "report.md")),
        "benchmark": script("benchmark_policies.py", "--root", root, "--name", "repro",
                            "--workers", str(args.workers)),
        "robustness": script("robustness.py", "--root", root, "--name", "repro",
                             "--workers", str(args.workers), "--episodes", episodes,
                             "--groups", *ROBUSTNESS_GROUPS),
        "compare": script("compare_results.py", "--root", root, "--name", "repro",
                          "--benchmark", "repro", "--robustness", "repro",
                          "--shaping-baseline", *SHAPING_BASELINE),
        "videos": script("final_videos.py", "--root", root, "--video", *videos),
    }


def batch_problem(root: str, step: str):
    """None if the batch finished with no failed and no skipped job, else a description."""
    finished = os.path.join(root, "results", "experiments", step, "FINISHED.txt")
    try:
        with open(finished, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return "no FINISHED.txt: the runner did not complete"
    counts = {word: int(n) for n, word in re.findall(r"(\d+) (done|failed|skipped)", text)}
    if set(counts) != {"done", "failed", "skipped"}:
        return f"cannot read the runner's final message: {text.strip()!r}"
    if counts["failed"] or counts["skipped"]:
        return (f"{counts['failed']} failed and {counts['skipped']} skipped jobs "
                f"(see results/experiments/{step}/issues.md)")
    return None


def read_marker(path: str, quick: bool) -> bool:
    """True if a step marker is valid for this run. Raises SystemExit if it was made in a
    different mode. Older plain-text markers ('12.3 minutes') are accepted."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        marker = json.loads(text)
    except ValueError:
        return bool(re.fullmatch(r"[\d.]+ minutes\s*", text))
    if not isinstance(marker, dict) or marker.get("status") != "ok":
        return False
    if marker.get("quick") != quick:
        raise SystemExit(f"[error] {path} was made in a different mode "
                         f"(quick={marker.get('quick')}). Use a new --name.")
    return True


def write_marker(path: str, step: str, quick: bool, minutes: float) -> None:
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump({"step": step, "status": "ok", "quick": quick,
                   "minutes": round(minutes, 1),
                   "finished": datetime.now().isoformat(timespec="seconds")}, f)
    os.replace(temporary, path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Rerun the project into a new folder.")
    p.add_argument("--quick", action="store_true", help="Tiny budgets; checks the steps.")
    p.add_argument("--name", help="Folder under reproduction/ (default: time stamp).")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--slots", type=int, default=5, help="Training processes at once.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    name = args.name or (("quick_" if args.quick else "full_")
                         + f"{datetime.now():%Y%m%d_%H%M%S}")
    validate_run_name(name)
    root = os.path.join(REPO_ROOT, "reproduction", name)
    plan = commands(args, root)
    if args.dry_run:
        for step in args.steps:
            print(f"{step}: {' '.join(plan[step])}\n")
        return 0
    os.makedirs(root, exist_ok=True)
    if args.quick and not os.path.isfile(os.path.join(root, "batch2_quick.json")):
        quick_spec(os.path.join(REPO_ROOT, "experiments", "batch2.json"),
                   os.path.join(root, "batch2_quick.json"))
    for step in args.steps:
        marker = os.path.join(root, f"{step}.done")
        if os.path.isfile(marker):
            if read_marker(marker, args.quick):
                print(f"== {step}: already done, skipped", flush=True)
                continue
            print(f"== {step}: marker unreadable, running it again", flush=True)
        print(f"== {step} ({datetime.now():%H:%M:%S})", flush=True)
        started = time.time()
        code = subprocess.run(plan[step], cwd=REPO_ROOT, check=False).returncode
        if code == 0 and step in ("batch1", "batch2"):
            # the runner exits normally even if a job failed or was skipped
            problem = batch_problem(root, step)
            if problem:
                print(f"[error] batch {step}: {problem}", flush=True)
                code = 1
        if code:
            print(f"[error] step '{step}' failed (exit {code}). Fix it, then rerun with "
                  f"--name {name}")
            return code
        write_marker(marker, step, args.quick, (time.time() - started) / 60)
    print(f"[done] all requested steps finished; outputs in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
