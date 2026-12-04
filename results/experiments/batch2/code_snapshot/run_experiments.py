"""
run_experiments.py - standalone runner for the whole training and evaluation batch.

It trains every job with train.py (several at a time), evaluates each finished model on the
final test seeds, and then builds the comparison tables and plots. It keeps its state on
disk, so after an interruption (crash, reboot, closed laptop) run the SAME command again:
finished work is skipped and unfinished runs continue from their last recovery point.

  python run_experiments.py --batch batch1             # run or resume
  python run_experiments.py --batch batch1 --status    # show progress
  python run_experiments.py --batch batch1 --dry-run   # show the plan

Files: results/experiments/<batch>/  plan.json, status.json, STATUS.md, runner.log,
issues.md, joblogs/. Checkpoints are never deleted. While running, Windows is asked not
to sleep (this changes no power settings). Closing the lid or losing power can still
suspend the laptop.
"""

import argparse
import ctypes
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

from run_utils import (REPO_ROOT, git_info, library_versions, sha256_file,
                       validate_run_name, write_json_new)
from train import EXIT_BUSY, RunLock, read_json, run_dirs, write_json_replace

SEEDS = (42, 43, 44)
COMMON_BUDGET = 500_000
TEST_SEED, TEST_EPISODES = 10_000, 20
MAX_ATTEMPTS = 3
STALL_SECONDS = 30 * 60

# (job group, algo, timesteps, extra args, threads, steps/s measured under load, optional)
# Listed in priority order. SAC comes first because it is the longest job.
GROUPS = (
    ("sac", "sac", COMMON_BUDGET, (), 2, 54, False),
    ("ppo", "ppo", 1_000_000, (), 1, 600, False),
    ("ppo_vecnorm", "ppo", 1_000_000, ("--normalize",), 1, 550, False),
    ("reinforce", "reinforce", COMMON_BUDGET, (), 1, 1800, False),
    ("reinforce_baseline", "reinforce_baseline", COMMON_BUDGET, (), 1, 1800, False),
    ("actor_critic", "actor_critic", COMMON_BUDGET, (), 1, 270, False),
    ("dqn", "dqn", COMMON_BUDGET, (), 1, 370, False),
    ("ddqn", "ddqn", COMMON_BUDGET, (), 1, 360, False),
    ("q_learning", "q_learning", COMMON_BUDGET, (), 1, 3000, False),
    ("sarsa", "sarsa", COMMON_BUDGET, (), 1, 3000, False),
    ("a2c", "a2c", COMMON_BUDGET, (), 1, 600, True),
    ("td3", "td3", COMMON_BUDGET, (), 2, 54, True),
)


def build_plan(batch: str, seeds=SEEDS, scale: float = 1.0, groups=None) -> list:
    """scale < 1 shrinks every budget (used only to smoke-test the runner)."""
    jobs = []
    for priority, (group, algo, steps, extra, threads, sps, optional) in enumerate(GROUPS):
        if groups and group not in groups:
            continue
        for seed in seeds:
            jobs.append({"id": f"{group}_seed{seed}", "group": group, "algo": algo,
                         "seed": seed, "timesteps": int(steps * scale),
                         "run_name": f"{batch}_{group}", "extra": list(extra),
                         "threads": threads, "expected_steps_per_s": sps,
                         "optional": optional, "priority": priority})
    return jobs


# Optional groups that must not compete with a long core group for the CPU
WAITS_FOR = {"td3": "sac"}


def jobs_from_spec(batch: str, spec: dict) -> list:
    """Jobs listed in a JSON job file. Entry keys: group, algo, seeds, timesteps and
    optionally variant, threads, sps, priority, test_eval, optional, extra."""
    jobs = []
    for index, entry in enumerate(spec["jobs"]):
        extra = list(entry.get("extra", []))
        if entry.get("variant"):
            extra += ["--variant", entry["variant"]]
        for seed in entry["seeds"]:
            jobs.append({"id": f"{entry['group']}_seed{seed}", "group": entry["group"],
                         "algo": entry["algo"], "seed": seed,
                         "variant": entry.get("variant"),
                         "timesteps": int(entry["timesteps"]),
                         "run_name": f"{batch}_{entry['group']}", "extra": extra,
                         "threads": int(entry.get("threads", 1)),
                         "expected_steps_per_s": entry.get("sps", 500),
                         "optional": bool(entry.get("optional", False)),
                         "test_eval": bool(entry.get("test_eval", True)),
                         "priority": entry.get("priority", index)})
    return jobs


def snapshot_code(folder: str) -> dict:
    """Copy the source files used by this batch (the work may not be committed yet)."""
    target = os.path.join(folder, "code_snapshot")
    os.makedirs(target, exist_ok=True)
    hashes = {}
    for path in sorted(glob.glob(os.path.join(REPO_ROOT, "*.py"))):
        name = os.path.basename(path)
        if not os.path.exists(os.path.join(target, name)):
            shutil.copyfile(path, os.path.join(target, name))
        hashes[name] = sha256_file(os.path.join(target, name))
    return hashes


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def free_memory_gb():
    """(free physical, free commit) in GB; (None, None) when unavailable."""
    if os.name != "nt":
        return None, None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_page",
                                              "avail_page", "total_virtual",
                                              "avail_virtual", "avail_extended")]

    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return status.avail_phys / 2 ** 30, status.avail_page / 2 ** 30


def keep_awake(on: bool) -> None:
    if os.name == "nt":
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | (es_system_required if on else 0))


def tail(path: str, lines: int = 25) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(no log)"


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = os.path.abspath(args.output_root)
        self.dir = os.path.join(self.root, "results", "experiments", args.batch)
        os.makedirs(os.path.join(self.dir, "joblogs"), exist_ok=True)
        plan_path = os.path.join(self.dir, "plan.json")
        self.spec_path = os.path.abspath(args.spec) if args.spec else None
        self.spec_mtime = None
        if not os.path.isfile(plan_path):
            jobs = (jobs_from_spec(args.batch, read_json(self.spec_path)) if self.spec_path
                    else build_plan(args.batch, tuple(args.seeds), args.scale, args.groups))
            write_json_new(plan_path, {
                "batch": args.batch, "created": now(), "slots": args.slots,
                "test_seed_first": TEST_SEED, "test_episodes": args.test_episodes,
                "versions": library_versions(), "git": git_info(),
                "code_sha256": snapshot_code(self.dir),
                "summarize": not self.spec_path, "jobs": jobs})
        self.plan_path = plan_path
        self.plan = read_json(plan_path)
        finished = os.path.join(self.dir, "FINISHED.txt")
        if os.path.isfile(finished):   # a restart: keep the old marker under a new name
            os.rename(finished, os.path.join(self.dir, f"FINISHED_{int(time.time())}.txt"))
        self.jobs = self.plan["jobs"]
        self.status_path = os.path.join(self.dir, "status.json")
        saved = (read_json(self.status_path)["jobs"]
                 if os.path.isfile(self.status_path) else {})
        self.state = {}
        for job in self.jobs:
            entry = saved.get(job["id"], {"state": "pending", "attempts": 0})
            if entry["state"] == "running":
                entry["state"] = "pending"      # interrupted: resume
            elif entry["state"] == "evaluating":
                entry["state"] = "trained"
            elif entry["state"] == "skipped":
                entry["state"] = "pending"      # reconsider with the new time limit
            elif entry["state"] == "failed" and args.retry_failed:
                entry.update(state="pending", attempts=0)
            self.state[job["id"]] = entry
        self.running = {}      # job id -> (process, kind, log handle, started)
        self.started = time.time()
        self.last_report = 0.0

    def reload_spec(self) -> None:
        """Add jobs that were appended to the job file. Existing jobs are never changed."""
        if not self.spec_path:
            return
        try:
            mtime = os.path.getmtime(self.spec_path)
            if mtime == self.spec_mtime:
                return
            jobs = jobs_from_spec(self.plan["batch"], read_json(self.spec_path))
        except (OSError, ValueError, KeyError) as error:
            self.log(f"job file not readable yet: {error!r}")
            return
        self.spec_mtime = mtime
        new = [job for job in jobs if job["id"] not in self.state]
        if not new:
            return
        self.jobs.extend(new)
        for job in new:
            self.state[job["id"]] = {"state": "pending", "attempts": 0}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        added = self.plan.setdefault("additions", [])
        snapshot = os.path.join(self.dir, f"additions_{stamp}")
        added.append({"at": now(), "jobs": [j["id"] for j in new],
                      "code_sha256": snapshot_code(snapshot)})
        write_json_replace(self.plan_path, self.plan)
        self.log(f"added {len(new)} jobs from the job file")

    # -- bookkeeping -----------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"{now()}  {message}"
        print(line, flush=True)
        with open(os.path.join(self.dir, "runner.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def issue(self, title: str, details: str = "") -> None:
        self.log(f"ISSUE: {title}")
        with open(os.path.join(self.dir, "issues.md"), "a", encoding="utf-8") as f:
            f.write(f"## {now()}  {title}\n\n")
            if details:
                f.write(f"```\n{details}\n```\n\n")

    def progress(self, job):
        path = os.path.join(run_dirs(self.root, job["algo"], job["run_name"],
                                     job["seed"])["results"], "progress.json")
        try:
            return read_json(path)
        except (OSError, ValueError):
            return None

    def save(self) -> None:
        write_json_replace(self.status_path, {"updated": now(), "runner_pid": os.getpid(),
                                              "jobs": self.state})
        if time.time() - self.last_report >= 60 or not self.running:
            self.last_report = time.time()
            self.write_markdown()

    def write_markdown(self) -> None:
        counts = {}
        for entry in self.state.values():
            counts[entry["state"]] = counts.get(entry["state"], 0) + 1
        lines = [f"# Batch {self.plan['batch']}", "", f"Updated {now()}", "",
                 ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())), "",
                 "| Job | State | Progress | Steps/s | Attempts |", "|---|---|---|---|---|"]
        for job in self.jobs:
            entry, progress = self.state[job["id"]], self.progress(job)
            done = f"{progress['step']:,} / {job['timesteps']:,}" if progress else "-"
            rate = progress["steps_per_s_this_session"] if progress else "-"
            lines.append(f"| {job['id']} | {entry['state']} | {done} | {rate} | "
                         f"{entry['attempts']} |")
        path = os.path.join(self.dir, "STATUS.md")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            pass

    # -- commands ---------------------------------------------------------------
    def train_command(self, job):
        command = [sys.executable, "-B", os.path.join(REPO_ROOT, "train.py"),
                   "--algo", job["algo"], "--seed", str(job["seed"]),
                   "--timesteps", str(job["timesteps"]), "--run-name", job["run_name"],
                   "--threads", str(job["threads"]), "--output-root", self.root,
                   "--resume", *job["extra"]]
        for name in ("eval_freq", "eval_episodes", "checkpoint_freq", "recovery_freq"):
            value = getattr(self.args, name)
            if value:
                command += [f"--{name.replace('_', '-')}", str(value)]
        return command

    def evaluations(self, job):
        """(label, checkpoint) pairs to score on the test seeds once training is done."""
        models = run_dirs(self.root, job["algo"], job["run_name"], job["seed"])["models"]
        config = read_json(os.path.join(models, "config.json"))
        extension = {"q_learning": ".npz", "sarsa": ".npz", "reinforce": ".pt",
                     "reinforce_baseline": ".pt", "actor_critic": ".pt"}.get(job["algo"],
                                                                             ".zip")
        pairs = [("final", os.path.join(models, f"final_model{extension}"))]
        if config["total_timesteps"] > COMMON_BUDGET:
            found = []
            for path in glob.glob(os.path.join(models, "checkpoints", f"step_*{extension}")):
                match = re.fullmatch(rf"step_(\d+){re.escape(extension)}",
                                     os.path.basename(path))
                if match and int(match.group(1)) >= COMMON_BUDGET:
                    found.append((int(match.group(1)), path))
            if found:
                pairs.append(("at500k", min(found)[1]))
        return pairs

    def evaluation_dir(self, job, label):
        return os.path.join(self.root, "results", "evaluation", self.plan["batch"],
                            f"{job['id']}_{label}")

    def pending_evaluation(self, job):
        if not job.get("test_eval", True):   # screening runs never see the test seeds
            return None
        for label, checkpoint in self.evaluations(job):
            out = self.evaluation_dir(job, label)
            if os.path.isfile(os.path.join(out, "summary.json")):
                continue
            if os.path.isdir(out) and os.listdir(out):   # partial output: keep it
                os.rename(out, f"{out}_partial_{int(time.time())}")
            command = [sys.executable, "-B", os.path.join(REPO_ROOT, "evaluate.py"),
                       "--algo", job["algo"], "--checkpoint", checkpoint,
                       "--episodes", str(self.plan["test_episodes"]),
                       "--seed", str(TEST_SEED), "--out-dir", out]
            statistics = os.path.splitext(checkpoint)[0] + ".vecnormalize.pkl"
            if "--normalize" in job["extra"] or os.path.isfile(statistics):
                command += ["--vecnormalize", statistics]
            return command
        return None

    def start(self, job, kind, command) -> None:
        threads = str(job["threads"] if kind == "train" else 1)
        env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
               "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
        log_path = os.path.join(self.dir, "joblogs", f"{job['id']}.log")
        handle = open(log_path, "a", encoding="utf-8")
        handle.write(f"\n===== {now()} {kind}: {' '.join(command[2:])}\n")
        handle.flush()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                   cwd=REPO_ROOT, env=env, creationflags=flags)
        self.running[job["id"]] = (process, kind, handle, time.time())
        entry = self.state[job["id"]]
        entry["state"] = "running" if kind == "train" else "evaluating"
        if kind == "train":
            entry.setdefault("first_started", now())
        self.log(f"start {kind:<5} {job['id']} (pid {process.pid})")

    # -- main loop ---------------------------------------------------------------
    def collect(self) -> None:
        by_id = {job["id"]: job for job in self.jobs}
        for job_id, (process, kind, handle, started) in list(self.running.items()):
            job, entry = by_id[job_id], self.state[job_id]
            code = process.poll()
            if code is None:
                progress = self.progress(job) if kind == "train" else None
                if progress and time.time() - started > STALL_SECONDS:
                    age = time.time() - datetime.fromisoformat(
                        progress["updated"]).timestamp()
                    if age > STALL_SECONDS:
                        self.issue(f"{job_id} made no progress for {age / 60:.0f} min; "
                                   "restarting it from its recovery point")
                        process.kill()
                continue
            handle.close()
            del self.running[job_id]
            log_path = os.path.join(self.dir, "joblogs", f"{job_id}.log")
            if code == 0:
                if kind == "train":
                    entry.update(state="trained", trained=now())
                    self.log(f"trained     {job_id}")
                else:
                    entry["state"] = "trained"   # more evaluations may remain
                    self.log(f"evaluated   {job_id}")
            elif code == EXIT_BUSY:
                entry.update(state="pending", not_before=time.time() + 300)
                self.log(f"{job_id} is held by another process; retrying in 5 min")
            else:
                key = "attempts" if kind == "train" else "eval_attempts"
                entry[key] = entry.get(key, 0) + 1
                give_up = entry[key] >= MAX_ATTEMPTS
                entry["state"] = ("failed" if give_up else
                                  "pending" if kind == "train" else "trained")
                entry["not_before"] = time.time() + 60
                self.issue(f"{job_id} {kind} exited with code {code} "
                           f"(failure {entry[key]} of {MAX_ATTEMPTS})"
                           + ("; skipped" if give_up else "; will retry"), tail(log_path))

    def memory_allows(self) -> bool:
        physical, commit = free_memory_gb()
        if not self.running or physical is None:
            return True
        return physical >= self.args.min_free_ram_gb and commit >= 2.0

    def schedule(self) -> None:
        # Evaluations first: they are short and produce results early
        for job in self.jobs:
            entry = self.state[job["id"]]
            if entry["state"] != "trained" or time.time() < entry.get("not_before", 0):
                continue
            try:
                command = self.pending_evaluation(job)
            except (OSError, ValueError, KeyError) as error:
                entry["state"] = "failed"
                self.issue(f"{job['id']}: cannot prepare evaluation: {error!r}")
                continue
            if command is None:
                entry.update(state="done", finished=now())
                self.log(f"done        {job['id']}")
            elif len(self.running) < self.plan["slots"] and self.memory_allows():
                self.start(job, "eval", command)
        for job in sorted(self.jobs, key=lambda j: (j["priority"], j["seed"])):
            if len(self.running) >= self.plan["slots"]:
                break
            entry = self.state[job["id"]]
            if entry["state"] != "pending" or time.time() < entry.get("not_before", 0):
                continue
            if job["optional"]:
                core_waiting = any(not j["optional"] and self.state[j["id"]]["state"]
                                   == "pending" for j in self.jobs)
                blocker = WAITS_FOR.get(job["group"])
                blocked = any(j["group"] == blocker and self.state[j["id"]]["state"]
                              in ("pending", "running") for j in self.jobs)
                if core_waiting or blocked:
                    continue
                progress = self.progress(job)
                left = job["timesteps"] - (progress["step"] if progress else 0)
                needed = left / job["expected_steps_per_s"] * 1.15
                available = (self.args.optional_deadline_hours * 3600
                             - (time.time() - self.started))
                if needed > available:
                    entry["state"] = "skipped"
                    self.issue(f"{job['id']} (optional) skipped: needs about "
                               f"{needed / 60:.0f} min, {max(0, available) / 60:.0f} min "
                               "left before the optional-job time limit")
                    continue
            if not self.memory_allows():
                break
            self.start(job, "train", self.train_command(job))

    def summarize(self, name: str) -> None:
        if not self.plan.get("summarize", True):
            return
        command = [sys.executable, "-B", os.path.join(REPO_ROOT, "aggregate_results.py"),
                   "--batch", self.plan["batch"], "--root", self.root, "--name", name]
        with open(os.path.join(self.dir, "joblogs", "aggregate.log"), "a",
                  encoding="utf-8") as handle:
            code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                  cwd=REPO_ROOT, check=False).returncode
        if code:
            self.issue(f"summary '{name}' failed",
                       tail(os.path.join(self.dir, "joblogs", "aggregate.log")))
        else:
            self.log(f"summary written: {name}")

    def run(self) -> int:
        self.log(f"runner started (pid {os.getpid()}), {len(self.jobs)} jobs, "
                 f"{self.plan['slots']} slots")
        keep_awake(True)
        core_reported = False
        try:
            while True:
                self.reload_spec()
                self.collect()
                self.schedule()
                self.save()
                open_states = ("pending", "running", "trained", "evaluating")
                if not self.running and not any(
                        e["state"] in open_states for e in self.state.values()):
                    break
                core_open = any(not j["optional"] and self.state[j["id"]]["state"]
                                in open_states for j in self.jobs)
                if not core_open and not core_reported:
                    core_reported = True
                    self.summarize(f"core_{datetime.now():%Y%m%d_%H%M%S}")
                time.sleep(self.args.poll_seconds)
        finally:
            self.save()
            keep_awake(False)
        self.summarize(f"final_{datetime.now():%Y%m%d_%H%M%S}")
        states = [e["state"] for e in self.state.values()]
        message = (f"batch finished: {states.count('done')} done, "
                   f"{states.count('failed')} failed, {states.count('skipped')} skipped")
        self.log(message)
        self.write_markdown()
        with open(os.path.join(self.dir, "FINISHED.txt"), "w", encoding="utf-8") as f:
            f.write(f"{now()}  {message}\n")
        return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run or resume the training batch.")
    p.add_argument("--batch", default="batch1")
    p.add_argument("--spec", help="JSON job file (see experiments/). Jobs appended to it "
                                  "while the runner is active are picked up.")
    p.add_argument("--output-root", default=REPO_ROOT)
    p.add_argument("--slots", type=int, default=6, help="Processes run at the same time.")
    p.add_argument("--min-free-ram-gb", type=float, default=0.8)
    p.add_argument("--optional-deadline-hours", type=float, default=6.5,
                   help="Optional jobs start only if they can finish within this time.")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--poll-seconds", type=float, default=10.0)
    # Used only when a new plan is created (smoke tests of the runner itself)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--groups", nargs="+", choices=[g[0] for g in GROUPS])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--test-episodes", type=int, default=TEST_EPISODES)
    for name in ("eval-freq", "eval-episodes", "checkpoint-freq", "recovery-freq"):
        p.add_argument(f"--{name}", type=int)
    args = p.parse_args(argv)
    validate_run_name(args.batch)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        jobs = build_plan(args.batch, tuple(args.seeds), args.scale, args.groups)
        total = 0.0
        for job in jobs:
            minutes = job["timesteps"] / job["expected_steps_per_s"] / 60
            total += minutes
            print(f"{job['id']:<28} {job['timesteps']:>9,} steps  ~{minutes:6.1f} min"
                  f"{'  (optional)' if job['optional'] else ''}")
        print(f"{len(jobs)} jobs, about {total / 60:.1f} process-hours; with {args.slots} "
              f"slots at least {total / args.slots / 60:.1f} h")
        return 0
    directory = os.path.join(os.path.abspath(args.output_root), "results", "experiments",
                             args.batch)
    if args.status:
        path = os.path.join(directory, "STATUS.md")
        print(tail(path, 200) if os.path.isfile(path) else "This batch has not started.")
        finished = os.path.join(directory, "FINISHED.txt")
        if os.path.isfile(finished):
            print(tail(finished))
        return 0
    os.makedirs(directory, exist_ok=True)
    lock = RunLock(os.path.join(directory, "runner.lock"))
    try:
        return Runner(args).run()
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
