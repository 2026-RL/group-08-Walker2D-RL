"""
train.py - one resumable training command for every algorithm.

  python train.py --algo reinforce --seed 42 --timesteps 500000 --run-name main
  python train.py --algo ppo --seed 43 --timesteps 1000000 --run-name vecnorm --normalize
  python train.py ... --resume        # continue after an interruption

Outputs for each run (existing runs are never overwritten):
  models/<algo>/<run>/seed_<n>/   config.json, checkpoints/, final model, recovery/
  results/<algo>/<run>/seed_<n>/  train_episodes.csv, training_summary.json, progress.json
  logs/<algo>/<run>/seed_<n>/     eval_curve.csv  (evaluation during training)

Training-curve evaluations use DEVELOPMENT seeds 20000+, on the original environment with
deterministic actions. The final test seeds (10000-10019) are never used here.

Recovery: at regular safe points the full learner state is written to one of two
alternating slots in recovery/ (rolling temporary files, safe to delete after a run).
Policy-gradient and tabular runs resume exactly. Stable-Baselines3 runs resume from the
saved model and replay buffer but start a new episode, so they are not bit-for-bit equal
to an uninterrupted run; every resume is recorded in training_summary.json.
"""

import argparse
import csv
import json
import os
import shutil
import time
from datetime import datetime

import gymnasium as gym
import torch

import evaluate
import policy_gradient
import tabular
import variants
from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, git_info,
                       library_versions, portable_path, sha256_file, validate_run_name,
                       write_json_new)

SB3_ALGOS = ("ppo", "a2c", "sac", "td3", "dqn", "ddqn")
ALGOS = SB3_ALGOS + policy_gradient.VARIANTS + tabular.VARIANTS
DEV_SEED = 20_000
EXIT_BUSY = 4  # another process holds this run
EPISODE_FIELDS = ("step", "episode_reward", "episode_length", "wall_time_s")
CURVE_FIELDS = ("step", "reward_mean", "reward_std", "length_mean", "velocity_mean_mps",
                "distance_mean_m", "falls", "episodes", "wall_time_s")


def run_dirs(root: str, algo: str, run_name: str, seed: int) -> dict:
    parts = (algo, run_name, f"seed_{seed}")
    return {kind: os.path.join(root, kind, *parts) for kind in ("models", "results", "logs")}


def write_json_replace(path: str, data) -> None:
    """Atomically replace a small status file that this run owns."""
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: another process is reading the file
            time.sleep(0.1)
    os.replace(temporary, path)


def slot_hashes(folder: str) -> dict:
    """SHA-256 of every file in a recovery slot."""
    return {name: sha256_file(os.path.join(folder, name))
            for name in sorted(os.listdir(folder))}


def check_recovery(models_dir: str, recovery: dict) -> None:
    """Refuse to resume from a recovery slot whose files differ from what was saved.

    Recovery points written before this check existed have no hashes and are accepted.
    """
    expected = recovery.get("files")
    if expected is None:
        return
    folder = os.path.join(models_dir, "recovery", f"slot_{recovery['slot']}")
    try:
        actual = slot_hashes(folder)
    except OSError as error:
        raise SystemExit(f"[error] Recovery slot '{folder}' cannot be read: {error}")
    if actual != expected:
        bad = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
        raise SystemExit(
            f"[error] Recovery slot '{folder}' does not match latest.json (files: {bad}). "
            "Nothing was changed. The other slot (older) is kept; to use it, copy its folder "
            "name into 'slot' of latest.json and set 'files' to null.")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class RunLock:
    """OS file lock. It is released automatically if the process dies."""

    def __init__(self, path: str):
        self.file = open(path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            print(f"[error] Another process is already using '{path}'.", flush=True)
            raise SystemExit(EXIT_BUSY)

    def release(self) -> None:
        self.file.close()


class CsvLog:
    def __init__(self, path: str, fields):
        self.path, self.fields = path, fields
        if not os.path.exists(path):
            with open(path, "x", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(fields)

    def append(self, rows) -> None:
        if rows:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)

    def rewind(self, step: int, backup_suffix: str) -> None:
        """Drop rows newer than `step` (they will be re-trained), keeping a backup copy."""
        shutil.copyfile(self.path, f"{self.path}.{backup_suffix}")
        with open(self.path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        kept = [rows[0]] + [r for r in rows[1:]
                            if len(r) == len(self.fields) and int(r[0]) <= step]
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(kept)


class Recorder:
    """Hooks called by every learner: episode logging, evaluation, checkpoints, recovery."""

    def __init__(self, learner, dirs, args, state):
        self.learner, self.dirs, self.args = learner, dirs, args
        self.episodes = CsvLog(os.path.join(dirs["results"], "train_episodes.csv"),
                               EPISODE_FIELDS)
        self.curve = CsvLog(os.path.join(dirs["logs"], "eval_curve.csv"), CURVE_FIELDS)
        self.eval_env = gym.make(args.env)
        self.buffer = []
        self.active_before = state.get("active_time_s", 0.0)
        self.resumes = state.get("resumes", [])
        self.start = time.time()
        self.start_step = learner.step
        self.next_eval = self._following(learner.step, args.eval_freq)
        self.next_checkpoint = self._following(learner.step, args.checkpoint_freq)
        self.next_recovery = self._following(learner.step, args.recovery_freq)
        self.slot = state.get("slot", "b")
        self.last_heartbeat = 0.0
        self.last_evaluated = state.get("last_evaluated", -1)

    @staticmethod
    def _following(step, every):
        return (step // every + 1) * every

    def active_time(self) -> float:
        return self.active_before + time.time() - self.start

    def episode_end(self, step, reward, length) -> None:
        self.buffer.append((step, round(reward, 4), length, round(self.active_time(), 2)))
        self.heartbeat(step)

    def flush(self) -> None:
        self.episodes.append(self.buffer)
        self.buffer = []

    def heartbeat(self, step, force: bool = False) -> None:
        now = time.time()
        if force or now - self.last_heartbeat >= 30:
            self.last_heartbeat = now
            rate = (step - self.start_step) / max(now - self.start, 1e-9)
            self.flush()
            write_json_replace(os.path.join(self.dirs["results"], "progress.json"), {
                "step": int(step), "total": self.args.timesteps,
                "steps_per_s_this_session": round(rate, 1),
                "active_time_s": round(self.active_time(), 1),
                "updated": datetime.now().isoformat(timespec="seconds")})

    def evaluate(self, step) -> None:
        if step == self.last_evaluated:
            return
        rows = evaluate.evaluate_policy(self.eval_env, self.learner.policy(True),
                                        self.args.eval_episodes, DEV_SEED)
        summary = evaluate.summarize(rows)
        m = summary["metrics"]
        self.curve.append([(step, round(m["reward"]["mean"], 3),
                            round(m["reward"]["std"], 3), round(m["length"]["mean"], 2),
                            round(m["avg_velocity_mps"]["mean"], 4),
                            round(m["distance_m"]["mean"], 4), summary["falls"],
                            summary["episodes"], round(self.active_time(), 2))])
        self.last_evaluated = step
        print(f"[eval] step {step:>9,} | reward {m['reward']['mean']:8.1f} | length "
              f"{m['length']['mean']:6.1f} | falls {summary['falls']}/{summary['episodes']}"
              f" | active {self.active_time() / 60:.1f} min", flush=True)

    def checkpoint(self, step) -> None:
        folder = os.path.join(self.dirs["models"], "checkpoints")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"step_{step}{self.learner.extension}")
        if os.path.exists(path):  # reached again after a resume: keep both
            path = os.path.join(folder, f"step_{step}_r{len(self.resumes)}"
                                        f"{self.learner.extension}")
        self.learner.save_model(path)

    def save_recovery(self, step) -> None:
        self.flush()
        self.slot = "a" if self.slot == "b" else "b"
        root = os.path.join(self.dirs["models"], "recovery")
        folder = os.path.join(root, f"slot_{self.slot}")
        os.makedirs(folder, exist_ok=True)
        self.learner.save_state(folder)
        write_json_replace(os.path.join(root, "latest.json"), {
            "slot": self.slot, "step": int(step), "active_time_s": self.active_time(),
            "files": slot_hashes(folder),
            "last_evaluated": self.last_evaluated, "resumes": self.resumes,
            "saved": datetime.now().isoformat(timespec="seconds")})

    def boundary(self, step) -> None:
        if step >= self.next_eval:
            self.evaluate(step)
            self.next_eval = self._following(step, self.args.eval_freq)
        due_checkpoint = step >= self.next_checkpoint
        if due_checkpoint:
            self.checkpoint(step)
            self.next_checkpoint = self._following(step, self.args.checkpoint_freq)
        if due_checkpoint or step >= self.next_recovery:
            self.save_recovery(step)
            self.next_recovery = self._following(step, self.args.recovery_freq)
        if self.args.stop_after and step >= self.args.stop_after:
            self.save_recovery(step)  # used to test interruption and resume
            raise KeyboardInterrupt


def build_learner(args):
    spec = variants.get(args.variant, args.algo) if args.variant else None
    if args.algo in SB3_ALGOS:
        from sb3_learner import SB3Learner
        return SB3Learner(args.algo, args.env, args.seed, args.timesteps, args.normalize,
                          args.device, spec)
    if args.normalize:
        raise SystemExit("[error] --normalize is only supported for SB3 algorithms")
    hparams = spec["hparams"] if spec else None
    if args.algo in policy_gradient.VARIANTS:
        return policy_gradient.PolicyGradientLearner(args.algo, args.env, args.seed, hparams)
    return tabular.TabularLearner(args.algo, args.env, args.seed, args.timesteps, hparams)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train one algorithm with one seed.")
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-root", default=REPO_ROOT)
    p.add_argument("--normalize", action="store_true", help="PPO only: VecNormalize.")
    p.add_argument("--variant", help="Named improved configuration from variants.py.")
    p.add_argument("--eval-freq", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--checkpoint-freq", type=int, default=100_000)
    p.add_argument("--recovery-freq", type=int, default=25_000)
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true", help="Continue an interrupted run.")
    p.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    for name in ("timesteps", "eval_freq", "eval_episodes", "checkpoint_freq",
                 "recovery_freq", "threads"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    try:
        validate_run_name(args.run_name)
    except ValueError as error:
        p.error(str(error))
    if args.variant and variants.get(args.variant, args.algo).get("normalize"):
        args.normalize = True  # recorded in config.json, so evaluation loads the statistics
    return args


FIXED_ON_RESUME = ("algo", "env_id", "seed", "total_timesteps", "normalize", "variant")


def prepare(args):
    """Create or reopen the run folders. Returns (dirs, recovery_info_or_None, lock)."""
    dirs = run_dirs(os.path.abspath(args.output_root), args.algo, args.run_name, args.seed)
    config_path = os.path.join(dirs["models"], "config.json")
    if not (args.resume and os.path.isdir(dirs["results"])):
        try:
            create_run_dirs(*dirs.values())
        except OutputExistsError as error:
            raise SystemExit(f"[error] {error} Add --resume to continue this run.")
    lock = RunLock(os.path.join(dirs["results"], "run.lock"))
    recovery = None
    latest = os.path.join(dirs["models"], "recovery", "latest.json")
    if args.resume and os.path.isfile(latest):
        config = read_json(config_path)
        wanted = {"algo": args.algo, "env_id": args.env, "seed": args.seed,
                  "total_timesteps": args.timesteps, "normalize": args.normalize,
                  "variant": args.variant}
        changed = [k for k in FIXED_ON_RESUME if config.get(k) != wanted[k]]
        if changed:
            raise SystemExit(f"[error] Cannot resume: these settings differ: {changed}")
        recovery = read_json(latest)
        check_recovery(dirs["models"], recovery)
    elif args.resume and os.path.isfile(config_path):
        # Interrupted before the first recovery point: set the partial run aside
        lock.release()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for path in dirs.values():
            if os.path.isdir(path):
                os.rename(path, f"{path}_interrupted_{stamp}")
        create_run_dirs(*dirs.values())
        lock = RunLock(os.path.join(dirs["results"], "run.lock"))
    else:
        for path in dirs.values():
            os.makedirs(path, exist_ok=True)
    return dirs, recovery, lock


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    dirs = run_dirs(os.path.abspath(args.output_root), args.algo, args.run_name, args.seed)
    summary_path = os.path.join(dirs["results"], "training_summary.json")
    if args.resume and os.path.isfile(summary_path):
        print("[done] this run is already complete")
        return 0
    dirs, recovery, lock = prepare(args)
    learner = build_learner(args)
    state = {}
    if recovery:
        resume_index = len(recovery["resumes"]) + 1
        learner.load_state(os.path.join(dirs["models"], "recovery",
                                        f"slot_{recovery['slot']}"), resume_index)
        state = dict(recovery)
        state["resumes"] = recovery["resumes"] + [{
            "from_step": recovery["step"],
            "at": datetime.now().isoformat(timespec="seconds")}]
        print(f"[resume] continuing from step {recovery['step']:,}", flush=True)
    else:
        write_json_new(os.path.join(dirs["models"], "config.json"), {
            "algo": args.algo, "env_id": args.env, "seed": args.seed,
            "run_name": args.run_name, "total_timesteps": args.timesteps,
            "normalize": args.normalize, "device": args.device,
            "variant": args.variant,
            "variant_spec": variants.get(args.variant, args.algo) if args.variant else None,
            "torch_threads": args.threads, "n_envs": getattr(learner, "n_envs", 1),
            "eval_freq": args.eval_freq, "eval_episodes": args.eval_episodes,
            "eval_first_seed": DEV_SEED, "checkpoint_freq": args.checkpoint_freq,
            "recovery_freq": args.recovery_freq, "learner": learner.describe(),
            "versions": library_versions(), "git": git_info(),
            "started": datetime.now().isoformat(timespec="seconds")})

    recorder = Recorder(learner, dirs, args, state)
    if recovery:
        suffix = f"before_resume_{len(state['resumes'])}"
        recorder.episodes.rewind(recovery["step"], suffix)
        recorder.curve.rewind(recovery["step"], suffix)
    else:
        recorder.evaluate(0)  # untrained policy: first point of the learning curve

    print(f"[info] {args.algo} | {args.env} | seed {args.seed} | {args.timesteps:,} steps",
          flush=True)
    try:
        learner.train(args.timesteps, recorder)
    except KeyboardInterrupt:
        recorder.flush()
        print("[stopped] interrupted; rerun with --resume", flush=True)
        lock.release()
        return 3

    recorder.heartbeat(learner.step, force=True)
    recorder.evaluate(learner.step)
    final_path = os.path.join(dirs["models"], f"final_model{learner.extension}")
    if os.path.exists(final_path):  # crash between saving the model and the summary
        os.rename(final_path, f"{final_path}.partial_{int(time.time())}")
    learner.save_model(final_path)
    active = recorder.active_time()
    extra = learner.extra_summary() if hasattr(learner, "extra_summary") else {}
    write_json_new(summary_path, {
        "algo": args.algo, "seed": args.seed, "run_name": args.run_name,
        "normalize": args.normalize, "timesteps_completed": int(learner.step),
        "training_time_sec": round(active, 1),
        "training_time_note": "includes periodic evaluation; other runs may share the CPU",
        "average_steps_per_s": round(learner.step / max(active, 1e-9), 1),
        "resumes": recorder.resumes,
        "final_model": portable_path(final_path, os.path.abspath(args.output_root)),
        "finished": datetime.now().isoformat(timespec="seconds"), **extra})
    print(f"[done] {learner.step:,} steps, {active / 60:.1f} min active", flush=True)
    lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
