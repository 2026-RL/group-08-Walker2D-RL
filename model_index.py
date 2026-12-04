"""
model_index.py - find the trained models of finished batches from their saved plans and
test evaluations, so analysis tools never rely on hand-typed paths.
"""

import csv
import os

from run_utils import REPO_ROOT, sha256_file
from train import read_json


def find_models(root: str, batches, labels=("final",)) -> list:
    """One entry per evaluated model: ids, paths and the saved test evaluation."""
    found = []
    for batch in batches:
        plan_path = os.path.join(root, "results", "experiments", batch, "plan.json")
        if not os.path.isfile(plan_path):
            continue
        for job in read_json(plan_path)["jobs"]:
            for label in labels:
                folder = os.path.join(root, "results", "evaluation", batch,
                                      f"{job['id']}_{label}")
                summary = os.path.join(folder, "summary.json")
                if not os.path.isfile(summary):
                    continue
                report = read_json(summary)
                model = report["model"]
                found.append({
                    "batch": batch, "group": job["group"], "algo": job["algo"],
                    "seed": job["seed"], "label": label,
                    "variant": job.get("variant"), "run_name": job["run_name"],
                    # saved paths are relative to the repository (absolute outside it)
                    "checkpoint": os.path.join(REPO_ROOT, model["checkpoint"]),
                    "checkpoint_sha256": model["checkpoint_sha256"],
                    "vecnormalize": (os.path.join(REPO_ROOT, model["vecnormalize"])
                                     if model.get("vecnormalize") else None),
                    "vecnormalize_sha256": model.get("vecnormalize_sha256"),
                    "training_timesteps": model["training_timesteps"],
                    "evaluation": folder, "summary": report["summary"]})
    return found


def missing_evaluations(root: str, batches, label: str = "final") -> list:
    """Ids of planned jobs that have no saved test evaluation (failed, skipped or not run).

    Screening jobs are left out on purpose: they never see the test seeds.
    """
    missing = []
    for batch in batches:
        plan_path = os.path.join(root, "results", "experiments", batch, "plan.json")
        if not os.path.isfile(plan_path):
            continue
        for job in read_json(plan_path)["jobs"]:
            if not job.get("test_eval", True):
                continue
            summary = os.path.join(root, "results", "evaluation", batch,
                                   f"{job['id']}_{label}", "summary.json")
            if not os.path.isfile(summary):
                missing.append(f"{batch}:{job['id']}")
    return missing


def saved_episodes(entry: dict) -> dict:
    """{reset_seed: row} of the saved test evaluation."""
    with open(os.path.join(entry["evaluation"], "episodes.csv"), newline="",
              encoding="utf-8") as f:
        return {int(row["reset_seed"]): row for row in csv.DictReader(f)}


def load_policy(entry: dict, env_id: str = "Walker2d-v5"):
    """Deterministic policy of an indexed model, after checking that the file is unchanged."""
    import evaluate
    if sha256_file(entry["checkpoint"]) != entry["checkpoint_sha256"]:
        raise RuntimeError(f"Model file changed since evaluation: {entry['checkpoint']}")
    if entry["vecnormalize"]:
        expected = entry.get("vecnormalize_sha256")
        if not expected:
            raise RuntimeError("No saved hash for the normalization file: "
                               f"{entry['vecnormalize']}")
        if sha256_file(entry["vecnormalize"]) != expected:
            raise RuntimeError(f"Normalization file changed since evaluation: "
                               f"{entry['vecnormalize']}")
    normalizer = (evaluate.load_observation_normalizer(env_id, entry["vecnormalize"])
                  if entry["vecnormalize"] else None)
    policy, _ = evaluate.load_trained_policy(entry["algo"], entry["checkpoint"], True,
                                             "cpu", normalizer)
    return policy
