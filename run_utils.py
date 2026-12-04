"""
run_utils.py - shared helpers for safe output handling and reproducibility records.

Rule used by every script in this project: never delete or overwrite earlier results.
"""

import hashlib
import json
import os
import platform
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

TRACKED_PACKAGES = ("gymnasium", "mujoco", "stable-baselines3", "torch", "numpy")


class OutputExistsError(RuntimeError):
    """Raised when a run would write into a location that already holds output."""


def validate_run_name(name: str) -> str:
    """Allow a single safe folder name. 'seed_<n>' is reserved for the per-seed level."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Invalid run name '{name}'. Use letters, digits, '.', '_' or '-'.")
    if re.fullmatch(r"seed_\d+", name):
        raise ValueError(f"Run name '{name}' is reserved. Choose a descriptive name.")
    return name


def is_occupied(path: str) -> bool:
    """True if path is a file, or a folder that contains anything."""
    if not os.path.exists(path):
        return False
    return not os.path.isdir(path) or bool(os.listdir(path))


def create_run_dirs(*paths: str) -> None:
    """Create output folders. All are checked first, so a refusal leaves nothing behind."""
    occupied = [p for p in paths if is_occupied(p)]
    if occupied:
        raise OutputExistsError(
            "Refusing to write into existing output: " + ", ".join(f"'{p}'" for p in occupied)
            + ". Choose a new run name or output folder."
        )
    for p in paths:
        os.makedirs(p, exist_ok=True)


def write_json_new(path: str, data) -> None:
    """Write JSON to a new file. Fails if the file already exists."""
    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_path(path: str, root: str = REPO_ROOT) -> str:
    """Path relative to root with forward slashes. Paths outside root stay absolute."""
    full = os.path.abspath(path)
    try:
        relative = os.path.relpath(full, root)
    except ValueError:  # different drive on Windows
        relative = full
    if relative.startswith(".."):
        relative = full
    return relative.replace("\\", "/")


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def git_info() -> dict:
    """Current commit and whether the working tree differs from it. None if unavailable."""
    def run(*args):
        try:
            result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                    text=True, timeout=30, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"),
            "uncommitted_changes": None if status is None else bool(status)}
