"""Tests for safe output handling. No training is run."""

import os
import tempfile
import unittest
from unittest import mock

import train_ppo
from run_utils import (REPO_ROOT, OutputExistsError, create_run_dirs, portable_path,
                       validate_run_name, write_json_new)


def touch(path: str, text: str = "keep me") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


class RunUtilsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def test_occupied_folder_is_refused_and_nothing_else_is_created(self):
        fresh, used = os.path.join(self.root, "a"), os.path.join(self.root, "b")
        touch(os.path.join(used, "model.zip"))
        with self.assertRaises(OutputExistsError):
            create_run_dirs(fresh, used)
        self.assertFalse(os.path.exists(fresh))
        self.assertEqual(read(os.path.join(used, "model.zip")), "keep me")

    def test_new_and_empty_folders_are_allowed(self):
        empty = os.path.join(self.root, "empty")
        os.makedirs(empty)
        create_run_dirs(empty, os.path.join(self.root, "new"))
        self.assertTrue(os.path.isdir(os.path.join(self.root, "new")))

    def test_json_is_never_overwritten(self):
        path = os.path.join(self.root, "summary.json")
        write_json_new(path, {"run": 1})
        with self.assertRaises(FileExistsError):
            write_json_new(path, {"run": 2})
        self.assertIn('"run": 1', read(path))

    def test_run_names(self):
        self.assertEqual(validate_run_name("ppo_1m-v2.0"), "ppo_1m-v2.0")
        for bad in ("", "..", "a/b", "a\\b", "seed_42"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                validate_run_name(bad)

    def test_portable_path_uses_forward_slashes(self):
        path = os.path.join(self.root, "models", "m.zip")
        self.assertEqual(portable_path(path, self.root), "models/m.zip")


class TrainOutputTest(unittest.TestCase):
    def test_existing_seed_42_run_is_protected(self):
        model_dir, results_dir = train_ppo.run_dirs(REPO_ROOT, None, 42)
        if not os.path.isdir(model_dir):
            self.skipTest("seed 42 run not present")
        with self.assertRaises(OutputExistsError):
            create_run_dirs(model_dir, results_dir)

    def test_training_stops_before_creating_anything(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, results_dir = train_ppo.run_dirs(root, None, 42)
            touch(os.path.join(results_dir, "progress.csv"))
            # If the refusal failed, this mock would be reached instead of real training
            with mock.patch.object(train_ppo, "PPO", side_effect=AssertionError("trained")):
                with self.assertRaises(SystemExit):
                    train_ppo.main(["--seed", "42", "--output-root", root])
            self.assertFalse(os.path.exists(model_dir))
            self.assertEqual(read(os.path.join(results_dir, "progress.csv")), "keep me")

    def test_run_name_gives_a_separate_folder(self):
        default = train_ppo.run_dirs("root", None, 42)
        named = train_ppo.run_dirs("root", "ppo_1m", 42)
        self.assertTrue(set(default).isdisjoint(named))

    def test_overwrite_flag_is_gone(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            train_ppo.parse_args(["--overwrite"])


if __name__ == "__main__":
    unittest.main()
