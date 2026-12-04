"""Tests for the unified evaluator. Uses short rollouts; no training is run."""

import contextlib
import csv
import io
import os
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import evaluate
from run_utils import REPO_ROOT

CHECKPOINT = os.path.join(REPO_ROOT, "models", "ppo", "seed_42", "ppo_walker2d_final.zip")
BASELINE_CSV = os.path.join(REPO_ROOT, "random_baseline_rewards.csv")


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.env = gym.make("Walker2d-v5")
        self.addCleanup(self.env.close)

    def rows(self, policy, episodes=3, seed=42, stochastic=False):
        return evaluate.evaluate_policy(self.env, policy, episodes, seed, stochastic)

    @unittest.skipUnless(os.path.isfile(BASELINE_CSV), "original baseline CSV not present")
    def test_random_policy_reproduces_original_baseline(self):
        expected = np.loadtxt(BASELINE_CSV, skiprows=1)
        rows = self.rows(evaluate.make_random_policy(self.env), episodes=len(expected))
        np.testing.assert_allclose([r["reward"] for r in rows], expected, rtol=1e-9)

    def test_metrics_are_consistent(self):
        dt = self.env.unwrapped.dt
        for row in self.rows(evaluate.make_random_policy(self.env)):
            self.assertAlmostEqual(
                row["reward"],
                row["forward_reward"] + row["survive_reward"] - row["control_cost"], places=4)
            self.assertAlmostEqual(row["distance_m"], row["forward_reward"] * dt, places=6)
            self.assertAlmostEqual(row["duration_s"], row["length"] * dt)
            self.assertGreaterEqual(row["control_cost"], 0.0)
            self.assertEqual(row["fell"] + row["time_limit"], 1)
            self.assertEqual(bool(row["fall_cause"]), bool(row["fell"]))
            self.assertNotEqual(row["fall_cause"], "unknown")

    @unittest.skipUnless(os.path.isfile(CHECKPOINT), "PPO checkpoint not present")
    def test_trained_policy_is_repeatable(self):
        for deterministic in (True, False):
            with self.subTest(deterministic=deterministic):
                policy, _ = evaluate.make_sb3_policy("ppo", CHECKPOINT, deterministic)
                first = self.rows(policy, 2, 10_000, not deterministic)
                second = self.rows(policy, 2, 10_000, not deterministic)
                self.assertEqual(first, second)

    def test_summary_statistics(self):
        rows = self.rows(evaluate.make_random_policy(self.env))
        summary = evaluate.summarize(rows)
        rewards = [r["reward"] for r in rows]
        self.assertAlmostEqual(summary["metrics"]["reward"]["mean"], np.mean(rewards))
        self.assertAlmostEqual(summary["metrics"]["reward"]["std"], np.std(rewards, ddof=1))
        self.assertEqual(summary["falls"], sum(r["fell"] for r in rows))

    def test_frozen_observation_normalization(self):
        with tempfile.TemporaryDirectory() as root:
            venv = VecNormalize(DummyVecEnv([lambda: gym.make("Walker2d-v5")]))
            venv.reset()
            for _ in range(20):
                venv.step([venv.action_space.sample()])
            path = os.path.join(root, "vecnormalize.pkl")
            venv.save(path)
            obs = np.ones(17)
            expected = venv.normalize_obs(obs)
            venv.close()
            normalize = evaluate.load_observation_normalizer("Walker2d-v5", path)
            np.testing.assert_allclose(normalize(obs), expected)
            np.testing.assert_allclose(normalize(obs), expected)  # statistics unchanged

    def test_normalization_mismatch_is_rejected(self):
        with self.assertRaises(SystemExit):
            evaluate.check_normalization({"normalize": True}, None)
        with self.assertRaises(SystemExit):
            evaluate.check_normalization({"normalize": False}, "stats.pkl")
        evaluate.check_normalization({"normalize": False}, None)

    def test_command_line_saves_once_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "run")
            argv = ["--algo", "random", "--episodes", "2", "--out-dir", out]
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate.main(argv)
            with open(os.path.join(out, "episodes.csv"), "rb") as f:
                original = f.read()
            with self.assertRaises(SystemExit):
                evaluate.main(argv)
            with open(os.path.join(out, "episodes.csv"), "rb") as f:
                self.assertEqual(f.read(), original)
            with open(os.path.join(out, "episodes.csv"), newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_trained_algorithm_requires_checkpoint(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate.parse_args(["--algo", "ppo"])


if __name__ == "__main__":
    unittest.main()
