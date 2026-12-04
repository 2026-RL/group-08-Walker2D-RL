"""Tests for telemetry, videos, fall analysis and the benchmark action wrapper."""

import json
import os
import tempfile
import unittest

import gymnasium as gym
import imageio_ffmpeg
import numpy as np

import analyze_falls
import benchmark_speed
import evaluate
import record_videos
import telemetry
from run_utils import REPO_ROOT

CHECKPOINT = os.path.join(REPO_ROOT, "models", "ppo", "seed_42", "ppo_walker2d_final.zip")
MEDIA = os.path.join(REPO_ROOT, "media")


class TelemetryTest(unittest.TestCase):
    @unittest.skipUnless(os.path.isfile(CHECKPOINT), "PPO checkpoint not present")
    def test_rollout_matches_the_evaluator(self):
        env = gym.make("Walker2d-v5")
        self.addCleanup(env.close)
        policy, _ = evaluate.make_sb3_policy("ppo", CHECKPOINT, deterministic=True)
        expected = evaluate.run_episode(env, policy, 10_003)
        steps, outcome = telemetry.rollout(env, policy, 10_003)
        self.assertEqual(outcome["length"], expected["length"])
        self.assertAlmostEqual(outcome["reward"], expected["reward"], places=8)
        self.assertAlmostEqual(outcome["distance_m"], expected["distance_m"], places=8)
        self.assertEqual(outcome["fall_cause"], expected["fall_cause"])
        self.assertEqual(len(steps), expected["length"] + 1)

    def test_gait_fractions_cover_every_step(self):
        env = gym.make("Walker2d-v5")
        self.addCleanup(env.close)
        steps, outcome = telemetry.rollout(env, evaluate.make_random_policy(env), 5)
        gait = analyze_falls.episode_gait(steps, outcome)
        total = sum(gait[k] for k in ("frac_both_feet", "frac_right_only",
                                      "frac_left_only", "frac_no_foot"))
        self.assertAlmostEqual(total, 1.0)

    def test_discounted_return(self):
        self.assertAlmostEqual(analyze_falls.discounted([1, 1, 1], 0.5), 1.75)

    def test_discretized_actions(self):
        env = benchmark_speed.DiscretizedActions(gym.make("Walker2d-v5"))
        self.addCleanup(env.close)
        self.assertEqual(env.action_space.n, 3 ** 6)
        self.assertEqual(len(np.unique(env.table, axis=0)), 729)
        np.testing.assert_array_equal(env.action(0), [-1] * 6)
        np.testing.assert_array_equal(env.action(728), [1] * 6)


class VideoTest(unittest.TestCase):
    def test_existing_video_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "clip.mp4")
            with open(path, "wb") as f:
                f.write(b"keep")
            with self.assertRaises(SystemExit):
                record_videos.build_video("untrained", path)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"keep")

    def test_failure_selection_follows_its_rule(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "episodes.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("reset_seed,reward,length\n1,50,30\n2,10,20\n3,90,40\n")
            picks = record_videos.failure_selection(path)
        self.assertEqual([p[1] for p in picks], [2, 1, 3])

    def test_saved_videos_match_their_manifests(self):
        found = 0
        for name in record_videos.OUTPUT_NAMES.values():
            video = os.path.join(MEDIA, name)
            if not os.path.isfile(video):
                continue
            found += 1
            with self.subTest(video=name):
                with open(os.path.splitext(video)[0] + ".json", encoding="utf-8") as f:
                    manifest = json.load(f)
                frames, seconds = imageio_ffmpeg.count_frames_and_secs(video)
                self.assertEqual(frames, manifest["frames"])
                self.assertAlmostEqual(seconds, manifest["duration_s"], delta=0.1)
                self.assertGreater(seconds, 10)
        if not found:
            self.skipTest("no recorded videos")


if __name__ == "__main__":
    unittest.main()
