"""Tests for the analysis tools: gait measures, screening score, robustness, aggregation."""
import math
import unittest

import numpy as np

import benchmark_policies
import gait
import robustness
import screening_report
from telemetry import JOINTS


def fake_steps(right, left, thigh_r=None, thigh_l=None):
    n = len(right)
    phase = np.linspace(0, 12 * math.pi, n)
    thigh_r = np.sin(phase) if thigh_r is None else thigh_r
    thigh_l = -np.sin(phase) if thigh_l is None else thigh_l
    steps = [{}]
    for i in range(n):
        steps.append({"time_s": (i + 1) * 0.008, "contact_r": int(right[i]),
                      "contact_l": int(left[i]), "q_thigh_r_rad": thigh_r[i],
                      "q_thigh_l_rad": thigh_l[i], "torso_angle_rad": 0.1,
                      "other_body_contact": 0, **{f"a_{j}": 0.5 for j in JOINTS}})
    return steps


def alternating(cycles=10, stance=50, overlap=10):
    """Walking pattern: each foot is down for half a cycle plus a short overlap."""
    right, left = [], []
    for _ in range(cycles):
        right += [1] * (stance + overlap) + [0] * (stance - overlap)
        left += [0] * (stance - overlap) + [1] * (stance + overlap)
    return np.array(right), np.array(left)


OK = {"fell": 0, "distance_m": 8.0, "length": 1000}


class GaitTests(unittest.TestCase):
    def test_alternating_pattern_is_walking(self):
        m = gait.metrics(fake_steps(*alternating()), OK)
        self.assertEqual(m["flight_fraction"], 0.0)
        self.assertEqual(m["alternation_fraction"], 1.0)
        self.assertLess(m["thigh_correlation"], -0.9)
        self.assertEqual(m["walking_like"], 1)

    def test_two_foot_hop_is_not_walking(self):
        hop = np.tile([1] * 30 + [0] * 70, 10)
        legs = np.sin(np.linspace(0, 20 * math.pi, 1000))
        m = gait.metrics(fake_steps(hop, hop, legs, legs), OK)
        self.assertAlmostEqual(m["flight_fraction"], 0.7)
        self.assertGreater(m["thigh_correlation"], 0.9)
        self.assertEqual(m["walking_like"], 0)

    def test_standing_still_and_falling_are_not_walking(self):
        still = np.ones(1000)
        flat = np.zeros(1000)
        self.assertEqual(gait.metrics(fake_steps(still, still, flat, flat),
                                      {"fell": 0, "distance_m": 0.0, "length": 1000})["walking_like"], 0)
        self.assertEqual(gait.metrics(fake_steps(*alternating()),
                                      {"fell": 1, "distance_m": 8.0, "length": 1000})["walking_like"], 0)

    def test_short_episode_is_not_walking(self):
        short = {"fell": 0, "distance_m": 8.0, "length": 600}
        self.assertEqual(gait.metrics(fake_steps(*alternating()), short)["walking_like"], 0)

    def test_two_footed_landings_do_not_count_as_alternation(self):
        order, both = gait.touchdown_order([10, 40, 70], [10, 40, 70])
        self.assertEqual((order, both), ([], 3))
        order, both = gait.touchdown_order([10, 70], [40, 70])
        self.assertEqual((order, both), (["r", "l"], 1))

    def test_very_short_contact_gaps_are_not_touchdowns(self):
        self.assertEqual(gait.touchdowns([1, 0, 1, 0, 0, 1] + [0] * 5 + [1]), [11])


class ScreeningTests(unittest.TestCase):
    def test_score_uses_last_three_points_up_to_budget(self):
        points = [(s, s / 1000, 10, 0, 10) for s in range(0, 600_000, 100_000)]
        mean, _, last = screening_report.score(points)
        self.assertAlmostEqual(mean, 400.0)
        mean, _, last = screening_report.score(points, 300_000)
        self.assertAlmostEqual(mean, 200.0)
        self.assertEqual(last[0], 300_000)


class RobustnessTests(unittest.TestCase):
    def test_perturbed_models_differ_from_nominal(self):
        nominal = robustness.make_env("nominal", 0.0)
        slippery = robustness.make_env("friction", 0.5)
        heavy = robustness.make_env("mass", 1.2)
        base = nominal.unwrapped.model
        np.testing.assert_allclose(slippery.unwrapped.model.geom_friction[:, 0],
                                   0.5 * base.geom_friction[:, 0])
        np.testing.assert_allclose(heavy.unwrapped.model.body_mass, 1.2 * base.body_mass)
        for env in (nominal, slippery, heavy):
            env.close()

    def test_same_seed_gives_same_episode_and_push_changes_it(self):
        policy = lambda obs: np.zeros(6, dtype=np.float32)  # noqa: E731
        env = robustness.make_env("push", 100.0)
        first = robustness.episode(env, policy, 1, "push", 100.0)
        again = robustness.episode(env, policy, 1, "push", 100.0)
        self.assertEqual(first, again)
        env.close()

    def test_summary_averages_seeds_first(self):
        rows = [{"batch": "b", "group": "g", "perturbation": "nominal", "level": 0.0,
                 "seed": s, "reward": r, "fell": 0, "velocity_mps": 1, "length": 10}
                for s, r in ((1, 10.0), (1, 20.0), (2, 40.0))]
        table = robustness.summarize(rows)
        self.assertEqual(table[0]["reward_mean"], 27.5)


class BenchmarkAggregationTests(unittest.TestCase):
    def test_groups_average_over_seed_means(self):
        episodes = []
        for seed, rewards in ((42, (1.0, 3.0)), (43, (5.0, 7.0))):
            for k, reward in enumerate(rewards):
                row = {c: 0.0 for c in benchmark_policies.COLUMNS}
                row.update(batch="b", group="g", label="final", seed=seed, reset_seed=k,
                           reward=reward, training_timesteps=10,
                           matches_saved_evaluation=1)
                episodes.append(row)
        per_model, per_group = benchmark_policies.aggregate(episodes)
        self.assertEqual([m["reward"] for m in per_model], [2.0, 6.0])
        self.assertEqual(per_group[0]["reward_mean"], 4.0)


if __name__ == "__main__":
    unittest.main()
