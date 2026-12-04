"""Tests for the batch runner and the result summary (no training)."""

import os
import tempfile
import unittest

import aggregate_results
import run_experiments
from run_utils import write_json_new


class RunnerTest(unittest.TestCase):
    def runner(self, root, *extra):
        argv = ["--batch", "t", "--output-root", root, "--seeds", "42", "--groups", "ppo",
                "sarsa", *extra]
        return run_experiments.Runner(run_experiments.parse_args(argv))

    def test_plan_covers_every_algorithm_with_three_seeds(self):
        jobs = run_experiments.build_plan("b")
        self.assertEqual(len(jobs), 36)
        self.assertEqual({j["group"] for j in jobs if j["optional"]}, {"a2c", "td3"})
        self.assertEqual(len({(j["algo"], j["run_name"], j["seed"]) for j in jobs}), 36)
        self.assertEqual({j["timesteps"] for j in jobs if j["algo"] == "ppo"}, {1_000_000})

    def test_interrupted_states_are_resumed(self):
        with tempfile.TemporaryDirectory() as root:
            first = self.runner(root)
            first.state["ppo_seed42"] = {"state": "running", "attempts": 1}
            first.state["sarsa_seed42"] = {"state": "evaluating", "attempts": 0}
            first.save()
            second = self.runner(root)
            self.assertEqual(second.state["ppo_seed42"], {"state": "pending", "attempts": 1})
            self.assertEqual(second.state["sarsa_seed42"]["state"], "trained")

    def test_long_runs_are_also_scored_at_the_first_checkpoint_past_500k(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root)
            job = next(j for j in runner.jobs if j["algo"] == "ppo")
            models = os.path.join(root, "models", "ppo", job["run_name"], "seed_42")
            os.makedirs(os.path.join(models, "checkpoints"))
            write_json_new(os.path.join(models, "config.json"),
                           {"total_timesteps": 1_000_000})
            for name in ("step_401408.zip", "step_501760.zip", "step_600064.zip",
                         "step_501760.vecnormalize.pkl"):
                open(os.path.join(models, "checkpoints", name), "w").close()
            pairs = dict(runner.evaluations(job))
            self.assertEqual(os.path.basename(pairs["at500k"]), "step_501760.zip")
            self.assertEqual(os.path.basename(pairs["final"]), "final_model.zip")

    def test_sample_efficiency_measures(self):
        steps, rewards = [0, 250_000, 500_000], [0, 1000, 1000]
        self.assertAlmostEqual(aggregate_results.area_under_curve(
            aggregate_results.np.array(steps, float),
            aggregate_results.np.array(rewards, float)), 750, delta=2)
        self.assertEqual(aggregate_results.first_step_reaching(steps, rewards, 1000), 250_000)
        self.assertIsNone(aggregate_results.first_step_reaching(steps, rewards, 2000))


if __name__ == "__main__":
    unittest.main()
