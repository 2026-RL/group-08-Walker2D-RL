"""Tests for the optional improvements: variants, normalization, shaping, job files."""
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch

import policy_gradient
import tabular
import variants
from discrete import action_table
from policy_gradient import GaussianPolicy, PolicyGradientLearner, RunningNorm
from run_experiments import jobs_from_spec
from shaping import WalkingReward


class StopAt:
    """Recorder stub: saves the learner state at the first boundary past `step`."""

    def __init__(self, learner=None, step=None, folder=None):
        self.learner, self.stop, self.folder = learner, step, folder

    def boundary(self, step):
        if self.stop is not None and step >= self.stop:
            self.learner.save_state(self.folder)
            raise KeyboardInterrupt

    def episode_end(self, *args):
        pass


class RunningNormTests(unittest.TestCase):
    def test_matches_numpy_across_batches(self):
        data = np.random.default_rng(0).normal(3.0, 2.0, size=(500, 4))
        norm = RunningNorm(4)
        for part in (data[:1], data[1:200], data[200:]):
            norm.update(part)
        np.testing.assert_allclose(norm.mean, data.mean(0))
        np.testing.assert_allclose(norm.var, data.var(0))
        self.assertTrue(np.all(np.abs(norm(data * 1000)) <= RunningNorm.CLIP))


class PolicyGradientOptionTests(unittest.TestCase):
    def test_defaults_are_the_batch1_behaviour(self):
        learner = PolicyGradientLearner("reinforce_baseline", "Walker2d-v5", 42)
        self.assertIsNone(learner.normalizer)
        self.assertFalse(learner.policy_net.tanh_mean)
        self.assertEqual(learner.h["batch_steps"], 0)
        self.assertTrue(learner.h["discount_weight"])

    def test_tanh_mean_is_bounded(self):
        net = GaussianPolicy(17, 6, tanh_mean=True)
        mean = net.distribution(torch.full((17,), 1e3)).mean
        self.assertTrue(torch.all(mean.abs() <= 1))

    def test_critic_updates_reduce_error(self):
        learner = PolicyGradientLearner("reinforce_baseline", "Walker2d-v5", 1,
                                        dict(variants.VARIANTS["rb_batch"]["hparams"]))
        states = torch.randn(512, 17)
        returns = 20 + 5 * states[:, 0]
        actions = torch.zeros(512, 6)

        def error():
            with torch.no_grad():
                return float((learner.critic(states).squeeze(-1) - returns).pow(2).mean())

        before = error()
        for _ in range(5):
            learner.update_from_batch(states, actions, returns, torch.ones(512))
        self.assertLess(error(), 0.2 * before)

    def test_plain_reinforce_does_not_subtract_a_baseline(self):
        """All returns positive: every sampled action must become MORE likely on average."""
        learner = PolicyGradientLearner("reinforce", "Walker2d-v5", 1,
                                        dict(obs_norm=True, batch_steps=10, adv_norm=True))
        states = torch.zeros(64, 17)
        actions = torch.full((64, 6), 0.5)
        returns = torch.linspace(10.0, 20.0, 64)
        before = float(learner.policy_net.log_prob(states, actions).sum().detach())
        learner.update_from_batch(states, actions, returns, torch.ones(64))
        self.assertGreater(float(learner.policy_net.log_prob(states, actions).sum().detach()),
                           before)

    def test_improved_variants_resume_exactly(self):
        for variant, name in (("reinforce_baseline", "rb_batch"),
                              ("actor_critic", "ac_scaled")):
            hparams = dict(variants.VARIANTS[name]["hparams"])
            if variant == "reinforce_baseline":
                hparams["batch_steps"] = 200
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                full = PolicyGradientLearner(variant, "Walker2d-v5", 3, hparams)
                full.train(900, StopAt())
                first = PolicyGradientLearner(variant, "Walker2d-v5", 3, hparams)
                with self.assertRaises(KeyboardInterrupt):
                    first.train(900, StopAt(first, 300, folder))
                second = PolicyGradientLearner(variant, "Walker2d-v5", 3, hparams)
                second.load_state(folder)
                second.train(900, StopAt())
                self.assertEqual(full.step, second.step)
                for a, b in zip(full.policy_net.parameters(), second.policy_net.parameters()):
                    self.assertTrue(torch.equal(a, b))
                np.testing.assert_array_equal(full.normalizer.mean, second.normalizer.mean)

    def test_saved_model_reproduces_actions_with_normalization(self):
        learner = PolicyGradientLearner("actor_critic", "Walker2d-v5", 5,
                                        dict(obs_norm=True, tanh_mean=True))
        learner.train(150, StopAt())
        obs = np.linspace(-1, 1, 17)
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/model.pt"
            learner.save_model(path)
            loaded, _ = policy_gradient.load_policy(path)
            np.testing.assert_array_equal(loaded(obs), learner.policy()(obs))


class VariantTests(unittest.TestCase):
    def test_dqn_and_ddqn_variants_differ_only_in_algorithm(self):
        for suffix in ("a64", "a64_norm", "a729_norm"):
            one = dict(variants.VARIANTS[f"dqn_{suffix}"])
            two = dict(variants.VARIANTS[f"ddqn_{suffix}"])
            self.assertEqual((one.pop("algo"), two.pop("algo")), ("dqn", "ddqn"))
            self.assertEqual(one, two)

    def test_action_sets(self):
        self.assertEqual(len(action_table(levels=(-0.5, 0.5))), 64)
        self.assertEqual(len(action_table()), 729)

    def test_wrong_algorithm_is_refused(self):
        with self.assertRaises(SystemExit):
            variants.get("ppo_decay", "sac")

    def test_tabular_visit_step_size(self):
        learner = tabular.TabularLearner("q_learning", "Walker2d-v5", 0, 1000,
                                         dict(alpha_power=0.6))
        learner.pair_visits[0, 0] = 1
        self.assertEqual(learner._alpha(0, 0), 1.0)
        learner.pair_visits[0, 0] = 10 ** 6
        self.assertEqual(learner._alpha(0, 0), learner.h["alpha_min"])
        constant = tabular.TabularLearner("q_learning", "Walker2d-v5", 0, 1000)
        self.assertEqual(constant._alpha(0, 0), 0.1)


class ShapingTests(unittest.TestCase):
    def setUp(self):
        self.env = WalkingReward(gym.make("Walker2d-v5"), effort=0.1, upright=1.0,
                                 flight=0.5, speed_cap=1.0, single_support=0.2,
                                 alternate=3.0, min_air_steps=2)
        self.env.reset(seed=0)

    def tearDown(self):
        self.env.close()

    def shaped(self, right, left, forward=2.0, angle=0.0, action=0.0):
        return self.env.shaped_reward(5.0, np.full(6, action), {"reward_forward": forward},
                                      {"contact_r": right, "contact_l": left}, angle, False)

    def test_terms(self):
        self.assertAlmostEqual(self.shaped(True, True), 5.0 - 1.0)       # speed cap
        self.assertAlmostEqual(self.shaped(False, False, 0.5), 4.5)      # flight
        self.assertAlmostEqual(self.shaped(True, False, 0.5), 5.2)       # one foot
        self.assertAlmostEqual(self.shaped(True, True, 0.5, angle=0.5, action=1.0),
                               5.0 - 0.25 - 0.6)

    def test_alternation_bonus_needs_the_other_foot(self):
        def land(foot):
            for _ in range(3):                       # both off for 3 steps
                self.shaped(False, False, 0.5)
            return self.shaped(foot == "r", foot == "l", 0.5)

        base = 5.0 + 0.2
        self.assertAlmostEqual(land("r"), base)      # first landing: no bonus
        self.assertAlmostEqual(land("r"), base)      # same foot again: no bonus
        self.assertAlmostEqual(land("l"), base + 3.0)

    def test_environment_reward_is_unchanged_underneath(self):
        plain = gym.make("Walker2d-v5")
        plain.reset(seed=0)
        action = np.full(6, 0.3, dtype=np.float32)
        _, reward, _, _, info = plain.step(action)
        _, _, _, _, shaped_info = self.env.step(action)
        self.assertAlmostEqual(info["reward_forward"], shaped_info["reward_forward"])
        plain.close()


class JobFileTests(unittest.TestCase):
    def test_jobs_from_spec(self):
        spec = {"jobs": [{"group": "x", "algo": "ppo", "variant": "ppo_decay",
                          "seeds": [42, 43], "timesteps": 1000, "test_eval": False}]}
        jobs = jobs_from_spec("b", spec)
        self.assertEqual([j["id"] for j in jobs], ["x_seed42", "x_seed43"])
        self.assertEqual(jobs[0]["run_name"], "b_x")
        self.assertEqual(jobs[0]["extra"], ["--variant", "ppo_decay"])
        self.assertFalse(jobs[0]["test_eval"])


if __name__ == "__main__":
    unittest.main()
