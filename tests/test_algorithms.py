"""Correctness tests for the new algorithms and for interruption recovery."""

import contextlib
import csv
import io
import os
import tempfile
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

import discrete
import evaluate
import policy_gradient as pg
import tabular
import train

OBS = np.linspace(-0.5, 0.5, 17)


def run_quietly(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return train.main(argv)


class PolicyGradientTest(unittest.TestCase):
    def learner(self, variant):
        return pg.PolicyGradientLearner(variant, "Walker2d-v5", seed=0)

    def test_returns_to_go(self):
        np.testing.assert_allclose(pg.returns_to_go([1, 2, 3], 0.5), [2.75, 3.5, 3.0])

    def test_gaussian_log_prob_gradient_matches_lecture_formula(self):
        # L05 p9: d ln pi / d mu = (a - mu) / sigma^2
        mean = torch.tensor([0.3], requires_grad=True)
        std, action = torch.tensor([0.7]), torch.tensor([1.1])
        torch.distributions.Normal(mean, std).log_prob(action).sum().backward()
        np.testing.assert_allclose(mean.grad, (action - mean.detach()) / std ** 2, rtol=1e-6)

    def test_reinforce_raises_probability_of_rewarded_action(self):
        learner = self.learner("reinforce")
        states = pg.to_tensor(OBS)[None]
        actions = torch.full((1, 6), 0.4)
        before = learner.policy_net.log_prob(states, actions).item()
        learner.update_from_episode(states, actions, [1.0], 0.99)
        self.assertGreater(learner.policy_net.log_prob(states, actions).item(), before)

    def test_baseline_critic_moves_toward_return(self):
        learner = self.learner("reinforce_baseline")
        states = pg.to_tensor(OBS)[None]
        before = abs(learner.critic(states).item() - 10.0)
        learner.update_from_episode(states, torch.zeros(1, 6), [10.0], 0.99)
        self.assertLess(abs(learner.critic(states).item() - 10.0), before)

    def test_actor_critic_td_error_and_terminal_value(self):
        learner = self.learner("actor_critic")
        next_obs = OBS * 0.5
        with torch.no_grad():
            v = learner.critic(pg.to_tensor(OBS)).item()
            v_next = learner.critic(pg.to_tensor(next_obs)).item()
        delta = learner.update_one_step(OBS, torch.zeros(6), 1.0, next_obs, False, 1.0)
        self.assertAlmostEqual(delta, 1.0 + 0.99 * v_next - v, places=5)
        with torch.no_grad():
            v = learner.critic(pg.to_tensor(OBS)).item()
        delta = learner.update_one_step(OBS, torch.zeros(6), 1.0, next_obs, True, 1.0)
        self.assertAlmostEqual(delta, 1.0 - v, places=5)

    def test_positive_td_error_makes_action_more_likely(self):
        learner = self.learner("actor_critic")
        state, action = pg.to_tensor(OBS), torch.full((6,), 0.4)
        before = learner.policy_net.log_prob(state, action).item()
        delta = learner.update_one_step(OBS, action, 50.0, OBS, True, 1.0)
        self.assertGreater(delta, 0)
        self.assertGreater(learner.policy_net.log_prob(state, action).item(), before)


    def test_evaluator_handles_the_learning_check_task(self):
        env = gym.make("InvertedPendulum-v5")
        self.addCleanup(env.close)
        learner = pg.PolicyGradientLearner("reinforce", "InvertedPendulum-v5", seed=0)
        rows = evaluate.evaluate_policy(env, learner.policy(), 2, 20_000)
        summary = evaluate.summarize(rows)
        self.assertGreater(summary["metrics"]["reward"]["mean"], 0)
        self.assertEqual(summary["falls"], 2)


class DiscreteTest(unittest.TestCase):
    def test_action_table(self):
        table = discrete.action_table()
        self.assertEqual(table.shape, (729, 6))
        self.assertEqual(len(np.unique(table, axis=0)), 729)

    def test_double_dqn_target_selects_online_and_scores_with_target(self):
        env = discrete.DiscreteTorques(gym.make("Walker2d-v5"))
        model = discrete.DoubleDQN("MlpPolicy", env, buffer_size=100, device="cpu", seed=0)
        with torch.no_grad():  # make the online and target networks clearly different
            for parameter in model.q_net.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.5)
        obs = torch.randn(32, 17)
        batch = SimpleNamespace(next_observations=obs, rewards=torch.ones(32, 1),
                                dones=torch.cat([torch.zeros(31, 1), torch.ones(1, 1)]),
                                discounts=None)
        with torch.no_grad():
            online, target = model.q_net(obs), model.q_net_target(obs)
        expected = 1 + 0.99 * target[torch.arange(32), online.argmax(1)]
        expected[-1] = 1.0
        np.testing.assert_allclose(model.compute_targets(batch).squeeze(1), expected,
                                   rtol=1e-6)
        plain = 1 + 0.99 * target.max(1).values[:31]
        self.assertFalse(torch.allclose(expected[:31], plain))
        env.close()


class TabularTest(unittest.TestCase):
    def test_discretize_stays_in_range(self):
        rng = np.random.default_rng(0)
        states = {tabular.discretize(rng.normal(0, 2, 17)) for _ in range(2000)}
        self.assertTrue(all(0 <= s < tabular.N_STATES for s in states))
        self.assertEqual(tabular.N_STATES, 3456)

    def test_q_learning_and_sarsa_targets(self):
        for variant, expected in (("q_learning", 0.5 * (1 + 0.9 * 5)),
                                  ("sarsa", 0.5 * (1 + 0.9 * 2))):
            with self.subTest(variant=variant):
                q = np.zeros((2, 2))
                q[1] = [2.0, 5.0]
                tabular.td_update(q, variant, 0, 0, 1.0, 1, 0, False, 0.5, 0.9)
                self.assertAlmostEqual(q[0, 0], expected)

    def test_terminal_state_has_no_bootstrap(self):
        q = np.full((2, 2), 3.0)
        tabular.td_update(q, "q_learning", 0, 0, 1.0, 1, 0, True, 1.0, 0.9)
        self.assertEqual(q[0, 0], 1.0)


class RecoveryTest(unittest.TestCase):
    """An interrupted and resumed run must finish; exact methods must match bit for bit."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def argv(self, algo, run, steps, *extra):
        return ["--algo", algo, "--run-name", run, "--timesteps", str(steps),
                "--output-root", self.root, "--eval-freq", "1000", "--eval-episodes", "1",
                "--checkpoint-freq", "2000", "--recovery-freq", "1000", *extra]

    def final(self, algo, run, extension):
        return os.path.join(self.root, "models", algo, run, "seed_42",
                            f"final_model{extension}")

    def curve_steps(self, algo, run):
        path = os.path.join(self.root, "logs", algo, run, "seed_42", "eval_curve.csv")
        with open(path, newline="") as f:
            return [int(r["step"]) for r in csv.DictReader(f)]

    def interrupted_then_resumed(self, algo, steps, *extra):
        self.assertEqual(run_quietly(self.argv(algo, "cut", steps, "--stop-after",
                                               str(steps // 2), *extra)), 3)
        self.assertEqual(run_quietly(self.argv(algo, "cut", steps, "--resume", *extra)), 0)

    def test_policy_gradient_and_tabular_resume_exactly(self):
        for algo, extension in (("reinforce_baseline", ".pt"), ("actor_critic", ".pt"),
                                ("sarsa", ".npz")):
            with self.subTest(algo=algo):
                self.assertEqual(run_quietly(self.argv(algo, "full", 4000)), 0)
                self.interrupted_then_resumed(algo, 4000)
                a, b = self.final(algo, "full", extension), self.final(algo, "cut", extension)
                if extension == ".pt":
                    one = torch.load(a, weights_only=True)
                    two = torch.load(b, weights_only=True)
                    self.assertEqual(one["timesteps"], two["timesteps"])
                    for key, value in one["policy"].items():
                        self.assertTrue(torch.equal(value, two["policy"][key]), key)
                else:
                    with np.load(a) as one, np.load(b) as two:
                        np.testing.assert_array_equal(one["q"], two["q"])
                        self.assertEqual(one["timesteps"], two["timesteps"])
                steps = self.curve_steps(algo, "cut")
                self.assertEqual(steps, sorted(set(steps)))

    def test_stable_baselines_runs_resume_and_evaluate(self):
        for algo, extra, steps in (("ppo", ("--normalize",), 8192), ("sac", (), 11_000),
                                   ("ddqn", (), 12_000)):
            with self.subTest(algo=algo):
                self.interrupted_then_resumed(algo, steps, *extra)
                model = self.final(algo, "cut", ".zip")
                argv = ["--algo", algo, "--checkpoint", model, "--episodes", "1",
                        "--out-dir", os.path.join(self.root, f"eval_{algo}")]
                if extra:
                    argv += ["--vecnormalize", model[:-4] + ".vecnormalize.pkl"]
                with contextlib.redirect_stdout(io.StringIO()):
                    report = evaluate.main(argv)
                self.assertGreaterEqual(report["model"]["training_timesteps"], steps)

    def test_existing_run_is_refused_without_resume(self):
        self.assertEqual(run_quietly(self.argv("sarsa", "once", 500)), 0)
        with self.assertRaises(SystemExit):
            run_quietly(self.argv("sarsa", "once", 500))
        self.assertEqual(run_quietly(self.argv("sarsa", "once", 500, "--resume")), 0)


if __name__ == "__main__":
    unittest.main()
