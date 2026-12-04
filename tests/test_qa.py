"""Regression tests for the final QA fixes (2026-12-03)."""

import json
import os
import tempfile
import unittest

import model_index
import reproduce
import train
from run_utils import sha256_file


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class NormalizationHashTests(unittest.TestCase):
    def test_changed_or_unhashed_normalization_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            model, stats = os.path.join(folder, "m.zip"), os.path.join(folder, "m.pkl")
            write(model, "model")
            write(stats, "stats")
            entry = {"checkpoint": model, "checkpoint_sha256": sha256_file(model),
                     "vecnormalize": stats, "vecnormalize_sha256": "0" * 64,
                     "algo": "ppo"}
            with self.assertRaisesRegex(RuntimeError, "Normalization file changed"):
                model_index.load_policy(entry)
            entry["vecnormalize_sha256"] = None
            with self.assertRaisesRegex(RuntimeError, "No saved hash"):
                model_index.load_policy(entry)


class MissingEvaluationTests(unittest.TestCase):
    def test_failed_and_skipped_jobs_are_listed_but_screening_is_not(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = [{"id": "a_seed42", "group": "a"}, {"id": "b_seed42", "group": "b"},
                    {"id": "s_seed42", "group": "s", "test_eval": False}]
            write(os.path.join(root, "results", "experiments", "bx", "plan.json"),
                  json.dumps({"jobs": jobs}))
            write(os.path.join(root, "results", "evaluation", "bx", "a_seed42_final",
                               "summary.json"), "{}")
            self.assertEqual(model_index.missing_evaluations(root, ["bx"]), ["bx:b_seed42"])


class RecoverySlotTests(unittest.TestCase):
    def make(self, root):
        slot = os.path.join(root, "recovery", "slot_a")
        write(os.path.join(slot, "model.zip"), "weights")
        return {"slot": "a", "step": 10, "files": train.slot_hashes(slot)}

    def test_intact_slot_passes_and_damaged_slot_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            recovery = self.make(root)
            train.check_recovery(root, recovery)
            write(os.path.join(root, "recovery", "slot_a", "model.zip"), "weights!")
            with self.assertRaises(SystemExit):
                train.check_recovery(root, recovery)

    def test_missing_file_is_refused_and_old_format_is_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            recovery = self.make(root)
            os.remove(os.path.join(root, "recovery", "slot_a", "model.zip"))
            with self.assertRaises(SystemExit):
                train.check_recovery(root, recovery)
            train.check_recovery(root, {"slot": "a", "step": 10})


class ReproduceMarkerTests(unittest.TestCase):
    def test_batch_with_skipped_or_failed_jobs_is_a_problem(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "results", "experiments", "batch2", "FINISHED.txt")
            self.assertIn("no FINISHED", reproduce.batch_problem(root, "batch2"))
            write(path, "2026 batch finished: 10 done, 0 failed, 0 skipped\n")
            self.assertIsNone(reproduce.batch_problem(root, "batch2"))
            write(path, "2026 batch finished: 9 done, 0 failed, 1 skipped\n")
            self.assertIn("1 skipped", reproduce.batch_problem(root, "batch2"))
            write(path, "2026 batch finished: 9 done, 10 failed, 0 skipped\n")
            self.assertIn("10 failed", reproduce.batch_problem(root, "batch2"))
            write(path, "garbled")
            self.assertIn("cannot read", reproduce.batch_problem(root, "batch2"))

    def test_marker_validation(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "x.done")
            reproduce.write_marker(path, "x", True, 1.5)
            self.assertTrue(reproduce.read_marker(path, True))
            with self.assertRaises(SystemExit):
                reproduce.read_marker(path, False)
            write(path, "12.3 minutes\n")
            self.assertTrue(reproduce.read_marker(path, True))
            write(path, "")
            self.assertFalse(reproduce.read_marker(path, True))
            write(path, '{"status": "bad"}')
            self.assertFalse(reproduce.read_marker(path, True))


if __name__ == "__main__":
    unittest.main()
