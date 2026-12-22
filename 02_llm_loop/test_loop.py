import contextlib
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import harness
import loop

BASE = (harness.ROOT / "candidate.py").read_text()
QUICK = BASE.replace("ITERATIONS = 800", "ITERATIONS = 30")


def scored(values, failure=None):
    return {"force_mae_by_seed": values, "force_mae_median": sorted(values)[len(values) // 2],
            "force_mae_min": min(values), "force_mae_max": max(values), "parameters": 1,
            "worst": {}, "failure": failure}


class SourceRules(unittest.TestCase):
    def test_baseline_passes(self):
        self.assertIsNone(harness.check_source(BASE))

    def test_escapes_are_rejected(self):
        for line in ("import physics", "from physics import lennard_jones", "import os",
                     "import torch.hub", "from torch import load", "x = open('a')",
                     "y = torch.load('a')", "z = ().__class__", "def broken(:"):
            with self.subTest(line):
                self.assertIsNotNone(harness.check_source(BASE + "\n" + line + "\n"))


class Decision(unittest.TestCase):
    def test_noise_is_rejected_and_clear_gain_is_kept(self):
        best = scored([1.0, 2.0, 3.0, 1.5])
        self.assertFalse(harness.decide(best, best)[0])
        self.assertFalse(harness.decide(best, scored([0.3, 2.9, 2.0, 1.6]))[0])
        self.assertTrue(harness.decide(best, scored([0.5, 1.1, 1.4, 0.8]))[0])

    def test_gate_failure_beats_a_better_score(self):
        best = scored([1.0, 2.0])
        self.assertFalse(harness.decide(best, scored([0.1, 0.2], failure="gate"))[0])


class Worker(unittest.TestCase):
    def run_source(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            path.write_text(source)
            return harness.run_worker(path, 42, "search")

    def test_metrics(self):
        out = self.run_source(QUICK)
        self.assertNotIn("error", out)
        self.assertGreater(out["force_mae"], 0)
        self.assertLess(out["cutoff_residual"], 1e-8)
        self.assertLess(out["batch_dependence"], 1e-9)

    def test_unswitched_model_breaks_the_cutoff_gate(self):
        out = self.run_source(QUICK.replace("squeeze(-1) * switch", "squeeze(-1)"))
        self.assertTrue("error" in out or out["cutoff_residual"] > 1e-8)

    def test_crash_is_reported(self):
        out = self.run_source(BASE.replace("torch.manual_seed(seed)", "raise ValueError('boom')"))
        self.assertIn("boom", out["error"])


class Search(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_ = loop.Run(Path(tmp.name) / "run")
        silent = contextlib.redirect_stdout(io.StringIO())
        silent.__enter__()
        self.addCleanup(silent.__exit__, None, None, None)

    def step(self, result, edit=None):
        if edit:
            self.run_.live.write_text(edit)
        with mock.patch.object(loop, "evaluate", return_value=result):
            self.run_.step(dict.fromkeys(loop.PROPOSAL_FIELDS, "x"))

    def start(self):
        with mock.patch.object(loop, "evaluate", return_value=scored([1.0, 2.0])):
            self.run_.start()

    def test_keep_then_revert(self):
        self.start()
        better = BASE + "# better\n"
        self.step(scored([0.5, 1.0]), better)
        self.assertEqual(self.run_.best.read_text(), better)
        # Compared with the new best this is worse, although it beats the baseline.
        self.step(scored([0.6, 1.2]), better + "# worse\n")
        self.step(scored([0.1, 0.2], "gate"), better + "# gated\n")
        self.step({"failure": "syntax error"}, "def (")
        self.assertEqual([t["accepted"] for t in self.run_.trials()],
                         [True, True, False, False, False])
        self.assertEqual(self.run_.best.read_text(), better)
        self.assertEqual(self.run_.live.read_text(), better)
        self.assertIn("syntax error", loop.describe(self.run_.trials()))

    def test_invalid_submissions_do_not_run(self):
        self.start()
        with self.assertRaisesRegex(SystemExit, "identical"):
            self.step(scored([0.5, 1.0]))
        with mock.patch.object(loop, "fingerprint", return_value="other"):
            with self.assertRaisesRegex(SystemExit, "changed since"):
                self.step(scored([0.5, 1.0]), BASE + "# edit\n")
        (self.run_.live.parent / "extra.py").write_text("")
        with self.assertRaisesRegex(SystemExit, "only contain"):
            self.step(scored([0.5, 1.0]), BASE + "# edit\n")
        self.assertEqual(len(self.run_.trials()), 1)

    def test_random_proposals_are_valid_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            first = loop.randomize(path, random.Random(3))
            self.assertIsNone(harness.check_source(path.read_text()))
            self.assertEqual(first, loop.randomize(path, random.Random(3)))
            self.assertNotEqual(first, loop.randomize(path, random.Random(4)))


if __name__ == "__main__":
    unittest.main()
