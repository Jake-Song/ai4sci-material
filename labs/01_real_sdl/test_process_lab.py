import argparse
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import benchmark
import compare
import replay
from process_lab import Process, STAGES, simulate


class TestProcessLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pool, cls.y = replay.load("spin")
        cls.process = Process("spin")

    def sample(self, process, stage="age"):
        return simulate(self.pool.recipe[45], self.y[45], 46, process, stage)

    def test_stage_prefixes_and_limits(self):
        full = self.sample(self.process)
        for i, stage in enumerate(STAGES):
            partial = self.sample(self.process, stage)
            self.assertEqual(list(partial), list(STAGES[:i+1]))
            self.assertEqual(partial[stage], full[stage])
        for key, value in (("rpm", 0), ("minutes", -1), ("volume", 91), ("seed", -1),
                           ("temperature", 151), ("mix_minutes", 0), ("method", "bad")):
            with self.assertRaises(ValueError):
                replace(self.process, **{key: value})
        with self.assertRaises(ValueError):
            self.sample(self.process, "other")

    def test_control_effects(self):
        p = self.process
        normal = self.sample(p)
        hot = self.sample(replace(p, temperature=150))
        self.assertEqual(normal["coat"], hot["coat"])
        self.assertGreater(hot["anneal"]["damage"], normal["anneal"]["damage"])
        self.assertLess(hot["age"]["hours"], normal["age"]["hours"])
        self.assertLess(self.sample(replace(p, rpm=4500))["coat"]["mean_nm"], normal["coat"]["mean_nm"])
        self.assertLess(self.sample(replace(p, mix_minutes=1))["mix"]["uniformity"], normal["mix"]["uniformity"])
        self.assertNotEqual(self.sample(replace(p, seed=1))["mix"], normal["mix"])
        drop = Process("drop")
        self.assertEqual(self.sample(drop, "coat"), self.sample(replace(drop, rpm=4000), "coat"))

    def test_all_recipes_cross_threshold(self):
        for name in ("drop", "spin"):
            pool, target = replay.load(name)
            for i, recipe in enumerate(pool.recipe):
                state = simulate(recipe, target[i], i+1, Process(name))
                times, signal = np.array(state["age"]["curve"]).T
                self.assertAlmostEqual(signal[0], 1.)
                self.assertEqual(signal[-1], .8)
                self.assertTrue(np.all(np.diff(signal) < 0))
                self.assertTrue(np.all(np.diff(times) > 0))
                self.assertEqual(times[-1], state["age"]["hours"])
                self.assertTrue(0 < times[-1] <= target[i])

    def test_feedback_and_scoring(self):
        backend = Mock(provider="claude", last_metadata={})
        prompts = []
        def choose(system, context):
            task = json.loads(context)["task"]
            prompts.append(task)
            ids = [int(row.split()[0]) for row in task.splitlines() if "?" in row]
            return json.dumps({"ids": ids[:4]})
        backend.complete.side_effect = choose
        result = replay.campaign(self.pool, self.y, "llm", 0, backend, process=self.process)
        self.assertEqual([s.count("?") for s in prompts], [60, 56])
        first = result["rounds"][0]
        self.assertEqual(len(first["process"]), 4)
        for i, value in zip(first["ids"], first["hours"]):
            self.assertIn(str(round(value, 2)), prompts[0])
            self.assertNotEqual(value, self.y[i-1])
        values = [simulate(r, self.y[i], i+1, self.process)["age"]["hours"]
                  for i, r in enumerate(self.pool.recipe)]
        self.assertAlmostEqual(result["regret"], max(values) - result["best"])
        self.assertEqual(result["hit"], result["best"] >= sorted(values)[-3])

    @patch("benchmark.print")
    def test_isolated_outputs_and_resume(self, _print):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=Path(tmp), only_llm=False, seeds=1, llm_seeds=0,
                                      simulate=True, resume=True, mix_minutes=10, rpm=3000,
                                      volume=60, temperature=110, minutes=20)
            benchmark.run(args)
            self.assertFalse((args.out / "drop_bo.jsonl").exists())
            root = args.out / "simulated"
            baseline = compare.matched_rows(root, "drop", ())
            self.assertEqual(len(baseline), 4)
            self.assertEqual(len({tuple(rows[0]["rounds"][0]["hours"]) for rows in baseline.values()}), 1)
            with patch.object(benchmark, "campaign") as run:
                benchmark.run(args)
                run.assert_not_called()
            args.minutes += 1
            with self.assertRaises(ValueError):
                benchmark.run(args)
