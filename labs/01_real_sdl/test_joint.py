import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import benchmark
import compare
import joint
import replay
from process_lab import JOINT_VERSION, Process, simulate


class TestJoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pool, cls.y = replay.load("spin")

    def test_profiles_and_interactions(self):
        for method, n in (("spin", 32), ("drop", 16)):
            grid = joint.profiles(method)
            self.assertEqual(len({Process(method, **c) for c in grid}), n)
            self.assertTrue(all(("rpm" in c) == (method == "spin") for c in grid))
        def fabricate(i, reference):
            return simulate(self.pool.recipe[i], reference, 1, Process("spin"), "anneal",
                            version=JOINT_VERSION)
        self.assertEqual(fabricate(8, 100), fabricate(8, 200))
        a, b = fabricate(8, 100), fabricate(12, 100)
        self.assertNotEqual(a["coat"], b["coat"])
        self.assertNotEqual(a["anneal"]["damage"], b["anneal"]["damage"])

    def test_feedback_changes_ei_without_target_changes(self):
        grid = joint.profiles("spin")
        history = {}
        for i, p in enumerate([0, 31, 7, 24]):
            state = simulate(self.pool.recipe[i], self.y[i], i+1, Process("spin", **grid[p]),
                             version=JOINT_VERSION)
            history[i, p] = dict(joint.diagnostics(state), hours=state["age"]["hours"])
        scores = joint.joint_ei(self.pool, grid, history)
        history[0, 0]["conversion"] = .12
        changed = joint.joint_ei(self.pool, grid, history)
        self.assertFalse(np.allclose(scores[4:], changed[4:]))

    def test_llm_sees_only_completed_measurements_and_can_retest(self):
        backend = Mock(provider="codex", last_metadata={})
        prompts = []
        def choose(system, context):
            task = json.loads(context)["task"]
            prompts.append(task)
            rows = task.split("damage T80\n")[1].split("Top 12")[0].splitlines()
            first = int(rows[0].split()[0])
            used = {int(r.split()[1]) for r in rows if int(r.split()[0]) == first}
            return json.dumps({"pairs": [{"id": first, "profile": p}
                                         for p in range(1, 33) if p not in used][:4]})
        backend.complete.side_effect = choose
        run = joint.campaign(self.pool, self.y, "blind_llm_bo", 0, backend, method="spin")
        for k, prompt in enumerate(prompts, 1):
            self.assertNotIn("Cs", prompt)
            self.assertNotIn("reference", prompt)
            self.assertIn("Top 12", prompt)
            rows = prompt.split("damage T80\n")[1].split("Top 12")[0].splitlines()
            self.assertEqual(len(rows), k*4)
            for r, step in enumerate(run["rounds"][:k]):
                for j, proc in enumerate(step["process"]):
                    observed = list(map(float, rows[4*r+j].split()[2:]))
                    self.assertEqual(observed, [round(proc[m], 5) for m in joint.METRICS] +
                                     [round(step["hours"][j], 2)])
        pairs = [(i, p) for s in run["rounds"] for i, p in zip(s["ids"], s["profiles"])]
        self.assertEqual(len(set(pairs)), 12)
        self.assertEqual(len({i for i, p in pairs}), 4)
        self.assertEqual(run["hit"], any(list(pair) in run["ranking"]["top"] for pair in pairs))
        self.assertAlmostEqual(run["best"] + run["regret"], run["ranking"]["peak"])

    def test_reject_invalid_pairs(self):
        backend = Mock(provider="agy", last_metadata={})
        def reply(ps):
            return json.dumps({"pairs": [{"id": 1, "profile": p} for p in ps]})
        backend.complete.side_effect = [reply(ps) for ps in ([2, 2, 3, 4], [2, 3, 4, 17], [1, 2, 3, 4])]
        history = {(0, 0): dict.fromkeys((*joint.METRICS, "hours"), 1)}
        with self.assertRaises(ValueError):
            joint.request_pairs(backend, self.pool, "drop", joint.profiles("drop"),
                                list(range(64)), history, None, False)
        self.assertEqual(backend.complete.call_count, 3)

    @patch("benchmark.print")
    def test_end_to_end(self, _print):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=Path(tmp), joint=True, seeds=1, llm_seeds=0, only_llm=False,
                                      resume=True, mix_minutes=10, volume=60, rpm=3000, temperature=110,
                                      minutes=20)
            benchmark.run(args)
            self.assertFalse((args.out / "simulated").exists())
            view = compare.dashboard_data(args.out / "joint", providers=())
            self.assertEqual(view["simulator"], JOINT_VERSION)
            for method, group in view["datasets"].items():
                pool, y = replay.load(method)
                for run in group["runs"]:
                    for step in run["rounds"]:
                        for i, p, h in zip(step["ids"], step["profiles"], step["hours"]):
                            cfg = group["settings"]["profiles"][p-1]
                            state = simulate(pool.recipe[i-1], y[i-1], i, Process(method, **cfg),
                                             version=JOINT_VERSION)
                            self.assertEqual(state["age"]["hours"], h)
            with patch.object(joint, "campaign") as campaign:
                benchmark.run(args)
                campaign.assert_not_called()
            args.minutes = 14
            with self.assertRaises(ValueError):
                benchmark.run(args)
