"""Offline tests. No CLI or eSCN calls."""

import copy
import json
import math
import unittest
from unittest.mock import patch

import advisor
import benchmark
import numpy as np
import scoring
import search
from common import oc20
from pool import DATA, SPLIT, N


def fixture():
    return [
        {
            "gnn": i * 0.02 - 1.5,
            "dft": i * 0.02 - 1.4,
            "x": {
                "CH": 1.1 + i / 100,
                "C_gap": 2 - i / 100,
                "H_gap": 2 + i / 100,
                "contacts": i % 8,
                "slab_Z": 10 + i % 21,
                "nearest": "Pt",
                "surface": {"Pt": 3},
            },
        }
        for i in range(N)
    ]


def choose(arm, payload):
    if arm == "C":
        return {"interpretation": "Nothing can modify acquisition"}
    return {"region": "CH_high", "sign": "positive", "hypothesis": "positive residual"}


class SearchTests(unittest.TestCase):
    def test_integral(self):
        for mu, sigma in [(-0.5, 0.1), (-0.4, 0.2), (-1.0, 0.45), (0.8, 0.55)]:
            xs = np.linspace(-0.8, -0.2, 20001)
            density = np.exp(-0.5 * ((xs - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
            numeric = np.sum(density * (0.3 - abs(xs + 0.5))) * (xs[1] - xs[0])
            self.assertAlmostEqual(search.improvement(mu, sigma, 0.3), numeric, 7)
        self.assertAlmostEqual(search.improvement(-0.55, 0, 0.12), 0.07)

    def test_blind_oracle_and_feedback(self):
        rows = fixture()

        def trace(pool):
            prompts = []

            def capture(arm, payload):
                prompts.append(copy.deepcopy(payload))
                return choose(arm, payload)

            return search.campaign(pool, 0, 0, "D", capture), prompts

        run, prompts = trace(rows)
        self.assertEqual([len(v["observations"]) for v in prompts], [6, 8, 10])
        self.assertEqual([len(v["past_tests"]) for v in prompts], [0, 1, 2])
        for v in prompts:
            self.assertNotIn("DFT", json.dumps(v["regions"]))
            self.assertNotIn("residual", json.dumps(v["BO_top4"]))
        used = set(run["initial"])
        for step in run["rounds"]:
            self.assertFalse(used.intersection(step["batch"]))
            self.assertTrue(set(step["members"]).isdisjoint(used.union(step["shortlist"])))
            self.assertEqual(step["batch"], [step["shortlist"][0], step["members"][0]])
            used.update(step["batch"])
        for i in set(range(N)) - used:
            rows[i]["dft"] += 100
        self.assertEqual(trace(rows), (run, prompts))
        rows[run["rounds"][0]["batch"][1]]["dft"] += 0.1
        _, changed = trace(rows)
        self.assertEqual(changed[0], prompts[0])
        self.assertNotEqual(changed[1], prompts[1])

    def test_interpretation_only(self):
        rows = fixture()
        a, b, c, d = [search.campaign(rows, 0, 1, arm, choose) for arm in "ABCD"]
        self.assertEqual([s["batch"] for s in b["rounds"]], [s["batch"] for s in c["rounds"]])
        self.assertTrue(all(v["initial"] == a["initial"] for v in (b, c, d)))
        self.assertEqual(scoring.score(rows, b), scoring.score(rows, c))
        with self.assertRaises(ValueError):
            b["rounds"][1]["batch"][0] = b["initial"][0]
            scoring.score(rows, b)

    def test_validation_omits_nominee(self):
        rows = fixture()
        result = search.campaign(rows, 0, 0, "D", choose)
        tests = scoring.check_hypotheses(rows, result)
        self.assertTrue(all(t["both"] for t in tests))
        first = result["rounds"][0]
        self.assertEqual(tests[0]["other_n"], len(first["members"]) - 1)
        self.assertAlmostEqual(tests[0]["other_median"], 0.1)

    def test_batched_cost_and_censoring(self):
        rows = fixture()
        for r in rows:
            r["dft"] = 3.0
        run = search.campaign(rows, 0, 0, "A")
        self.assertIsNone(scoring.score(rows, run)["first"])
        rows[run["rounds"][1]["batch"][0]]["dft"] = search.TARGET
        score = scoring.score(rows, run)
        self.assertEqual(score["first"], 10)
        self.assertTrue(score["top1"])
        self.assertEqual(score["regret"], 0.0)

    def test_request_is_bound_to_observations(self):
        payload = {"regions": {"C_gap_low": {}}, "observations": []}
        query = advisor.request("D", payload, "v")
        with self.assertRaises(ValueError):
            advisor.validate(choose("D", payload), query.schema)
        payload["observations"].append({"id": 2, "DFT": 1})
        self.assertNotEqual(query.key, advisor.request("D", payload, "v").key)
        with self.assertRaises(KeyError):
            advisor.Advisor("v", {})("D", payload)

    @unittest.skipUnless(
        (DATA / "calls.json").exists() and (oc20.CACHE / f"oc_05_{SPLIT}.tar").exists(),
        "needs archived experiment and OC20 shard",
    )
    def test_archive(self):
        pool = json.loads((DATA / "pool.json").read_text())
        benchmark.check_pool(pool)
        calls = json.loads((DATA / "calls.json").read_text())
        version = next(iter(calls.values()))["cli"]
        groups = [(i, pool["rows"][i * N : (i + 1) * N]) for i in range(benchmark.FOLDS)]
        with patch.object(advisor.codex, "execute", side_effect=AssertionError("unexpected CLI")):
            runs, replayed = benchmark.run(groups, version, calls, 2)
        self.assertEqual(replayed, calls)
        self.assertEqual(len(runs), 40)
        self.assertEqual(len(calls), 60)
        self.assertTrue(all(c["effort"] == "max" for c in calls.values()))
        for r in runs:
            scoring.score(groups[r["fold"]][1], r)


if __name__ == "__main__":
    unittest.main()
