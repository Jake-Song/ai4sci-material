"""Unit tests for Lab 04: multi-adsorbate descriptors, Batch BO, Adaptive Gating, and blind replay."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import advisor
import pool
import scoring
import search


def synthetic_rows(n: int = 100, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        near_d = int(rng.choice([0, 2, 4, 6, 8, 10]))
        near_en = float(round(rng.uniform(1.2, 2.6), 3))
        min_gap = float(round(rng.uniform(1.4, 2.4), 4))
        contacts = int(rng.integers(1, 8))
        gnn = float(round(rng.normal(-0.4, 0.7), 4))
        # True residual correlates with high d-electrons & short gap.
        true_res = (0.35 if near_d >= 6 and min_gap <= 1.9 else -0.15) + float(rng.normal(0, 0.1))
        rows.append(
            {
                "adsorbate": "CHO",
                "row": i,
                "sid": f"syn_{i}",
                "frame": "frame0",
                "geometry": f"g_{i}",
                "x": {
                    "surface": {"Ni": 8, "Cu": 4},
                    "nearest": "Ni" if near_d >= 6 else "Al",
                    "min_gap": min_gap,
                    "mean_gap": round(min_gap + 0.3, 4),
                    "ads_bond": 1.12,
                    "contacts": contacts,
                    "slab_Z": round(20.0 + near_d * 2.5, 3),
                    "near_en": near_en,
                    "near_d": near_d,
                    "surf_en": near_en,
                    "surf_d": float(near_d),
                    "tm_frac": 1.0 if near_d > 0 else 0.0,
                },
                "gnn": gnn,
                "dft": round(gnn + true_res, 5),
            }
        )
    return rows


class Lab04Tests(unittest.TestCase):
    def test_electronic_helpers(self):
        self.assertEqual(pool.d_electrons(6), 0)   # C
        self.assertEqual(pool.d_electrons(13), 0)  # Al
        self.assertEqual(pool.d_electrons(26), 6)  # Fe
        self.assertEqual(pool.d_electrons(28), 8)  # Ni
        self.assertEqual(pool.d_electrons(78), 8)  # Pt
        self.assertAlmostEqual(pool.electronegativity(8), 3.44)
        self.assertEqual(pool.fold_meta(0), ("CH", 0))
        self.assertEqual(pool.fold_meta(3), ("CHO", 0))
        self.assertEqual(pool.fold_meta(8), ("NH2", 2))

    def test_kriging_believer_diversifies_duplicate_points(self):
        rows = synthetic_rows(40, seed=11)
        # Clone candidate 10 onto candidate 11 so Vanilla BO ranks them together.
        rows[11]["x"] = dict(rows[10]["x"])
        rows[11]["gnn"] = rows[10]["gnn"]
        public = [{"gnn": r["gnn"], "x": r["x"]} for r in rows]
        seen = {i: rows[i]["dft"] for i in range(6)}
        ranked, mu, _ = search.rank(public, seen)
        first = ranked[0]
        second = search.kriging_believer_second(public, seen, first, mu)
        self.assertNotEqual(first, second)
        self.assertNotIn(second, seen)

    def test_regions_include_1d_and_2d_disjoint_from_top4(self):
        rows = synthetic_rows(100, seed=13)
        public = [{"gnn": r["gnn"], "x": r["x"]} for r in rows]
        seen = {i: rows[i]["dft"] for i in range(6)}
        ranked, _, _ = search.rank(public, seen)
        opts = search.regions(public, ranked)
        kinds = {v["kind"] for v in opts.values()}
        self.assertEqual(kinds, {"1D", "2D"})
        top4 = set(ranked[:4])
        for info in opts.values():
            self.assertTrue(top4.isdisjoint(info["ids"]))
            self.assertTrue(set(seen).isdisjoint(info["ids"]))

    def test_select_with_prior_shifts_target_preference(self):
        # Candidate 0 has BO_mean = -0.80, Candidate 1 has BO_mean = -0.20, TARGET = -0.50
        # Under +0.30 residual shift, Candidate 0 moves to -0.50 (exact target!).
        # Under -0.30 residual shift, Candidate 1 moves to -0.50 (exact target!).
        mu = np.array([-0.80, -0.20])
        std = np.array([0.15, 0.15])
        self.assertEqual(search.select_with_prior([0, 1], mu, std, incumbent=0.25, delta=+0.30), 0)
        self.assertEqual(search.select_with_prior([0, 1], mu, std, incumbent=0.25, delta=-0.30), 1)

    def test_end_to_end_campaigns_blindness_and_replay_scoring(self):
        rows = synthetic_rows(100, seed=19)
        calls = 0

        def fake_advisor(arm: str, payload: dict) -> dict:
            nonlocal calls
            calls += 1
            # Verify zero label leakage on unmeasured candidates.
            for item in payload["BO_top4"]:
                self.assertNotIn("DFT", item)
                self.assertNotIn("residual", item)
            for reg in payload["regions"].values():
                self.assertNotIn("DFT", reg["nominee"])
            region_name = sorted(payload["regions"])[0]
            ans = {
                "region": region_name,
                "sign": "positive",
                "hypothesis": "전이금속 d-전자 구간에서 양의 잔차를 예상한다.",
            }
            if arm == "D2":
                ans["override"] = (calls % 2 == 1)
                ans["strength"] = "medium"
            req = advisor.request(arm, payload, "test-cli", effort="low")
            return advisor.validate(ans, req.schema)

        results = []
        for arm in search.ARMS:
            res = search.campaign(rows, fold=3, repeat=0, arm=arm, ask=fake_advisor)
            sc = scoring.score(rows, res)
            self.assertEqual(len(sc["curve"]), search.ROUNDS + 1)
            res["score"] = sc
            results.append(res)
            if arm in ("D1", "D2"):
                tests = scoring.check_hypotheses(rows, res)
                self.assertEqual(len(tests), search.ROUNDS)

        # Verify D2 exercised both override=True and override=False.
        d2 = next(r for r in results if r["arm"] == "D2")
        overrides = [s["override"] for s in d2["rounds"]]
        self.assertIn(True, overrides)
        self.assertIn(False, overrides)

    def test_advisor_validation_rejects_bad_schema(self):
        req = advisor.request("D2", {"regions": {"r1": {}}}, "v1")
        good = {"region": "r1", "sign": "positive", "hypothesis": "ok", "override": True, "strength": "small"}
        self.assertEqual(advisor.validate(good, req.schema), good)
        with self.assertRaises(ValueError):
            advisor.validate({**good, "override": "true"}, req.schema)
        with self.assertRaises(ValueError):
            advisor.validate({**good, "strength": "huge"}, req.schema)
        with self.assertRaises(ValueError):
            advisor.validate({**good, "region": "unknown"}, req.schema)


if __name__ == "__main__":
    unittest.main()
