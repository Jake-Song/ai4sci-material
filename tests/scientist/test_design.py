import json
import unittest

import numpy as np
from scientist.design import POLICIES, DesignLab


class DesignTests(unittest.TestCase):
    def test_known_means_and_warm_start(self):
        for method, top in [("drop", [49, 1, 8]), ("spin", [46, 43, 42])]:
            lab = DesignLab(method)
            snapshot = lab.public()
            self.assertEqual([r["id"] for r in snapshot["history"]], [17, 37, 28, 9])
            self.assertEqual(snapshot["remaining"], 80)
            self.assertEqual(len(snapshot["recipes"]), 64)
            self.assertEqual("100" in snapshot["costs"], method == "drop")
            self.assertNotIn("hours_85", json.dumps(snapshot))
            snapshot["history"][0]["hours"] = -1
            self.assertGreater(lab.public()["history"][0]["hours"], 0)
            if method == "drop":
                first = lab.step({"id": 49, "temp": 100})
                self.assertAlmostEqual(first["hours"], 417.67595722)
                self.assertFalse(lab.evaluate()["hit"])
            self.assertEqual(lab.evaluate()["top"], top)
            self.assertTrue(lab.done)
            with self.assertRaises(ValueError):
                lab.step({"id": top[0], "temp": 85})

    def test_atomic_validation_and_confirmation_reserve(self):
        for bad in (
            {"method": "../drop"},
            {"budget": 39},
            {"cost100": False},
            {"cost140": -1},
            {"seed": 0.5},
        ):
            with self.assertRaises(ValueError):
                DesignLab(**bad)
        lab = DesignLab("spin", budget=51)
        before = lab.public()
        for action in (
            {"id": 1, "temp": 100},
            {"id": True, "temp": 85},
            {"id": 1, "temp": 85.0},
            {"id": 65, "temp": 85},
            {"id": 17, "temp": 85},
            {"id": 1},
            {"id": 2, "temp": 85, "cost": 0},
            {},
            None,
        ):
            with self.assertRaises(ValueError):
                lab.step(action)
            self.assertEqual(lab.public(), before)
        lab.step({"id": 46, "temp": 140})
        with self.assertRaises(ValueError):
            lab.step({"id": 12, "temp": 140})
        lab.step({"id": 46, "temp": 85})
        self.assertTrue(lab.done)
        self.assertEqual(lab.evaluate()["regret"], 0.0)
        self.assertTrue(lab.evaluate()["hit"])
        self.assertTrue(DesignLab(budget=40).done)

    def test_policy_replay_and_budget(self):
        for method in ("drop", "spin"):
            for policy in POLICIES:
                with self.subTest(method=method, policy=policy):
                    lab = DesignLab(method, seed=14)
                    while not lab.done:
                        a = lab.choose(policy)
                        self.assertEqual(lab.choose(policy), a)
                        lab.step(a)
                    score = lab.evaluate()
                    s = lab.public()
                    rows = s["history"]
                    self.assertLess(s["remaining"], 10)
                    self.assertEqual(s["spent"], sum(r["cost"] for r in rows))
                    self.assertEqual(s["spent"] + s["remaining"], 120)
                    self.assertEqual(len(rows), len({(r["id"], r["temp"]) for r in rows}))
                    self.assertEqual(
                        score["best"], max(r["hours"] for r in rows if r["temp"] == 85)
                    )
                    self.assertEqual(score["regret"], score["peak"] - score["best"])
                    self.assertEqual(rows[-1]["temp"], 85)
                    if policy in ("bo", "kg85", "random"):
                        self.assertEqual(len(rows), 12)
                    if policy == "screen":
                        self.assertEqual(sum(r["temp"] == 140 for r in rows), 20)
                    json.dumps([s, score], allow_nan=False)

    def test_pricing_and_switching(self):
        cheap = DesignLab("drop", seed=14)
        costly = DesignLab("drop", seed=14, cost100=100, cost140=100)
        a = cheap.choose("cost_bo")
        self.assertNotEqual(a["temp"], 85)
        self.assertEqual(costly.choose("cost_bo")["temp"], 85)
        cheap.step(a)
        with self.assertRaises(ValueError):
            cheap.step(a)
        self.assertEqual(cheap.choose("bo"), costly.choose("bo"))
        self.assertNotEqual(cheap.choose("cost_bo"), a)

    def test_restricted_knowledge_gradient(self):
        differs_from_ei = False
        for method in ("drop", "spin"):
            control = DesignLab(method, seed=14)
            expensive = DesignLab(method, seed=14, cost100=100, cost140=100)
            while not control.done:
                a = control.choose("kg85")
                self.assertEqual(a["temp"], 85)
                self.assertEqual(a, expensive.choose("cost_bo"))
                if control.public()["remaining"] == 10:
                    self.assertEqual(a, control.choose("bo"))
                differs_from_ei |= a != control.choose("bo")
                control.step(a)
                expensive.step(a)
        self.assertTrue(differs_from_ei)

    def test_hidden_entries_do_not_change_decisions(self):
        for policy in POLICIES:
            lab = DesignLab(seed=14)
            while not lab.done:
                altered = DesignLab(seed=14)
                for r in lab.public()["history"][4:]:
                    altered.step({"id": r["id"], "temp": r["temp"]})
                for key in altered._unseen:
                    altered._hours[key] = 99999.0
                self.assertEqual(altered.public(), lab.public())
                a = lab.choose(policy)
                self.assertEqual(altered.choose(policy), a)
                lab.step(a)

    def test_gp_incremental_conditioning(self):
        lab = DesignLab()
        lab.choose("info")
        gp = lab._gp
        old = gp.cov.copy()
        a = {"temp": 100, "id": 49}
        i = 64 + 49 - 1
        lab.step(a)
        self.assertAlmostEqual(gp.mean[i], np.log(lab.public()["history"][-1]["hours"]))
        self.assertTrue(np.all(gp.cov.diagonal() <= old.diagonal() + 1e-10))
        self.assertLess(gp.cov[48, 48], old[48, 48])
        np.testing.assert_allclose(gp.cov[i], 0, atol=1e-10)
