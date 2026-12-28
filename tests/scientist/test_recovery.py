import json
import unittest

import numpy as np
from scientist.recovery import CAUSES, FIXES, LIMIT, POLICIES, RecoveryLab


class RecoveryTests(unittest.TestCase):
    def test_seeds_and_public_evidence(self):
        seen = set()
        for seed in range(48):
            lab = RecoveryLab(seed)
            state = lab.public()
            self.assertNotIn("truth", state)
            self.assertIsNone(state["diagnosis"])
            self.assertEqual(
                [r["phase"] for r in state["history"]], ["normal"] * 3 + ["incident"] * 2
            )
            self.assertEqual(state["spent"], 0)
            self.assertEqual(state["history"], RecoveryLab(seed).public()["history"])
            state["history"][0]["values"][0] = -100
            self.assertNotEqual(state, lab.public())
            self.assertNotIn({"action": "verify"}, state["actions"])
            seen.add(lab.evaluate()["truth"])
            self.assertTrue(lab.done)
            self.assertFalse(lab.public()["actions"])
            with self.assertRaises(ValueError):
                lab.step({"action": "control"})
        self.assertEqual(seen, set(CAUSES))

    def test_blind_planners_and_no_repair_oracle(self):
        lab = RecoveryLab(0)
        changed = RecoveryLab(0)
        changed._truth = next(k for k in CAUSES if k != lab._truth)
        changed._magnitude = 27
        for policy in POLICIES:
            self.assertEqual(lab.choose(policy), changed.choose(policy))
        repair = {"action": "fix_" + lab._truth}
        for variant in (lab, changed):
            variant.step(repair)
        self.assertEqual(lab.public(), changed.public())
        self.assertEqual(lab.public()["actions"], [{"action": "verify"}])
        self.assertEqual(lab.public()["history"][-1]["values"], [])
        for repeated in FIXES:
            with self.assertRaises(ValueError):
                lab.step({"action": repeated})
        self.assertTrue(lab.evaluate()["correct"])
        self.assertFalse(lab.evaluate()["recovered"])
        self.assertIsNone(lab.evaluate()["recovery_cost"])
        self.assertFalse(changed.evaluate()["correct"])

    def test_fresh_verification_and_failed_repair(self):
        for seed in range(12):
            direct = RecoveryLab(seed)
            inspected = RecoveryLab(seed)
            wrong = RecoveryLab(seed)
            checked = inspected.step({"action": "control"})
            self.assertNotEqual(checked["values"], inspected.step({"action": "control"})["values"])
            for variant in (direct, inspected):
                variant.step({"action": "fix_" + variant._truth})
                result = variant.step({"action": "verify"})
                self.assertEqual(len(result["values"]), 3)
                self.assertTrue(variant.done)
                score = variant.evaluate()
                rms = np.sqrt(np.mean((np.array(result["values"]) - 100) ** 2))
                self.assertAlmostEqual(score["rms"], rms)
                self.assertEqual(score["recovered"], rms <= LIMIT)
                self.assertEqual(
                    score["recovery_cost"], variant.public()["spent"] if rms <= LIMIT else None
                )
                with self.assertRaises(ValueError):
                    variant.step({"action": "verify"})
            self.assertEqual(direct.evaluate()["rms"], inspected.evaluate()["rms"])
            wrong.step({"action": next(k for k in FIXES if k != "fix_" + wrong._truth)})
            wrong.step({"action": "verify"})
            self.assertFalse(wrong.evaluate()["recovered"])
            self.assertFalse(wrong.evaluate()["correct"])

    def test_invalid_actions_and_tiny_budgets(self):
        for invalid in (
            {"seed": False},
            {"seed": -1},
            {"budget": 0},
            {"budget": 41},
            {"budget": 2.5},
        ):
            with self.assertRaises(ValueError):
                RecoveryLab(**invalid)
        lab = RecoveryLab(budget=1)
        before = lab.public()
        for invalid in (
            None,
            {},
            [],
            {"action": []},
            {"action": "manual"},
            {"action": "verify"},
            {"action": "fix_sensor"},
            {"action": "standard", "cost": 0},
        ):
            with self.assertRaises(ValueError):
                lab.step(invalid)
            self.assertEqual(lab.public(), before)
        lab.step({"action": "standard"})
        self.assertTrue(lab.done)
        self.assertFalse(lab.evaluate()["correct"])
        five = RecoveryLab(budget=5)
        five.step({"action": "fix_reagent"})
        self.assertTrue(five.done)
        self.assertFalse(five.evaluate()["recovered"])

    def test_random_probes_share_map_inference(self):
        for seed in range(8):
            lab = RecoveryLab(seed=seed)
            while lab.public()["remaining"] > 6:
                a = lab.choose("random_probe")
                self.assertEqual(a, lab.choose("random"))
                lab.step(a)
            self.assertIn(lab.choose("random_probe")["action"], FIXES)
            self.assertEqual(lab.choose("random_probe"), lab.choose("balanced"))

    def test_all_bounds_and_replay(self):
        for budget in (1, 3, 4, 5, 6, 7, 8, 12, 40):
            for policy in POLICIES:
                lab = RecoveryLab(seed=budget, budget=budget)
                replay = RecoveryLab(seed=budget, budget=budget)
                while not lab.done:
                    a = lab.choose(policy)
                    self.assertEqual(a, lab.choose(policy))
                    self.assertIn(a, lab.public()["actions"])
                    self.assertEqual(lab.step(a), replay.step(a))
                s = lab.public()
                self.assertEqual(s["spent"], sum(r["cost"] for r in s["history"]))
                self.assertEqual(s["remaining"], budget - s["spent"])
                self.assertGreaterEqual(s["remaining"], 0)
                self.assertEqual(lab.evaluate(), replay.evaluate())
                self.assertEqual(s["history"][-1]["phase"] == "verify", budget >= 6)
                json.dumps([s, lab.evaluate()], allow_nan=False)
