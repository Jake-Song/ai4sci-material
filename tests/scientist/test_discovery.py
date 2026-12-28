import json
import unittest

import numpy as np
from scientist.discovery import NOISE, POLICIES, DiscoveryLab, K, _catalog, _grid


class TestDiscovery(unittest.TestCase):
    def test_hypotheses_are_distinguishable_even_with_free_intercept_and_scale(self):
        for level in range(1, 6):
            grid = _grid(level)
            names, _, templates = _catalog(level, grid)
            self.assertEqual(len(set(names)), 4)
            # Perfect positive or negative correlation would allow two shapes to
            # describe exactly the same law after an affine change of scale.
            shapes = templates.reshape(-1, len(grid))
            corr = np.abs(np.corrcoef(shapes))
            np.fill_diagonal(corr, 0)
            self.assertLess(corr.max(), 0.99999)
            self.assertTrue(np.isfinite(corr).all())

    def test_marginal_likelihood_against_direct_observation_covariance(self):
        # Independent check in the observation space rather than the parameter space.
        lab = DiscoveryLab(3)
        lab.step(lab.choose("balanced"))
        view = lab.public()
        rows = view["observations"] + view["history"]
        ids = [r["id"] - 1 for r in rows]
        y = np.array([r["y"] for r in rows])
        names, _, template = _catalog(view["level"], _grid(view["level"]))
        likelihoods = []
        for family in template:
            evidence = 0
            for shape in family:
                means = shape[ids]
                cov = 0.3**2 + 0.2**2 * np.outer(means, means) + np.eye(len(ids)) * NOISE**2
                exponent = (y - means) @ np.linalg.solve(cov, y - means)
                evidence += np.exp(-0.5 * exponent) / np.sqrt(np.linalg.det(cov))
            likelihoods.append(evidence)
        for m in view["models"]:
            p = likelihoods[names.index(m["name"])] / sum(likelihoods)
            self.assertAlmostEqual(p, m["probability"], places=10)

    def test_no_peek_and_independent_state(self):
        lab = DiscoveryLab(4)
        before = lab.public()
        self.assertFalse({"test", "truth", "seed", "correct"} & before.keys())
        self.assertTrue(all("y" not in row for row in before["grid"]))
        suggestion = lab.choose("info")
        lab._truth = (3, 0)
        lab._params[:] = 0
        lab._values[:] = -100
        self.assertEqual(suggestion, lab.choose("info"))
        self.assertEqual(before, lab.public())
        before["models"][0]["probability"] = 0
        before["observations"].clear()
        before["actions"].clear()
        self.assertEqual(lab.public(), DiscoveryLab(4).public())

    def test_policy_order_does_not_change_a_measurement(self):
        lab1, lab2 = DiscoveryLab(9), DiscoveryLab(9)
        a, b = lab1.public()["actions"][:2]
        for action in (a, b):
            lab1.step(action)
        for action in (b, a):
            lab2.step(action)
        h1, h2 = lab1.public()["history"], lab2.public()["history"]
        self.assertEqual(h1[0]["y"], h2[1]["y"])
        self.assertEqual(h1[1]["y"], h2[0]["y"])

    def test_all_levels_and_policies(self):
        for seed in range(5):
            for policy in POLICIES:
                lab = DiscoveryLab(seed)
                state = lab.public()
                self.assertEqual(len(state["observations"]), 4)
                self.assertEqual(state["level"], seed + 1)
                while not lab.done:
                    prev = state["hypothesis"]
                    action = lab.choose(policy)
                    self.assertIn(action, state["actions"])
                    lab.step(action)
                    state = lab.public()
                    self.assertNotIn(action, state["actions"])
                    self.assertAlmostEqual(sum(m["probability"] for m in state["models"]), 1)
                    self.assertEqual(state["history"][-1]["before"], prev)
                    self.assertEqual(state["history"][-1]["after"], state["hypothesis"])
                score = lab.evaluate()
                self.assertEqual(state["spent"], 8)
                self.assertEqual(score["correct"], score["truth"] == state["hypothesis"])
                self.assertEqual(
                    score["revisions"], sum(r["before"] != r["after"] for r in state["history"])
                )
                key = lambda r: (r["x"], r["z"], r["branch"])
                self.assertTrue(set(map(key, state["grid"])).isdisjoint(map(key, score["test"])))
                truth = np.array([r["actual"] for r in score["test"]])
                pred = np.array([r["predicted"] for r in score["test"]])
                winner = state["models"][0]
                names, _, templates = _catalog(seed + 1, _grid(seed + 1, held_out=True))
                shape = templates[names.index(winner["name"]), K.tolist().index(winner["k"])]
                np.testing.assert_allclose(pred, winner["a"] + winner["s"] * shape)
                self.assertAlmostEqual(score["rmse"], np.sqrt(np.mean((truth - pred) ** 2)))
                self.assertAlmostEqual(score["nrmse"], score["rmse"] / truth.std())
                json.dumps((state, score), allow_nan=False)

    def test_validation_budget_and_close(self):
        for kwargs in (
            {"seed": -1},
            {"seed": 2**32},
            {"seed": True},
            {"budget": 0},
            {"budget": 41},
            {"budget": 1.5},
        ):
            with self.assertRaises(ValueError):
                DiscoveryLab(**kwargs)
        lab = DiscoveryLab()
        state = lab.public()
        observed = state["observations"][0]["id"]
        for action in (
            None,
            {"id": observed},
            {"id": 0},
            {"id": True},
            {"id": 78},
            {"id": 1.1},
            {"id": "1"},
            {"id": 1, "y": 0},
        ):
            with self.assertRaises(ValueError):
                lab.step(action)
        self.assertEqual(lab.public(), state)
        lab.step({"id": 1})
        with self.assertRaises(ValueError):
            lab.step({"id": 1})
        self.assertEqual(lab.evaluate(), lab.evaluate())
        self.assertTrue(lab.done)
        self.assertEqual(lab.public()["actions"], [])
        with self.assertRaises(ValueError):
            lab.choose("random")
        with self.assertRaises(ValueError):
            lab.step({"id": 2})

    def test_long_run_is_finite(self):
        lab = DiscoveryLab(4, budget=40)
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not lab.done:
                lab.step(lab.choose("info"))
        self.assertEqual(len(lab.public()["history"]), 40)
        json.dumps(lab.evaluate(), allow_nan=False)

    def test_separate_agent_hypothesis(self):
        for seed in range(5):
            lab = DiscoveryLab(seed, 1)
            lab.step(lab.choose("info"))
            winner = lab.public()["models"][0]
            answer = {k: winner[k] for k in ("name", "a", "s", "k")}
            with self.assertRaises(ValueError):
                lab.grade_submission(answer)
            result = lab.evaluate()
            grade = lab.grade_submission(answer)
            self.assertEqual(grade, {k: result[k] for k in grade})
            exact = {
                "name": result["truth"],
                "a": float(lab._params[0]),
                "s": float(lab._params[1]),
                "k": float(K[lab._truth[1]]),
            }
            self.assertEqual(lab.grade_submission(exact), {"correct": True, "rmse": 0, "nrmse": 0})
            for invalid in (
                None,
                {},
                winner,
                dict(answer, name="unknown"),
                dict(answer, k=0.31),
                dict(answer, a=False),
                dict(answer, s=float("inf")),
                dict(answer, s=float("nan")),
                dict(answer, a=1e300),
            ):
                with self.assertRaises(ValueError):
                    lab.grade_submission(invalid)
            self.assertEqual(lab.evaluate(), result)
