import json
import unittest

import numpy as np
from scientist.causal import BATCH, OUTCOME, POLICIES, WARM, CausalLab, N, _fit, _sample


class TestCausal(unittest.TestCase):
    def test_initial_state_is_shared_and_detached(self):
        a = CausalLab(11)
        b = CausalLab(11)
        state = a.public()
        self.assertEqual(state, b.public())
        self.assertEqual(len(state["observations"]), WARM)
        self.assertNotEqual(state["observations"], CausalLab(12).public()["observations"])
        self.assertFalse({"truth", "effects", "seed", "curve", "f1"} & state.keys())
        state["observations"][0][0] = -999
        state["actions"].clear()
        state["edges"].clear()
        state["weights"][0][4] = 999
        self.assertEqual(a.public(), b.public())
        self.assertNotEqual(b.evaluate()["truth"], CausalLab(12).evaluate()["truth"])

    def test_surgery_and_downstream_propagation(self):
        # 0 → 4 → 7 and 0 → 7. Clamping node 4 breaks only the first edge.
        w = np.zeros((N, N))
        w[0, 4], w[4, 7], w[0, 7] = 3, -0.5, 1
        noise = np.zeros(N)
        noise[0] = 1
        x = _sample(w, noise, np.random.default_rng(5), 6, (4, 2))
        np.testing.assert_allclose(x[:, 4], 2)
        np.testing.assert_allclose(x[:, 7], x[:, 0] - 1)
        self.assertEqual(w[0, 4], 3)

    def test_repeat_noise_is_matched_by_action(self):
        a, b = CausalLab(37), CausalLab(37)
        x = {"node": 2, "value": -2}
        y = {"node": 6, "value": 2}
        for action in (x, y, x):
            a.step(action)
        for action in (y, x, x):
            b.step(action)
        a1, a2, a3 = a.public()["history"]
        b1, b2, b3 = b.public()["history"]
        self.assertEqual(a1["samples"], b2["samples"])
        self.assertEqual(a2["samples"], b1["samples"])
        self.assertEqual(a3["samples"], b3["samples"])
        self.assertNotEqual(a1["samples"], a3["samples"])

    def test_public_samples_suffice_for_inference(self):
        lab = CausalLab(6)
        for _ in range(7):
            lab.step(lab.choose("info"))
        state = lab.public()
        x = np.array(state["observations"])
        grams = np.tile(x.T @ x, (N, 1, 1))
        counts = np.full(N, WARM)
        for row in state["history"]:
            x = np.array(row["samples"])
            self.assertEqual(x.shape, (BATCH, N))
            np.testing.assert_allclose(x[:, row["node"]], row["value"])
            for j in range(N):
                if j != row["node"]:
                    grams[j] += x.T @ x
                    counts[j] += BATCH
        np.testing.assert_allclose(_fit(grams, counts)[0], state["weights"])
        choice = lab.choose("info")
        lab._truth.fill(0)
        lab._noise_sd.fill(10)
        self.assertEqual(choice, lab.choose("info"))
        self.assertEqual(state, lab.public())

    def test_graph_metrics_and_held_out_effects(self):
        for policy in POLICIES:
            lab = CausalLab(0)
            edges = set(map(tuple, lab.public()["edges"]))
            while not lab.done:
                action = lab.choose(policy)
                self.assertIn(action, lab.public()["actions"])
                lab.step(action)
                row = lab.public()["history"][-1]
                edges.update(map(tuple, row["added"]))
                edges.difference_update(map(tuple, row["removed"]))
                self.assertEqual(edges, set(map(tuple, lab.public()["edges"])))
            score = lab.evaluate()
            truth = set(map(tuple, score["truth"]))
            for graph in (truth, edges):
                # Acyclic, no edges into inputs or out of the endpoint.
                adj = np.zeros((N, N))
                for i, j in graph:
                    self.assertTrue(i < OUTCOME and j >= 4)
                    adj[i, j] = 1
                self.assertFalse(np.linalg.matrix_power(adj, N).any())
                self.assertLessEqual(adj.sum(0).max(), 3)
            self.assertAlmostEqual(score["f1"], 2 * len(edges & truth) / (len(truth) + len(edges)))
            self.assertEqual(len(score["curve"]), 13)
            self.assertEqual(score["curve"][-1], score["f1"])
            self.assertEqual(
                score["first_hit"],
                next((i for i, f in enumerate(score["curve"]) if f >= 0.8), None),
            )
            self.assertEqual(len(score["effects"]), 14)
            errors = []
            for row in score["effects"]:
                self.assertEqual(abs(row["value"]), 1)
                for w, key in (
                    (lab._truth, "actual"),
                    (np.array(lab.public()["weights"]), "predicted"),
                ):
                    effect = _sample(
                        w, np.zeros(N), np.random.default_rng(0), 1, (row["node"], row["value"])
                    )
                    self.assertAlmostEqual(effect[0, OUTCOME], row[key])
                errors.append(row["predicted"] - row["actual"])
            self.assertAlmostEqual(score["rmse"], np.sqrt(np.mean(np.square(errors))))
            self.assertEqual(score, lab.evaluate())
            json.dumps((score, lab.public()), allow_nan=False)

    def test_invalid_actions_and_early_close(self):
        for kwargs in (
            {"seed": -1},
            {"seed": 2**32},
            {"seed": True},
            {"budget": 0},
            {"budget": 65},
            {"budget": 1.5},
        ):
            with self.assertRaises(ValueError):
                CausalLab(**kwargs)
        lab = CausalLab()
        state = lab.public()
        for action in (
            None,
            {},
            {"node": 7, "value": 2},
            {"node": 1, "value": 2, "price": 0},
            {"node": True, "value": 2},
            {"node": 0, "value": 1},
            {"node": -1, "value": 2},
        ):
            with self.assertRaises(ValueError):
                lab.step(action)
        self.assertEqual(state, lab.public())
        self.assertEqual(len(lab.evaluate()["curve"]), 1)
        self.assertTrue(lab.done)
        self.assertEqual(lab.public()["actions"], [])
        with self.assertRaises(ValueError):
            lab.step(state["actions"][0])
        with self.assertRaises(ValueError):
            lab.choose("random")

    def test_independent_graph_and_effect_answer(self):
        lab = CausalLab(4, 1)
        lab.step(lab.choose("info"))
        null_answer = {"edges": [], "effects": [0] * 7}
        with self.assertRaises(ValueError):
            lab.grade_submission(null_answer)
        score = lab.evaluate()
        actual = [r["actual"] for r in score["effects"] if r["value"] == 1]
        predicted = [r["predicted"] for r in score["effects"] if r["value"] == 1]
        grade = lab.grade_submission({"edges": lab.public()["edges"], "effects": predicted})
        self.assertEqual(grade, {k: score[k] for k in grade})
        best = lab.grade_submission({"edges": score["truth"], "effects": actual})
        self.assertEqual((best["f1"], best["rmse"]), (1, 0))
        self.assertEqual(lab.grade_submission(null_answer)["rmse"], score["null_rmse"])
        for invalid in (None, {"edges": []}, dict(null_answer, leak=0)):
            with self.assertRaises(ValueError):
                lab.grade_submission(invalid)
        for edges in (
            [[4, 5], [5, 4]],
            [[0, 4]] * 2,
            [[3, 2]],
            [[7, 5]],
            [[4, 4]],
            [[-1, 7]],
            [[0, 8]],
            [[False, 7]],
            [[0, 1, 4]],
            [[i, 4] for i in range(4)],
        ):
            with self.assertRaises(ValueError):
                lab.grade_submission(dict(null_answer, edges=edges))
        for effects in ([0] * 6, [True] * 7, [float("nan")] * 7, [float("inf")] * 7, [1e300] * 7):
            with self.assertRaises(ValueError):
                lab.grade_submission(dict(null_answer, effects=effects))
        self.assertEqual(score, lab.evaluate())
