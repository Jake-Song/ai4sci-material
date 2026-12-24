import argparse
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import benchmark
import compare
import replay
from common.llm import PROVIDERS


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pool, cls.y = replay.load("drop")

    def test_data(self):
        spin, spin_y = replay.load("spin")
        self.assertEqual(self.pool.temps, (100, 140))
        self.assertEqual(spin.temps, (140,))
        np.testing.assert_array_equal(spin.recipe, self.pool.recipe)
        self.assertEqual(len(np.unique(spin.recipe, axis=0)), 64)
        self.assertEqual(self.y.argmax()+1, 49)
        self.assertEqual(spin_y.argmax()+1, 46)
        self.assertAlmostEqual(float(self.y.max()), 2786.39827778)
        self.assertAlmostEqual(np.corrcoef(self.y, self.pool.hot[:, 0])[0, 1], 0.33691371)

    def test_atomic_validation(self):
        lab = replay.ReplayLab(self.y)
        lab.observe([0, 1, 2, 3])
        for bad in ([4], [4, 5, 6, 6], [4, 5, -1, 7], [4, 5, 6, 64], [4, 5, 6, 0]):
            with self.assertRaises(ValueError):
                lab.observe(bad)
            self.assertEqual(len(lab.seen), 4)
        lab.observe([4, 5, 6, 7])
        lab.observe([8, 9, 10, 11])
        with self.assertRaises(ValueError):
            lab.observe([12, 13, 14, 15])

    def test_budget_and_ranking(self):
        starts = []
        for strategy in replay.BASELINES:
            result = replay.campaign(self.pool, self.y, strategy, 8)
            starts.append(result["rounds"][0]["ids"])
            ids = [i for step in result["rounds"] for i in step["ids"]]
            self.assertEqual(len(set(ids)), 12)
            self.assertEqual(result["recommended"], sorted(ids, key=lambda i: -self.y[i-1])[:3])
            self.assertEqual(result["hit"], bool({49, 1, 8}.intersection(ids)))
            self.assertAlmostEqual(result["regret"], self.y.max() - self.y[result["recommended"][0]-1])
        self.assertTrue(all(x == starts[0] for x in starts))

    def test_hidden_labels_cannot_change_picks(self):
        for policy in ("bo", "mf_bo"):
            result = replay.campaign(self.pool, self.y, policy, 5)
            unseen = set(range(64)) - {i-1 for step in result["rounds"] for i in step["ids"]}
            changed = self.y.copy()
            changed[list(unseen)] = 99999
            other = replay.campaign(self.pool, changed, policy, 5)
            self.assertEqual(result["rounds"], other["rounds"])
            self.assertFalse(other["hit"])

    def test_blind_model(self):
        backend = Mock(provider="codex", last_metadata={})
        backend.complete.return_value = '{"ids":[5,6,7,8]}'
        seen = {i: 100.0 for i in range(4)}
        batch, calls = replay.request_batch(backend, self.pool, seen, list(range(64)), None, True)
        self.assertEqual(batch, [4, 5, 6, 7])
        self.assertEqual(len(calls), 1)
        prompt = json.loads(backend.complete.call_args.args[1])["task"]
        self.assertNotIn("Cs", prompt)
        self.assertNotIn("2786", prompt)
        self.assertEqual(prompt.count("?"), 60)
        self.assertNotIn("EI_rank", prompt)

    def test_invalid_choices_never_become_measurements(self):
        backend = Mock(provider="claude", last_metadata={})
        seen = {i: 100.0 for i in range(4)}
        backend.complete.side_effect = ["bad", '{"ids":[1,6,7,8]}', '{"ids":[5,5,7,8]}']
        with self.assertRaises(ValueError):
            replay.request_batch(backend, self.pool, seen, list(range(64)), None, False)
        self.assertEqual(backend.complete.call_count, 3)
        self.assertEqual(len(seen), 4)

    def test_cli_campaign_and_aliases(self):
        backend = Mock(provider="agy", last_metadata={})

        def choose(system, context):
            prompt = json.loads(context)["task"]
            self.assertIn("EI_rank", prompt)
            candidates = [int(line.split()[0]) for line in prompt.splitlines() if "?" in line]
            return json.dumps({"ids": candidates[:4]})

        backend.complete.side_effect = choose
        result = replay.campaign(self.pool, self.y, "llm_bo", 4, backend)
        self.assertEqual(backend.complete.call_count, 2)
        first = replay.campaign(self.pool, self.y, "random", 4)["rounds"][0]["ids"]
        self.assertEqual(result["rounds"][0]["ids"], first)
        aliases = np.random.default_rng([4, 1]).permutation(64) + 1
        chosen = [i for i in aliases if i not in first][:8]
        self.assertEqual([i for r in result["rounds"][1:] for i in r["ids"]], chosen)
        self.assertEqual(result["rounds"][1]["calls"][0]["backend"], "agy")

    def test_cli_providers_only(self):
        for provider in ("codex", "claude", "agy"):
            backend = replay.cli_backend(provider)
            self.assertEqual(backend.provider, provider)
            self.assertEqual(backend.schema, replay.SELECTION_SCHEMA)
        with self.assertRaises(ValueError):
            replay.cli_backend("local")
        with self.assertRaises(ValueError):
            replay.campaign(self.pool, self.y, "llm", 0)

    @patch("benchmark.print")
    def test_provider_results_and_resume(self, _print):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=Path(tmp), resume=True, only_llm=True,
                                      seeds=256, llm_seeds=1, providers=list(PROVIDERS),
                                      mix_minutes=10, volume=60, rpm=3000, temperature=110, minutes=20)

            def backend(provider):
                return Mock(provider=provider, model=f"{provider}-test", effort="low")

            with patch.object(benchmark, "cli_backend", side_effect=backend), \
                    patch.object(benchmark, "campaign", side_effect=lambda p, y, s, i, b, process: dict(seed=i, strategy=s)) as run:
                benchmark.run(args)
                self.assertEqual(run.call_count, 24)
                run.reset_mock()
                benchmark.run(args)
                run.assert_not_called()
                path = args.out / "simulated" / "codex" / "drop_llm.jsonl"
                row = json.loads(path.read_text())
                self.assertEqual(row["provider"], "codex")
                for key in ("provider", "model", "effort", "seed", "csv_sha256"):
                    with self.subTest(key=key):
                        path.write_text(json.dumps({**row, key: "mismatch"}))
                        with self.assertRaisesRegex(ValueError, "Incompatible"):
                            benchmark.run(args)
                run.assert_not_called()

    @patch("benchmark.print")
    def test_compare_matches_only_shared_seeds(self, _print):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=Path(tmp), resume=True, only_llm=False,
                                      seeds=2, llm_seeds=1, providers=list(PROVIDERS),
                                      mix_minutes=10, volume=60, rpm=3000, temperature=110, minutes=20)
            backend = Mock(provider="codex", model="test", effort="low", last_metadata={})

            def choose(system, context):
                table = json.loads(context)["task"]
                ids = [int(line.split()[0]) for line in table.splitlines() if "?" in line]
                return json.dumps({"ids": ids[:4]})

            backend.complete.side_effect = choose
            with patch.object(benchmark, "cli_backend", return_value=backend):
                benchmark.run(args)
            groups = compare.matched_rows(args.out / "simulated", "drop", args.providers)
            self.assertEqual(len(groups), 16)
            view = compare.dashboard_data(args.out / "simulated")
            self.assertEqual(view["count"], 1)
            self.assertEqual(view["simulator"], "film-v1")
            for dataset in view["datasets"].values():
                ranking = dataset["rankings"][0]
                for run in dataset["runs"]:
                    self.assertAlmostEqual(run["best"] + run["regret"], ranking["peak"])
                    self.assertEqual(run["hit"], bool(set(run["recommended"]) & set(ranking["top"])))
                    self.assertEqual([len(step["process"]) for step in run["rounds"]], [4, 4, 4])
            self.assertEqual(len(view["datasets"]["drop"]["runs"]), 16)
            self.assertNotIn("calls", json.dumps(view))
            self.assertNotIn("response", json.dumps(view))
            self.assertTrue(all(len(rows) == 1 for rows in groups.values()))
            row = groups["codex", "llm"][0]
            path = args.out / "simulated" / "codex/drop_llm.jsonl"
            legacy = dict(row)
            legacy.pop("simulator")
            path.write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, "Expected film"):
                compare.matched_rows(args.out / "simulated", "drop", args.providers)
            row["rounds"][0]["ids"].reverse()
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Initial observations differ"):
                compare.matched_rows(args.out / "simulated", "drop", args.providers)
