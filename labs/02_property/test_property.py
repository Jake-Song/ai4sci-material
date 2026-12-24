"""Offline tests. The last two additionally use the pinned files if already cached."""
import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ase import Atoms

import benchmark
import codex_predict as codex
from common import oc20
import predictors
from common import geometry, codex as client
import replay
import report


FRAME = """3
Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:tags:I:1:forces:R:3 energy=-23.125 pbc="T T T"
Cu 0.5 0 0 1 91 93 94
Cu 4 0 0 0 95 97 98
O 9 0 0 2 99 97 95
"""


def demo():
    return oc20.parse_frame(FRAME, "val_id", 4, "random56789,frame6789,-20.0")


class DataTests(unittest.TestCase):
    def test_reference_subtraction_and_geometry_allowlist(self):
        point = demo()
        self.assertEqual(point.target, -3.125)
        self.assertEqual(set(point.geometry.arrays), {"numbers", "tags", "positions"})
        self.assertFalse(point.geometry.info)
        self.assertIsNone(point.geometry.calc)
        self.assertEqual(geometry.structure(point.geometry)["atoms"][-1], ["O", 2, 9, 0, 0])
        features = geometry.describe(point.geometry)
        self.assertEqual(features["min_gap"], 1.5)  # across the periodic boundary
        self.assertEqual(features["contact_Cu"], 1)
        self.assertEqual(features["ads_O"], 1)
        self.assertEqual(features["surface_Cu"], 1)
        self.assertEqual(features["slab_Cu"], 2)

    def test_system_sampling_nested_and_blind_to_labels(self):
        refs = [str(i // 2) + ",frame1,0" for i in range(50)]
        small = oc20.select_rows(refs, 4, 12, "val_id")
        large = oc20.select_rows([r + "9" for r in refs], 24, 12, "val_id")
        self.assertEqual(small, large[:4])
        self.assertEqual({i // 2 for i in large}, set(range(1, 25)))
        with self.assertRaises(ValueError):
            oc20.select_rows(refs, 25, 12, "val_id")

    def test_disjoint_and_corrupt_file(self):
        row = demo()
        with self.assertRaisesRegex(ValueError, "system"):
            oc20.check_disjoint([row, replace(row, split="train_200K")])
        with self.assertRaisesRegex(ValueError, "geometry"):
            oc20.check_disjoint([row, replace(row, sid="different")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                oc20.asset(path, "https://invalid.example", oc20.WEIGHTS_SHA)

    def test_forest_and_gp_are_independent_of_unseen_query_columns(self):
        base = [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 5}]
        forecasts = predictors.supervised(base, [-1, 0, 1, 2], [{"a": 2}, {"a": 2, "never": 9}], 42)
        self.assertEqual(set(forecasts), {"gp", "rf"})
        for values in forecasts.values():
            self.assertAlmostEqual(values[0], values[1])
            self.assertTrue(np.isfinite(values).all())
        with self.assertRaises(ValueError):
            predictors.supervised([], [], base, 42)


class CodexTests(unittest.TestCase):
    def test_prompts_pair_without_labels_or_metadata(self):
        point = demo()
        query = {"structure": geometry.structure(point.geometry),
                 "features": geometry.describe(point.geometry),
                 "dft_eV": point.target, "sid": point.sid, "frame": point.frame}
        solo = codex.make_prompt([], [query], None)
        hybrid = codex.make_prompt([], [query], [-4.375])
        for value in ("random56789", "frame6789", "-3.125", "-20.0", "-23.125", "forces"):
            self.assertNotIn(value, solo + hybrid)
        self.assertNotIn("escn_eV", solo)
        a = json.loads(solo.removeprefix(codex.TASK))
        b = json.loads(hybrid.removeprefix(codex.TASK + codex.HYBRID))
        self.assertEqual(b["queries"]["q1"].pop("escn_eV"), -4.375)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            codex.make_prompt([], [query], [])

    def test_invalid_json_values_or_tool_use_never_score(self):
        for bad in ({}, {"q1": 1, "q2": 2}, {"q1": False}, {"q1": float("nan")},
                    {"q1": math.inf}, {"q1": "1.2"}):
            with self.assertRaises(ValueError):
                codex.validate(bad, ["q1"])
        self.assertEqual(codex.validate({"q2": 2, "q1": 1}, ["q1", "q2"]), [1, 2])
        for action in ("command_execution", "web_search", "mcp_tool_call", "file_change"):
            with self.assertRaisesRegex(RuntimeError, "Disallowed"):
                client.parse_events(json.dumps({"type": "item.started", "item": {"type": action}}))
        duplicate = json.dumps({"type": "item.completed", "item": {
            "type": "agent_message", "text": '{"q1":1,"q1":2}'}})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            client.decode(client.parse_events(duplicate + '\n{"type":"turn.completed"}')[0])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            client.parse_events('{"type":"turn.started"}')

    def test_fresh_isolated_invocations_and_cache_keys(self):
        event = {"type": "item.completed", "item": {"type": "agent_message", "text": '{"q1":0.25}'}}
        stdout = json.dumps(event) + '\n{"type":"turn.completed","usage":{"input_tokens":70}}'
        done = SimpleNamespace(returncode=0, stdout=stdout)
        with tempfile.TemporaryDirectory() as directory, patch.object(codex, "CACHE", Path(directory)), \
                patch.object(client.subprocess, "run", return_value=done) as cli:
            a = codex.run_batch("prompt A", 1, "version")
            self.assertEqual(codex.run_batch("prompt A", 1, "version"), a)
            self.assertEqual(codex.run_batch("prompt B", 1, "version")[0], [0.25])
            self.assertEqual(cli.call_count, 2)
            first, second = cli.call_args_list
            self.assertNotEqual(first.kwargs["cwd"], second.kwargs["cwd"])
            self.assertFalse(Path(first.kwargs["cwd"]).exists())
            self.assertEqual(first.kwargs["input"], "prompt A")
            for flag in ("--ephemeral", "--no-read-memories", "--no-subagents",
                         "--ignore-user-config", "disabled", "read-only"):
                self.assertIn(flag, first.args[0])
            self.assertNotIn("resume", first.args[0])
            _, meta = codex.run_batch("prompt A", 1, "version", effort="max")
            self.assertEqual(cli.call_count, 3)
            args = cli.call_args.args[0]
            self.assertEqual(args[args.index("--effort") + 1], "max")
            self.assertEqual(meta["effort"], "max")
            self.assertNotEqual(meta["request_sha256"], a[1]["request_sha256"])
            self.assertEqual(codex.run_batch("prompt A", 1, "version"), a)

    def test_target_changes_cannot_change_model_inputs(self):
        row = demo()
        calls = []

        def capture(examples, queries, hints, size):
            calls.append(copy.deepcopy((examples, queries, hints, size)))
            return {"codex": [0., 0.], "hybrid": hints}, []

        with patch.object(benchmark, "infer", side_effect=capture), \
                patch.object(benchmark, "escn_predictions", return_value=[1., 2.]), \
                patch.object(benchmark, "dataset") as data:
            for label in (1., 1000.):
                data.return_value = [], [replace(row, target=label), replace(row, split="val_ood_both")]
                result = benchmark.run(0, 1, 42, 1, True)
                self.assertEqual(set(result["rows"][0]["predictions"]), {"escn", "hybrid", "codex"})
        self.assertEqual(calls[0], calls[1])


class MetricsTests(unittest.TestCase):
    def test_known_deltas_and_group_scores(self):
        rows = [{"id": str(i), "dft_eV": y, "split": "val_id" if i < 2 else "val_ood_both",
                 "predictions": {"escn": y + 1, "hybrid": y, "codex": 0}}
                for i, y in enumerate([1., 2., 3., 4.])]
        data = {"rows": rows, "config": {"batch_size": 2, "seed": 1, "per_split": 2}}
        metrics = report.score(data)
        self.assertEqual(metrics["all"]["hybrid"]["delta_ci"], [-1., -1.])
        self.assertAlmostEqual(metrics["all"]["escn"]["spearman"], 1.)
        self.assertEqual(metrics["all"]["escn"]["bias"], 1.)
        self.assertEqual(metrics["val_id"]["codex"]["mae"], 1.5)
        self.assertAlmostEqual(metrics["val_ood_both"]["codex"]["rmse"], math.sqrt(12.5))
        self.assertIsNone(metrics["all"]["codex"]["spearman"])
        self.assertIsNone(metrics["val_id"]["hybrid"]["delta_ci"])
        rows[0]["predictions"].pop("hybrid")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            report.score(data)

    def test_recorded_pilot_all_arms_and_curve(self):
        data = json.loads(replay.PILOT.read_text())
        stats = report.score(data)
        self.assertEqual(set(stats["all"]), set(report.METHODS))
        self.assertEqual(stats["all"]["rf"]["n"], 64)
        self.assertAlmostEqual(stats["all"]["escn"]["mae"], 0.4641127532)
        self.assertAlmostEqual(stats["all"]["hybrid"]["mae"], 0.4624750346)
        self.assertEqual(len({c["request_sha256"] for c in data["calls"]}), 16)
        curves = report.curve_scores(data)
        for name in ("rf", "gp"):
            self.assertAlmostEqual(curves["32"]["all"][name], stats["all"][name]["mae"])
        self.assertEqual(len(curves), 5)
        data["learning_curve"]["8"]["gp"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.curve_scores(data)

    @unittest.skipUnless(all((oc20.CACHE / f"oc_05_{s}.tar").is_file() for s in oc20.SHARDS),
                         "no cached OC20 shards")
    def test_replay_verifies_all_request_hashes(self):
        original = json.loads(replay.PILOT.read_text())
        self.assertEqual(replay.compact(replay.restore(copy.deepcopy(original))), original)

    @unittest.skipUnless((oc20.CACHE / oc20.CHECKPOINT).is_file(), "no cached eSCN checkpoint")
    def test_real_checkpoint_repeatability(self):
        model = oc20.FrozenESCN(42)
        point = Atoms("CuCuO", positions=[[0, 0, 0], [2, 0, 0], [1, 0, 2]],
                      cell=[10., 10., 15.], tags=[0, 1, 2], pbc=True)
        value = model.predict(point)
        self.assertTrue(math.isfinite(value))
        self.assertAlmostEqual(value, model.predict(point))


if __name__ == "__main__":
    unittest.main()
