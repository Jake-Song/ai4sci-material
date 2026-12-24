"""Regression tests for the geometry transformations and archived inference. No CLI calls."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms

import codex_predict
import effort
from common import oc20
import spatial
import spatial_inputs as inputs
import spatial_pairs as pairs
from common.geometry import describe, structure
from replay import PILOT
from spatial_report import prediction_rows, score_group


def tiny():
    return Atoms("CuCuHO", tags=[1, 0, 2, 2], pbc=True,
                 cell=[[7, 0, 0], [1, 8, 0], [0.5, 1, 12]],
                 positions=[[.5, 1, 0], [3, 2, 1], [6.4, 1, .1], [6.7, .2, .3]])


class GeometryTests(unittest.TestCase):
    def test_mic_and_mapping_on_skewed_lattice(self):
        atoms = tiny()
        original = structure(atoms)
        distances = atoms.get_all_distances(mic=True)
        for name in inputs.RIGID:
            changed, order = inputs.transform(atoms, name, 42, 0)
            self.assertLess(inputs.verify_geometry(atoms, distances, changed, order), 1e-11)
            self.assertEqual(structure(atoms), original)
            if name == "rotate":
                np.testing.assert_allclose(changed.positions[0], [-1, .5, 0])
                np.testing.assert_allclose(changed.cell[1], [-8, 1, 0])
            if name == "shift":
                np.testing.assert_allclose(changed.positions, atoms.positions + inputs.SHIFT)
                self.assertEqual(changed.positions[2, 2], 2.1)
            if name == "shuffle":
                np.testing.assert_array_equal(order, inputs.transform(atoms, name, 42, 0)[1])
                np.testing.assert_array_equal(changed.positions, atoms.positions[order])

    def test_incorrect_geometry_rejected(self):
        atoms = tiny()
        changed = atoms.copy()
        changed.positions[-1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "distances"):
            inputs.verify_geometry(atoms, atoms.get_all_distances(mic=True), changed, np.arange(4))
        with self.assertRaises(ValueError):
            inputs.transform(atoms, "stretch", 42, 0)

    def test_composition_is_blind_to_geometry_for_queries_and_training(self):
        a = tiny()
        b = a.copy()
        b.positions[2] += 1.8
        def prompt(atom, name):
            query = {"features": describe(atom), "structure": structure(atom),
                     "dft_eV": 9012.34, "sid": "secret_id", "frame": "secret_frame"}
            example = {"dft_eV": -3.4, "features": query["features"]}
            return inputs.prompt_for([example], [query], name)
        for mode in inputs.CONDITIONS:
            body = prompt(a, mode)
            for forbidden in ("9012.34", "secret_", "escn_eV"):
                self.assertNotIn(forbidden, body)
        self.assertEqual(prompt(a, "composition"), prompt(b, "composition"))
        self.assertNotEqual(prompt(a, "summary"), prompt(b, "summary"))
        self.assertNotIn('"structure"', prompt(a, "summary"))
        doc = json.loads(prompt(a, "composition").removeprefix(inputs.COMPOSITION_TASK))
        expected = {"ads_H": 1, "ads_O": 1, "slab_Cu": 2}
        self.assertEqual(doc["examples"][0], {"features": expected, "dft_eV": -3.4})
        self.assertEqual(doc["queries"]["q1"], {"features": expected})

    def test_identical_prompt_repeats_in_independent_cache(self):
        self.assertNotEqual(spatial.STUDY_CACHE, codex_predict.CACHE)
        if not all((oc20.CACHE / f"oc_05_{s}.tar").is_file() for s in oc20.SHARDS):
            self.skipTest("no cached OC20 files")
        pilot, examples, views, errors = inputs.prepare()
        self.assertLess(max(errors.values()), 1e-9)
        record = json.loads(spatial.ARCHIVE.read_text())
        spatial.verify(record, pilot, examples, views)
        with patch.object(spatial, "run_batch") as invoke, \
                patch.object(spatial.client, "version", return_value=record["calls"][0]["cli"]):
            invoke.side_effect = RuntimeError("no CLI in tests")
            with self.assertRaisesRegex(RuntimeError, "no CLI"):
                spatial.run_codex(pilot, examples, views)
            self.assertEqual(invoke.call_args.kwargs["cache_root"], spatial.STUDY_CACHE)
        broken = copy.deepcopy(record)
        broken["calls"][0]["count"] -= 1
        with self.assertRaisesRegex(ValueError, "request"):
            spatial.verify(broken, pilot, examples, views)
        broken = copy.deepcopy(record)
        broken["codex"]["rotate"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            spatial.verify(broken, pilot, examples, views)


class PairTests(unittest.TestCase):
    def test_reversal_only_changes_coordinates(self):
        a, b = tiny(), tiny()
        b.positions[2] += 1.5
        self.assertGreater(pairs.separation(a, b), 0)
        forward, reverse = [json.loads(pairs.pair_prompt([(a, b)], rev)
                                       .removeprefix(pairs.PAIR_TASK))["q1"] for rev in (False, True)]
        self.assertEqual(set(forward), {"cell", "pbc", "atoms"})
        self.assertEqual(forward["cell"], reverse["cell"])
        for x, y in zip(forward["atoms"], reverse["atoms"], strict=True):
            self.assertEqual(x, [y[0], y[1], y[3], y[2]])
        b.set_tags([0, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, "Unmatched pair"):
            pairs.separation(a, b)

    def test_swap_relabels_predictions_once_and_counts_ties(self):
        a = oc20.Sample("val_id", 0, "a", "frame1", tiny(), 2.0)
        b = oc20.Sample("val_id", 1, "a", "frame2", tiny(), -1.0)
        record = {"forward": [1, 0], "reverse": [0, 0], "escn": [2., 0., 1., 1.]}
        rows = pairs.pair_rows([(a, b, 1.), (a, a, 0.)], record)
        self.assertEqual(rows[0]["reverse"], 1)
        score = pairs.pair_score(rows)
        self.assertEqual(score["both_correct"], 1)
        self.assertEqual(score["n"], 1)
        self.assertEqual(score["ties"], 1)
        self.assertEqual(score["median_gap_eV"], 3.)

    @unittest.skipUnless(all((oc20.CACHE / f"oc_05_{s}.tar").is_file() for s in oc20.SHARDS),
                         "no cached OC20 files")
    def test_positive_controls_are_matched_and_disjoint(self):
        pilot = json.loads(PILOT.read_text())
        selection = pairs.select_pairs()
        used = {r["sid"] for r in pilot["rows"] + pilot["training"]}
        self.assertEqual(len(selection), 32)
        for a, b, rms in selection:
            self.assertNotIn(a.sid, used)
            self.assertEqual(a.sid, b.sid)
            self.assertNotEqual(a.frame, b.frame)
            self.assertGreater(rms, 0.)
        record = json.loads(spatial.ARCHIVE.read_text())["pairs"]
        cli = pilot["calls"][0]["cli"]
        pairs.verify_pairs(record, selection, cli)
        tally = pairs.pair_score(pairs.pair_rows(selection, record))
        self.assertEqual([tally[k] for k in ("forward", "reverse", "both_correct", "same_choice",
                                             "escn_correct")], [28, 27, 25, 27, 32])
        record["reverse"][0] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            pairs.verify_pairs(record, selection, cli)


class SpatialReportTests(unittest.TestCase):
    @unittest.skipUnless(all((oc20.CACHE / f"oc_05_{s}.tar").is_file() for s in oc20.SHARDS),
                         "no cached OC20 files")
    def test_max_replay_preserves_baselines_and_repeated_inputs(self):
        pilot, examples, views, _ = inputs.prepare()
        study = json.loads(spatial.ARCHIVE.read_text())
        selection = pairs.select_pairs()
        jobs = list(effort.requests(pilot, study, examples, views, selection))
        answers = json.loads(effort.MAX_RECORD.read_text())
        p, s = effort.apply_answers(jobs, answers, pilot, study)
        self.assertEqual(s["escn"], study["escn"])
        self.assertEqual(s["pairs"]["escn"], study["pairs"]["escn"])
        for old, new in zip(pilot["rows"], p["rows"], strict=True):
            for method in ("escn", "rf", "gp"):
                self.assertEqual(old["predictions"][method], new["predictions"][method])
        initial = {c["start"]: c["request_sha256"] for c in p["calls"] if c["method"] == "codex"}
        repeat = {c["start"]: c["request_sha256"] for c in s["calls"] if c["condition"] == "repeat"}
        self.assertEqual(initial, repeat)
        result = effort.compare(pilot, study, p, s)
        self.assertEqual(result["usage"]["max"]["calls"], 80)
        self.assertAlmostEqual(result["max_minus_low_eV"]["codex"]["max"], 1.004940593)
        tally = pairs.pair_score(pairs.pair_rows(selection, s["pairs"]))
        self.assertEqual(tally["both_correct"], 32)
        answers[0]["meta"]["effort"] = "low"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            effort.apply_answers(jobs, answers, pilot, study)

    def test_repeated_forecasts_measure_noise_separately_from_target_error(self):
        pilot = json.loads(PILOT.read_text())
        record = json.loads(spatial.ARCHIVE.read_text())
        r = prediction_rows(pilot, record)
        scores = score_group(r, pilot["config"], "all")
        c = scores["codex"]
        self.assertEqual(scores["n"], 64)
        self.assertEqual(scores["escn"]["repeat"]["drift"], 0.)
        self.assertAlmostEqual(c["repeat"]["drift"], 0.38890625)
        self.assertAlmostEqual(c["shuffle"]["excess_drift"]["mean"], .16015625)
        self.assertAlmostEqual(c["shuffle"]["symmetric_excess"]["mean"], .102265625)
        self.assertGreater(c["shuffle"]["excess_drift"]["ci95"][0], 0.)
        self.assertLess(c["rotate"]["excess_drift"]["ci95"][0], 0.)
        self.assertAlmostEqual(scores["input"]["full_mae"], (c["original"]["mae"]+c["repeat"]["mae"])/2)
        for row in r:
            row["dft_eV"] += 50
        changed = score_group(r, pilot["config"], "all")
        self.assertNotEqual(changed["codex"]["shuffle"]["mae"], c["shuffle"]["mae"])
        self.assertEqual(changed["codex"]["shuffle"]["drift"], c["shuffle"]["drift"])


if __name__ == "__main__":
    unittest.main()
