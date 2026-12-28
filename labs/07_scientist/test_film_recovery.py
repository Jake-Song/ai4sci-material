"""Integration checks for film-v2 recovery, including blinded action replay."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path

from benchmark import arguments, run
from common.sdl import new_lab, simulate
from planner import context

mod = import_module("labs.07_scientist.film_recovery")


class FilmTests(unittest.TestCase):
    def test_upstream_faults_and_healthy_equivalence(self):
        for method in ("drop", "spin"):
            p = mod.film_lab.Process(method, seed=123)
            healthy = mod._fabricate(p, 46)
            recipe, ref = mod._recipes(method)[45]
            source = mod.film_lab.simulate(recipe, ref, 46, p, version="film-v2")
            self.assertEqual(healthy["hours"], source["age"]["hours"])
            self.assertEqual(healthy, mod._fabricate(p, 46, "sensor", 20))
            for cause, field in (("phase", "uniformity"), ("dispenser", "deviation"),
                                 ("reagent", "conversion"), ("environment", "conversion")):
                bad = mod._fabricate(p, 46, cause, 20)
                self.assertNotEqual(bad[field], healthy[field])
                self.assertLess(bad["hours"], healthy["hours"])
                if cause == "dispenser":
                    self.assertGreater(bad["cv"], healthy["cv"])
                    self.assertLess(bad["conversion"], healthy["conversion"])
                if field == "conversion":
                    self.assertEqual(bad["mean_nm"], healthy["mean_nm"])
                    self.assertEqual(bad["uniformity"], healthy["uniformity"])

    def test_bypass_is_temporary_and_sensor_only_changes_reading(self):
        lab = new_lab("recovery", {"film": {}})
        for cause, probe in (("phase", "control"), ("reagent", "fresh"),
                             ("dispenser", "manual"), ("environment", "shift")):
            self.assertEqual(lab._read(probe, "diagnostic", cause),
                             lab._read(probe, "diagnostic", None))
            self.assertNotEqual(lab._read("repeat", "diagnostic", cause),
                                lab._read("repeat", "diagnostic", None))
        a = lab._read("repeat", "diagnostic", "sensor")
        b = lab._read("repeat", "diagnostic", None)
        for k in ("hours", "quality"):
            self.assertGreater(a.pop(k), b.pop(k))
        self.assertEqual(a, b)
        self.assertEqual(set(lab._read("standard", "diagnostic", "sensor")), {"quality"})

    def test_blinding_repair_and_verification(self):
        seen = set()
        for seed in range(25):
            settings = {"seed": seed, "film": {"id": 1, "method": "drop"}}
            lab = new_lab("recovery", settings)
            twin = new_lab("recovery", settings)
            seen.add(lab._truth)
            self.assertEqual(lab.control_id, 2)
            state = lab.public()
            prompt = json.loads(context("recovery", state, state["actions"], None))
            for field in ("truth", "magnitude", "seed", "score"):
                self.assertNotIn(field, prompt["state"])
            twin._truth = next(c for c in mod.CAUSES if c != lab._truth)
            twin._magnitude = 22
            self.assertEqual(lab.choose("info"), twin.choose("info"))
            for env in (lab, twin):
                env.step({"action": "fix_" + lab._truth})
                self.assertFalse(env.done)
            self.assertEqual(lab.public(), twin.public())
            with self.assertRaises(ValueError):
                lab.step({"action": "fix_reagent"})
            result = lab.step({"action": "verify"})
            self.assertEqual(len(result["samples"]), 3)
            self.assertEqual(len({s["hours"] for s in result["samples"]}), 3)
            self.assertEqual(lab.evaluate()["recovered"], lab.evaluate()["rms"] <= 8)
            twin.step({"action": "verify"})
            self.assertFalse(twin.evaluate()["recovered"])
        self.assertEqual(seen, set(mod.CAUSES))

    def test_settings_replay_and_budget(self):
        for invalid in (None, [], {"id": True}, {"id": 65}, {"method": "x"},
                        {"seed": 0}, {"cause": "sensor"}, {"temperature": 69}):
            with self.assertRaises(ValueError):
                simulate("recovery", {"film": invalid})
        for budget in (1, 4, 6, 7, 12, 40):
            for policy in ("random", "random_probe", "balanced", "info"):
                cfg = dict(film={"method": "spin", "id": 64, "temperature": 122}, budget=budget)
                result = simulate("recovery", dict(cfg, command="run", policy=policy))
                self.assertEqual(result, simulate("recovery", dict(cfg, actions=result["actions"])))
                self.assertLessEqual(result["state"]["spent"], budget)
                self.assertEqual(result["score"]["rms"] is not None, budget >= 6)
                json.dumps(result, allow_nan=False)

    def test_cli_replay(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            flags = ["--out", folder, "--tasks", "recovery", "--film", "spin",
                     "--film-id", "46", "--seeds", "2"]
            summary = run(arguments(flags))
            self.assertEqual(summary, run(arguments(flags + ["--replay"])))
            self.assertIn("labs/01_real_sdl/process_lab.py", summary["sources"])
            self.assertIn("labs/01_real_sdl/data/spin.csv", summary["sources"])
            path = Path(folder) / "runs.jsonl"
            lines = path.read_text().splitlines()
            record = json.loads(lines[1])
            record["history"][0]["samples"][0]["hours"] += 1
            lines[1] = json.dumps(record)
            path.write_text("\n".join(lines))
            with self.assertRaises(ValueError):
                run(arguments(flags + ["--replay"]))
