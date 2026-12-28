"""End-to-end comparison, prompt isolation and deterministic replay, without network."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scientist.benchmark import arguments, run
from scientist.metrics import paired_difference, points
from scientist.planner import Planner, context, options

from common.llm import CLIBackend
from common.sdl import TASKS, new_lab


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "runs.jsonl"

    def execute(self, *flags):
        with redirect_stdout(io.StringIO()):
            return run(arguments(["--out", str(self.root), *flags]))

    def test_end_to_end_and_tamper_rejection(self):
        with patch.object(CLIBackend, "complete", side_effect=AssertionError):
            summary = self.execute("--seeds", "2")
            self.assertEqual(summary, self.execute("--replay"))
        self.assertEqual(len(summary["leaderboard"]), 3)
        self.assertEqual(set(summary["tasks"]), set(TASKS))
        for row in summary["leaderboard"]:
            self.assertAlmostEqual(row["total"], sum(row["scores"].values()) / 4)
            self.assertTrue(0 <= row["total"] <= 100)
            self.assertIsNone(row["vs_balanced"]["ci95"])
        lines = self.archive.read_text().splitlines()
        self.assertEqual(len(lines), 1 + 2 * (2 * 6 + 3 + 3 + 4))
        for index, key, change in (
            (0, "sources", {}),
            (1, "score", {}),
            (1, "actions", []),
            (2, "settings", {}),
        ):
            with self.subTest(key=key):
                modified = lines.copy()
                entry = json.loads(modified[index])
                entry[key] = change
                modified[index] = json.dumps(entry)
                self.archive.write_text("\n".join(modified))
                with self.assertRaises(ValueError):
                    self.execute("--replay")
        self.archive.write_text("\n".join(lines[:-1]))
        with self.assertRaises(ValueError):
            self.execute("--replay")

    def test_no_composite_for_partial_tasks(self):
        result = self.execute(
            "--seeds", "1", "--tasks", "design", "--cost140", "9", "--design-budget", "50"
        )
        self.assertEqual(result["leaderboard"], [])
        self.assertEqual(result["tasks"]["design"]["costs"]["140"], 9)
        self.assertTrue(all(r["confirmed"] == 5 for r in result["tasks"]["design"]["rows"]))

    def test_scoring_scale_and_pairing(self):
        self.assertEqual(points("design", {"best": 1, "peak": 2}), 50)
        self.assertEqual(points("causal", {"f1": 1, "null_rmse": 1, "rmse": 1}), 75)
        self.assertEqual(points("discovery", {"correct": False, "nrmse": 1}), 25)
        self.assertEqual(points("recovery", {"correct": True, "recovered": False}), 50)
        self.assertEqual(paired_difference([2] * 12), {"mean": 2.0, "ci95": [2, 2]})

    def test_prompt_contains_no_fitted_answers_or_hidden_truth(self):
        for task in TASKS:
            lab = new_lab(task, {})
            lab.step(lab.choose("random"))
            state = lab.public()
            choices = options(task, state)
            prompt = json.loads(context(task, state, choices, None))
            self.assertNotIn("suggested_choice", prompt)
            for key in ("truth", "score", "hypothesis", "weights", "edges", "seed"):
                self.assertNotIn(key, prompt["state"])
            if task == "design":
                self.assertEqual(len(prompt["state"]["history"]), 5)
                self.assertEqual(len(choices), 64 * 3 - 5)
                self.assertEqual(set(choices[0]), {"id", "temp"})
            if task == "discovery":
                names = [m["name"] for m in prompt["state"]["models"]]
                self.assertEqual(names, sorted(names))
                self.assertNotIn("probability", str(prompt))
            assisted = json.loads(context(task, state, choices, choices[0]))
            self.assertEqual(assisted["suggested_choice"], 1)

    def test_offline_planners_and_direct_answers(self):
        def fake(system, prompt):
            data = json.loads(prompt)
            self.assertNotIn("truth", data["state"])
            if "submission" in data:
                if "models" in data["state"]:
                    return json.dumps(
                        {"name": data["state"]["models"][0]["name"], "a": 0, "s": 1, "k": 0.5}
                    )
                return json.dumps({"edges": [], "effects": [0] * 7})
            return json.dumps({"choice": data.get("suggested_choice", 1)})

        with patch.object(CLIBackend, "complete", side_effect=fake) as provider:
            result = self.execute(
                "--providers",
                "codex",
                "--seeds",
                "1",
                "--design-budget",
                "50",
                "--discovery-budget",
                "1",
                "--recovery-budget",
                "6",
                "--causal-budget",
                "1",
            )
            self.assertGreater(provider.call_count, 4)
        self.assertEqual(len(result["leaderboard"]), 5)
        for task in ("causal", "discovery"):
            direct = [r for r in result["tasks"][task]["rows"] if "direct" in r]
            self.assertEqual(len(direct), 2)
            self.assertTrue(all(0 <= r["direct"]["points"] <= 100 for r in direct))
        with patch.object(CLIBackend, "complete", side_effect=AssertionError):
            self.assertEqual(result, self.execute("--replay"))

    def test_bad_choices_do_not_pollute_cache(self):
        planner = Planner("codex", self.root)
        state = new_lab("causal", {}).public()
        for answer in ("null", '{"choice":0}', '{"choice":true}', '{"choice":1,"choice":2}'):
            with (
                patch.object(planner.client, "complete", return_value=answer),
                self.assertRaises(ValueError),
            ):
                planner.select("causal", state)
        self.assertFalse(list(self.root.glob("*.json")))
        with patch.object(planner.client, "complete", return_value='{"choice":2}') as call:
            expected = planner.select("causal", state)
            self.assertEqual(expected, planner.select("causal", state))
            self.assertEqual(call.call_count, 1)

    def test_replay_binds_model_prompts_and_advice(self):
        args = ["--tasks", "causal", "--providers", "claude", "--causal-budget", "1"]
        self.assertEqual(arguments(args).seeds, 1)

        def fake(system, prompt):
            if "submission" in json.loads(prompt):
                return json.dumps({"edges": [], "effects": [0] * 7})
            return '{"choice":1}'

        with patch.object(CLIBackend, "complete", side_effect=fake):
            original = self.execute(*args)
        with patch.object(CLIBackend, "complete", side_effect=AssertionError):
            self.assertEqual(original, self.execute(*args))
        lines = self.archive.read_text().splitlines()
        for field in ("effort", "advice", "key", "answer_key"):
            rows = [json.loads(line) for line in lines]
            agent = next(row for row in rows[1:] if row["policy"] == "claude/llm")
            if field == "effort":
                rows[0]["providers"]["claude"][field] = "different"
            elif field == "answer_key":
                agent[field] = "corrupt"
            else:
                agent["requests"][0][field] = "corrupt"
            self.archive.write_text("\n".join(map(json.dumps, rows)))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.execute("--replay")
