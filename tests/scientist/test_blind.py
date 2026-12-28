"""Check blinded recovery prompts, effort isolation, paired archives and replay."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scientist.benchmark import arguments, run
from scientist.blind import blind_state
from common.llm import CLIBackend
from common.sdl import new_lab
from scientist.compare_recovery import compare, markdown


class BlindTests(unittest.TestCase):
    def test_whitelist_excludes_future_hints(self):
        state = new_lab("recovery", {"film": {}}).public()
        state["hint"] = "do not send"
        view = blind_state(state)
        self.assertEqual(set(view), {"history", "actions", "costs", "labels", "budget",
                                     "remaining", "spent", "film"})
        self.assertEqual(state["history"], view["history"])
        self.assertIn("model", state)
        self.assertNotIn("do not send", json.dumps(view))

    def test_paired_prompts_and_cache_keys(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            full, blind = root / "full", root / "blind"
            flags = ["--tasks", "recovery", "--film", "spin", "--providers", "agy",
                     "--seeds", "1", "--effort", "high"]
            requests = []

            def reply(client, system, prompt):
                self.assertEqual((client.model, client.effort), ("gemini-4-neon-high", "high"))
                data = json.loads(prompt)
                requests.append(data)
                index = data["choices"].index({"action": "fix_environment"})
                return json.dumps({"choice": index + 1})

            with patch.object(CLIBackend, "complete", reply):
                run(arguments(flags + ["--out", str(full)]))
                result = run(arguments(flags + ["--blind", "--out", str(blind)]))
            self.assertEqual(len(requests), 4)
            for i in range(2):
                a, b = requests[i], requests[i+2]
                self.assertEqual(a["choices"], b["choices"])
                self.assertEqual(a["state"]["history"], b["state"]["history"])
                self.assertIn("model", a["state"])
                for key in ("model", "bypassed_by_probe", "causes", "truth", "seed", "diagnosis"):
                    self.assertNotIn(json.dumps(key) + ':', json.dumps(b))
                self.assertEqual("suggested_choice" in b, bool(i))
                self.assertEqual(a.get("suggested_choice"), b.get("suggested_choice"))
            self.assertEqual(CLIBackend("agy", {}).effort, "low")
            with patch.object(CLIBackend, "complete", side_effect=AssertionError):
                self.assertEqual(result, run(arguments(["--replay", "--out", str(blind)])))
                comparison = compare(full, blind)
                self.assertEqual(len(comparison["pairs"]), 2)
                self.assertIn("Full", markdown(comparison))
                self.assertTrue(all(r["delta"] == 0 for r in comparison["rows"]))
                with self.assertRaises(ValueError):
                    compare(blind, blind)
                with self.assertRaises(ValueError):
                    run(arguments(["--replay", "--blind", "--out", str(full)]))
                archive = blind / "runs.jsonl"
                lines = archive.read_text().splitlines()
                record = json.loads(lines[-1])
                record["requests"][0]["key"] = "corrupt"
                lines[-1] = json.dumps(record)
                archive.write_text("\n".join(lines))
                with self.assertRaises(ValueError):
                    compare(full, blind)
