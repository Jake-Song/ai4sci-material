"""Offline contracts shared across experiment entry points."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import codex, llm
from common.artifacts import write_json, write_report


class ProviderTests(unittest.TestCase):
    def test_isolated_providers_and_payloads(self):
        schema = {"type": "object"}
        answer = {"ids": [2, 4, 6, 8]}
        for provider in llm.PROVIDERS:
            with self.subTest(provider=provider):
                backend = llm.CLIBackend(provider, schema)
                if provider == "codex":
                    events = [
                        {
                            "type": "item.completed",
                            "item": {"type": "agent_message", "text": json.dumps(answer)},
                        },
                        {"type": "turn.completed", "usage": {"input_tokens": 4}},
                    ]
                else:
                    events = [{"structured_output": answer, "usage": {"input_tokens": 4}}]
                result = SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)))
                with (
                    patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sentinel"}),
                    patch("shutil.which", return_value=provider),
                    patch("subprocess.run", return_value=result) as cli,
                ):
                    reply = backend.complete("system", "query")
                self.assertEqual(json.loads(reply), answer)
                self.assertEqual(backend.last_metadata["usage"]["input_tokens"], 4)
                args = cli.call_args.args[0]
                kwargs = cli.call_args.kwargs
                self.assertFalse(Path(kwargs["cwd"]).exists())
                self.assertEqual(args[args.index("--model") + 1], backend.model)
                if provider == "codex":
                    self.assertIn("--no-read-memories", args)
                    self.assertIn("--no-subagents", args)
                    self.assertIn("query", kwargs["input"])
                else:
                    self.assertEqual(json.loads(args[args.index("--json-schema") + 1]), schema)
                    if provider == "claude":
                        self.assertNotIn("ANTHROPIC_API_KEY", kwargs["env"])
                        self.assertEqual(args[args.index("--tools") + 1], "")
                    else:
                        self.assertIn("--print-timeout", args)

    def test_cache_migration_and_identity(self):
        schema = {"required": ["q1"]}
        request = codex.Request("p", schema, "v", "low")
        key = request.key
        data = {
            "predictions": {"q1": 7},
            "meta": {"request_sha256": key, "model": codex.MODEL, "effort": "low", "cli": "v"},
        }
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(codex, "execute", side_effect=AssertionError),
        ):
            root = Path(t)
            path = root / "codex" / (key + ".json")
            write_json(path, data)

            def read():
                return request.resolve(root, lambda answer, schema: answer)[0]

            self.assertEqual(read(), data["predictions"])
            data["meta"]["effort"] = "max"
            write_json(path, data)
            with self.assertRaisesRegex(ValueError, "metadata"):
                read()

    def test_invalid_answer_does_not_enter_cache(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(codex, "execute", return_value=("{}", {"model": codex.MODEL, "effort": "max"})),
        ):

            def reject(answer, schema):
                raise ValueError("invalid answer")

            with self.assertRaisesRegex(ValueError, "invalid answer"):
                codex.Request("p", {}, "v", "max").resolve(Path(t), reject)
            self.assertFalse(list(Path(t).rglob("*.json")))

    def test_report_payload_and_navigation(self):
        with tempfile.TemporaryDirectory() as t:
            html = "<style>__LAYOUT__</style>__NAV__<script>const data=__STUDY__</script>"
            write_report(Path(t), html, {"text": "</script>한글"}, "/hypothesis")
            result = (Path(t) / "report.html").read_text()
            self.assertEqual(result.count("</script>"), 1)
            self.assertEqual(result.count('aria-current="page"'), 1)
            self.assertIn('href="/hypothesis" aria-current="page"', result)
            self.assertIn("한글", result)
