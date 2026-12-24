"""Isolated, structured Codex CLI requests. Option order is part of archived identities."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .artifacts import write_json
from .runtime import cli_binary

MODEL = "gpt-6.3-astra"
EFFORT = "low"
OPTIONS = [
    "--ephemeral",
    "--no-read-memories",
    "--ignore-user-config",
    "--web-search",
    "disabled",
    "--no-subagents",
    "--sandbox",
    "read-only",
    "--skip-git-repo-check",
    "--json",
]


def _unique(pairs: list[tuple]) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate prediction key")
    return dict(pairs)


def parse_events(stdout: str) -> tuple[str, dict]:
    answer, usage = None, None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["type"].startswith("item."):
            item = event["item"]
            if item["type"] not in {"agent_message", "reasoning"}:
                raise RuntimeError(f"Disallowed Codex activity: {item['type']}")
            if event["type"] == "item.completed" and item["type"] == "agent_message":
                answer = item["text"]
        elif event["type"] == "turn.completed":
            usage = event.get("usage", {})
        elif event["type"] in {"turn.failed", "error"}:
            raise RuntimeError(f"Codex inference failed: {str(event.get('message', ''))[:220]}")
    if not answer or usage is None:
        raise RuntimeError("Incomplete Codex turn")
    return answer, usage


def options(effort: str) -> list[str]:
    return ["--model", MODEL, "--effort", effort, *OPTIONS]


def version() -> str:
    return subprocess.check_output([cli_binary("codex"), "--version"], text=True).strip()


def execute(prompt: str, schema: dict, effort: str, *, timeout: int | None = None) -> tuple[str, dict]:
    """Send only the prompt on stdin. Callers decide how to validate or retry the answer."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="materials_codex_") as temp:
        spec = Path(temp) / "schema.json"
        spec.write_text(json.dumps(schema))
        cmd = [
            cli_binary("codex"),
            "exec",
            *options(effort),
            "-C",
            temp,
            "--output-schema",
            str(spec),
            "-",
        ]
        done = subprocess.run(
            cmd,
            cwd=temp,
            input=prompt,
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout or (1800 if effort == "max" else 300),
        )
        if done.returncode:
            errors = [line for line in done.stdout.splitlines() if '"error"' in line]
            detail = (errors or done.stderr.splitlines() or ["no diagnostic"])[-1]
            raise RuntimeError(f"Codex exit {done.returncode}: {detail[:300]}")
        text, usage = parse_events(done.stdout)
    return text, {
        "model": MODEL,
        "effort": effort,
        "usage": usage,
        "seconds": round(time.monotonic() - start, 3),
    }


def decode(text: str) -> dict:
    return json.loads(text, object_pairs_hook=_unique)


@dataclass(frozen=True)
class Request:
    """Bind the prompt, schema and CLI settings used for both inference and replay."""

    prompt: str
    schema: dict
    cli: str
    effort: str

    @property
    def key(self) -> str:
        spec = [self.cli, options(self.effort), self.schema, self.prompt]
        return hashlib.sha256(json.dumps(spec).encode()).hexdigest()

    def resolve(self, cache_root: Path, validate, *, archive=None):
        """Return the validated answer and raw record. An archive disables live inference."""
        key = self.key
        path = cache_root / "codex" / (key + ".json")
        fresh = False
        if archive is not None:
            record = archive[key]
        elif path.exists():
            record = decode(path.read_text())
            # Existing numeric OC20 caches predate the unified record format.
            if "predictions" in record:
                meta = record["meta"].copy()
                record = {"key": meta.pop("request_sha256"), "answer": record["predictions"], **meta}
        else:
            text, meta = execute(self.prompt, self.schema, self.effort)
            record = {"key": key, "cli": self.cli, "answer": decode(text), **meta}
            fresh = True
        identity = record["key"], record["model"], record["effort"], record["cli"]
        if identity != (key, MODEL, self.effort, self.cli):
            raise ValueError("Codex request metadata mismatch")
        answer = validate(record["answer"], self.schema)
        if fresh:
            write_json(path, record)
        return answer, record
