"""CLI adapters for experiments that choose among local provider logins."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar

from . import codex
from .runtime import cli_binary

PROVIDERS = ("codex", "claude", "agy")
MODELS = {"codex": codex.MODEL, "claude": "claude-opus-5-6", "agy": "gemini-4-neon-low"}


_effort = ContextVar("cli_effort", default=None)


@contextmanager
def reasoning_effort(level):
    """Scope an experiment's CLI settings to its calls, including final submissions."""
    token = _effort.set(level)
    try:
        yield
    finally:
        _effort.reset(token)


class CLIBackend:
    def __init__(self, provider, json_schema):
        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported CLI provider: {provider}")
        self.provider = provider
        self.model = MODELS[provider]
        self.effort = _effort.get() or codex.EFFORT
        if provider == "agy" and _effort.get() == "high":
            self.model = "gemini-4-neon-high"
        self.schema = json_schema
        self.last_metadata = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        provider = self.provider
        context = f"Context JSON:\n{user_prompt}"
        if provider == "claude":
            prompt = (
                "IMPORTANT: Do NOT call any tools or read any files. "
                "Base your response strictly on the JSON context below and return ONLY the JSON object.\n\n"
                + context
            )
        else:
            noun = "decision" if provider == "agy" else "response"
            prompt = (
                f"{system_prompt}\n\n"
                "IMPORTANT: Do NOT call any tools, read any files, or run any shell commands. "
                f"Base your {noun} strictly on the JSON context below and return ONLY the JSON object.\n\n"
                + context
            )
        if provider == "codex":
            answer, self.last_metadata = codex.execute(prompt, self.schema, self.effort, timeout=110)
            return answer

        flags = [
            "--disable-slash-commands",
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--json-schema",
            json.dumps(self.schema, separators=(",", ":")),
        ]
        cmd = [cli_binary(provider), "-p", prompt, "--output-format", "json", *flags]
        env = None
        timeout = 110
        if provider == "claude":
            cmd.extend(["--system-prompt", system_prompt, "--tools", "", "--no-session-persistence"])
            env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        else:
            if self.effort == "high":
                timeout = 390
            cmd.extend(["--print-timeout", f"{timeout - 20}s"])
        with tempfile.TemporaryDirectory(prefix=f"materials_{provider}_") as cwd:
            done = subprocess.run(
                cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False
            )
        if done.returncode:
            raise RuntimeError(f"{provider} CLI failed (exit {done.returncode}): {done.stderr[-500:]}")
        lines = [line for line in done.stdout.splitlines() if line.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"{provider} CLI returned no JSON envelope")
        result = json.loads(lines[-1])
        if result.get("is_error") or result.get("status") not in (None, "SUCCESS"):
            raise RuntimeError(f"{provider} CLI reported an error")
        self.last_metadata = {"model": self.model, "effort": self.effort, "usage": result.get("usage")}
        value = result.get("structured_output")
        if value is None:
            value = result.get("response" if provider == "agy" else "result", "")
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
