"""Layer 3 — LLM Research Supervisor & Hybrid (GNN + Residual BO + LLM) SDL Agent.

Architecture:
- Layer 1 (GNN Prior): CompositionProcessGNN screens promising chemical basins at zero lab cost.
- Layer 2 (Residual BO): HeteroscedasticGP learns (y_lab - GNN_prior) + FeasibilityClassifier.
- Layer 3 (LLM Supervisor): Reads public ledger, GNN top regions, and Residual BO Top-K advisor
  candidates, then outputs a strict JSON experimental decision (hypothesis, rationale, risk,
  calibration timing, fidelity, or custom exploration recipe).
- Layer 4 (Hard Safety Gate): Every LLM decision is validated by `safety.py` before execution;
  unsafe proposals are rejected with structured violation feedback for bounded retries.

Supports live API backends (`openai`, `gemini`, `anthropic`) via Python stdlib `urllib.request`,
plus a transparent offline `mock` supervisor that exercises the identical prompt/JSON/safety-retry
protocol without requiring network credentials.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from lab import SYSTEMS
from planners import ResidualGNNBOPlanner, extract_debiased_dataset
from safety import DEFAULT_POLICY, validate_action
from schema import ACTION_COSTS, DEFAULT_BUDGET, Action, LabStatus, Recipe, public_schema

SYSTEM_PROMPT = """You are the scientific research supervisor of a Self-Driving Lab (SDL).
You receive:
1) Public lab SOP safety rules, costs, and live budget/inventory status
2) Public experiment ledger (never hidden ground truth)
3) Layer-1 GNN Prior insights (pre-trained on approximate theory; has Sim-to-Real bias)
4) Layer-2 Residual GP-BO Advisor Top-K recommendations (with predicted mean, std, P(feasible), cEI)

Decide the single best next action: either an experiment (fast or precise) or sensor calibration.
Remember:
- Sensor drift accumulates after 3 uncalibrated runs; calibrate periodically and before final precise checks.
- Avoid regions with low P(feasible) if recent runs failed.
- Use `fast` (cost 1) to explore/refine and `precise` (cost 4) to verify high-confidence optima.
- Strictly obey all safety rules and remaining budget/inventory.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "action": "experiment" | "calibrate",
  "choice_mode": "bo_candidate" | "gnn_candidate" | "custom_recipe" | "calibrate",
  "candidate_rank": 1,
  "fidelity": "fast" | "precise",
  "recipe": {"x_a": 0.4, "x_b": 0.3, "x_c": 0.3, "temperature": 350.0, "hold_time": 50.0},
  "hypothesis": "short falsifiable scientific hypothesis",
  "rationale": "why this choice beats alternatives given ledger, GNN prior, and BO advisor",
  "risk": "main risk of this decision"
}
For "calibrate", omit or set "recipe": null. For "bo_candidate"/"gnn_candidate", include both
"candidate_rank" (1-indexed) and the chosen "recipe" fields."""


HYPOTHESIS_SYSTEM_PROMPT = """You are the scientific hypothesis author for a Self-Driving Lab (SDL).
Layer 1 (GNN prior) and Layer 2 (Residual GP-BO) have selected the next laboratory action.
Given the public experiment ledger (no hidden ground truth), live lab status, the selected action,
and the surrogate statistics, write a clear, concise, falsifiable scientific explanation in Korean:
- hypothesis: what physical/experimental outcome is expected from this specific recipe or calibration
- rationale: why this choice makes sense compared to previous ledger outcomes and surrogate metrics
- risk: main experimental or modeling risk (noise, failure boundary, Sim-to-Real bias, drift, or cost)

Respond ONLY with a valid JSON object:
{"hypothesis": "...", "rationale": "...", "risk": "..."}"""

HYPOTHESIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["hypothesis", "rationale", "risk"],
    "properties": {
        "hypothesis": {"type": "string"},
        "rationale": {"type": "string"},
        "risk": {"type": "string"},
    },
}

DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "choice_mode",
        "candidate_rank",
        "fidelity",
        "recipe",
        "hypothesis",
        "rationale",
        "risk",
    ],
    "properties": {
        "action": {"type": "string", "enum": ["experiment", "calibrate"]},
        "choice_mode": {
            "type": "string",
            "enum": ["bo_candidate", "gnn_candidate", "custom_recipe", "calibrate"],
        },
        "candidate_rank": {"type": ["integer", "null"], "minimum": 1},
        "fidelity": {"type": ["string", "null"], "enum": ["fast", "precise", None]},
        "recipe": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "properties": {
                "x_a": {"type": "number"},
                "x_b": {"type": "number"},
                "x_c": {"type": "number"},
                "temperature": {"type": "number"},
                "hold_time": {"type": "number"},
            },
            "required": ["x_a", "x_b", "x_c", "temperature", "hold_time"],
        },
        "hypothesis": {"type": "string"},
        "rationale": {"type": "string"},
        "risk": {"type": "string"},
    },
}

CLI_MODEL_PRESETS: dict[str, dict[str, str]] = {
    "agy": {
        "bin": "agy",
        "model": "gemini-4-neon-low",
        "effort": "low",
        "label": "agy (Neon, low)",
    },
    "claude": {
        "bin": "claude",
        "model": "claude-opus-5-6",
        "effort": "low",
        "label": "claude (Opus 5.6, low)",
    },
    "codex": {
        "bin": "codex",
        "model": "gpt-6.3-astra",
        "effort": "low",
        "label": "codex (Astra 6.3, low)",
    },
}


def _resolve_cli_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (Path.home() / ".local" / "bin" / name,):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"CLI binary {name!r} not found in PATH or ~/.local/bin.")


class LLMBackend(Protocol):
    provider: str

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class AgyCLIBackend:
    """Runs Antigravity CLI (`agy -p`) in non-interactive mode without requiring an API key.

    Each decision executes inside an isolated empty temporary working directory so the agent
    can never inspect `lab.py` or hidden oracle fields in `ledger.jsonl`.
    """

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = "low",
        agy_bin: str = "agy",
        timeout_seconds: int = 90,
        use_json_schema: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> None:
        self.provider = "agy"
        self.effort = effort or CLI_MODEL_PRESETS["agy"]["effort"]
        if model is None and self.effort in ("low", "medium", "high", "xhigh"):
            self.model = f"gemini-4-neon-{self.effort}"
        else:
            self.model = model or CLI_MODEL_PRESETS["agy"]["model"]
        self.agy_bin = _resolve_cli_bin(agy_bin)
        self.timeout_seconds = int(timeout_seconds)
        self.use_json_schema = use_json_schema
        self.json_schema = DECISION_JSON_SCHEMA if json_schema is None else json_schema
        self.last_metadata: dict[str, Any] = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        prompt = (
            f"{system_prompt}\n\n"
            "IMPORTANT: Do NOT call any tools, read any files, or run any shell commands. "
            "Base your decision strictly on the JSON context below and return ONLY the JSON object.\n\n"
            f"Context JSON:\n{user_prompt}"
        )
        cmd = [
            self.agy_bin,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{self.timeout_seconds}s",
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if self.use_json_schema:
            cmd.extend(["--json-schema", json.dumps(self.json_schema, separators=(",", ":"))])

        with tempfile.TemporaryDirectory(prefix="sdl_agy_isolated_") as tmp_dir:
            done = subprocess.run(
                cmd,
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds + 20,
            )
        if done.returncode != 0:
            err = (done.stderr or done.stdout).strip()[-500:]
            raise RuntimeError(f"agy CLI failed (exit {done.returncode}): {err}")

        lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("agy CLI returned empty stdout")
        envelope = json.loads(lines[-1])
        if envelope.get("status") not in (None, "SUCCESS"):
            raise RuntimeError(f"agy CLI status={envelope.get('status')}: {envelope}")
        self.last_metadata = {
            "model": self.model,
            "effort": self.effort,
            "conversation_id": envelope.get("conversation_id"),
            "duration_seconds": envelope.get("duration_seconds"),
            "usage": envelope.get("usage"),
        }
        if "structured_output" in envelope and envelope["structured_output"] is not None:
            out = envelope["structured_output"]
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        resp = envelope.get("response", "")
        return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)


class ClaudeCLIBackend:
    """Runs Claude Code CLI (`claude -p`) non-interactively using subscription login (Opus 5.6, low).

    Strips `ANTHROPIC_API_KEY` from the subprocess environment so Claude Code uses the local
    subscription auth, disables all tools (`--tools ""`), and runs in an isolated empty temp dir.
    """

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = "low",
        claude_bin: str = "claude",
        timeout_seconds: int = 90,
        use_json_schema: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> None:
        self.provider = "claude"
        self.model = model or CLI_MODEL_PRESETS["claude"]["model"]
        self.effort = effort or CLI_MODEL_PRESETS["claude"]["effort"]
        self.claude_bin = _resolve_cli_bin(claude_bin)
        self.timeout_seconds = int(timeout_seconds)
        self.use_json_schema = use_json_schema
        self.json_schema = DECISION_JSON_SCHEMA if json_schema is None else json_schema
        self.last_metadata: dict[str, Any] = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        prompt = (
            "IMPORTANT: Do NOT call any tools or read any files. "
            "Base your response strictly on the JSON context below and return ONLY the JSON object.\n\n"
            f"Context JSON:\n{user_prompt}"
        )
        cmd = [
            self.claude_bin,
            "-p",
            prompt,
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--output-format",
            "json",
            "--system-prompt",
            system_prompt,
            "--tools",
            "",
            "--no-session-persistence",
            "--disable-slash-commands",
        ]
        if self.use_json_schema:
            cmd.extend(["--json-schema", json.dumps(self.json_schema, separators=(",", ":"))])

        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with tempfile.TemporaryDirectory(prefix="sdl_claude_isolated_") as tmp_dir:
            done = subprocess.run(
                cmd,
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds + 20,
            )
        if done.returncode != 0:
            err = (done.stderr or done.stdout).strip()[-500:]
            raise RuntimeError(f"claude CLI failed (exit {done.returncode}): {err}")

        lines = [line.strip() for line in done.stdout.splitlines() if line.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"claude CLI returned no JSON envelope: {done.stdout[:300]}")
        envelope = json.loads(lines[-1])
        if envelope.get("is_error"):
            raise RuntimeError(f"claude CLI error: {envelope.get('result')}")

        duration_ms = envelope.get("duration_ms")
        self.last_metadata = {
            "model": self.model,
            "effort": self.effort,
            "session_id": envelope.get("session_id"),
            "duration_seconds": round(float(duration_ms) / 1000.0, 3) if duration_ms is not None else None,
            "usage": envelope.get("usage"),
        }
        if "structured_output" in envelope and envelope["structured_output"] is not None:
            out = envelope["structured_output"]
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        resp = envelope.get("result", "")
        return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)


class CodexCLIBackend:
    """Runs Codex CLI (`codex exec`) non-interactively (Astra 6.3, low) in an isolated temp dir."""

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = "low",
        codex_bin: str = "codex",
        timeout_seconds: int = 90,
        use_json_schema: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> None:
        self.provider = "codex"
        self.model = model or CLI_MODEL_PRESETS["codex"]["model"]
        self.effort = effort or CLI_MODEL_PRESETS["codex"]["effort"]
        self.codex_bin = _resolve_cli_bin(codex_bin)
        self.timeout_seconds = int(timeout_seconds)
        self.use_json_schema = use_json_schema
        self.json_schema = DECISION_JSON_SCHEMA if json_schema is None else json_schema
        self.last_metadata: dict[str, Any] = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        import time

        prompt = (
            f"{system_prompt}\n\n"
            "IMPORTANT: Do NOT call any tools, read any files, or run any shell commands. "
            "Base your response strictly on the JSON context below and return ONLY the JSON object.\n\n"
            f"Context JSON:\n{user_prompt}"
        )
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="sdl_codex_isolated_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_file = tmp_path / "last_message.txt"
            cmd = [
                self.codex_bin,
                "exec",
                "--model",
                self.model,
                "--effort",
                self.effort,
                "--ephemeral",
                "--skip-git-repo-check",
                "--no-subagents",
                "--sandbox",
                "read-only",
                "--json",
                "-C",
                tmp_dir,
                "-o",
                str(out_file),
            ]
            if self.use_json_schema:
                schema_file = tmp_path / "schema.json"
                schema_file.write_text(json.dumps(self.json_schema), encoding="utf-8")
                cmd.extend(["--output-schema", str(schema_file)])
            cmd.append(prompt)

            done = subprocess.run(
                cmd,
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds + 20,
            )
            elapsed = round(time.perf_counter() - t0, 3)

            thread_id = None
            usage = None
            last_text = ""
            error_msg = None
            for line in done.stdout.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ev_type = ev.get("type")
                if ev_type == "thread.started":
                    thread_id = ev.get("thread_id")
                elif ev_type == "item.completed":
                    item = ev.get("item") or {}
                    if item.get("type") == "agent_message" and item.get("text"):
                        last_text = str(item["text"])
                elif ev_type == "turn.completed":
                    usage = ev.get("usage")
                elif ev_type in ("turn.failed", "error"):
                    err = ev.get("error")
                    error_msg = err.get("message") if isinstance(err, dict) else ev.get("message")

            if out_file.exists():
                file_text = out_file.read_text(encoding="utf-8").strip()
                if file_text:
                    last_text = file_text

        if done.returncode != 0 or error_msg:
            detail = error_msg or (done.stderr or done.stdout).strip()[-500:]
            raise RuntimeError(f"codex CLI failed (exit {done.returncode}): {detail}")
        if not last_text:
            raise RuntimeError("codex CLI returned empty message")

        self.last_metadata = {
            "model": self.model,
            "effort": self.effort,
            "thread_id": thread_id,
            "duration_seconds": elapsed,
            "usage": usage,
        }
        return last_text


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 45) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"LLM HTTP {err.code}: {detail}") from err


class OpenAICompatibleBackend:
    """Works with OpenAI, OpenRouter, vLLM, Ollama (/v1/chat/completions)."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None, base_url: str | None = None) -> None:
        self.provider = "openai"
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        if not self.api_key and "api.openai.com" in self.base_url:
            raise ValueError("OPENAI_API_KEY is required for OpenAI API.")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(f"{self.base_url}/chat/completions", payload, headers)
        return str(data["choices"][0]["message"]["content"])


class GeminiBackend:
    """Google Gemini REST API backend via stdlib urllib."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.provider = "gemini"
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini API.")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        data = _http_post_json(url, payload, {"Content-Type": "application/json"})
        return str(data["candidates"][0]["content"]["parts"][0]["text"])


class AnthropicBackend:
    """Anthropic Messages API backend via stdlib urllib."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None) -> None:
        self.provider = "anthropic"
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for Anthropic API.")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.2,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = _http_post_json("https://api.anthropic.com/v1/messages", payload, headers)
        return str(data["content"][0]["text"])


class MockSupervisorBackend:
    """Deterministic offline supervisor that parses the exact JSON context given to a live LLM.

    Transparently labeled as a mock supervisor so the full LLM prompt -> JSON -> safety-retry
    protocol can be benchmarked and unit-tested deterministically without network API keys.
    """

    def __init__(self, seed: int = 0) -> None:
        self.provider = "mock"
        self.seed = seed

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        ctx = json.loads(user_prompt)
        status = ctx["lab_status"]
        recent = ctx["recent_ledger"]
        bo_cands = ctx["bo_advisor_candidates"]
        gnn_cands = ctx["gnn_prior_candidates"]
        warmup_cand = ctx.get("warmup_suggestion")
        rem = float(status["budget_remaining"])
        runs_since_cal = int(status["runs_since_calibration"])
        est_drift = float(ctx.get("estimated_drift", 0.0))

        # 1) Drift / pre-verification calibration policy
        need_cal = (
            rem >= ACTION_COSTS["calibrate"] + 1.0 - 1e-9
            and (
                runs_since_cal >= 7
                or est_drift >= 0.085
                or (6.0 <= rem <= 7.5 and runs_since_cal >= 4)
            )
        )
        if need_cal:
            return json.dumps({
                "action": "calibrate",
                "choice_mode": "calibrate",
                "recipe": None,
                "hypothesis": "Reset accumulated sensor drift before it creates false optima",
                "rationale": f"runs_since_calibration={runs_since_cal}, est_drift={est_drift:.3f}",
                "risk": "Consumes 2 cost units without sampling a new recipe",
            })

        # 2) Final precise confirmation when budget is down to its final exploitation slot
        final_confirm = ctx.get("final_confirm_candidate")
        if final_confirm is not None and 4.0 <= rem <= 5.5:
            return json.dumps({
                "action": "experiment",
                "choice_mode": "bo_candidate",
                "candidate_rank": 1,
                "fidelity": "precise",
                "recipe": final_confirm["recipe"],
                "hypothesis": "Confirm top Residual GNN+GP optimum with low-noise precise measurement",
                "rationale": (
                    f"Final verification: pred={final_confirm['pred_mean']:.3f}±{final_confirm['pred_std']:.3f}, "
                    f"gnn={final_confirm['gnn_prior']:.3f}, P(feas)={final_confirm['p_feasible']:.2f}"
                ),
                "risk": "Uses final 4-cost precise slot",
            })

        # 3) Warmup phase: combine space-filling coverage and GNN-screened basins
        if not bo_cands:
            if warmup_cand is not None:
                return json.dumps({
                    "action": "experiment",
                    "choice_mode": "gnn_candidate" if warmup_cand["source"] == "gnn" else "custom_recipe",
                    "candidate_rank": 1,
                    "fidelity": "fast",
                    "recipe": warmup_cand["recipe"],
                    "hypothesis": warmup_cand["hypothesis"],
                    "rationale": warmup_cand["rationale"],
                    "risk": "Early warmup before Residual GP activates",
                })
            if gnn_cands:
                return json.dumps({
                    "action": "experiment",
                    "choice_mode": "gnn_candidate",
                    "candidate_rank": 1,
                    "fidelity": "fast",
                    "recipe": gnn_cands[0]["recipe"],
                    "hypothesis": "Probe top GNN-predicted chemical basin",
                    "rationale": f"gnn_prior={gnn_cands[0]['gnn_prior']:.3f}",
                    "risk": "GNN prior may have Sim-to-Real bias",
                })
            # Fallback safe central point if warmup returned no candidate and no BO data yet
            return json.dumps({
                "action": "experiment",
                "choice_mode": "custom_recipe",
                "fidelity": "fast",
                "recipe": {"x_a": 0.34, "x_b": 0.33, "x_c": 0.33, "temperature": 340.0, "hold_time": 50.0},
                "hypothesis": "Central safe probe to bootstrap surrogate model",
                "rationale": "Fallback when warmup and GNN pools are exhausted",
                "risk": "Generic probe",
            })

        # 4) Failure-streak awareness: if the last 2 experiments failed, pivot to safer P(feasible)
        recent_exps = [r for r in recent if r["action_kind"] == "experiment"][-2:]
        fail_streak = len(recent_exps) == 2 and all(r["status"] != "OK" for r in recent_exps)
        if fail_streak and len(bo_cands) > 1:
            picked_idx = int(np.argmax([c["p_feasible"] * (0.5 + c["pred_mean"]) for c in bo_cands]))
            strategy_note = "Recent 2-run failure streak detected; pivoting to higher P(feasible) BO candidate"
        else:
            picked_idx = 0
            strategy_note = "Selected top Residual GNN+BO cEI candidate"

        chosen = bo_cands[picked_idx]
        precise_done = int(ctx.get("precise_experiments_done", 0))
        use_precise = (
            rem >= 10.0
            and runs_since_cal <= 3
            and chosen["pred_mean"] >= chosen["best_pred"] + 0.025
            and chosen["p_feasible"] >= 0.88
            and int(status["total_experiments"]) >= 12
            and precise_done < 2
        )
        fidelity = "precise" if use_precise else "fast"
        return json.dumps({
            "action": "experiment",
            "choice_mode": "bo_candidate",
            "candidate_rank": picked_idx + 1,
            "fidelity": fidelity,
            "recipe": chosen["recipe"],
            "hypothesis": "Improve performance while correcting GNN Sim-to-Real residual",
            "rationale": (
                f"{strategy_note}: pred={chosen['pred_mean']:.3f}±{chosen['pred_std']:.3f}, "
                f"gnn={chosen['gnn_prior']:.3f}, P(feas)={chosen['p_feasible']:.2f}"
            ),
            "risk": "Near failure boundary" if chosen["p_feasible"] < 0.75 else "Residual model uncertainty",
        })


def make_llm_backend(
    provider: str = "mock",
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    seed: int = 0,
    effort: str | None = "low",
    agy_bin: str = "agy",
    claude_bin: str = "claude",
    codex_bin: str = "codex",
    timeout_seconds: int = 90,
    json_schema: dict[str, Any] | None = None,
) -> LLMBackend:
    if provider == "agy":
        return AgyCLIBackend(
            model=model,
            effort=effort,
            agy_bin=agy_bin,
            timeout_seconds=timeout_seconds,
            json_schema=json_schema,
        )
    if provider == "claude":
        return ClaudeCLIBackend(
            model=model,
            effort=effort,
            claude_bin=claude_bin,
            timeout_seconds=timeout_seconds,
            json_schema=json_schema,
        )
    if provider == "codex":
        return CodexCLIBackend(
            model=model,
            effort=effort,
            codex_bin=codex_bin,
            timeout_seconds=timeout_seconds,
            json_schema=json_schema,
        )
    if provider == "mock":
        return MockSupervisorBackend(seed=seed)
    if provider == "openai":
        return OpenAICompatibleBackend(model=model or "gpt-4o-mini", api_key=api_key, base_url=base_url)
    if provider == "gemini":
        return GeminiBackend(model=model or "gemini-2.5-flash", api_key=api_key)
    if provider == "anthropic":
        return AnthropicBackend(model=model or "claude-sonnet-4-20250514", api_key=api_key)
    raise ValueError(
        f"Unknown LLM provider: {provider!r}. Choose from agy, claude, codex, mock, openai, gemini, anthropic."
    )


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response (handling optional markdown fences)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("LLM response JSON must be an object")
    return obj


def decision_to_action(
    decision: dict[str, Any],
    bo_cands: list[dict[str, Any]],
    gnn_cands: list[dict[str, Any]],
) -> Action:
    """Convert structured LLM JSON into a typed Action (still subject to hard safety gate)."""
    kind = str(decision.get("action", "experiment"))
    hypothesis = str(decision.get("hypothesis", ""))
    rationale = str(decision.get("rationale", ""))
    risk = str(decision.get("risk", ""))

    if kind == "calibrate":
        return Action(kind="calibrate", recipe=None, hypothesis=hypothesis, rationale=rationale, risk=risk)

    fidelity = str(decision.get("fidelity", "fast"))
    rec_dict = decision.get("recipe")
    if rec_dict is None:
        mode = str(decision.get("choice_mode", "bo_candidate"))
        rank = max(1, int(decision.get("candidate_rank", 1))) - 1
        source = gnn_cands if mode == "gnn_candidate" else bo_cands
        if source and rank < len(source):
            base: Recipe = source[rank]["recipe"]
            rec_dict = base.to_dict()
        else:
            raise ValueError("LLM omitted recipe and candidate_rank is out of range")

    recipe = Recipe(
        x_a=float(rec_dict["x_a"]),
        x_b=float(rec_dict["x_b"]),
        x_c=float(rec_dict["x_c"]),
        temperature=float(rec_dict["temperature"]),
        hold_time=float(rec_dict["hold_time"]),
        fidelity=fidelity,  # type: ignore[arg-type]
    )
    return Action(kind="experiment", recipe=recipe, hypothesis=hypothesis, rationale=rationale, risk=risk)


class LLMHypothesisAuthor:
    """Uses an LLM backend (e.g. `agy -p`) to formulate scientific hypotheses for GNN+BO actions."""

    def __init__(self, backend: LLMBackend, trace_path: Path | None = None) -> None:
        self.backend = backend
        self.trace_path = trace_path

    def _log(self, entry: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def author(
        self,
        action: Action,
        history: list[dict[str, Any]],
        status: LabStatus,
        surrogate_meta: dict[str, Any] | None = None,
    ) -> Action:
        ctx = {
            "lab_status": status.to_dict(),
            "recent_ledger": history[-10:],
            "selected_action": {
                "kind": action.kind,
                "recipe": action.recipe.to_dict() if action.recipe is not None else None,
            },
            "surrogate_metrics": surrogate_meta or {},
        }
        raw = self.backend.complete(HYPOTHESIS_SYSTEM_PROMPT, json.dumps(ctx, ensure_ascii=False))
        parsed = parse_llm_json(raw)
        hyp = str(parsed.get("hypothesis", "")).strip()
        rat = str(parsed.get("rationale", "")).strip()
        risk = str(parsed.get("risk", "")).strip()
        entry: dict[str, Any] = {
            "provider": self.backend.provider,
            "safety_ok": True,
            "decision": {
                "action": action.kind,
                "choice_mode": (surrogate_meta or {}).get("stage", "gnn_bo"),
                "hypothesis": hyp,
                "rationale": rat,
                "risk": risk,
            },
        }
        if hasattr(self.backend, "last_metadata") and getattr(self.backend, "last_metadata"):
            entry["backend_meta"] = getattr(self.backend, "last_metadata")
        self._log(entry)
        return Action(
            kind=action.kind,
            recipe=action.recipe,
            hypothesis=hyp,
            rationale=rat,
            risk=risk,
        )


class HybridLLMPlanner:
    """Full 4-layer SDL planner: GNN Prior (#1) + Residual BO (#2) + LLM Supervisor (#3) + Safety (#4)."""

    def __init__(
        self,
        system_key: str = "search",
        seed: int = 0,
        provider: str = "mock",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        effort: str | None = "low",
        agy_bin: str = "agy",
        timeout_seconds: int = 90,
        backend: LLMBackend | None = None,
        max_retries: int = 2,
        trace_path: Path | None = None,
    ) -> None:
        self.name = "hybrid_llm" if provider == "mock" else f"hybrid_{provider}"
        self.system_key = system_key
        self.seed = seed
        self.max_retries = max_retries
        self.trace_path = trace_path
        self.advisor = ResidualGNNBOPlanner(system_key=system_key, seed=seed, calibration_interval=7)
        self.backend: LLMBackend = (
            backend
            if backend is not None
            else make_llm_backend(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                seed=seed,
                effort=effort,
                agy_bin=agy_bin,
                timeout_seconds=timeout_seconds,
            )
        )

    def _build_context(
        self,
        history: list[dict[str, Any]],
        status: LabStatus,
        bo_cands: list[dict[str, Any]],
        gnn_cands: list[dict[str, Any]],
        warmup_suggestion: dict[str, Any] | None,
        final_confirm: dict[str, Any] | None,
        retry_feedback: list[str] | None = None,
    ) -> dict[str, Any]:
        data = extract_debiased_dataset(history)
        est_drift = data["est_drift_rate"] * max(0, status.runs_since_calibration - 3)
        return {
            "schema": public_schema(),
            "lab_status": status.to_dict(),
            "estimated_drift": round(float(est_drift), 4),
            "precise_experiments_done": data["fidelities_ok"].count("precise"),
            "recent_ledger": history[-12:],
            "gnn_prior_candidates": [
                {"rank": i + 1, "recipe": c["recipe"].to_dict(), "gnn_prior": round(c["gnn_prior"], 4)}
                for i, c in enumerate(gnn_cands)
            ],
            "bo_advisor_candidates": [
                {
                    "rank": i + 1,
                    "recipe": c["recipe"].to_dict(),
                    "pred_mean": round(c["pred_mean"], 4),
                    "pred_std": round(c["pred_std"], 4),
                    "gnn_prior": round(c["gnn_prior"], 4),
                    "p_feasible": round(c["p_feasible"], 4),
                    "cei": round(c["cei"], 5),
                    "best_pred": round(c["best_pred"], 4),
                }
                for i, c in enumerate(bo_cands)
            ],
            "warmup_suggestion": warmup_suggestion,
            "final_confirm_candidate": final_confirm,
            "previous_safety_rejection": retry_feedback or [],
        }

    def _log_trace(self, entry: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def propose(self, history: list[dict[str, Any]], status: LabStatus, batch_size: int = 1) -> list[Action]:
        data = extract_debiased_dataset(history)
        gnn_cands = self.advisor.top_gnn_prior_candidates(status, top_k=3, exclude_vecs=data["x_all"])

        bo_cands: list[dict[str, Any]] = []
        warmup_suggestion: dict[str, Any] | None = None
        final_confirm: dict[str, Any] | None = None

        if len(data["x_all"]) < self.advisor.warmup_runs or len(data["x_ok"]) < 3:
            fallback = self.advisor.propose(history, status, batch_size=1)
            if fallback and fallback[0].kind == "experiment" and fallback[0].recipe is not None:
                warmup_suggestion = {
                    "source": "gnn" if len(data["x_all"]) >= max(3, self.advisor.warmup_runs // 2) else "sobol",
                    "recipe": fallback[0].recipe.to_dict(),
                    "hypothesis": fallback[0].hypothesis,
                    "rationale": fallback[0].rationale,
                }
        else:
            bo_cands = self.advisor.recommend_candidates(history, status, top_k=5)
            if 4.0 <= status.budget_remaining <= 5.5:
                gp, a, b = self.advisor._fit_residual_gp(data)
                from planners import FeasibilityClassifier, _can_afford_recipe, _sample_safe_candidates
                from safety import is_recipe_safe

                clf = FeasibilityClassifier()
                clf.fit(data["x_all"], data["feas_all"])
                order = np.argsort(data["y_ok"])[::-1][:3]
                centers = [data["x_ok"][int(i)] for i in order]
                pool = _sample_safe_candidates(200, status, self.advisor.rng, centers=centers) + list(data["recipes_ok"])
                x_pool = [r.to_unit_vector() for r in pool]
                mean, std, prior_raw = self.advisor.predict_surrogate(gp, a, b, x_pool)
                p_feas = clf.predict_proba(x_pool)
                score = (mean - 0.35 * std) * (p_feas**2)
                for idx in np.argsort(score)[::-1]:
                    base = pool[int(idx)]
                    rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, "precise")
                    if is_recipe_safe(rec) and _can_afford_recipe(rec, status):
                        final_confirm = {
                            "recipe": rec.to_dict(),
                            "pred_mean": float(mean[int(idx)]),
                            "pred_std": float(std[int(idx)]),
                            "gnn_prior": float(prior_raw[int(idx)]),
                            "p_feasible": float(p_feas[int(idx)]),
                        }
                        break

        retry_feedback: list[str] = []
        for attempt in range(self.max_retries + 1):
            ctx = self._build_context(
                history=history,
                status=status,
                bo_cands=bo_cands,
                gnn_cands=gnn_cands,
                warmup_suggestion=warmup_suggestion,
                final_confirm=final_confirm,
                retry_feedback=retry_feedback,
            )
            user_prompt = json.dumps(ctx, ensure_ascii=False)
            raw = self.backend.complete(SYSTEM_PROMPT, user_prompt)
            try:
                decision = parse_llm_json(raw)
                action = decision_to_action(decision, bo_cands, gnn_cands)
            except Exception as exc:
                retry_feedback = [f"PARSE_ERROR: {exc}"]
                self._log_trace({"attempt": attempt, "provider": self.backend.provider, "error": retry_feedback})
                continue

            verdict = validate_action(action, status, DEFAULT_POLICY)
            trace_entry: dict[str, Any] = {
                "attempt": attempt,
                "provider": self.backend.provider,
                "decision": decision,
                "safety_ok": verdict.ok,
                "violations": verdict.violations,
            }
            if hasattr(self.backend, "last_metadata") and getattr(self.backend, "last_metadata"):
                trace_entry["backend_meta"] = getattr(self.backend, "last_metadata")
            self._log_trace(trace_entry)
            if verdict.ok:
                return [action]
            retry_feedback = list(verdict.violations)

        # Safe fallback to Residual GNN+BO if the LLM repeatedly violates safety rules or JSON schema
        return self.advisor.propose(history, status, batch_size=batch_size)


def main(argv: list[str] | None = None) -> None:
    from orchestrator import Campaign, summarize_campaign

    parser = argparse.ArgumentParser(description="Run 4-layer Hybrid SDL (GNN + Residual BO + LLM + Safety)")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--provider",
        choices=("agy", "claude", "codex", "mock", "openai", "gemini", "anthropic"),
        default="agy",
    )
    parser.add_argument("--model", default=None, help="Override preset model (defaults: agy=gemini-4-neon-low, claude=claude-opus-5-6, codex=gpt-6.3-astra)")
    parser.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="low")
    parser.add_argument("--agy-bin", default="agy")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--system", choices=list(SYSTEMS), default="search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    args = parser.parse_args(argv)

    camp = Campaign(args.run_dir)
    planner = HybridLLMPlanner(
        system_key=args.system,
        seed=args.seed,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        effort=args.effort,
        agy_bin=args.agy_bin,
        timeout_seconds=args.timeout,
        trace_path=args.run_dir / "llm_trace.jsonl",
    )
    camp.start(system_key=args.system, seed=args.seed, budget=args.budget, planner_name=planner.name)

    for _ in range(120):
        _, lab = camp.load_meta_and_lab()
        status = lab.status()
        if status.budget_remaining < 1.0 - 1e-9:
            break
        actions = planner.propose(camp.public_history(), status, batch_size=1)
        if not actions:
            break
        obs = camp.step(actions[0])
        if obs.status == "SAFETY_REJECTED":
            break

    summary = summarize_campaign(camp.observations(), system_key=args.system, planner_name=planner.name)
    summary["seed"] = args.seed
    summary["provider"] = args.provider
    camp.summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cost_curve"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
