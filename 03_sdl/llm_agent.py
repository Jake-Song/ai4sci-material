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


class LLMBackend(Protocol):
    provider: str

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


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
) -> LLMBackend:
    if provider == "mock":
        return MockSupervisorBackend(seed=seed)
    if provider == "openai":
        return OpenAICompatibleBackend(model=model or "gpt-4o-mini", api_key=api_key, base_url=base_url)
    if provider == "gemini":
        return GeminiBackend(model=model or "gemini-2.5-flash", api_key=api_key)
    if provider == "anthropic":
        return AnthropicBackend(model=model or "claude-sonnet-4-20250514", api_key=api_key)
    raise ValueError(f"Unknown LLM provider: {provider!r}. Choose from mock, openai, gemini, anthropic.")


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
            else make_llm_backend(provider=provider, model=model, api_key=api_key, base_url=base_url, seed=seed)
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
            self._log_trace({
                "attempt": attempt,
                "provider": self.backend.provider,
                "decision": decision,
                "safety_ok": verdict.ok,
                "violations": verdict.violations,
            })
            if verdict.ok:
                return [action]
            retry_feedback = list(verdict.violations)

        # Safe fallback to Residual GNN+BO if the LLM repeatedly violates safety rules or JSON schema
        return self.advisor.propose(history, status, batch_size=batch_size)


def main(argv: list[str] | None = None) -> None:
    from orchestrator import Campaign, summarize_campaign

    parser = argparse.ArgumentParser(description="Run 4-layer Hybrid SDL (GNN + Residual BO + LLM + Safety)")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--provider", choices=("mock", "openai", "gemini", "anthropic"), default="mock")
    parser.add_argument("--model", default=None)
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
