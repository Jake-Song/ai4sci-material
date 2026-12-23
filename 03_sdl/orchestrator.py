"""Disk-backed Self-Driving Lab campaign orchestrator and CLI.

Supports both:
- Automated closed-loop runs (`run`) with built-in planners (random, sobol, bo, bo_uncalibrated)
- Turn-by-turn interactive / LLM-driven campaigns (`start`, `history`, `step`) with optional
  BO advisor recommendations (`history --advisor`) for Hybrid LLM+BO workflows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from lab import SYSTEMS, VirtualLab, estimate_system_optimum
from planners import (
    ConstrainedBOPlanner,
    HeteroscedasticGP,
    ResidualGNNBOPlanner,
    extract_debiased_dataset,
    make_planner,
)
from safety import DEFAULT_POLICY, SafetyPolicy, validate_action
from schema import (
    DEFAULT_BUDGET,
    Action,
    Observation,
    Recipe,
    public_schema,
)

ROOT = Path(__file__).resolve().parent
FIXED_FILES = [
    ROOT / name
    for name in ("schema.py", "safety.py", "lab.py", "gnn_prior.py", "orchestrator.py", "llm_agent.py", "program.md")
]


def fingerprint() -> str:
    digest = hashlib.sha256()
    for path in FIXED_FILES:
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def select_recommended_observation(
    observations: list[Observation],
    planner_name: str = "bo",
    system_key: str = "search",
) -> Observation | None:
    """Pick the recipe the planner would recommend at campaign end using ONLY public data."""
    ok_obs = [
        o for o in observations
        if o.action_kind == "experiment" and o.status == "OK" and o.measured_value is not None
    ]
    if not ok_obs:
        return None
    if planner_name in ("random", "bo_uncalibrated"):
        return max(ok_obs, key=lambda o: float(o.measured_value))  # type: ignore[arg-type]

    public = [o.public_dict() for o in observations]
    data = extract_debiased_dataset(public)
    if len(data["y_ok"]) != len(ok_obs):
        return max(ok_obs, key=lambda o: float(o.measured_value))  # type: ignore[arg-type]

    # Residual GNN+GP planners recommend highest posterior LCB over executed OK points.
    if (planner_name == "gnn_bo" or planner_name.startswith("hybrid_")) and len(data["x_ok"]) >= 4:
        res_bo = ResidualGNNBOPlanner(system_key=system_key)
        gp, a, b = res_bo._fit_residual_gp(data)
        mean, std, _ = res_bo.predict_surrogate(gp, a, b, data["x_ok"])
        scores = mean - 0.5 * std
        return ok_obs[int(np.argmax(scores))]

    # Surrogate-backed planners recommend the executed OK point with highest GP lower confidence bound,
    # preventing single-shot noisy fast measurements from masquerading as the optimum.
    if planner_name == "bo" and len(data["x_ok"]) >= 4:
        gp = HeteroscedasticGP()
        gp.fit(data["x_ok"], data["y_ok"], data["var_ok"])
        mean, std = gp.predict(data["x_ok"])
        scores = mean - 0.5 * std
        return ok_obs[int(np.argmax(scores))]

    # Non-surrogate calibrated planners use conservative uncertainty penalty (y - 1.5 * sigma).
    scores = [
        y - 1.5 * float(np.sqrt(v))
        for y, v in zip(data["y_ok"], data["var_ok"])
    ]
    return ok_obs[int(np.argmax(scores))]


def summarize_campaign(
    observations: list[Observation],
    system_key: str,
    planner_name: str,
    system_optimum: float | None = None,
) -> dict[str, Any]:
    """Compute post-hoc ground-truth SDL metrics for a finished or in-progress campaign."""
    if system_optimum is None:
        system_optimum, _ = estimate_system_optimum(SYSTEMS[system_key])

    experiments = [o for o in observations if o.action_kind == "experiment"]
    executed = [o for o in experiments if o.status != "SAFETY_REJECTED"]
    ok_obs = [o for o in executed if o.status == "OK" and o.true_value is not None]
    failed_obs = [o for o in executed if o.status != "OK"]
    safety_rejected = [o for o in experiments if o.status == "SAFETY_REJECTED"]
    calibrations = [o for o in observations if o.action_kind == "calibrate" and o.status == "CALIBRATED"]

    rec_obs = select_recommended_observation(observations, planner_name=planner_name, system_key=system_key)

    true_best_visited = max((float(o.true_value) for o in ok_obs), default=0.0)
    recommended_true = float(rec_obs.true_value) if (rec_obs and rec_obs.true_value is not None) else 0.0
    recommended_measured = float(rec_obs.measured_value) if (rec_obs and rec_obs.measured_value is not None) else 0.0
    simple_regret = max(0.0, system_optimum - recommended_true)
    false_optimum_gap = max(0.0, true_best_visited - recommended_true)

    # Cost vs best-true-visited trajectory
    cum_cost = 0.0
    running_best = 0.0
    cost_curve: list[list[float]] = [[0.0, 0.0]]
    for obs in observations:
        cum_cost += obs.cost
        if obs.action_kind == "experiment" and obs.status == "OK" and obs.true_value is not None:
            running_best = max(running_best, float(obs.true_value))
        cost_curve.append([round(cum_cost, 3), round(running_best, 6)])

    total_cost = round(sum(o.cost for o in observations), 3)
    valid_yield = (len(ok_obs) / len(executed)) if executed else 0.0
    precise_count = sum(1 for o in executed if o.target_recipe and o.target_recipe.fidelity == "precise")
    max_drift_seen = max((float(o.true_drift) for o in observations if o.true_drift is not None), default=0.0)

    return {
        "planner": planner_name,
        "system": system_key,
        "system_optimum": round(system_optimum, 6),
        "recommended_true_value": round(recommended_true, 6),
        "recommended_measured_value": round(recommended_measured, 6),
        "recommended_step": rec_obs.step if rec_obs else None,
        "recommended_recipe": rec_obs.executed_recipe.to_dict() if (rec_obs and rec_obs.executed_recipe) else None,
        "true_best_visited": round(true_best_visited, 6),
        "simple_regret": round(simple_regret, 6),
        "false_optimum_gap": round(false_optimum_gap, 6),
        "valid_yield": round(valid_yield, 6),
        "total_steps": len(observations),
        "executed_experiments": len(executed),
        "ok_experiments": len(ok_obs),
        "failed_experiments": len(failed_obs),
        "safety_rejections": len(safety_rejected),
        "calibrations": len(calibrations),
        "precise_experiments": precise_count,
        "total_cost": total_cost,
        "max_true_drift": round(max_drift_seen, 6),
        "cost_curve": cost_curve,
    }


class Campaign:
    """Crash-recoverable, tamper-checked disk-backed SDL campaign."""

    def __init__(self, out_dir: Path, policy: SafetyPolicy = DEFAULT_POLICY):
        self.out = out_dir
        self.policy = policy
        self.state_path = out_dir / "state.json"
        self.ledger_path = out_dir / "ledger.jsonl"
        self.lock_path = out_dir / "fixed.sha256"
        self.summary_path = out_dir / "summary.json"

    def start(
        self,
        system_key: str = "search",
        seed: int = 42,
        budget: float = DEFAULT_BUDGET,
        planner_name: str = "manual",
        batch_size: int = 1,
        enable_drift: bool = True,
        enable_failures: bool = True,
    ) -> None:
        if self.out.exists():
            raise SystemExit(f"{self.out} already exists. Choose a new output directory.")
        self.out.mkdir(parents=True)
        lab = VirtualLab(
            system_key=system_key,
            seed=seed,
            budget=budget,
            enable_drift=enable_drift,
            enable_failures=enable_failures,
        )
        meta = {
            "planner": planner_name,
            "batch_size": batch_size,
            "created_at": time.time(),
            "lab": lab.to_state(),
        }
        self.state_path.write_text(json.dumps(meta, indent=2) + "\n")
        self.ledger_path.write_text("")
        self.lock_path.write_text(fingerprint())

    def _check_lock(self) -> None:
        if not self.lock_path.exists():
            raise SystemExit(f"{self.out} is not an initialized campaign.")
        if self.lock_path.read_text().strip() != fingerprint():
            raise SystemExit("SDL harness, safety policy, or simulator changed since this campaign started.")

    def load_meta_and_lab(self) -> tuple[dict[str, Any], VirtualLab]:
        self._check_lock()
        meta = json.loads(self.state_path.read_text())
        return meta, VirtualLab.from_state(meta["lab"])

    def save_meta_and_lab(self, meta: dict[str, Any], lab: VirtualLab) -> None:
        meta["lab"] = lab.to_state()
        self.state_path.write_text(json.dumps(meta, indent=2) + "\n")

    def observations(self) -> list[Observation]:
        if not self.ledger_path.exists():
            return []
        lines = [line for line in self.ledger_path.read_text().splitlines() if line.strip()]
        return [Observation.from_dict(json.loads(line)) for line in lines]

    def public_history(self) -> list[dict[str, Any]]:
        """Planner-visible history with all oracle ground-truth fields removed."""
        return [obs.public_dict() for obs in self.observations()]

    def step(self, action: Action) -> Observation:
        """Validate through safety interlock, execute on LabBackend, and append to ledger."""
        meta, lab = self.load_meta_and_lab()
        status = lab.status()
        step_num = len(self.observations()) + 1
        verdict = validate_action(action, status, self.policy)

        if not verdict.ok:
            obs = Observation(
                step=step_num,
                action_kind=action.kind,
                target_recipe=action.recipe,
                executed_recipe=None,
                status="SAFETY_REJECTED",
                measured_value=None,
                measured_std_est=None,
                cost=0.0,
                budget_remaining=status.budget_remaining,
                runs_since_calibration=status.runs_since_calibration,
                safety_violations=list(verdict.violations),
                hypothesis=action.hypothesis,
                rationale=action.rationale,
                risk=action.risk,
            )
            self._append(obs)
            return obs

        res = lab.calibrate() if action.kind == "calibrate" else lab.execute_experiment(action.recipe)  # type: ignore[arg-type]
        new_status = lab.status()
        obs = Observation(
            step=step_num,
            action_kind=action.kind,
            target_recipe=action.recipe,
            executed_recipe=res.executed_recipe,
            status=res.status,
            measured_value=res.measured_value,
            measured_std_est=res.measured_std_est,
            cost=res.cost,
            budget_remaining=new_status.budget_remaining,
            runs_since_calibration=new_status.runs_since_calibration,
            calibration_offset_measured=res.calibration_offset_measured,
            hypothesis=action.hypothesis,
            rationale=action.rationale,
            risk=action.risk,
            true_value=res.true_value,
            true_feasible=res.true_feasible,
            true_drift=res.true_drift,
        )
        self._append(obs)
        self.save_meta_and_lab(meta, lab)
        return obs

    def _append(self, obs: Observation) -> None:
        with self.ledger_path.open("a") as stream:
            stream.write(json.dumps(obs.full_dict(), ensure_ascii=False) + "\n")

    def run_automated(
        self,
        planner_name: str,
        system_key: str = "search",
        seed: int = 42,
        budget: float = DEFAULT_BUDGET,
        batch_size: int = 1,
        max_rounds: int = 120,
        system_optimum: float | None = None,
        hypothesis_provider: str | None = None,
        effort: str = "low",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run a full closed-loop campaign with a built-in planner."""
        self.start(
            system_key=system_key,
            seed=seed,
            budget=budget,
            planner_name=planner_name,
            batch_size=batch_size,
        )
        trace_path = (
            self.out / "llm_trace.jsonl"
            if (hypothesis_provider and hypothesis_provider != "none") or planner_name.startswith("hybrid_")
            else None
        )
        planner = make_planner(
            planner_name,
            seed=seed,
            system_key=system_key,
            hypothesis_provider=hypothesis_provider,
            effort=effort,
            model=model,
            trace_path=trace_path,
        )
        for _ in range(max_rounds):
            _, lab = self.load_meta_and_lab()
            status = lab.status()
            if status.budget_remaining < 1.0 - 1e-9:
                break
            history = self.public_history()
            actions = planner.propose(history, status, batch_size=batch_size)
            if not actions:
                break
            progressed = False
            for action in actions:
                obs = self.step(action)
                if obs.status != "SAFETY_REJECTED":
                    progressed = True
            if not progressed:
                break

        summary = summarize_campaign(
            self.observations(),
            system_key=system_key,
            planner_name=planner_name,
            system_optimum=system_optimum,
        )
        summary["seed"] = seed
        summary["budget"] = budget
        summary["batch_size"] = batch_size
        self.summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def format_public_history(campaign: Campaign, advisor: bool = False) -> str:
    """Format strictly public campaign history for human or LLM agent consumption."""
    meta, lab = campaign.load_meta_and_lab()
    status = lab.status()
    history = campaign.public_history()
    lines = [
        f"# SDL Campaign Status ({campaign.out})",
        f"- budget: spent {status.budget_spent:.1f} / {status.budget_total:.1f} (remaining {status.budget_remaining:.1f})",
        f"- inventory: A={status.inventory['A']:.2f}, B={status.inventory['B']:.2f}, C={status.inventory['C']:.2f}",
        f"- experiments: {status.total_experiments}, calibrations: {status.total_calibrations}, "
        f"runs_since_calibration: {status.runs_since_calibration}",
    ]
    if status.last_calibration_offset is not None:
        lines.append(f"- last_calibration_offset: {status.last_calibration_offset:+.4f}")
    lines.append("")
    lines.append("## Ledger (Public Observations Only)")
    if not history:
        lines.append("(no actions yet)")
    for obs in history:
        if obs["action_kind"] == "calibrate":
            lines.append(
                f"- step {obs['step']:02d} | CALIBRATE | {obs['status']} | "
                f"offset={obs['calibration_offset_measured']} | cost={obs['cost']} | rem={obs['budget_remaining']:.1f}"
            )
        else:
            rec = obs["executed_recipe"] or obs["target_recipe"]
            val = "N/A" if obs["measured_value"] is None else f"{obs['measured_value']:.4f}"
            viol = f" | violations={obs['safety_violations']}" if obs["safety_violations"] else ""
            lines.append(
                f"- step {obs['step']:02d} | {rec['fidelity']:7s} | "
                f"A={rec['x_a']:.3f} B={rec['x_b']:.3f} C={rec['x_c']:.3f} "
                f"T={rec['temperature']:.1f}C t={rec['hold_time']:.1f}m | "
                f"{obs['status']} | y={val} | rem={obs['budget_remaining']:.1f}{viol}"
            )

    if advisor:
        sys_key = str(meta["lab"]["system_key"])
        adv = ResidualGNNBOPlanner(system_key=sys_key, seed=int(meta["lab"]["seed"]))
        data = extract_debiased_dataset(history)
        lines.append("")
        lines.append("## Layer-1 GNN Prior Screening (Zero Lab Cost)")
        for rank, item in enumerate(adv.top_gnn_prior_candidates(status, top_k=3, exclude_vecs=data["x_all"]), start=1):
            r = item["recipe"]
            lines.append(
                f"- #{rank}: A={r.x_a:.3f} B={r.x_b:.3f} C={r.x_c:.3f} "
                f"T={r.temperature:.1f}C t={r.hold_time:.1f}m | gnn_prior={item['gnn_prior']:.3f}"
            )
        lines.append("")
        lines.append("## Layer-2 Residual GNN+BO Advisor Suggestions (Hybrid Mode)")
        recs = adv.recommend_candidates(history, status, top_k=5)
        if not recs:
            lines.append("(need at least 3 successful experiments before Residual GP advisor activates)")
        for rank, item in enumerate(recs, start=1):
            r = item["recipe"]
            lines.append(
                f"- #{rank}: A={r.x_a:.3f} B={r.x_b:.3f} C={r.x_c:.3f} "
                f"T={r.temperature:.1f}C t={r.hold_time:.1f}m | "
                f"pred={item['pred_mean']:.3f}±{item['pred_std']:.3f}, "
                f"gnn={item['gnn_prior']:.3f}, P(feas)={item['p_feasible']:.2f}, cEI={item['cei']:.4f}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="03_sdl Self-Driving Lab campaign orchestrator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Initialize a new interactive / LLM-driven campaign")
    p_start.add_argument("run_dir", type=Path)
    p_start.add_argument("--system", choices=list(SYSTEMS), default="search")
    p_start.add_argument("--seed", type=int, default=42)
    p_start.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    p_start.add_argument("--planner", default="llm")

    p_step = sub.add_parser("step", help="Submit one safety-checked action to an active campaign")
    p_step.add_argument("run_dir", type=Path)
    p_step.add_argument("--action", choices=("experiment", "calibrate"), required=True)
    p_step.add_argument("--xa", type=float, default=None)
    p_step.add_argument("--xb", type=float, default=None)
    p_step.add_argument("--xc", type=float, default=None)
    p_step.add_argument("--temp", type=float, default=None)
    p_step.add_argument("--time", type=float, default=None)
    p_step.add_argument("--fidelity", choices=("fast", "precise"), default="fast")
    p_step.add_argument("--hypothesis", default="")
    p_step.add_argument("--rationale", default="")
    p_step.add_argument("--risk", default="")

    p_hist = sub.add_parser("history", help="Print public ledger and lab status (no oracle leakage)")
    p_hist.add_argument("run_dir", type=Path)
    p_hist.add_argument("--advisor", action="store_true", help="Include BO surrogate top-5 suggestions")

    p_schema = sub.add_parser("schema", help="Print public domain schema and safety SOP rules")
    p_schema.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Compute post-hoc ground-truth metrics for a finished campaign")
    p_eval.add_argument("run_dir", type=Path)

    p_run = sub.add_parser("run", help="Run a full automated campaign with a built-in planner")
    p_run.add_argument("run_dir", type=Path)
    p_run.add_argument(
        "--planner",
        choices=(
            "random",
            "sobol",
            "bo",
            "bo_uncalibrated",
            "gnn_bo",
            "hybrid_llm",
            "hybrid_agy",
            "hybrid_claude",
            "hybrid_codex",
        ),
        default="gnn_bo",
    )
    p_run.add_argument("--system", choices=list(SYSTEMS), default="search")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    p_run.add_argument("--batch", type=int, default=1)
    p_run.add_argument(
        "--hypothesis-provider",
        choices=("none", "agy", "claude", "codex", "openai", "gemini", "anthropic"),
        default="none",
        help="Optional LLM backend to author scientific hypotheses for gnn_bo steps",
    )
    p_run.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="low")
    p_run.add_argument("--model", default=None)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "schema":
        print(json.dumps(public_schema(), indent=2, ensure_ascii=False))
        return

    if args.command == "start":
        camp = Campaign(args.run_dir)
        camp.start(system_key=args.system, seed=args.seed, budget=args.budget, planner_name=args.planner)
        print(format_public_history(camp))
        return

    if args.command == "history":
        camp = Campaign(args.run_dir)
        print(format_public_history(camp, advisor=args.advisor))
        return

    if args.command == "step":
        camp = Campaign(args.run_dir)
        recipe = None
        if args.action == "experiment":
            if None in (args.xa, args.xb, args.xc, args.temp, args.time):
                raise SystemExit("experiment requires --xa --xb --xc --temp --time")
            recipe = Recipe(args.xa, args.xb, args.xc, args.temp, args.time, args.fidelity)
        action = Action(
            kind=args.action,
            recipe=recipe,
            hypothesis=args.hypothesis,
            rationale=args.rationale,
            risk=args.risk,
        )
        obs = camp.step(action)
        print(json.dumps(obs.public_dict(), indent=2, ensure_ascii=False))
        return

    if args.command == "evaluate":
        camp = Campaign(args.run_dir)
        meta, _ = camp.load_meta_and_lab()
        summary = summarize_campaign(
            camp.observations(),
            system_key=meta["lab"]["system_key"],
            planner_name=meta["planner"],
        )
        camp.summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.command == "run":
        camp = Campaign(args.run_dir)
        summary = camp.run_automated(
            planner_name=args.planner,
            system_key=args.system,
            seed=args.seed,
            budget=args.budget,
            batch_size=args.batch,
            hypothesis_provider=None if args.hypothesis_provider == "none" else args.hypothesis_provider,
            effort=args.effort,
            model=args.model,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "cost_curve"}, indent=2))
        return


if __name__ == "__main__":
    main()
