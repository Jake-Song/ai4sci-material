"""Multi-seed SDL planner benchmark and sealed material-system evaluation."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lab import SYSTEMS, estimate_system_optimum, evaluate_true_physics
from orchestrator import Campaign
from report import write_report
from safety import is_recipe_safe
from schema import DEFAULT_BUDGET, Recipe

SEARCH_SEEDS = tuple(range(42, 50))
SEALED_SEEDS = tuple(range(1000, 1008))
DEFAULT_PLANNERS = ("random", "sobol", "bo_uncalibrated", "bo", "gnn_bo", "hybrid_llm")


def _paired_comparison(base_vals: list[float], cand_vals: list[float], lower_is_better: bool = False) -> dict[str, Any]:
    diffs = [(a - b if lower_is_better else b - a) for a, b in zip(base_vals, cand_vals)]
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    return {
        "mean_gain": round(mean, 5),
        "se": round(se, 5),
        "ci95_low": round(mean - 2 * se, 5),
        "ci95_high": round(mean + 2 * se, 5),
        "significant_better": bool(mean - 2 * se > 0.0),
    }


def _interpolate_cost_curve(curves: list[list[list[float]]], budget: float, points: int = 31) -> list[dict[str, float]]:
    grid = np.linspace(0.0, budget, points)
    rows: list[dict[str, float]] = []
    for c in grid:
        vals = []
        for curve in curves:
            best = 0.0
            for cost, val in curve:
                if cost <= c + 1e-9:
                    best = val
                else:
                    break
            vals.append(best)
        vals.sort()
        rows.append({
            "cost": round(float(c), 2),
            "median": round(float(np.median(vals)), 5),
            "min": round(float(vals[0]), 5),
            "max": round(float(vals[-1]), 5),
        })
    return rows


def _build_ternary_field(system_key: str, opt_recipe: Recipe, resolution: int = 44) -> list[list[float]]:
    """Sample ground-truth performance & failure probability on the composition simplex at opt (T, t)."""
    system = SYSTEMS[system_key]
    points: list[list[float]] = []
    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            xa = i / resolution
            xb = j / resolution
            xc = max(0.0, 1.0 - xa - xb)
            rec = Recipe(xa, xb, xc, opt_recipe.temperature, opt_recipe.hold_time, "precise")
            safe = 1.0 if is_recipe_safe(rec) else 0.0
            val, fail_p, _ = evaluate_true_physics(rec, system)
            points.append([round(xa, 4), round(xb, 4), round(val, 4), round(fail_p, 4), safe])
    return points


def _run_one_job(
    item: tuple[str, str, int, str, float, int, float],
) -> tuple[str, int, dict[str, Any]]:
    import shutil

    torch.set_num_threads(1)
    out_dir_str, planner, seed, system_key, budget, batch_size, opt_val = item
    run_dir = Path(out_dir_str) / "runs" / f"{planner}_seed{seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    camp = Campaign(run_dir)
    summary = camp.run_automated(
        planner_name=planner,
        system_key=system_key,
        seed=seed,
        budget=budget,
        batch_size=batch_size,
        system_optimum=opt_val,
    )
    return planner, seed, summary


def run_benchmark(
    out_dir: Path,
    system_key: str = "search",
    planners: tuple[str, ...] = DEFAULT_PLANNERS,
    seeds: tuple[int, ...] | None = None,
    budget: float = DEFAULT_BUDGET,
    batch_size: int = 1,
    workers: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = seeds if seeds is not None else (SEARCH_SEEDS if system_key == "search" else SEALED_SEEDS)
    system = SYSTEMS[system_key]
    t0 = time.perf_counter()
    opt_val, opt_recipe = estimate_system_optimum(system)

    jobs = [
        (str(out_dir), planner, seed, system_key, budget, batch_size, opt_val)
        for planner in planners
        for seed in seed_list
    ]

    results_by_planner: dict[str, list[dict[str, Any]]] = {p: [] for p in planners}
    if workers <= 1:
        completed = [_run_one_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            completed = list(pool.map(_run_one_job, jobs))

    for planner, _, summary in completed:
        results_by_planner[planner].append(summary)
    for planner in planners:
        results_by_planner[planner].sort(key=lambda s: int(s["seed"]))

    aggregate: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    for planner, runs in results_by_planner.items():
        rec_vals = [r["recommended_true_value"] for r in runs]
        regrets = [r["simple_regret"] for r in runs]
        gaps = [r["false_optimum_gap"] for r in runs]
        yields = [r["valid_yield"] for r in runs]
        cals = [r["calibrations"] for r in runs]
        aggregate[planner] = {
            "recommended_true_median": round(statistics.median(rec_vals), 5),
            "recommended_true_mean": round(statistics.mean(rec_vals), 5),
            "recommended_true_min": round(min(rec_vals), 5),
            "recommended_true_max": round(max(rec_vals), 5),
            "simple_regret_median": round(statistics.median(regrets), 5),
            "false_optimum_gap_median": round(statistics.median(gaps), 5),
            "valid_yield_median": round(statistics.median(yields), 5),
            "calibrations_median": round(statistics.median(cals), 2),
            "by_seed": [
                {
                    "seed": r["seed"],
                    "recommended_true_value": r["recommended_true_value"],
                    "true_best_visited": r["true_best_visited"],
                    "simple_regret": r["simple_regret"],
                    "false_optimum_gap": r["false_optimum_gap"],
                    "valid_yield": r["valid_yield"],
                    "calibrations": r["calibrations"],
                }
                for r in runs
            ],
        }
        curves[planner] = _interpolate_cost_curve([r["cost_curve"] for r in runs], budget=budget)

    comparisons: dict[str, Any] = {}
    if "bo" in results_by_planner:
        bo_vals = [r["recommended_true_value"] for r in results_by_planner["bo"]]
        for baseline in ("random", "sobol", "bo_uncalibrated"):
            if baseline in results_by_planner:
                base_vals = [r["recommended_true_value"] for r in results_by_planner[baseline]]
                comparisons[f"bo_vs_{baseline}"] = _paired_comparison(base_vals, bo_vals)
    if "gnn_bo" in results_by_planner:
        gnn_vals = [r["recommended_true_value"] for r in results_by_planner["gnn_bo"]]
        for baseline in ("sobol", "bo"):
            if baseline in results_by_planner:
                base_vals = [r["recommended_true_value"] for r in results_by_planner[baseline]]
                comparisons[f"gnn_bo_vs_{baseline}"] = _paired_comparison(base_vals, gnn_vals)
    if "hybrid_llm" in results_by_planner:
        hyb_vals = [r["recommended_true_value"] for r in results_by_planner["hybrid_llm"]]
        for baseline in ("sobol", "bo"):
            if baseline in results_by_planner:
                base_vals = [r["recommended_true_value"] for r in results_by_planner[baseline]]
                comparisons[f"hybrid_llm_vs_{baseline}"] = _paired_comparison(base_vals, hyb_vals)

    # Extract detailed trace of the first seed for interactive HTML visualization
    rep_seed = seed_list[0]
    representative: dict[str, Any] = {}
    for planner in planners:
        camp = Campaign(out_dir / "runs" / f"{planner}_seed{rep_seed}")
        obs_list = [o.full_dict() for o in camp.observations()]
        summary = results_by_planner[planner][0]
        representative[planner] = {
            "seed": rep_seed,
            "summary": {k: v for k, v in summary.items() if k != "cost_curve"},
            "observations": obs_list,
        }

    report_data = {
        "system": system_key,
        "system_name": system.name,
        "budget": budget,
        "batch_size": batch_size,
        "seeds": list(seed_list),
        "planners": list(planners),
        "system_optimum": round(opt_val, 6),
        "system_optimum_recipe": opt_recipe.to_dict(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "aggregate": aggregate,
        "comparisons": comparisons,
        "curves": curves,
        "ternary_field": _build_ternary_field(system_key, opt_recipe),
        "representative": representative,
    }

    (out_dir / "benchmark.json").write_text(json.dumps(report_data, indent=2, ensure_ascii=False) + "\n")
    write_report(report_data, out_dir / "report.html")
    return report_data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed SDL benchmark and generate report.html")
    parser.add_argument("--output", type=Path, default=Path("outputs/sdl/search"))
    parser.add_argument("--system", choices=list(SYSTEMS), default="search")
    parser.add_argument("--planners", nargs="+", default=list(DEFAULT_PLANNERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    data = run_benchmark(
        out_dir=args.output,
        system_key=args.system,
        planners=tuple(args.planners),
        seeds=tuple(args.seeds) if args.seeds else None,
        budget=args.budget,
        batch_size=args.batch,
        workers=args.workers,
    )
    print(f"Benchmark ({data['system']} / {data['system_name']}) finished in {data['elapsed_seconds']}s")
    print(f"System reference optimum: {data['system_optimum']:.4f}")
    print(f"{'Planner':<18} {'RecTrue(med)':>12} {'Regret(med)':>12} {'FalseGap':>10} {'Yield':>8} {'Cals':>6}")
    for p in data["planners"]:
        a = data["aggregate"][p]
        print(
            f"{p:<18} {a['recommended_true_median']:>12.4f} {a['simple_regret_median']:>12.4f} "
            f"{a['false_optimum_gap_median']:>10.4f} {a['valid_yield_median']*100:>7.1f}% "
            f"{a['calibrations_median']:>6.1f}"
        )
    if data["comparisons"]:
        print("\nPaired comparisons (recommended true performance, mean gain ± 2 SE):")
        for key, comp in data["comparisons"].items():
            sig = "SIGNIFICANT" if comp["significant_better"] else "within noise"
            print(f"- {key}: {comp['mean_gain']:+.4f} [{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}] ({sig})")
    print(f"\nReport written to {args.output / 'report.html'}")


if __name__ == "__main__":
    main()
