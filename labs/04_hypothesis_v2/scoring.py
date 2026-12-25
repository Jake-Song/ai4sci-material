"""Post-search scoring, paired causal ablations, and report generation for Lab 04."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from common.artifacts import write_json, write_report
from pool import ADSORBATES, FOLDS, N, OUT, SEED, fold_meta
from search import (
    ARMS,
    REPEATS,
    ROUNDS,
    START,
    TARGET,
    TOL,
    campaign,
    kriging_believer_second,
    rank,
    regions,
    select_with_prior,
)

DRAWS = 50
BUDGETS = list(range(START, START + 2 * ROUNDS + 1, 2))
BOOT_DRAWS = 4000


def score(rows: list[dict], result: dict) -> dict:
    error = [abs(r["dft"] - TARGET) for r in rows]
    optimum = min(error)
    ids = list(result["initial"])
    best = [min(error[i] for i in ids)]
    for step in result["rounds"]:
        ids.extend(step["batch"])
        best.append(min(best[-1], *(error[i] for i in step["batch"])))
    if len(ids) != len(set(ids)) or len(ids) != BUDGETS[-1] or not all(0 <= i < N for i in ids):
        raise ValueError("Invalid budget or duplicate query")
    first = next((n for n, value in zip(BUDGETS, best) if value <= TOL), None)
    return {
        "curve": best,
        "auc": mean(best),
        "hit": first is not None,
        "first": first,
        "top1": best[-1] == optimum,
        "regret": best[-1] - optimum,
        "best_id": min(ids, key=error.__getitem__),
    }


def summary(values: list[dict]) -> dict:
    if not values:
        return {"n": 0}
    first = [s["first"] for s in values if s["hit"]]
    return {
        "n": len(values),
        "hits": len(first),
        "first_mean_if_hit": mean(first) if first else None,
        "mean_capped_cost": mean(s["first"] or BUDGETS[-1] for s in values),
        "top1": sum(s["top1"] for s in values),
        "mean_regret": mean(s["regret"] for s in values),
        "mean_auc": mean(s["auc"] for s in values),
        "curve": [mean(col) for col in zip(*(s["curve"] for s in values), strict=True)],
        "hit_curve": [sum(s["hit"] and s["first"] <= n for s in values) for n in BUDGETS],
    }


def check_hypotheses(rows: list[dict], result: dict) -> list[dict]:
    arm = result["arm"]
    public = [{"gnn": r["gnn"], "x": r["x"]} for r in rows]

    def residual(i: int) -> float:
        return rows[i]["dft"] - rows[i]["gnn"]

    def loss(i: int) -> float:
        return abs(rows[i]["dft"] - TARGET)

    seen = {i: rows[i]["dft"] for i in result["initial"]}
    tests = []
    for t, step in enumerate(result["rounds"], 1):
        proposal = step["proposal"]
        ranked, mu, total_std = rank(public, seen)
        incumbent = min(abs(y - TARGET) for y in seen.values())
        kb_second = kriging_believer_second(public, seen, ranked[0], mu)
        options = regions(public, ranked)
        info = options[proposal["region"]]
        members = info["ids"]
        first, second = step["batch"]
        if first != ranked[0] or members != step["members"] or len(members) < 2:
            raise ValueError(f"Mismatched replay state in {arm} round {t}")
        if arm == "D1":
            nominee = members[0]
            override = True
            if second != nominee:
                raise ValueError("D1 batch mismatch")
        else:
            override = bool(step["override"])
            nominee = select_with_prior(members, mu, total_std, incumbent, step["delta"])
            expected_second = nominee if override else kb_second
            if second != expected_second or nominee != step["hyp_nominee"]:
                raise ValueError("D2 batch mismatch")

        rest_members = [i for i in members if i != nominee]
        direction = 1 if proposal["sign"] == "positive" else -1
        other = median(residual(i) for i in rest_members)
        observed_sign = 1 if median(residual(i) for i in seen) > 0 else -1
        hit = direction * residual(nominee) > 0
        general = direction * other > 0
        tests.append(
            {
                "arm": arm,
                "adsorbate": result["adsorbate"],
                "local_fold": result["local_fold"],
                "fold": result["fold"],
                "repeat": result["repeat"],
                "round": t,
                "region": proposal["region"],
                "rule": info["rule"],
                "kind": info["kind"],
                "sign": proposal["sign"],
                "strength": proposal.get("strength", "none"),
                "override": override,
                "hypothesis": proposal["hypothesis"],
                "id": nominee,
                "kb_second": kb_second,
                "residual": residual(nominee),
                "other_n": len(rest_members),
                "other_median": other,
                "hit": hit,
                "general": general,
                "both": hit and general,
                "history_both": observed_sign * residual(nominee) > 0 and observed_sign * other > 0,
                "beat_kb": loss(nominee) < loss(kb_second),
                "batch_gain_vs_kb": min(loss(first), loss(kb_second)) - min(loss(first), loss(second)),
            }
        )
        seen.update({i: rows[i]["dft"] for i in step["batch"]})
    return tests


def random_control(rows: list[dict], fold: int, repeat: int) -> list[dict]:
    scores = []
    for trial in range(DRAWS):
        rng = np.random.default_rng([SEED, fold, repeat, trial, 1])
        path = campaign(rows, fold, repeat, "random", draw=rng)
        scores.append(score(rows, path))
    return scores


def paired_comparison(by_key: dict[tuple[int, int, str], dict], left_arm: str, right_arm: str) -> dict | None:
    keys = sorted({(f, r) for f, r, a in by_key if a == left_arm and (f, r, right_arm) in by_key})
    if not keys:
        return None
    diffs = []
    by_fold_map: dict[int, list[float]] = {}
    sources = []
    for f, r in keys:
        lhs = by_key[(f, r, left_arm)]
        rhs = by_key[(f, r, right_arm)]
        if lhs["initial"] != rhs["initial"]:
            raise ValueError("Unmatched initial observations")
        d = lhs["score"]["regret"] - rhs["score"]["regret"]
        diffs.append(d)
        by_fold_map.setdefault(f, []).append(d)
        winner = lhs["score"]["best_id"]
        src = next(
            (
                ("BO" if step["batch"][0] == winner else ("hypothesis" if step.get("override", True) else "batch_bo"))
                for step in lhs["rounds"]
                if winner in step["batch"]
            ),
            "initial",
        )
        sources.append(src)

    fold_means = [mean(by_fold_map[f]) for f in sorted(by_fold_map)]
    rng = np.random.default_rng([SEED, hash((left_arm, right_arm)) & 0xFFFFFFFF])
    boot = rng.choice(fold_means, size=(BOOT_DRAWS, len(fold_means)), replace=True).mean(axis=1)
    return {
        "n": len(diffs),
        "mean": mean(diffs),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "by_fold": fold_means,
        "better": sum(v < 0 for v in diffs),
        "same": diffs.count(0),
        "worse": sum(v > 0 for v in diffs),
        "wins_from_hypothesis": sum(
            v < 0 and s == "hypothesis" for v, s in zip(diffs, sources, strict=True)
        ),
    }


def summarize_tests(items: list[dict]) -> dict:
    if not items:
        return {"n": 0}
    n = len(items)
    by_round = {}
    for rnd in range(1, ROUNDS + 1):
        sub = [x for x in items if x["round"] == rnd]
        if sub:
            by_round[str(rnd)] = {
                "n": len(sub),
                "both": sum(x["both"] for x in sub),
                "history_both": sum(x["history_both"] for x in sub),
                "override": sum(x["override"] for x in sub),
            }
    return {
        "n": n,
        "mean_batch_gain_vs_kb": mean(x["batch_gain_vs_kb"] for x in items),
        "override": sum(x["override"] for x in items),
        "kind_2d": sum(x["kind"] == "2D" for x in items),
        **{
            k: sum(x[k] for x in items)
            for k in ("hit", "general", "both", "history_both", "beat_kb")
        },
        "by_round": by_round,
    }


def build(rows: list[dict], results: list[dict], calls: dict[str, dict]) -> dict:
    tests: list[dict] = []
    controls_all: list[dict] = []
    controls_by_ads: dict[str, list[dict]] = {label: [] for label, _ in ADSORBATES}
    done_controls: set[tuple[int, int]] = set()

    for r in results:
        fold = r["fold"]
        subset = rows[fold * N : (fold + 1) * N]
        r["score"] = score(subset, r)
        if r["arm"] in ("D1", "D2"):
            tests.extend(check_hypotheses(subset, r))
        key = (fold, r["repeat"])
        if key not in done_controls:
            done_controls.add(key)
            ctrl = random_control(subset, fold, r["repeat"])
            controls_all.extend(ctrl)
            controls_by_ads[r["adsorbate"]].extend(ctrl)

    present_arms = [a for a in ARMS if any(r["arm"] == a for r in results)]
    metrics: dict = {"arms": present_arms, "adsorbates": [label for label, _ in ADSORBATES]}
    for arm in present_arms:
        metrics[arm] = summary([r["score"] for r in results if r["arm"] == arm])
    metrics["random"] = summary(controls_all)

    # Per-adsorbate breakdown
    by_ads: dict[str, dict] = {}
    for label, _ in ADSORBATES:
        entry = {}
        for arm in present_arms:
            entry[arm] = summary([r["score"] for r in results if r["arm"] == arm and r["adsorbate"] == label])
        entry["random"] = summary(controls_by_ads[label])
        by_ads[label] = entry
    metrics["by_adsorbate"] = by_ads

    # Paired causal comparisons
    by_key = {(r["fold"], r["repeat"], r["arm"]): r for r in results}
    comparisons = {}
    for name, lhs, rhs in (
        ("B2_minus_B1", "B2", "B1"),
        ("D1_minus_B2", "D1", "B2"),
        ("D2_minus_B2", "D2", "B2"),
        ("D2_minus_D1", "D2", "D1"),
        ("D2_minus_B1", "D2", "B1"),
    ):
        comp = paired_comparison(by_key, lhs, rhs)
        if comp is not None:
            comparisons[name] = comp
    metrics["comparisons"] = comparisons

    # Hypothesis diagnostics per arm
    metrics["tests"] = {
        arm: summarize_tests([t for t in tests if t["arm"] == arm])
        for arm in ("D1", "D2")
        if any(t["arm"] == arm for t in tests)
    }

    # Usage accounting
    usage = {}
    for arm in ("D1", "D2"):
        records = [c for c in calls.values() if ("override" in c["answer"]) == (arm == "D2")]
        if records:
            usage[arm] = {
                "calls": len(records),
                "seconds_sum": round(sum(c["seconds"] for c in records), 3),
                **{
                    k: sum(c["usage"].get(k, 0) for c in records)
                    for k in ("input_tokens", "output_tokens", "reasoning_output_tokens")
                },
            }
    metrics["usage"] = usage

    metrics["attainable"] = [
        {
            "fold": i,
            "adsorbate": fold_meta(i)[0],
            "local_fold": fold_meta(i)[1],
            "count": sum(abs(r["dft"] - TARGET) <= TOL for r in rows[i * N : (i + 1) * N]),
        }
        for i in range(FOLDS)
    ]

    write_json(OUT / "metrics.json", metrics)
    if tests:
        with (OUT / "hypotheses.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(tests[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(tests)

    data = {
        "metrics": metrics,
        "tests": tests,
        "campaigns": results,
        "rows": rows,
        "budgets": BUDGETS,
        "target": TARGET,
        "tol": TOL,
        "size": N,
    }
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    write_report(OUT, template, data, "/hypothesis-v2")
    return metrics
