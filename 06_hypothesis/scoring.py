"""Post-search scoring. The full oracle is used only here for diagnostics."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
from pool import FOLDS, OUT, SEED, N, write_json
from search import REPEATS, ROUNDS, START, TARGET, TOL, campaign, rank, regions

DRAWS = 100
BUDGETS = list(range(START, START + 2 * ROUNDS + 1, 2))


def score(rows, result):
    error = [abs(r["dft"] - TARGET) for r in rows]
    optimum = min(error)
    ids = list(result["initial"])
    best = [min(error[i] for i in ids)]
    for step in result["rounds"]:
        ids.extend(step["batch"])
        best.append(min(best[-1], *(error[i] for i in step["batch"])))
    if len(ids) != len(set(ids)) or len(ids) != BUDGETS[-1] or not all(0 <= i < N for i in ids):
        raise ValueError("Invalid budget")
    first = next((n for n, value in zip(BUDGETS, best) if value <= TOL), None)
    return {
        "curve": best,
        "hit": first is not None,
        "first": first,
        "top1": best[-1] == optimum,
        "regret": best[-1] - optimum,
        "best_id": min(ids, key=error.__getitem__),
    }


def summary(values):
    first = [s["first"] for s in values if s["hit"]]
    return {
        "n": len(values),
        "hits": len(first),
        "first_mean_if_hit": mean(first) if first else None,
        "mean_capped_cost": mean(s["first"] or BUDGETS[-1] for s in values),
        "top1": sum(s["top1"] for s in values),
        "mean_regret": mean(s["regret"] for s in values),
        "curve": [mean(col) for col in zip(*(s["curve"] for s in values), strict=True)],
        "hit_curve": [sum(s["hit"] and s["first"] <= n for s in values) for n in BUDGETS],
    }


def check_hypotheses(rows, result):
    public = [{"gnn": r["gnn"], "x": r["x"]} for r in rows]

    def residual(i):
        return rows[i]["dft"] - rows[i]["gnn"]

    def loss(i):
        return abs(rows[i]["dft"] - TARGET)

    seen = {i: rows[i]["dft"] for i in result["initial"]}
    tests = []
    for t, step in enumerate(result["rounds"], 1):
        proposal = step["proposal"]
        ranked, _ = rank(public, seen)
        options = regions(public, ranked)
        members = options[proposal["region"]]["ids"]
        first, nominee = step["batch"]
        if (
            members != step["members"]
            or first != ranked[0]
            or nominee != members[0]
            or len(members) < 2
        ):
            raise ValueError("Wrong or empty hypothesis test")
        direction = 1 if proposal["sign"] == "positive" else -1
        other = median(residual(i) for i in members[1:])
        observed_sign = 1 if median(residual(i) for i in seen) > 0 else -1
        hit = direction * residual(nominee) > 0
        general = direction * other > 0
        tests.append(
            {
                "fold": result["fold"],
                "repeat": result["repeat"],
                "round": t,
                **proposal,
                "id": nominee,
                "residual": residual(nominee),
                "other_n": len(members) - 1,
                "other_median": other,
                "hit": hit,
                "general": general,
                "both": hit and general,
                "history_both": observed_sign * residual(nominee) > 0 and observed_sign * other > 0,
                "beat_second": loss(nominee) < loss(ranked[1]),
                "batch_gain": min(loss(first), loss(ranked[1])) - min(loss(first), loss(nominee)),
            }
        )
        seen.update({i: rows[i]["dft"] for i in step["batch"]})
    return tests


def random_control(rows, fold, repeat):
    scores = []
    for trial in range(DRAWS):
        rng = np.random.default_rng([SEED, fold, repeat, trial, 1])
        path = campaign(rows, fold, repeat, "random", draw=rng)
        scores.append(score(rows, path))
    return scores


def build(rows, results, calls):
    metrics, tests, controls = {}, [], []
    for r in results:
        fold = r["fold"]
        subset = rows[fold * N : (fold + 1) * N]
        r["score"] = score(subset, r)
        if r["arm"] == "D":
            tests.extend(check_hypotheses(subset, r))
            controls.extend(random_control(subset, fold, r["repeat"]))
    for arm in "ABCD":
        metrics[arm] = summary([r["score"] for r in results if r["arm"] == arm])
    metrics["random"] = summary(controls)
    paired = []
    sources = []
    for i in range(0, len(results), 4):
        a, b, c, d = results[i : i + 4]
        if [r["arm"] for r in (a, b, c, d)] != list("ABCD") or b["score"] != c["score"]:
            raise ValueError("Strategy grouping changed")
        if any(a[k] != r[k] for r in (b, c, d) for k in ("fold", "repeat", "initial")):
            raise ValueError("Unmatched starting observations")
        paired.append(d["score"]["regret"] - b["score"]["regret"])
        winner = d["score"]["best_id"]
        source = next(
            (
                ("BO" if step["batch"][0] == winner else "hypothesis")
                for step in d["rounds"]
                if winner in step["batch"]
            ),
            "initial",
        )
        sources.append(source)
    metrics["D_minus_B"] = {
        "differences": paired,
        "mean": mean(paired),
        "by_fold": [mean(paired[i : i + REPEATS]) for i in range(0, len(paired), REPEATS)],
        "better": sum(v < 0 for v in paired),
        "same": paired.count(0),
        "worse": sum(v > 0 for v in paired),
        "D_best_sources": sources,
        "wins_from_hypothesis": sum(
            diff < 0 and source == "hypothesis" for diff, source in zip(paired, sources, strict=True)
        ),
    }
    # Both starts use the same 100 structures. Resample groups, not ten independent runs.
    grouped = metrics["D_minus_B"]["by_fold"]
    samples = [mean(v) for v in product(grouped, repeat=FOLDS)]
    metrics["D_minus_B"]["ci95"] = np.percentile(samples, [2.5, 97.5]).tolist()
    metrics["tests"] = {
        "n": len(tests),
        "mean_batch_gain": mean(t["batch_gain"] for t in tests),
        **{
            k: sum(t[k] for t in tests)
            for k in ("hit", "general", "both", "history_both", "beat_second")
        },
    }
    metrics["usage"] = {}
    for arm in "CD":
        records = [c for c in calls.values() if ("hypothesis" in c["answer"]) == (arm == "D")]
        metrics["usage"][arm] = {
            "calls": len(records),
            "seconds_sum": round(sum(c["seconds"] for c in records), 3),
            **{
                k: sum(c["usage"][k] for c in records)
                for k in ("input_tokens", "output_tokens", "reasoning_output_tokens")
            },
        }
    metrics["attainable"] = [
        sum(abs(r["dft"] - TARGET) <= TOL for r in rows[i * N : (i + 1) * N]) for i in range(FOLDS)
    ]
    write_json(OUT / "metrics.json", metrics)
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
    template = Path(__file__).with_name("report.html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (OUT / "report.html").write_text(template.replace("__STUDY__", encoded.replace("<", "\\u003c")))
    print(json.dumps(metrics, indent=2))
