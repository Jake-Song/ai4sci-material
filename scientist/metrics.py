"""AI Scientist v1. Keep physical units and task scores alongside the macro average."""

from collections import defaultdict
from statistics import mean

from common.sdl import TASKS

TRACKS = {"random": "무작위", "balanced": "고정 계획", "active": "적응형 계획"}


def paired_difference(deltas):
    """Matched bootstrap over entire seeds, preserving the within-seed correlations."""
    import numpy as np

    values = np.asarray(deltas)
    result = {"mean": float(values.mean()), "ci95": None}
    if len(values) >= 10:
        rng = np.random.default_rng(42)
        # Bound temporary memory even for a large number of simulations.
        bootstrap = np.concatenate(
            [rng.choice(values, size=(100, len(values))).mean(axis=1) for _ in range(20)]
        )
        result["ci95"] = np.percentile(bootstrap, [2.5, 97.5]).tolist()
    return result


def points(task, s):
    if task == "design":
        quality = s["best"] / s["peak"]
    elif task == "causal":
        scale = s["null_rmse"]
        prediction = scale / (scale + s["rmse"]) if scale else float(s["rmse"] == 0)
        quality = (s["f1"] + prediction) / 2
    elif task == "discovery":
        quality = (s["correct"] + 1 / (1 + s["nrmse"])) / 2
    elif task == "recovery":
        quality = (s["correct"] + s["recovered"]) / 2
    else:
        raise ValueError(task)
    return 100 * quality


def summarize_group(task, rows):
    scores = [r["score"] for r in rows]
    fields = {
        "design": ("best", "regret", "hit"),
        "causal": ("precision", "recall", "f1", "rmse", "revisions"),
        "discovery": ("correct", "rmse", "nrmse", "revisions"),
        "recovery": ("correct", "recovered"),
    }
    row = {k: mean(float(s[k]) for s in scores) for k in fields[task]}
    row.update(
        count=len(rows),
        policy=rows[0]["policy"],
        label=rows[0]["label"],
        track=rows[0]["track"],
        points=mean(points(task, s) for s in scores),
        spent=mean(r["spent"] for r in rows),
    )
    if "direct" in rows[0]:
        direct = [r["direct"] for r in rows]
        row["direct"] = {"points": mean(points(task, s) for s in direct)}
        for key in ("f1", "rmse") if task == "causal" else ("correct", "nrmse"):
            row["direct"][key] = mean(float(s[key]) for s in direct)
    if task == "design":
        row["method"] = rows[0]["settings"]["method"]
        row["hot_cost"] = mean(
            sum(h["cost"] for h in r["history"] if h["temp"] != 85) for r in rows
        )
        row["confirmed"] = mean(sum(h["temp"] == 85 for h in r["history"]) for r in rows)
    elif task == "causal":
        hits = [s["first_hit"] for s in scores if s["first_hit"] is not None]
        row.update(
            first_hit=mean(hits) if hits else None,
            success_rate=len(hits) / len(rows),
            initial_f1=mean(s["curve"][0] for s in scores),
        )
    elif task == "recovery":
        costs = [s["recovery_cost"] for s in scores if s["recovered"]]
        row["recovery_cost"] = mean(costs) if costs else None
    if task in ("discovery", "recovery"):
        groups = defaultdict(list)
        for r in rows:
            groups[str(r["scenario"])].append(r["score"])
        row["scenarios"] = [
            {
                "name": name,
                "count": len(ss),
                "points": mean(points(task, s) for s in ss),
                **{k: mean(float(s[k]) for s in ss) for k in fields[task]},
            }
            for name, ss in sorted(groups.items())
        ]
    return row


def summarize(spec, runs):
    """Match seeds before comparing. Both coatings contribute equally to the A score."""
    data = {**spec, "tasks": {}, "leaderboard": []}
    grouped = defaultdict(list)
    by_track = defaultdict(dict)
    for row in runs:
        task, policy = row["task"], row["policy"]
        method = row["settings"].get("method")
        grouped[task, method, policy].append(row)
        if row["track"]:
            group = by_track[row["track"]]
            key = (task, method, row["settings"]["seed"])
            if key in group:
                raise ValueError("Duplicate result for task and seed")
            group[key] = points(task, row["score"])
    for (task, method, policy), rows in grouped.items():
        if [r["settings"]["seed"] for r in rows] != list(range(spec["seeds"])):
            raise ValueError("Unmatched seed set")
        entry = data["tasks"].setdefault(task, {"budget": spec["budgets"][task], "rows": []})
        if task == "design":
            entry["costs"] = spec["costs"]
        entry["rows"].append(summarize_group(task, rows))

    def macro(scores, seed):
        design = mean(scores["design", coating, seed] for coating in ("drop", "spin"))
        return mean([design] + [scores[t, None, seed] for t in TASKS if t != "design"])

    for track, results in by_track.items():
        averages = {}
        for task in TASKS:
            samples = [v for (t, _, _), v in results.items() if t == task]
            if len(samples) == spec["seeds"] * (2 if task == "design" else 1):
                averages[task] = mean(samples)
        if len(averages) == len(TASKS):
            baseline = by_track["balanced"]
            delta = [macro(results, i) - macro(baseline, i) for i in range(spec["seeds"])]
            data["leaderboard"].append(
                {
                    "track": track,
                    "label": TRACKS.get(track, track),
                    "scores": averages,
                    "total": mean(averages.values()),
                    "vs_balanced": paired_difference(delta),
                }
            )
    data["leaderboard"].sort(key=lambda r: -r["total"])
    return data
