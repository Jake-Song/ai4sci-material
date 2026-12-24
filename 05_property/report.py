"""Score fully paired predictions and generate an offline HTML report."""
from __future__ import annotations

import argparse
import csv
import json
from html import escape
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from oc20 import OUTPUT
from predictors import write_json

METHODS = ("escn", "hybrid", "codex", "rf", "gp")
GROUPS = ("all", "val_id", "val_ood_both")


def interval(delta: np.ndarray, blocks: np.ndarray, seed: int) -> list[float] | None:
    """Bootstrap whole paired query batches, preserving dependence within each prompt."""
    _, indices, counts = np.unique(blocks, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        return None
    totals = np.bincount(indices, weights=delta)
    rng = np.random.default_rng([seed, 4])
    draws = rng.integers(len(counts), size=(5000, len(counts)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def score(data: dict) -> dict:
    rows, config = data["rows"], data["config"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique nonempty predictions")
    methods = set(rows[0]["predictions"])
    if "escn" not in methods or methods.difference(METHODS):
        raise ValueError("Missing reference or unknown arm")
    if any(set(r["predictions"]) != methods for r in rows):
        raise ValueError("Unpaired predictions")
    if any(sum(r["split"] == key for r in rows) != config["per_split"] for key in GROUPS[1:]):
        raise ValueError("Unexpected validation split count")
    if len(rows) != 2 * config["per_split"]:
        raise ValueError("Unexpected evaluation count")
    scores = {}
    for split in GROUPS:
        selected = [(i, row) for i, row in enumerate(rows) if split == "all" or row["split"] == split]
        blocks = np.array([i // config["batch_size"] for i, _ in selected])
        y = np.array([row["dft_eV"] for _, row in selected])
        pred = {k: np.array([r["predictions"][k] for _, r in selected])
                for k in METHODS if k in methods}
        if not all(np.isfinite(x).all() for x in (y, *pred.values())):
            raise ValueError("Nonfinite energy")
        stats = {}
        for key, values in pred.items():
            residual = values - y
            errors = abs(residual)
            delta = errors - abs(pred["escn"] - y)
            rho = None
            if np.ptp(y) > 0 and np.ptp(values) > 0:
                rho = float(spearmanr(y, values).statistic)
            stats[key] = {
                "n": len(values), "mae": float(errors.mean()), "median_ae": float(np.median(errors)),
                "rmse": float(np.sqrt(np.mean(residual ** 2))), "bias": float(residual.mean()),
                "spearman": rho, "mae_delta": float(delta.mean()),
                "delta_ci": interval(delta, blocks, config["seed"]),
                "better": int((delta < -1e-6).sum()), "worse": int((delta > 1e-6).sum()),
                "tied": int((abs(delta) <= 1e-6).sum()),
            }
        scores[split] = stats
    return scores


def curve_scores(data: dict) -> dict:
    rows = data["rows"]
    result = {}
    for size, estimates in data.get("learning_curve", {}).items():
        if set(estimates) != {"rf", "gp"} or any(len(x) != len(rows) for x in estimates.values()):
            raise ValueError("Incomplete learning curve")
        result[size] = {}
        for split in GROUPS:
            indices = [i for i, r in enumerate(rows) if split == "all" or r["split"] == split]
            result[size][split] = {
                key: float(np.mean([abs(values[i] - rows[i]["dft_eV"]) for i in indices]))
                for key, values in estimates.items()
            }
    return result


def build(output: Path) -> None:
    data = json.loads((output / "predictions.json").read_text())
    stats = score(data)
    curve = curve_scores(data)
    write_json(output / "metrics.json", stats)
    write_json(output / "learning_curve.json", curve)
    keys = list(stats["all"])
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        cols = ["id", "split", "row", "sid", "frame", "dft_eV"]
        writer.writerow(cols + [k + "_eV" for k in keys])
        for row in data["rows"]:
            writer.writerow([row[c] for c in cols] + [row["predictions"][k] for k in keys])
    for split, metrics in stats.items():
        print(split, "MAE (eV)", " ".join(f"{k}={v['mae']:.5f}" for k, v in metrics.items()))
    view = {"config": data["config"], "stats": stats, "rows": data["rows"], "curve": curve}
    encoded = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = Path(__file__).with_name("report.html").read_text()
    info = ""
    if data.get("calls"):
        call = data["calls"][0]
        info = f'<small>Codex {escape(call["model"])} · {escape(call["effort"])}</small>'
    html = html.replace("__CODEX_INFO__", info)
    page = output / "report.html"
    tmp = page.with_suffix(".tmp")
    tmp.write_text(html.replace("__BENCHMARK__", encoded.replace("<", "\\u003c")))
    tmp.replace(page)
    print(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "pilot")
    build(parser.parse_args().output)
