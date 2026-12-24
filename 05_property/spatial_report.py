"""Metrics and self-contained report for the 05 spatial controls."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from predictors import write_json
from report import GROUPS, interval
from spatial_inputs import CONDITIONS, RIGID, SHIFT
from spatial_pairs import pair_score


def prediction_rows(pilot: dict, record: dict) -> list[dict]:
    rows = []
    for i, r in enumerate(pilot["rows"]):
        row = {"id": r["id"], "split": r["split"], "dft_eV": r["dft_eV"]}
        for model in ("codex", "escn"):
            row[model + "_original"] = r["predictions"][model]
            for mode, series in record[model].items():
                row[f"{model}_{mode}"] = series[i]
        rows.append(row)
    return rows


def estimate(deltas: np.ndarray, blocks: np.ndarray, seed: int) -> dict:
    return {"mean": float(deltas.mean()), "ci95": interval(deltas, blocks, seed)}


def score_group(rows: list[dict], cfg: dict, split: str) -> dict:
    """Resample the same prompt blocks, do not count individual predictions as independent."""
    selected = [(i, r) for i, r in enumerate(rows) if split == "all" or r["split"] == split]
    blocks = np.array([i // cfg["batch_size"] for i, _ in selected])
    seed = cfg["seed"]
    truth = np.array([r["dft_eV"] for _, r in selected])
    result = {"n": len(selected)}
    escn_modes = ("repeat", *RIGID, "seed")
    for model, modes in (("codex", CONDITIONS), ("escn", escn_modes)):
        pred = {k: np.array([r[model + "_" + k] for _, r in selected])
                for k in ("original", *modes)}
        drift = {k: abs(values - pred["original"]) for k, values in pred.items()}
        errors = {k: abs(values - truth) for k, values in pred.items()}
        result[model] = {}
        for name, values in pred.items():
            rho = None
            if np.ptp(truth) > 0 and np.ptp(values) > 0:
                rho = float(spearmanr(truth, values).statistic)
            metrics = {
                "mae": float(errors[name].mean()),
                "median_ae": float(np.median(errors[name])), "spearman": rho,
                "drift": float(drift[name].mean()), "median_drift": float(np.median(drift[name])),
                "max_drift": float(drift[name].max()), "over_0.1": int((drift[name] > 0.1 + 1e-12).sum()),
                "over_0.5": int((drift[name] > 0.5 + 1e-12).sum()),
            }
            if name in RIGID:
                metrics["excess_drift"] = estimate(drift[name] - drift["repeat"], blocks, seed)
                vs_both = (drift[name] + abs(values - pred["repeat"])) / 2
                metrics["symmetric_excess"] = estimate(vs_both - drift["repeat"], blocks, seed)
            result[model][name] = metrics
        if model == "codex":
            # Two unmodified runs. Average their losses, not their forecasts.
            full = (errors["original"] + errors["repeat"]) / 2
            result["input"] = {
                "full_mae": float(full.mean()),
                "summary_minus_full": estimate(errors["summary"] - full, blocks, seed),
                "composition_minus_full": estimate(errors["composition"] - full, blocks, seed),
                "composition_minus_summary": estimate(errors["composition"] - errors["summary"], blocks, seed),
            }
    return result


def export_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(output: Path, pilot: dict, record: dict, views: dict, errors: dict,
          pairs: list[dict]) -> None:
    rows = prediction_rows(pilot, record)
    scores = {k: score_group(rows, pilot["config"], k) for k in GROUPS}
    export_csv(output / "predictions.csv", rows)
    export_csv(output / "pairs.csv", [{k: v for k, v in p.items() if k != "atoms"} for p in pairs])
    for split in GROUPS:
        chosen = [p for p in pairs if split == "all" or p["split"] == split]
        scores[split]["pairs"] = pair_score(chosen)
    data = {"scores": scores, "max_distance_error_A": errors}
    write_json(output / "metrics.json", data)
    print("Codex MAE and mean absolute change (eV)")
    for name, metrics in scores["all"]["codex"].items():
        print(f"{name:12} {metrics['mae']:.6f} {metrics['drift']:.6f}")
    # The CSV stays compact. Embed both views' actual coordinates for offline inspection.
    for i, row in enumerate(rows):
        row["atoms"] = {mode: view[i]["structure"]["atoms"] for mode, view in views.items()}
    data.update({"rows": rows, "pairs": pairs, "translation": SHIFT,
                 "batch": pilot["config"]["batch_size"], "shots": pilot["config"]["shots"]})
    encoded = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    html = Path(__file__).with_name("spatial.html").read_text()
    call = record["calls"][0]
    html = html.replace("__MODEL__", call["model"]).replace("__EFFORT__", call["effort"])
    page = output / "report.html"
    tmp = page.with_suffix(".tmp")
    tmp.write_text(html.replace("__STUDY__", encoded.replace("<", "\\u003c")))
    tmp.replace(page)
    print(page)
