"""Repeat all archived OC20 Codex requests with max effort and fixed baselines."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import spatial
import codex_predict as codex
import numpy as np
import report
import spatial_report
from common import codex as client
from common.oc20 import CACHE, OUTPUT
from common.artifacts import write_json
from spatial_inputs import prepare
from spatial_pairs import pair_batches, pair_rows, pair_score, select_pairs, verify_pairs

MAX_RECORD = Path(__file__).with_name("data") / "max.json"


def requests(pilot, study, examples, views, pairs):
    """Reconstruct exactly the low prompts, including the independent repeat."""
    for call in pilot["calls"]:
        start = call["start"]
        rows = pilot["rows"][start:start + call["count"]]
        hints = [r["predictions"]["escn"] for r in rows] if call["method"] == "hybrid" else None
        yield "pilot", call, codex.make_prompt(examples, rows, hints)
    for call, batch in zip(study["calls"], spatial.plan(pilot, examples, views), strict=True):
        yield "spatial", call, batch[3]
    for call, batch in zip(study["pairs"]["calls"], pair_batches(pairs), strict=True):
        yield "pairs", call, batch[3]


def check_request(job, effort, meta):
    _, call, prompt = job
    key = codex.request_spec(prompt, call["count"], call["cli"], effort=effort).key
    if (meta["model"], meta["effort"], meta["cli"], meta["request_sha256"]) != (
            client.MODEL, effort, call["cli"], key):
        raise ValueError("Model, effort, CLI or prompt mismatch")


def predict(job):
    group, call, prompt = job
    values, meta = codex.run_batch(prompt, call["count"], call["cli"], effort="max",
                                   cache_root=CACHE / "max" / group)
    return {"group": group, "values": values, "meta": meta}


def collect(jobs, workers):
    version = client.version()
    if any(call["cli"] != version for _, call, _ in jobs):
        raise ValueError("Use the original Codex CLI version")
    answers = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(predict, jobs[i]): i for i in reversed(range(len(jobs)))}
        for n, future in enumerate(as_completed(pending), 1):
            i = pending[future]
            group, call, _ = jobs[i]
            try:
                answers[i] = future.result()
            except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
                print(f"Failed {i}: {exc}", flush=True)
                if n == 1:
                    for task in pending:
                        task.cancel()
                    raise
                continue
            print(f"{n}/{len(jobs)} {group} {i} {answers[i]['meta']['seconds']}s", flush=True)
    if None in answers:
        raise RuntimeError("Incomplete run. Run again to retry missing batches.")
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT / "max")
    args = parser.parse_args()
    pilot, examples, views, errors = prepare()
    study = json.loads(spatial.ARCHIVE.read_text())
    pairs = select_pairs()
    spatial.verify(study, pilot, examples, views)
    verify_pairs(study["pairs"], pairs, pilot["calls"][0]["cli"])
    jobs = list(requests(pilot, study, examples, views, pairs))
    for job in jobs:
        check_request(job, "low", job[1])
    print(f"Validated {len(jobs)} original requests", flush=True)
    answers = json.loads(MAX_RECORD.read_text()) if args.replay else collect(jobs, args.workers)
    pilot_max, study_max = apply_answers(jobs, answers, pilot, study)
    write_json(args.output / "max.json", answers)
    write_json(args.output / "pilot/predictions.json", pilot_max)
    report.build(args.output / "pilot")
    write_json(args.output / "spatial/spatial.json", study_max)
    choices = pair_rows(pairs, study_max["pairs"])
    spatial_report.build(args.output / "spatial", pilot_max, study_max, views, errors, choices)
    comparison = compare(pilot, study, pilot_max, study_max)
    comparison["pairs"] = {"low": pair_score(pair_rows(pairs, study["pairs"])),
                           "max": pair_score(choices)}
    write_json(args.output / "comparison.json", comparison)


def apply_answers(jobs, answers, pilot, study):
    """Replace just the Codex columns. Preserve eSCN, RF, GP, targets and pair order."""
    pilot, study = copy.deepcopy((pilot, study))
    study["protocol"]["baseline_pilot_sha256"] = study["protocol"].pop("pilot_sha256")
    for job, answer in zip(jobs, answers, strict=True):
        check_request(job, "max", answer["meta"])
        if answer["group"] != job[0] or len(answer["values"]) != job[1]["count"]:
            raise ValueError("Misaligned answer")
        if job[0] == "pairs" and any(v not in (0, 1) for v in answer["values"]):
            raise ValueError("Nonbinary choice")
        group, call, _ = job
        start, values = call["start"], answer["values"]
        if any(type(x) not in (int, float) or not np.isfinite(x) for x in values):
            raise ValueError("Expected finite predictions")
        if group == "pilot":
            for i, value in enumerate(values, start):
                pilot["rows"][i]["predictions"][call["method"]] = value
        elif group == "spatial":
            study["codex"][call["condition"]][start:start+len(values)] = values
        else:
            direction = "reverse" if call["reverse"] else "forward"
            study["pairs"][direction][start:start+len(values)] = list(map(int, values))
    calls = pilot["calls"] + study["calls"] + study["pairs"]["calls"]
    for call, answer in zip(calls, answers, strict=True):
        call.update(answer["meta"])
    return pilot, study


def compare(pilot, study, pilot_max, study_max):
    """Paired error differences, resampled by original prompt batch."""
    cfg = pilot["config"]
    blocks = np.arange(len(pilot["rows"])) // cfg["batch_size"]

    def losses(data, record):
        y = np.array([r["dft_eV"] for r in data["rows"]])
        pred = {k: np.array([r["predictions"][k] for r in data["rows"]])
                for k in ("codex", "hybrid")}
        pred.update({k: np.array(v) for k, v in record["codex"].items()})
        errors = {k: abs(v - y) for k, v in pred.items()}
        errors["full"] = (errors["codex"] + errors["repeat"]) / 2
        for key in ("repeat", *spatial.RIGID):
            errors["drift_" + key] = abs(pred[key] - pred["codex"])
        return errors

    def usage(data, record):
        calls = data["calls"] + record["calls"] + record["pairs"]["calls"]
        return {"calls": len(calls), "seconds_sum": round(sum(c["seconds"] for c in calls), 3),
                **{k: sum(c["usage"][k] for c in calls)
                   for k in ("input_tokens", "output_tokens", "reasoning_output_tokens")}}

    low, maximum = losses(pilot, study), losses(pilot_max, study_max)
    result = {}
    for k in low:
        delta = maximum[k] - low[k]
        result[k] = {"low": float(low[k].mean()), "max": float(maximum[k].mean()),
                     "improved": int((delta < -1e-6).sum()), "worse": int((delta > 1e-6).sum()),
                     **spatial_report.estimate(delta, blocks, cfg["seed"])}
    return {"max_minus_low_eV": result,
            "usage": {"low": usage(pilot, study), "max": usage(pilot_max, study_max)}}


if __name__ == "__main__":
    main()
