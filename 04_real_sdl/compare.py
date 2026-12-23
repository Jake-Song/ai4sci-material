"""Compare the same seeds across all requested CLI providers and baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from replay import BASELINES, DATA, LLMS, PROVIDERS


def matched_rows(root, dataset, providers):
    digest = hashlib.sha256((DATA / f"{dataset}.csv").read_bytes()).hexdigest()
    groups = {}
    starts = {}
    prompts = {}
    conditions = set()
    for provider in (None, *providers):
        directory = root / provider if provider else root
        for strategy in LLMS if provider else BASELINES:
            path = directory / f"{dataset}_{strategy}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if not rows:
                raise ValueError(f"No results in {path}")
            for seed, row in enumerate(rows):
                if (row["seed"], row["dataset"], row["csv_sha256"], row["strategy"], row.get("provider")) != (
                    seed, dataset, digest, strategy, provider
                ):
                    raise ValueError(f"Inconsistent metadata in {path}")
                conditions.add((row.get("simulator"), json.dumps(row.get("settings"), sort_keys=True)))
                if len(conditions) > 1:
                    raise ValueError(f"Mixed experiment settings in {path}")
                first = row["rounds"][0]["ids"]
                if first != starts.setdefault(seed, first):
                    raise ValueError(f"Initial observations differ in {path}")
                if provider:
                    prompt = row["rounds"][1]["calls"][0]["prompt_sha256"]
                    if prompt != prompts.setdefault((seed, strategy), prompt):
                        raise ValueError(f"First decision prompts differ in {path}")
            groups[provider, strategy] = rows
    count = min(map(len, groups.values()))
    return {key: rows[:count] for key, rows in groups.items()}


def dashboard_data(root):
    """Only publish matched observations, without model responses or account metadata."""
    paired = {name: matched_rows(root, name, PROVIDERS) for name in ("drop", "spin")}
    count = min(len(rows) for groups in paired.values() for rows in groups.values())
    datasets = {}
    for name, groups in paired.items():
        if next(iter(groups.values()))[0].get("simulator"):
            raise ValueError("Use the replay results for the empirical comparison dashboard")
        with (DATA / f"{name}.csv").open() as f:
            samples = list(csv.DictReader(f))
        ranking = sorted(samples, key=lambda r: -float(r["hours_85"]))
        runs = []
        for (provider, strategy), rows in groups.items():
            for row in rows[:count]:
                runs.append({
                    "provider": provider or "baseline", "strategy": strategy,
                    "model": row["model"], "seed": row["seed"], "hit": row["hit"],
                    "best": row["best"], "regret": row["regret"],
                    "recommended": row["recommended"],
                    "rounds": [{"ids": step["ids"], "hours": step["hours"],
                                "seconds": sum(c["seconds"] for c in step["calls"])}
                               for step in row["rounds"]],
                })
        datasets[name] = {"runs": runs, "peak": float(ranking[0]["hours_85"]),
                          "top": [int(r["id"]) for r in ranking[:3]]}
    return {"count": count, "datasets": datasets}


def report(root, providers):
    for name in ("drop", "spin"):
        groups = matched_rows(root, name, providers)
        first = next(iter(groups.values()))[0]
        label = f" · 모의 실험 ({first['simulator']})" if first.get("simulator") else ""
        print(f"## {name}{label}\n")
        print("| CLI | 전략 | 시드 수 | 상위 3개 발견 횟수 | 평균 최고 T80 (h) | 평균 regret (h) | 평균 CLI 시간 (초/실험) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for (provider, strategy), rows in groups.items():
            total = sum(c["seconds"] for r in rows for step in r["rounds"] for c in step["calls"])
            seconds = f"{total / len(rows):.1f}" if provider else "–"
            print(f"| {provider or '기준'} | {strategy} | {len(rows)} | {sum(r['hit'] for r in rows)} "
                  f"| {mean(r['best'] for r in rows):.1f} | {mean(r['regret'] for r in rows):.1f} | {seconds} |")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/real_sdl"))
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=PROVIDERS)
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    report(args.out, () if args.baselines_only else args.providers)
