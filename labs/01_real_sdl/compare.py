"""Compare the same seeds across all requested CLI providers and baselines."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from joint import profiles
from process_lab import JOINT_VERSION, MODEL_VERSION, Process
from common.llm import PROVIDERS
from replay import BASELINES, DATA, LLMS, ReplayLab, load


def matched_rows(root, dataset, providers):
    digest = hashlib.sha256((DATA / f"{dataset}.csv").read_bytes()).hexdigest()
    groups = {}
    starts = {}
    rankings = {}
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
                if row.get("simulator") not in (MODEL_VERSION, JOINT_VERSION) or row["settings"]["method"] != dataset:
                    raise ValueError(f"Expected {MODEL_VERSION} results in {path}")
                conditions.add((row.get("simulator"), json.dumps(row.get("settings"), sort_keys=True)))
                if len(conditions) > 1:
                    raise ValueError(f"Mixed experiment settings in {path}")
                initial = row["rounds"][0]
                first = (initial["ids"], initial["hours"], initial.get("profiles"), initial["process"])
                if first != starts.setdefault(seed, first):
                    raise ValueError(f"Initial observations differ in {path}")
                if row["simulator"] == JOINT_VERSION:
                    if row["settings"]["profiles"] != profiles(dataset):
                        raise ValueError(f"Unexpected process grid in {path}")
                    if row["ranking"] != rankings.setdefault(seed, row["ranking"]):
                        raise ValueError(f"Different joint rankings in {path}")
                if provider:
                    prompt = row["rounds"][1]["calls"][0]["prompt_sha256"]
                    if prompt != prompts.setdefault((seed, strategy), prompt):
                        raise ValueError(f"First decision prompts differ in {path}")
            groups[provider, strategy] = rows
    count = min(map(len, groups.values()))
    return {key: rows[:count] for key, rows in groups.items()}


def dashboard_data(root, providers=PROVIDERS):
    """Only publish matched observations, without model responses or account metadata."""
    paired = {name: matched_rows(root, name, providers) for name in ("drop", "spin")}
    versions = {rows[0]["simulator"] for groups in paired.values() for rows in groups.values()}
    if len(versions) != 1:
        raise ValueError("Mixed simulator versions")
    version = versions.pop()
    count = min(len(rows) for groups in paired.values() for rows in groups.values())
    datasets = {}
    for name, groups in paired.items():
        settings = next(iter(groups.values()))[0]["settings"]
        pool, references = load(name)
        rankings = []
        for seed in range(count):
            if version == JOINT_VERSION:
                rankings.append(next(iter(groups.values()))[seed]["ranking"])
                continue
            lab = ReplayLab(references, pool, Process(seed=seed, **settings))
            values = lab.evaluation_values()
            top = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:3]
            rankings.append({"peak": float(values[top[0]]), "top": [i+1 for i in top]})
        runs = []
        for (provider, strategy), rows in groups.items():
            for row in rows[:count]:
                runs.append({
                    "provider": provider or "baseline", "strategy": strategy,
                    "model": row["model"], "seed": row["seed"], "hit": row["hit"],
                    "best": row["best"], "regret": row["regret"],
                    "recommended": row["recommended"],
                    "rounds": [{"ids": step["ids"], "hours": step["hours"], "process": step["process"],
                                "profiles": step.get("profiles"),
                                "seconds": sum(c["seconds"] for c in step["calls"])}
                               for step in row["rounds"]],
                })
        datasets[name] = {"runs": runs, "rankings": rankings, "settings": settings}
    return {"count": count, "datasets": datasets, "simulator": version}


def report(root, providers):
    for name in ("drop", "spin"):
        groups = matched_rows(root, name, providers)
        first = next(iter(groups.values()))[0]
        print(f"## {name} · 모의 실험 ({first['simulator']})\n")
        cfg = first["settings"]
        if "profiles" in cfg:
            print(f"조성 64개 × 공정 {len(cfg['profiles'])}개 중 12개 조합 측정, 열화 85°C\n")
        else:
            spin = f", {cfg['rpm']} rpm" if name == "spin" else ""
            print(f"혼합 {cfg['mix_minutes']}분, 도포 {cfg['volume']} μL{spin}, "
                  f"열처리 {cfg['temperature']}°C {cfg['minutes']}분, 열화 85°C\n")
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
    parser.add_argument("--out", type=Path, default=Path("outputs/real_sdl/simulated"))
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=PROVIDERS)
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    report(args.out, () if args.baselines_only else args.providers)
