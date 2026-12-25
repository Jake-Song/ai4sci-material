"""Run Lab 04 multi-adsorbate benchmark: baselines, live LLM v2, or verified replay."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from advisor import DEFAULT_EFFORT, Advisor
from common import codex, oc20
from common.artifacts import write_json
from pool import ADSORBATES, ESCN_SEED, FOLDS, FOLDS_PER_ADS, N, OUT, SEED, SPLIT, make_rows, prepare, select
from scoring import build
from search import ARMS, REPEATS, ROUNDS, campaign

DATA = Path(__file__).resolve().parent / "data"
BASELINE_ARMS = ("A", "B1", "B2")


def check_pool(record: dict) -> None:
    expected_meta = (
        SPLIT,
        SEED,
        [label for label, _ in ADSORBATES],
        FOLDS_PER_ADS,
        N,
        oc20.WEIGHTS_SHA,
        oc20.SHARDS[SPLIT][1],
        ESCN_SEED,
    )
    actual_meta = (
        record["split"],
        record["seed"],
        record["adsorbates"],
        record["folds_per_adsorbate"],
        record["size"],
        record["weights"],
        record["shard"],
        record["escn_seed"],
    )
    if actual_meta != expected_meta:
        raise ValueError("Pool metadata mismatch")
    expected = make_rows(select(), [r["gnn"] for r in record["rows"]])
    if expected != record["rows"]:
        raise ValueError("Pool structures, descriptors, or DFT labels changed")


def run_one(rows: list[dict], fold: int, repeat: int, arm: str, cli: str | None, archive: dict | None, effort: str):
    advisor = Advisor(cli, archive, effort=effort) if arm in ("D1", "D2") else None
    result = campaign(rows, fold, repeat, arm, ask=advisor)
    return result, (advisor.calls if advisor else {})


def run(
    rows: list[dict],
    arms: tuple[str, ...],
    cli: str | None,
    archive: dict | None,
    effort: str,
    workers: int,
) -> tuple[list[dict], dict[str, dict]]:
    calls: dict[str, dict] = {}
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for fold in range(FOLDS):
            subset = rows[fold * N : (fold + 1) * N]
            for arm in arms:
                for repeat in range(REPEATS):
                    tasks.append(pool.submit(run_one, subset, fold, repeat, arm, cli, archive, effort))
        done = 0
        total = len(tasks)
        for task in as_completed(tasks):
            result, extra = task.result()
            results.append(result)
            calls.update(extra)
            done += 1
            if done % 6 == 0 or done == total:
                print(f"Completed {done}/{total} campaigns (arm={result['arm']} fold={result['fold']+1})", flush=True)

    llm_arms = [a for a in arms if a in ("D1", "D2")]
    expected_calls = FOLDS * REPEATS * ROUNDS * len(llm_arms)
    if len(calls) != expected_calls:
        raise ValueError(f"Expected {expected_calls} LLM calls, got {len(calls)}")
    if archive is not None and calls != archive:
        raise ValueError("Replayed calls do not match archive")

    arm_order = {a: i for i, a in enumerate(ARMS)}
    results.sort(key=lambda r: (r["fold"], r["repeat"], arm_order[r["arm"]]))
    return results, dict(sorted(calls.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baselines-only", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--effort", default=DEFAULT_EFFORT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--escn-workers", type=int, default=8)
    args = parser.parse_args()

    pool_path = (DATA / "pool.json") if (args.replay and (DATA / "pool.json").is_file()) else (OUT / "pool.json")
    if not pool_path.is_file():
        if args.replay:
            raise FileNotFoundError(f"Missing {pool_path} for replay")
        record = prepare(workers=args.escn_workers)
    else:
        record = json.loads(pool_path.read_text(encoding="utf-8"))
        check_pool(record)

    rows = record["rows"]
    if args.baselines_only:
        results, calls = run(rows, BASELINE_ARMS, cli=None, archive=None, effort=args.effort, workers=1)
    elif args.replay:
        calls_path = (DATA / "calls.json") if (DATA / "calls.json").is_file() else (OUT / "calls.json")
        saved = json.loads(calls_path.read_text(encoding="utf-8"))
        cli = saved["cli"]
        effort = saved.get("effort", args.effort)
        results, calls = run(rows, ARMS, cli=cli, archive=saved["calls"], effort=effort, workers=1)
    else:
        cli = codex.version()
        results, calls = run(rows, ARMS, cli=cli, archive=None, effort=args.effort, workers=args.workers)
        write_json(OUT / "calls.json", {"cli": cli, "effort": args.effort, "calls": calls})

    write_json(OUT / "campaigns.json", results)
    metrics = build(rows, results, calls)
    print(json.dumps(metrics["comparisons"], indent=2, ensure_ascii=False))
    print(json.dumps(metrics["tests"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
