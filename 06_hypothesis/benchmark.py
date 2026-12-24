"""Matched four-policy search with blind OC20 DFT replay."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import Advisor
from common import codex, oc20
from common.artifacts import write_json
from common.geometry import prediction_path
from pool import DATA, FOLDS, OUT, SEED, SPLIT, N, make_rows, select
from search import REPEATS, ROUNDS, campaign


def check_pool(record):
    if (record["split"], record["seed"], record["weights"], record["shard"], record["escn_seed"]) != (
        SPLIT,
        SEED,
        oc20.WEIGHTS_SHA,
        oc20.SHARDS[SPLIT][1],
        42,
    ):
        raise ValueError("Wrong source or model")
    expected = make_rows(select(), [r["gnn"] for r in record["rows"]])
    if expected != record["rows"]:
        raise ValueError("OC20 structures, descriptors or labels changed")


def ready_folds():
    """Start isolated calls as whole folds finish during first-time eSCN inference."""
    samples = select()
    files = [prediction_path(oc20.geometry_key(s.geometry), 42, OUT / "cache") for s in samples]
    pending = set(range(FOLDS))
    deadline = time.monotonic() + 3600
    while pending:
        if time.monotonic() > deadline:
            raise TimeoutError("Run pool.py to finish eSCN predictions")
        for fold in sorted(pending):
            sl = slice(fold * N, (fold + 1) * N)
            if all(p.exists() for p in files[sl]):
                pending.remove(fold)
                yield fold, make_rows(samples[sl], [json.loads(p.read_text()) for p in files[sl]])
        if pending:
            time.sleep(4)


def run_one(rows, fold, repeat, arm, cli, archive):
    advisor = Advisor(cli, archive)
    result = campaign(rows, fold, repeat, arm, advisor)
    return result, advisor.calls


def run(folds, cli, archive, workers):
    calls, results = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for fold, rows in folds:
            print(f"Fold {fold + 1} ready", flush=True)
            for arm in "DCAB":
                for repeat in range(REPEATS):
                    tasks.append(pool.submit(run_one, rows, fold, repeat, arm, cli, archive))
        for task in as_completed(tasks):
            result, extra = task.result()
            results.append(result)
            calls.update(extra)
    if len(calls) != FOLDS * REPEATS * ROUNDS * 2 or (archive is not None and calls != archive):
        raise ValueError("Missing or extra advisor responses")
    results.sort(key=lambda r: (r["fold"], r["repeat"], r["arm"]))
    for b, c in zip(results[1::4], results[2::4], strict=True):
        if [r["batch"] for r in b["rounds"]] != [r["batch"] for r in c["rounds"]]:
            raise ValueError("Interpretation-only arm changed acquisition")
    return results, dict(sorted(calls.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--replay", action="store_true", help="Verify saved predictions without model calls"
    )
    modes.add_argument("--live", action="store_true", help="Use actual Codex CLI on cache misses")
    parser.add_argument("--follow", action="store_true", help="Consume pool.py caches as folds finish")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.follow and not args.live:
        parser.error("--follow requires --live")
    source = DATA if args.replay else OUT
    archive = None
    if args.replay:
        archive = json.loads((DATA / "calls.json").read_text())
        cli = next(iter(archive.values()))["cli"]
    else:
        cli = codex.version()
    if args.follow:
        folds = ready_folds()
    else:
        record = json.loads((source / "pool.json").read_text())
        check_pool(record)
        folds = [(i, record["rows"][i * N : (i + 1) * N]) for i in range(FOLDS)]
    results, calls = run(folds, cli, archive, args.workers)
    write_json(OUT / "calls.json", calls)
    write_json(OUT / "campaigns.json", results)
    if args.follow:
        return
    from scoring import build

    build(record["rows"], results, calls)


if __name__ == "__main__":
    main()
