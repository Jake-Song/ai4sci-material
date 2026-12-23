"""Run finite-pool baselines and matched CLI campaigns, resuming at seed boundaries."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from replay import BASELINES, DATA, LLMS, PROVIDERS, campaign, cli_backend, load


def next_seed(path, meta, strategy, limit):
    if not path.exists():
        return 0
    count = 0
    with path.open() as f:
        for seed, line in enumerate(f):
            row = json.loads(line)
            expected = dict(meta, seed=seed, strategy=strategy)
            if seed >= limit or not expected.items() <= row.items():
                raise ValueError(f"Incompatible previous results in {path}")
            count += 1
    return count


def run_group(args, provider=None):
    backend = cli_backend(provider) if provider else None
    directory = args.out / provider if provider else args.out
    directory.mkdir(parents=True, exist_ok=True)
    strategies = LLMS if backend else BASELINES
    limit = args.llm_seeds if backend else args.seeds
    tasks = []
    for name in ("drop", "spin"):
        pool, target = load(name)
        digest = hashlib.sha256((DATA / f"{name}.csv").read_bytes()).hexdigest()
        meta = {"dataset": name, "csv_sha256": digest, "model": None}
        if backend:
            meta.update(provider=provider, model=backend.model, effort=backend.effort)
        for strategy in strategies:
            path = directory / f"{name}_{strategy}.jsonl"
            start = next_seed(path, meta, strategy, limit) if args.resume else 0
            tasks.append((path, pool, target, strategy, meta, start))

    # Finish all conditions for a seed before advancing to the next one.
    for seed in range(limit):
        for path, pool, target, strategy, meta, start in tasks:
            if seed < start:
                continue
            result = campaign(pool, target, strategy, seed, backend)
            result.update(meta)
            with path.open("a" if args.resume or seed else "w") as f:
                f.write(json.dumps(result, allow_nan=False) + "\n")
            if backend or seed + 1 == limit:
                print(path, f"{seed+1}/{limit}", flush=True)


def run(args):
    if not 0 <= args.llm_seeds <= args.seeds or args.seeds < 1:
        raise ValueError("Require 0 <= llm-seeds <= seeds and positive seeds")
    if args.only_llm and not args.llm_seeds:
        raise ValueError("--only-llm requires --llm-seeds")
    torch.set_num_threads(1)
    if not args.only_llm:
        run_group(args)
    if args.llm_seeds:
        for provider in args.providers:
            run_group(args, provider)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/real_sdl"))
    parser.add_argument("--seeds", type=int, default=256)
    parser.add_argument("--llm-seeds", type=int, default=0)
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only-llm", action="store_true")
    args = parser.parse_args()
    if len(set(args.providers)) != len(args.providers):
        parser.error("Each provider may only appear once")
    run(args)
