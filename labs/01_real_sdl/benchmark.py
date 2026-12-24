"""Run virtual-lab baselines and matched CLI campaigns, resuming at seed boundaries."""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joint
from process_lab import JOINT_VERSION, MODEL_VERSION, Process
from common.llm import PROVIDERS
from replay import BASELINES, DATA, LLMS, campaign, cli_backend, load


def next_seed(path, meta, strategy, limit):
    if not path.exists():
        return 0
    count = 0
    with path.open() as f:
        for seed, line in enumerate(f):
            row = json.loads(line)
            expected = dict(meta, seed=seed, strategy=strategy)
            if seed >= limit or row.get("simulator") != meta.get("simulator") or not expected.items() <= row.items():
                raise ValueError(f"Incompatible previous results in {path}")
            count += 1
    return count


def run_group(args, provider=None):
    adaptive = getattr(args, "joint", False)
    backend = None
    if provider:
        backend = cli_backend(provider, joint.PAIR_SCHEMA) if adaptive else cli_backend(provider)
    root = args.out / ("joint" if adaptive else "simulated")
    directory = root / provider if provider else root
    directory.mkdir(parents=True, exist_ok=True)
    strategies = LLMS if backend else BASELINES
    limit = args.llm_seeds if backend else args.seeds
    tasks = []
    for name in ("drop", "spin"):
        pool, target = load(name)
        digest = hashlib.sha256((DATA / f"{name}.csv").read_bytes()).hexdigest()
        meta = {"dataset": name, "csv_sha256": digest, "model": None}
        config = asdict(Process(name, mix_minutes=args.mix_minutes, volume=args.volume,
                                rpm=args.rpm, temperature=args.temperature, minutes=args.minutes))
        config.pop("seed")  # use the campaign seed
        if adaptive:
            if config != {k: v for k, v in asdict(Process(name)).items() if k != "seed"}:
                raise ValueError("Fixed process overrides cannot be combined with --joint")
            meta.update(simulator=JOINT_VERSION, settings={"method": name, "profiles": joint.profiles(name)})
        else:
            meta.update(simulator=MODEL_VERSION, settings=config)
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
            if adaptive:
                result = joint.campaign(pool, target, strategy, seed, backend, method=meta["dataset"])
            else:
                process = Process(seed=seed, **meta["settings"])
                result = campaign(pool, target, strategy, seed, backend, process=process)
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
    parser.add_argument("--joint", action="store_true", help="Choose composition and fabrication profile together")
    parser.add_argument("--simulate", action="store_true", help="Retained for compatibility. Virtual fabrication is always enabled.")
    parser.add_argument("--mix-minutes", type=int, default=10)
    parser.add_argument("--volume", type=int, default=60)
    parser.add_argument("--rpm", type=int, default=3000)
    parser.add_argument("--temperature", type=int, default=110)
    parser.add_argument("--minutes", type=int, default=20)
    args = parser.parse_args()
    if len(set(args.providers)) != len(args.providers):
        parser.error("Each provider may only appear once")
    run(args)
