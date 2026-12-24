"""Run the paired OC20 energy benchmark. No optimization loop or simulated observations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.runtime import configure_cpu

configure_cpu()

from codex_predict import infer
from common.oc20 import CHECKPOINT, OUTPUT, SHARDS, WEIGHTS_SHA, dataset
from common.geometry import describe, escn_predictions, structure
from common.artifacts import write_json
from predictors import supervised


def run(shots: int, per_split: int, seed: int, batch_size: int, use_codex: bool,
        curve: tuple[int, ...] = ()) -> dict:
    if shots < 0 or shots == 1 or seed < 0 or per_split < 1 or batch_size < 1:
        raise ValueError("Use 0 or >=2 examples, nonnegative seed and positive split/batch sizes")
    if any(n < 2 for n in curve):
        raise ValueError("Every learning-curve size must be at least two")
    pool, test = dataset(max((shots, *curve)), per_split, seed)
    support = pool[:shots]
    train = [describe(s.geometry) for s in pool]
    labels = [s.target for s in pool]
    examples = [{"features": train[i], "dft_eV": labels[i]} for i in range(shots)]
    queries = [{"features": describe(s.geometry), "structure": structure(s.geometry)} for s in test]

    forecasts, learning_curve = {}, {}
    for count in sorted(set(curve).union({shots}) - {0}):
        fitted = supervised(train[:count], labels[:count], [q["features"] for q in queries], seed)
        if count == shots:
            forecasts.update(fitted)
        if count in curve:
            learning_curve[str(count)] = fitted
        print(f"RF + GP fit on {count} examples", flush=True)
    forecasts["escn"] = escn_predictions([s.geometry for s in test], seed)
    calls = []
    if use_codex:
        llm, calls = infer(examples, queries, forecasts["escn"], batch_size)
        forecasts.update(llm)

    # Only now join the prediction matrix with held-out DFT labels.
    rows = []
    for i, (s, query) in enumerate(zip(test, queries, strict=True)):
        rows.append({"id": f"S{i+1:03d}", "split": s.split, "row": s.row,
                     "sid": s.sid, "frame": s.frame, "dft_eV": s.target,
                     "predictions": {key: values[i] for key, values in forecasts.items()}, **query})
    return {
        "config": {"shots": shots, "per_split": per_split, "seed": seed, "batch_size": batch_size,
                   "checkpoint": CHECKPOINT, "weights_sha256": WEIGHTS_SHA, "shards": SHARDS},
        "training": [{"row": s.row, "sid": s.sid, "frame": s.frame, **e}
                     for s, e in zip(support, examples, strict=True)],
        "calls": calls, "rows": rows, "learning_curve": learning_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=32, help="0 skips RF and GP")
    parser.add_argument("--per-split", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--curve", type=int, nargs="+", default=(),
                        help="Additional RF and GP training sizes, never sent to Codex")
    parser.add_argument("--without-codex", action="store_true", help="No LLM usage")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or OUTPUT / ("offline" if args.without_codex else "pilot")
    data = run(args.shots, args.per_split, args.seed, args.batch_size, not args.without_codex,
               tuple(args.curve))
    write_json(output / "predictions.json", data)
    from report import build
    build(output)


if __name__ == "__main__":
    main()
