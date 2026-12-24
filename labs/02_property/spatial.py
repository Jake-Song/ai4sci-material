"""Paired invariance and input ablation study on the original energy pilot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.runtime import configure_cpu

configure_cpu()

import numpy as np

from common.codex import EFFORT, MODEL
from codex_predict import request_spec, run_batch
from common import codex as client
from common.oc20 import CACHE, OUTPUT
from common.geometry import escn_predictions
from common.artifacts import write_json
from spatial_inputs import CONDITIONS, RIGID, as_atoms, prepare, prompt_for, protocol
from spatial_pairs import pair_rows, run_pairs, select_pairs, verify_pairs

ARCHIVE = Path(__file__).with_name("data") / "spatial.json"
# Never serve the original pilot's cached response as the identical-prompt repeat.
STUDY_CACHE = CACHE / "spatial-v1"


def plan(pilot: dict, examples: list[dict], views: dict):
    cfg = pilot["config"]
    size = cfg["batch_size"]
    origins = {c["start"]: c for c in pilot["calls"] if c["method"] == "codex"}
    for start in range(0, len(views["repeat"]), size):
        # Randomize condition order within the same group of structures.
        order = list(CONDITIONS)
        np.random.default_rng([cfg["seed"], 6, start]).shuffle(order)
        reference = origins[start]
        for mode in order:
            batch = views.get(mode, views["repeat"])[start:start + size]
            prompt = prompt_for(examples, batch, mode)
            key = request_spec(prompt, len(batch), reference["cli"]).key
            if (reference["request_sha256"] == key) != (mode == "repeat"):
                raise ValueError("Unexpected prompt identity relative to the pilot")
            yield mode, start, len(batch), prompt, key, reference["cli"]


def run_codex(pilot: dict, examples: list[dict], views: dict) -> tuple[dict, list]:
    version = client.version()
    predictions, calls = {k: [] for k in CONDITIONS}, []
    for mode, start, count, prompt, key, original_version in plan(pilot, examples, views):
        if version != original_version:
            raise ValueError(f"Use the same Codex CLI as the pilot ({original_version})")
        values, meta = run_batch(prompt, count, version, cache_root=STUDY_CACHE)
        if meta["request_sha256"] != key or len(predictions[mode]) != start:
            raise ValueError("Misaligned batch")
        predictions[mode].extend(values)
        calls.append({"condition": mode, "start": start, "count": count, **meta})
        print(f"Codex {len(calls)} | {mode} {start + count}/{len(views['repeat'])}", flush=True)
    return predictions, calls


def run_escn(pilot: dict, views: dict) -> dict:
    predictions = {}
    for mode in ("repeat", *RIGID, "seed"):
        print(f"eSCN {mode}", flush=True)
        source = views["repeat" if mode == "seed" else mode]
        seed = pilot["config"]["seed"] + int(mode == "seed")
        predictions[mode] = escn_predictions([as_atoms(q["structure"]) for q in source],
                                            seed, cache_root=STUDY_CACHE)
    return predictions


def verify(record: dict, pilot: dict, examples: list[dict], views: dict) -> None:
    if record["protocol"] != protocol():
        raise ValueError("Different pilot or transformation protocol")
    for request, call in zip(plan(pilot, examples, views), record["calls"], strict=True):
        mode, start, count, _, key, cli = request
        expected = (mode, start, count, key, cli, MODEL, EFFORT)
        fields = ("condition", "start", "count", "request_sha256", "cli", "model", "effort")
        if tuple(call[k] for k in fields) != expected:
            raise ValueError("Spatial request differs from recorded batch")
    n = len(views["repeat"])
    for model, modes in (("codex", CONDITIONS), ("escn", ("repeat", *RIGID, "seed"))):
        values = record[model]
        if set(values) != set(modes):
            raise ValueError("Incomplete conditions")
        for column in values.values():
            array = np.asarray(column)
            if array.shape != (n,) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                raise ValueError("Expected one finite prediction per structure")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Check and score saved data, no inference")
    parser.add_argument("--output", type=Path, default=OUTPUT / "spatial")
    args = parser.parse_args()
    pilot, examples, views, errors = prepare()
    print("Maximum periodic distance errors (Å)", errors, flush=True)
    pairs = select_pairs()
    cli = pilot["calls"][0]["cli"]
    if args.replay:
        record = json.loads(ARCHIVE.read_text())
    else:
        codex, calls = run_codex(pilot, examples, views)
        record = {"protocol": protocol(), "calls": calls, "codex": codex, "escn": run_escn(pilot, views),
                  "pairs": run_pairs(pairs, pilot["config"]["seed"], cli, STUDY_CACHE)}
    verify(record, pilot, examples, views)
    verify_pairs(record["pairs"], pairs, cli)
    write_json(args.output / "spatial.json", record)
    from spatial_report import build
    build(args.output, pilot, record, views, errors, pair_rows(pairs, record["pairs"]))


if __name__ == "__main__":
    main()
