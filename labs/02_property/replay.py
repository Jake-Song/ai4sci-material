"""Verify the recorded pilot against OC20 and regenerate the dashboard without inference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codex_predict import make_prompt, request_spec
from common.oc20 import OUTPUT, SHARDS, WEIGHTS_SHA, dataset
from common.geometry import describe, structure
from common.artifacts import write_json
from report import build

PILOT = Path(__file__).with_name("data") / "pilot.json"


def compact(data: dict) -> dict:
    """Retain the actual predictions, provenance and hashes. Recover geometry from OC20."""
    stripped = dict(data)
    for group in ("rows", "training"):
        stripped[group] = [{k: v for k, v in r.items() if k not in ("features", "structure")}
                           for r in data[group]]
    return stripped


def restore(record: dict) -> dict:
    cfg = record["config"]
    if cfg["weights_sha256"] != WEIGHTS_SHA or cfg["shards"] != json.loads(json.dumps(SHARDS)):
        raise ValueError("Unexpected OC20 source or checkpoint")
    train, test = dataset(cfg["shots"], cfg["per_split"], cfg["seed"])
    for group, samples in (("training", train), ("rows", test)):
        for row, sample in zip(record[group], samples, strict=True):
            if (row.get("split", "train_200K"), row["row"], row["sid"], row["frame"], row["dft_eV"]) != (
                    sample.split, sample.row, sample.sid, sample.frame, sample.target):
                raise ValueError("Recorded split, system, frame or DFT energy changed")
            row["features"] = describe(sample.geometry)
            if group == "rows":
                row["structure"] = structure(sample.geometry)

    examples = [{"features": r["features"], "dft_eV": r["dft_eV"]} for r in record["training"]]
    rows = record["rows"]
    size = cfg["batch_size"]
    expected = [(start, arm) for start in range(0, len(rows), size) for arm in ("codex", "hybrid")]
    if [(c["start"], c["method"]) for c in record["calls"]] != expected:
        raise ValueError("Missing paired Codex request")
    for call in record["calls"]:
        start = call["start"]
        batch = rows[start:start + size]
        hints = [r["predictions"]["escn"] for r in batch] if call["method"] == "hybrid" else None
        prompt = make_prompt(examples, batch, hints)
        fingerprint = request_spec(prompt, len(batch), call["cli"]).key
        if call["count"] != len(batch) or fingerprint != call["request_sha256"]:
            raise ValueError("Codex request differs from recorded prompt, schema or options")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "pilot")
    args = parser.parse_args()
    restored = restore(json.loads(PILOT.read_text()))
    # Match benchmark.run's training-row key order in the original pilot export.
    for row in restored["training"]:
        row["dft_eV"] = row.pop("dft_eV")
    write_json(args.output / "predictions.json", restored)
    build(args.output)
