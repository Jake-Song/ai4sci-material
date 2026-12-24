"""Stateless Codex CLI regression. Only an allowlisted public input is sent."""
from __future__ import annotations

import json
import math
from pathlib import Path

from common import codex
from common.codex import EFFORT
from common.oc20 import CACHE

TASK = """Act only as a scalar regression predictor. No tools, browsing, files or code.
For each anonymous query predict the OC20 S2EF DFT energy in eV of the CURRENT structure,
relative to the clean slab and gas reference. This is a signed energy, not a relaxed minimum.
Minimize expected mean absolute error. Return one finite numeric prediction per key as JSON.
Use the supplied training examples and your knowledge of surface chemistry.
Cell vectors and Cartesian coordinates are in angstroms. Atom rows are [element,tag,x,y,z].
Tag 2 is adsorbate, 1 surface, 0 subsurface. PBC indicates periodic axes.
The examples contain features and DFT labels. Queries contain features and full geometry.
ads/slab/surface_Element count atoms. contact_Element counts adsorbate-slab pairs under 3 A
by slab element. Gaps summarize each adsorbate atom's nearest slab distance.
ads_min/max_pair are internal distances (0 if one atom), Z is atomic number.
"""
HYBRID = """Each query also supplies a frozen Meta eSCN energy prediction in eV.
You may keep or revise it to minimize expected absolute error. Return the final energy.
"""


def make_prompt(examples: list[dict], queries: list[dict], gnn: list[float] | None) -> str:
    if gnn is not None and len(queries) != len(gnn):
        raise ValueError("Unpaired query and eSCN prediction")
    payload = {"examples": examples, "queries": {}}
    for i, row in enumerate(queries):
        item = {"features": row["features"], "structure": row["structure"]}
        if gnn is not None:
            item["escn_eV"] = gnn[i]
        payload["queries"][f"q{i + 1}"] = item
    return TASK + (HYBRID if gnn is not None else "") + json.dumps(
        payload, allow_nan=False, separators=(",", ":")
    )


def validate(predictions: dict, keys: list[str]) -> list[float]:
    if not isinstance(predictions, dict) or set(predictions) != set(keys):
        raise ValueError("Codex returned missing or extra keys")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in predictions.values()):
        raise ValueError("Expected finite numeric predictions")
    return [float(predictions[k]) for k in keys]


def request_spec(prompt: str, count: int, version: str, *, effort: str = EFFORT) -> codex.Request:
    keys = [f"q{i + 1}" for i in range(count)]
    schema = {"type": "object", "properties": {k: {"type": "number"} for k in keys},
              "required": keys, "additionalProperties": False}
    return codex.Request(prompt, schema, version, effort)


def run_batch(prompt: str, count: int, version: str, *, cache_root: Path | None = None,
              effort: str = EFFORT) -> tuple[list[float], dict]:
    request = request_spec(prompt, count, version, effort=effort)
    values, record = request.resolve(
        cache_root or CACHE, lambda answer, spec: validate(answer, spec["required"])
    )
    meta = {k: record[k] for k in ("model", "effort", "cli", "seconds", "usage")}
    return values, {"request_sha256": record["key"], **meta}


def infer(examples: list[dict], queries: list[dict], escn: list[float], size: int) -> tuple[dict, list]:
    version = codex.version()
    predictions = {"codex": [], "hybrid": []}
    calls = []
    for start in range(0, len(queries), size):
        stop = start + size
        batch = queries[start:stop]
        for method, hints in (("codex", None), ("hybrid", escn[start:stop])):
            prompt = make_prompt(examples, batch, hints)
            values, meta = run_batch(prompt, len(batch), version)
            predictions[method].extend(values)
            calls.append({"method": method, "start": start, "count": len(batch), **meta})
            print(f"{method} {start + len(batch)}/{len(queries)}", flush=True)
    return predictions, calls
