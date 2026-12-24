"""Stateless Codex CLI regression. Only an allowlisted public input is sent."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

from oc20 import CACHE
from predictors import write_json

MODEL = "gpt-6.3-astra"
EFFORT = "low"
OPTIONS = [
    "--ephemeral", "--no-read-memories",
    "--ignore-user-config", "--web-search", "disabled", "--no-subagents",
    "--sandbox", "read-only", "--skip-git-repo-check", "--json",
]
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


def _unique(pairs: list[tuple]) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate prediction key")
    return dict(pairs)


def validate(predictions: dict, keys: list[str]) -> list[float]:
    if not isinstance(predictions, dict) or set(predictions) != set(keys):
        raise ValueError("Codex returned missing or extra keys")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in predictions.values()):
        raise ValueError("Expected finite numeric predictions")
    return [float(predictions[k]) for k in keys]


def parse_events(stdout: str) -> tuple[dict, dict]:
    answer, usage = None, None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["type"].startswith("item."):
            item = event["item"]
            if item["type"] not in {"agent_message", "reasoning"}:
                raise RuntimeError(f"Disallowed Codex activity: {item['type']}")
            if event["type"] == "item.completed" and item["type"] == "agent_message":
                answer = item["text"]
        elif event["type"] == "turn.completed":
            usage = event.get("usage", {})
        elif event["type"] in {"turn.failed", "error"}:
            raise RuntimeError(f"Codex inference failed: {str(event.get('message',''))[:220]}")
    if not answer or usage is None:
        raise RuntimeError("Incomplete Codex turn")
    return json.loads(answer, object_pairs_hook=_unique), usage


def options(effort: str) -> list[str]:
    return ["--model", MODEL, "--effort", effort, *OPTIONS]


def request_spec(prompt: str, count: int, version: str, *, effort: str = EFFORT) -> tuple[dict, str]:
    keys = [f"q{i + 1}" for i in range(count)]
    schema = {"type": "object", "properties": {k: {"type": "number"} for k in keys},
              "required": keys, "additionalProperties": False}
    key = hashlib.sha256(json.dumps([version, options(effort), schema, prompt]).encode()).hexdigest()
    return schema, key


def run_batch(prompt: str, count: int, version: str, *, cache_root: Path | None = None,
              effort: str = EFFORT) -> tuple[list[float], dict]:
    schema, key = request_spec(prompt, count, version, effort=effort)
    keys = schema["required"]
    path = (cache_root or CACHE) / "codex" / (key + ".json")
    if path.exists():
        cached = json.loads(path.read_text(), object_pairs_hook=_unique)
        if (cached["meta"]["request_sha256"] != key or cached["meta"]["effort"] != effort
                or cached["meta"]["model"] != MODEL or cached["meta"]["cli"] != version):
            raise ValueError("Wrong Codex cache entry")
        return validate(cached["predictions"], keys), cached["meta"]

    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="oc20_") as temp:
        spec = Path(temp) / "schema.json"
        spec.write_text(json.dumps(schema))
        command = ["codex", "exec", *options(effort), "-C", temp, "--output-schema", str(spec), "-"]
        done = subprocess.run(command, cwd=temp, input=prompt, text=True,
                              timeout=1800 if effort == "max" else 300,
                              capture_output=True)
        if done.returncode:
            errors = [x for x in done.stdout.splitlines() if '"error"' in x]
            detail = (errors or done.stderr.splitlines() or ["no diagnostic"])[-1]
            raise RuntimeError(f"Codex exit {done.returncode}: {detail[:300]}")
        answer, usage = parse_events(done.stdout)
    values = validate(answer, keys)
    meta = {"request_sha256": key, "model": MODEL, "effort": effort, "cli": version,
            "seconds": round(time.monotonic() - start, 3), "usage": usage}
    write_json(path, {"predictions": answer, "meta": meta})
    return values, meta


def infer(examples: list[dict], queries: list[dict], escn: list[float], size: int) -> tuple[dict, list]:
    version = subprocess.check_output(["codex", "--version"], text=True).strip()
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
