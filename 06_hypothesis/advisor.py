"""Isolated Codex calls. Replays validate all prompt, schema and option hashes."""

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

from pool import OUT, write_json

# isort: split
from codex_predict import MODEL, options, parse_events

EFFORT = "max"
BASE = """Analyze one OC20 search for a CH adsorbate on different slabs. Use only the supplied data.
No files, tools, code, browsing or outside lookups. This is the current geometry, not a relaxed minimum.
Minimize |DFT - target|, all energies in eV. GNN is frozen eSCN. Residual means DFT minus GNN.
C_gap and H_gap are nearest slab distances in angstroms. CH is the C-H distance, contacts counts
slab atoms within 3 angstroms of C, nearest is the closest slab element to C, surface counts tag-1
elements, slab_Z is the mean slab atomic number. Give a concise Korean response, no causal claims.
"""
TASKS = {
    "C": """Interpret the latest two measurements in the context of the earlier ones, including prediction
errors and proximity to target. Only report observations in one or two short Korean sentences.
No hypotheses, candidate choices or recommendations.""",
    "D": """Choose ONE physical feature region to open for the second experiment in the next batch.
The first is always BO_top4[0]. We remove all four finalists for the second slot. Each remaining
feature tail (low <= cut, high >= cut) nominates its highest ranked candidate by BO expected improvement.
BO_mean is GNN plus a GP residual correction. Select a region whose nominee could approach target.
Commit to a testable hypothesis that the nominee AND the median of the rest of that region will
have a positive or negative DFT minus GNN residual. Pick sign 'positive' or 'negative'.
Reflect on observed errors and past tests, using geometry or composition. In 'hypothesis' write one
short Korean sentence with your proposed pattern and direction. No unobserved labels are available.""",
}


def request(arm, payload, version):
    fields = {"interpretation" if arm == "C" else "hypothesis": {"type": "string"}}
    if arm == "D":
        fields["region"] = {"type": "string", "enum": list(payload["regions"])}
        fields["sign"] = {"type": "string", "enum": ["positive", "negative"]}
    schema = {
        "type": "object",
        "properties": fields,
        "additionalProperties": False,
        "required": list(fields),
    }
    prompt = (
        BASE
        + TASKS[arm]
        + "\n"
        + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    key = hashlib.sha256(json.dumps([version, options(EFFORT), schema, prompt]).encode()).hexdigest()
    return key, schema, prompt


def validate(answer, schema):
    if not isinstance(answer, dict) or set(answer) != set(schema["properties"]):
        raise ValueError("Wrong advisor fields")
    for k, spec in schema["properties"].items():
        v = answer[k]
        if not isinstance(v, str) or not v.strip() or ("enum" in spec and v not in spec["enum"]):
            raise ValueError(f"Invalid value for {k}")


def invoke(key, schema, prompt, version):
    cache = OUT / "cache/codex" / (key + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    with tempfile.TemporaryDirectory(prefix="oc06_") as tmp:
        path = Path(tmp) / "schema.json"
        path.write_text(json.dumps(schema))
        cmd = ["codex", "exec", *options(EFFORT), "-C", tmp, "--output-schema", str(path), "-"]
        start = time.monotonic()
        done = subprocess.run(
            cmd, input=prompt, cwd=tmp, text=True, timeout=1800, capture_output=True, check=False
        )
        if done.returncode:
            errors = [line for line in done.stdout.splitlines() if '"error"' in line]
            diagnostic = (errors or done.stderr.splitlines() or ["Codex error"])[-1][:350]
            print(diagnostic, flush=True)
            raise RuntimeError(diagnostic)
        answer, usage = parse_events(done.stdout)
        validate(answer, schema)
        record = {
            "key": key,
            "model": MODEL,
            "effort": EFFORT,
            "cli": version,
            "answer": answer,
            "usage": usage,
            "seconds": round(time.monotonic() - start, 3),
        }
    write_json(cache, record)
    print(f"{key[:10]} {record['seconds']:.1f}s", flush=True)
    return record


class Advisor:
    def __init__(self, version, archive=None):
        self.version = version
        self.archive = archive
        self.calls = {}

    def __call__(self, arm, payload):
        key, schema, prompt = request(arm, payload, self.version)
        rec = (
            self.archive[key] if self.archive is not None else invoke(key, schema, prompt, self.version)
        )
        if (rec["key"], rec["model"], rec["effort"], rec["cli"]) != (key, MODEL, EFFORT, self.version):
            raise ValueError("Request metadata mismatch")
        validate(rec["answer"], schema)
        self.calls[key] = rec
        return rec["answer"]
