"""Isolated Codex CLI advisor for Lab 04 (D1 fixed-slot and D2 adaptive gating + prior)."""

from __future__ import annotations

import json
import time

from common import codex
from pool import OUT
from search import STRENGTH_EV

DEFAULT_EFFORT = "medium"

BASE = """Analyze an OC20 catalyst search for an adsorbate on different slabs. Use ONLY the supplied JSON.
No files, tools, code, browsing, or external lookups. Structures are unrelaxed OC20 frames.
Goal: minimize |DFT - target| (all energies in eV). GNN is frozen eSCN. Residual = DFT - GNN.
Descriptors:
- min_gap, mean_gap: nearest / mean adsorbate-to-slab distance (angstrom)
- ads_bond: shortest intra-adsorbate bond length (angstrom)
- contacts: slab atoms within 3.0 angstrom of the binding adsorbate atom
- slab_Z: mean slab atomic number
- near_en, surf_en: Pauling electronegativity of nearest slab atom / local <3.5A shell
- near_d, surf_d: nominal valence d-electron count (0 for main-group, 1..10 for d-block)
- tm_frac: transition-metal fraction on the surface layer
- nearest: element symbol of closest slab atom; surface: surface element counts
Give concise Korean in 'hypothesis', no causal overclaiming.
"""

TASKS = {
    "D1": """Choose ONE 1D or 2D physical/chemical region outside BO_top4 for the second batch slot.
Slot 1 is always BO_top4[0]. Each region nominates its top BO candidate ('nominee').
Use observed residuals, electronic/geometric trends, and past hypothesis outcomes to pick a region
whose nominee can approach target AND whose DFT-GNN residuals show a consistent sign.
Commit to 'sign' ('positive' or 'negative') predicting BOTH the nominee's residual and the median
residual of the remaining candidates in that region.
Write one concise Korean sentence in 'hypothesis' stating the pattern and predicted residual sign.""",
    "D2": """You are deciding whether to accept Batch BO's second pick ('batch_bo_second', chosen via
Kriging Believer for diversity) OR override slot 2 with a hypothesis-guided candidate from ONE 1D/2D
physical/chemical region outside BO_top4.
Slot 1 is always BO_top4[0]. If you set 'override': true, slot 2 will select the best candidate
inside your chosen region AFTER shifting BO_mean by your predicted residual direction ('sign') and
magnitude ('strength': 'small'=0.15, 'medium'=0.30, 'large'=0.50 eV).
Preview candidates under +0.30/-0.30 shifts are shown as 'pos_prior_nominee' and 'neg_prior_nominee'.
Set 'override': false if observed residuals show no reliable regional pattern or batch_bo_second is
already stronger; set 'override': true when a clear geometric/electronic residual bias can unlock a
better candidate near target. Always still specify your best 'region', 'sign', 'strength', and a
concise Korean 'hypothesis' explaining both the residual pattern and why you chose to override or keep.""",
}


def request(arm: str, payload: dict, version: str, effort: str = DEFAULT_EFFORT) -> codex.Request:
    fields: dict = {
        "region": {"type": "string", "enum": list(payload["regions"])},
        "sign": {"type": "string", "enum": ["positive", "negative"]},
        "hypothesis": {"type": "string"},
    }
    if arm == "D2":
        fields["override"] = {"type": "boolean"}
        fields["strength"] = {"type": "string", "enum": list(STRENGTH_EV)}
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
    return codex.Request(prompt, schema, version, effort)


def validate(answer: dict, schema: dict) -> dict:
    props = schema["properties"]
    if not isinstance(answer, dict) or set(answer) != set(props):
        raise ValueError("Wrong advisor fields")
    for k, spec in props.items():
        v = answer[k]
        expected_type = spec["type"]
        if expected_type == "boolean":
            if not isinstance(v, bool):
                raise ValueError(f"Expected bool for {k}")
        elif expected_type == "string":
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"Empty string for {k}")
            if "enum" in spec and v not in spec["enum"]:
                raise ValueError(f"Invalid enum value for {k}: {v}")
        else:
            raise ValueError(f"Unsupported schema type for {k}")
    return answer


class Advisor:
    def __init__(self, version: str, archive: dict | None = None, effort: str = DEFAULT_EFFORT):
        self.version = version
        self.archive = archive
        self.effort = effort
        self.calls: dict[str, dict] = {}

    def __call__(self, arm: str, payload: dict) -> dict:
        query = request(arm, payload, self.version, effort=self.effort)
        for attempt in range(5):
            try:
                answer, rec = query.resolve(OUT / "cache", validate, archive=self.archive)
                self.calls[rec["key"]] = rec
                return answer
            except RuntimeError as err:
                if self.archive is not None or attempt == 4:
                    raise
                wait = 15 * (attempt + 1)
                print(f"Transient Codex error ({str(err)[:80]}), retrying in {wait}s...", flush=True)
                time.sleep(wait)
        raise RuntimeError("Unreachable")
