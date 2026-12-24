"""Predefined, paired views of the energy pilot. The prediction API never sees evaluation labels."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal

import numpy as np
from ase import Atoms

from codex_predict import TASK, make_prompt
from common.geometry import structure
from replay import PILOT, restore

RIGID = ("shuffle", "rotate", "shift")
CONDITIONS = ("repeat", *RIGID, "summary", "composition")
SHIFT = (1.25, -0.75, 2.0)
COUNT = re.compile(r"(?:ads|slab)_[A-Z][a-z]?")
# Preserve the regression objective. Only describe fields actually supplied.
BASE_TASK = TASK[:TASK.index("Cell vectors")]
SUMMARY_TASK = (
    BASE_TASK + "The examples contain features and DFT labels. Queries contain features only.\n"
    "Distances are in angstroms.\n" + TASK[TASK.index("ads/slab/surface_Element"):]
)
COMPOSITION_TASK = (
    BASE_TASK + "The examples contain features and DFT labels. Queries contain features only.\n"
    "ads_Element and slab_Element count atoms in the adsorbate and catalyst slab respectively.\n"
)


def as_atoms(geometry: dict) -> Atoms:
    rows = geometry["atoms"]
    return Atoms(symbols=[a[0] for a in rows], tags=[a[1] for a in rows],
                 positions=[a[2:] for a in rows], cell=geometry["cell"], pbc=geometry["pbc"])


def transform(atoms: Atoms, mode: str, seed: int, index: int) -> tuple[Atoms, np.ndarray]:
    """Return the transformed structure and the new-row -> original-row mapping."""
    order = np.arange(len(atoms))
    if mode == "shuffle":
        order = np.random.default_rng([seed, 5, index]).permutation(len(atoms))
        return atoms[order], order
    result = atoms.copy()
    if mode == "rotate":
        # Exact right-handed 90-degree turn about z. Lattice vectors are stored as rows.
        for vectors in (result.positions, result.cell.array):
            vectors[:, :2] = np.column_stack((-vectors[:, 1], vectors[:, 0]))
    elif mode == "shift":
        # Preserve the original decimal precision in the prompt. Do not wrap across the cell.
        offset = [Decimal(str(x)) for x in SHIFT]
        result.positions[:] = [[float(Decimal(str(v)) + d) for v, d in zip(row, offset, strict=True)]
                               for row in atoms.positions]
    else:
        raise ValueError(f"Invalid rigid transformation: {mode}")
    return result, order


def verify_geometry(original: Atoms, distances: np.ndarray, changed: Atoms, order: np.ndarray) -> float:
    if not (np.array_equal(np.sort(order), np.arange(len(original)))
            and np.array_equal(original.numbers[order], changed.numbers)
            and np.array_equal(original.get_tags()[order], changed.get_tags())
            and np.array_equal(original.pbc, changed.pbc)):
        raise ValueError("Atom identities, order map, tags or periodic axes changed")
    before, after = original.cell.array, changed.cell.array
    if not np.allclose(before @ before.T, after @ after.T, atol=1e-9, rtol=0):
        raise ValueError("Cell shape changed")
    error = float(np.max(abs(changed.get_all_distances(mic=True) - distances[np.ix_(order, order)])))
    if not error < 1e-9:
        raise ValueError(f"Periodic pair distances changed by {error} angstrom")
    return error


def prepare() -> tuple[dict, list[dict], dict, dict]:
    pilot = restore(json.loads(PILOT.read_text()))
    seed = pilot["config"]["seed"]
    examples = [{"features": r["features"], "dft_eV": r["dft_eV"]} for r in pilot["training"]]
    views = {k: [] for k in ("repeat", *RIGID)}
    max_error = {k: 0.0 for k in RIGID}
    for index, row in enumerate(pilot["rows"]):
        original = as_atoms(row["structure"])
        distances = original.get_all_distances(mic=True)
        views["repeat"].append({"features": row["features"], "structure": row["structure"]})
        for mode in RIGID:
            changed, order = transform(original, mode, seed, index)
            error = verify_geometry(original, distances, changed, order)
            max_error[mode] = max(max_error[mode], error)
            # Freeze the feature summary byte-for-byte, even if atom ties round differently.
            views[mode].append({"features": row["features"], "structure": structure(changed)})
    return pilot, examples, views, max_error


def prompt_for(examples: list[dict], batch: list[dict], mode: str) -> str:
    if mode in ("repeat", *RIGID):
        return make_prompt(examples, batch, None)
    if mode not in ("summary", "composition"):
        raise ValueError("Unknown information condition")

    def fields(row):
        features = row["features"]
        if mode == "composition":
            features = {k: v for k, v in features.items() if COUNT.fullmatch(k)}
        return {"features": features}

    payload = {
        "examples": [{**fields(e), "dft_eV": e["dft_eV"]} for e in examples],
        "queries": {f"q{i+1}": fields(r) for i, r in enumerate(batch)},
    }
    prefix = SUMMARY_TASK if mode == "summary" else COMPOSITION_TASK
    return prefix + json.dumps(payload, allow_nan=False, separators=(",", ":"))


def protocol() -> dict:
    return {"pilot_sha256": hashlib.sha256(PILOT.read_bytes()).hexdigest(),
            "escn_seed_control": "pilot_seed + 1",
            "shuffle_rng": "[pilot_seed, 5, zero_based_row_index]",
            "rotation": "Rz(+90)", "translation_A": list(SHIFT)}
