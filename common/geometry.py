"""Geometry descriptors and frozen eSCN predictions shared by OC20 experiments."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms

from .artifacts import write_json
from .oc20 import CACHE, WEIGHTS_SHA, FrozenESCN, geometry_key


def prediction_path(key: str, seed: int, cache_root: Path = CACHE) -> Path:
    return cache_root / "escn-v1" / WEIGHTS_SHA / str(seed) / (key + ".json")


def escn_predictions(geometries: list[Atoms], seed: int, *, cache_root: Path = CACHE) -> list[float]:
    # The namespace changes when the checkpoint, edge-frame seed or inference recipe changes.
    model = None
    result = []
    for i, atoms in enumerate(geometries, 1):
        path = prediction_path(geometry_key(atoms), seed, cache_root)
        if path.exists():
            value = float(json.loads(path.read_text()))
        else:
            if model is None:
                model = FrozenESCN(seed)
            value = model.predict(atoms)
            write_json(path, value)
        if not math.isfinite(value):
            raise ValueError("Invalid eSCN prediction")
        result.append(value)
        if i % 8 == 0 or i == len(geometries):
            print(f"eSCN {i}/{len(geometries)}", flush=True)
    return result


def describe(atoms: Atoms) -> dict[str, float]:
    """Common feature dictionary. All distances in Å, using periodic minimum images."""
    tags = atoms.get_tags()
    ads, slab = np.flatnonzero(tags == 2), np.flatnonzero(tags != 2)
    symbols = np.array(atoms.get_chemical_symbols())
    distances = np.array([atoms.get_distances(int(i), slab, mic=True) for i in ads])
    nearest = distances.min(axis=1)
    pairs = [
        atoms.get_distance(int(i), int(j), mic=True) for k, i in enumerate(ads) for j in ads[k + 1 :]
    ]
    contact = distances < 3.0
    features = {
        "n_ads": len(ads),
        "n_slab": len(slab),
        "min_gap": float(nearest.min()),
        "mean_gap": float(nearest.mean()),
        "max_gap": float(nearest.max()),
        "contact_pairs": int(contact.sum()),
        "ads_min_pair": min(pairs, default=0.0),
        "ads_max_pair": max(pairs, default=0.0),
        "ads_mean_Z": float(atoms.numbers[ads].mean()),
        "slab_mean_Z": float(atoms.numbers[slab].mean()),
        "nearest_mean_Z": float(atoms.numbers[slab][distances.argmin(axis=1)].mean()),
    }
    for prefix, indices in (
        ("ads", ads),
        ("slab", slab),
        ("surface", np.flatnonzero(tags == 1)),
        ("contact", slab[np.nonzero(contact)[1]]),
    ):
        for element, count in sorted(Counter(symbols[indices]).items()):
            features[f"{prefix}_{element}"] = count
    return {key: round(value, 5) for key, value in features.items()}


def structure(atoms: Atoms) -> dict:
    # Explicit whitelist, independent of the source file format and sample IDs.
    return {
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
        "atoms": [[a.symbol, int(a.tag), *a.position.tolist()] for a in atoms],
    }
