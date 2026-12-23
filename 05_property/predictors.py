"""Geometry-only descriptors for tree/GP regression and Codex context."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from oc20 import CACHE, WEIGHTS_SHA, FrozenESCN, geometry_key


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def escn_predictions(geometries: list[Atoms], seed: int, *, cache_root: Path = CACHE) -> list[float]:
    # The namespace changes when the checkpoint, edge-frame seed or inference recipe changes.
    directory = cache_root / "escn-v1" / WEIGHTS_SHA / str(seed)
    model = None
    result = []
    for i, atoms in enumerate(geometries, 1):
        path = directory / (geometry_key(atoms) + ".json")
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
    pairs = [atoms.get_distance(int(i), int(j), mic=True)
             for k, i in enumerate(ads) for j in ads[k + 1:]]
    contact = distances < 3.0
    features = {
        "n_ads": len(ads), "n_slab": len(slab),
        "min_gap": float(nearest.min()), "mean_gap": float(nearest.mean()),
        "max_gap": float(nearest.max()), "contact_pairs": int(contact.sum()),
        "ads_min_pair": min(pairs, default=0.), "ads_max_pair": max(pairs, default=0.),
        "ads_mean_Z": float(atoms.numbers[ads].mean()),
        "slab_mean_Z": float(atoms.numbers[slab].mean()),
        "nearest_mean_Z": float(atoms.numbers[slab][distances.argmin(axis=1)].mean()),
    }
    for prefix, indices in (("ads", ads), ("slab", slab), ("surface", np.flatnonzero(tags == 1)),
                            ("contact", slab[np.nonzero(contact)[1]])):
        for element, count in sorted(Counter(symbols[indices]).items()):
            features[f"{prefix}_{element}"] = count
    return {key: round(value, 5) for key, value in features.items()}


def structure(atoms: Atoms) -> dict:
    # Explicit whitelist, independent of the source file format and sample IDs.
    return {
        "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
        "atoms": [[a.symbol, int(a.tag), *a.position.tolist()] for a in atoms],
    }


def supervised(train: list[dict], labels: list[float], queries: list[dict], seed: int) -> dict:
    if len(train) < 2 or len(labels) != len(train):
        raise ValueError("RF and GP need at least two labeled training structures")
    encoder = DictVectorizer(sparse=False)
    x = encoder.fit_transform(train)
    test = encoder.transform(queries)
    forest = RandomForestRegressor(n_estimators=512, random_state=seed, n_jobs=1)
    rf = forest.fit(x, labels).predict(test)

    # Use train-only normalization and a fixed kernel to avoid tuning on validation labels.
    scale = StandardScaler().fit(x)
    length = math.sqrt(max(1, np.count_nonzero(scale.var_)))
    kernel = Matern(length_scale=length, nu=2.5) + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None)
    mean = gp.fit(scale.transform(x), labels).predict(scale.transform(test))
    return {"rf": rf.tolist(), "gp": mean.tolist()}
