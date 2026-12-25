"""Multi-adsorbate OC20 pool (CH, CHO, NH2) with geometric and electronic descriptors."""

from __future__ import annotations

import argparse
import io
import json
import lzma
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXCLUDED = ROOT / "labs" / "03_hypothesis" / "data" / "excluded_systems.json"
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from common.runtime import configure_cpu

configure_cpu()

import numpy as np
from ase import Atoms
from common import oc20
from common.artifacts import OUTPUTS, write_json
from common.geometry import describe, prediction_path

OUT = OUTPUTS / "hypothesis_v2"
SHARED_CACHES = (OUT / "cache", OUTPUTS / "hypothesis" / "cache", OUTPUTS / "property" / "cache")

SPLIT = "val_ood_both"
SEED = 404
N = 100
FOLDS_PER_ADS = 3
ADSORBATES = (
    ("CH", "CH"),
    ("CHO", "CHO"),
    ("NH2", "HHN"),
)
FOLDS = len(ADSORBATES) * FOLDS_PER_ADS
ESCN_SEED = 42

# Standard Pauling electronegativities for elements present in OC20 catalysts.
PAULING_EN = {
    1: 2.20, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16,
    19: 0.82, 20: 1.00, 21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55,
    26: 1.83, 27: 1.88, 28: 1.91, 29: 1.90, 30: 1.65, 31: 1.81, 32: 2.01,
    33: 2.18, 34: 2.55, 35: 2.96, 37: 0.82, 38: 0.95, 39: 1.22, 40: 1.33,
    41: 1.60, 42: 2.16, 43: 1.90, 44: 2.20, 45: 2.28, 46: 2.20, 47: 1.93,
    48: 1.69, 49: 1.78, 50: 1.96, 51: 2.05, 52: 2.10, 53: 2.66, 55: 0.79,
    56: 0.89, 57: 1.10, 58: 1.12, 72: 1.30, 73: 1.50, 74: 2.36, 75: 1.90,
    76: 2.20, 77: 2.20, 78: 2.28, 79: 2.54, 80: 2.00, 81: 1.62, 82: 2.33,
    83: 2.02,
}


def d_electrons(z: int) -> int:
    """Nominal d-block column count (1..10 for transition metals, 0 otherwise)."""
    if 21 <= z <= 30:
        return z - 20
    if 39 <= z <= 48:
        return z - 38
    if z == 57:
        return 1
    if 72 <= z <= 80:
        return z - 70
    return 0


def electronegativity(z: int) -> float:
    return PAULING_EN.get(int(z), 1.80)


def fold_meta(fold: int) -> tuple[str, int]:
    """Return (adsorbate_label, local_fold_index_0_based) for global fold."""
    ads_idx, local = divmod(fold, FOLDS_PER_ADS)
    return ADSORBATES[ads_idx][0], local


def select() -> list[tuple[str, oc20.Sample]]:
    """Select disjoint systems per adsorbate by identity and geometry only."""
    used = set(json.loads(EXCLUDED.read_text())) if EXCLUDED.is_file() else set()
    packed, refs = oc20.shard(SPLIT)
    wanted = {formula: label for label, formula in ADSORBATES}
    buckets: dict[str, list[int]] = {label: [] for label, _ in ADSORBATES}
    with lzma.open(io.BytesIO(packed), "rt") as f:
        for i, ref in enumerate(refs):
            sid = ref.split(",")[0]
            n = int(next(f))
            if "Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:" not in next(f):
                raise ValueError("Unexpected extxyz layout")
            atoms = [next(f).split() for _ in range(n)]
            if sid in used:
                continue
            formula = "".join(sorted(a[0] for a in atoms if a[5] == "2"))
            label = wanted.get(formula)
            if label is not None:
                buckets[label].append(i)
                used.add(sid)

    need = FOLDS_PER_ADS * N
    chosen_indices: list[int] = []
    chosen_labels: list[str] = []
    for idx, (label, _) in enumerate(ADSORBATES):
        pool = buckets[label]
        if len(pool) < need:
            raise ValueError(f"Insufficient {label} systems: {len(pool)} < {need}")
        rng = np.random.default_rng([SEED, idx])
        order = rng.permutation(len(pool))[:need]
        chosen_indices.extend(pool[int(j)] for j in order)
        chosen_labels.extend([label] * need)

    samples = oc20.read_rows(SPLIT, packed, refs, chosen_indices)
    oc20.check_disjoint(samples)
    return list(zip(chosen_labels, samples, strict=True))


def features(atoms: Atoms) -> dict:
    """Universal geometric + local electronic descriptors for any adsorbate."""
    f = describe(atoms)
    tags = atoms.get_tags()
    ads = np.flatnonzero(tags == 2)
    slab = np.flatnonzero(tags != 2)
    surf = np.flatnonzero(tags == 1)
    if len(ads) == 0 or len(slab) == 0:
        raise ValueError("Missing adsorbate or slab")

    # Distance matrix: shape (n_ads, n_slab)
    dmat = np.array([atoms.get_distances(int(i), slab, mic=True) for i in ads])
    nearest_per_ads = dmat.min(axis=1)
    anchor_pos = int(np.argmin(nearest_per_ads))
    anchor_dists = dmat[anchor_pos]
    nearest_slab_idx = int(slab[int(np.argmin(anchor_dists))])
    nearest_z = int(atoms.numbers[nearest_slab_idx])

    local_mask = anchor_dists < 3.5
    local_slab = slab[local_mask] if local_mask.any() else np.array([nearest_slab_idx])
    local_z = [int(atoms.numbers[int(j)]) for j in local_slab]

    surf_indices = surf if len(surf) else slab
    surf_z = [int(atoms.numbers[int(j)]) for j in surf_indices]
    tm_frac = sum(d_electrons(z) > 0 for z in surf_z) / len(surf_z)

    return {
        "surface": {k[8:]: v for k, v in f.items() if k.startswith("surface_")},
        "nearest": atoms[nearest_slab_idx].symbol,
        "min_gap": round(float(nearest_per_ads.min()), 4),
        "mean_gap": round(float(nearest_per_ads.mean()), 4),
        "ads_bond": round(float(f["ads_min_pair"]), 4),
        "contacts": int((anchor_dists < 3.0).sum()),
        "slab_Z": round(float(f["slab_mean_Z"]), 3),
        "near_en": round(electronegativity(nearest_z), 3),
        "near_d": int(d_electrons(nearest_z)),
        "surf_en": round(float(np.mean([electronegativity(z) for z in local_z])), 3),
        "surf_d": round(float(np.mean([d_electrons(z) for z in local_z])), 3),
        "tm_frac": round(float(tm_frac), 3),
    }


def cached_prediction(key: str) -> float | None:
    for root in SHARED_CACHES:
        path = prediction_path(key, ESCN_SEED, root)
        if path.exists():
            val = float(json.loads(path.read_text()))
            if not math.isfinite(val):
                raise ValueError(f"Nonfinite cached prediction for {key}")
            return val
    return None


def _predict_chunk(items: list[tuple[str, dict]]) -> list[tuple[str, float]]:
    """Worker process for low-impact frozen eSCN CPU inference."""
    configure_cpu()
    import torch

    torch.set_num_threads(1)
    model = oc20.FrozenESCN(ESCN_SEED)
    out = []
    for idx, (key, spec) in enumerate(items, 1):
        atoms = Atoms(
            symbols=[a[0] for a in spec["atoms"]],
            positions=[a[2:] for a in spec["atoms"]],
            tags=[a[1] for a in spec["atoms"]],
            cell=spec["cell"],
            pbc=spec["pbc"],
        )
        val = float(model.predict(atoms))
        if not math.isfinite(val):
            raise ValueError(f"Nonfinite eSCN prediction for {key}")
        write_json(prediction_path(key, ESCN_SEED, OUT / "cache"), val)
        out.append((key, val))
        if idx % 20 == 0 or idx == len(items):
            print(f"worker progress: {idx}/{len(items)}", flush=True)
    return out


def predict_all(pairs: list[tuple[str, oc20.Sample]], workers: int = 2) -> list[float]:
    from common.geometry import structure

    keys = [oc20.geometry_key(s.geometry) for _, s in pairs]
    values: dict[str, float] = {}
    missing: list[tuple[str, dict]] = []
    for key, (_, sample) in zip(keys, pairs, strict=True):
        hit = cached_prediction(key)
        if hit is not None:
            values[key] = hit
        elif key not in {k for k, _ in missing}:
            missing.append((key, structure(sample.geometry)))

    print(f"eSCN cache hits: {len(values)}/{len(keys)}, missing: {len(missing)}", flush=True)
    if missing:
        n_workers = max(1, min(workers, len(missing)))
        if n_workers == 1:
            for k, v in _predict_chunk(missing):
                values[k] = v
        else:
            chunks = [missing[i::n_workers] for i in range(n_workers)]
            done = 0
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for batch in ex.map(_predict_chunk, chunks):
                    for k, v in batch:
                        values[k] = v
                    done += len(batch)
                    print(f"eSCN inferred {done}/{len(missing)}", flush=True)
    return [values[k] for k in keys]


def make_rows(pairs: list[tuple[str, oc20.Sample]], preds: list[float]) -> list[dict]:
    return [
        {
            "adsorbate": label,
            "row": s.row,
            "sid": s.sid,
            "frame": s.frame,
            "geometry": oc20.geometry_key(s.geometry),
            "x": features(s.geometry),
            "gnn": p,
            "dft": s.target,
        }
        for (label, s), p in zip(pairs, preds, strict=True)
    ]


def prepare(workers: int = 2) -> dict:
    start = time.monotonic()
    pairs = select()
    preds = predict_all(pairs, workers=workers)
    rows = make_rows(pairs, preds)
    record = {
        "split": SPLIT,
        "seed": SEED,
        "adsorbates": [label for label, _ in ADSORBATES],
        "folds_per_adsorbate": FOLDS_PER_ADS,
        "size": N,
        "weights": oc20.WEIGHTS_SHA,
        "shard": oc20.SHARDS[SPLIT][1],
        "escn_seed": ESCN_SEED,
        "rows": rows,
    }
    write_json(OUT / "pool.json", record)
    elapsed = round(time.monotonic() - start, 2)
    print(f"Prepared {len(rows)} rows in {elapsed}s -> {OUT / 'pool.json'}", flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(workers=args.workers)
