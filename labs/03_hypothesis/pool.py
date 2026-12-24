"""CH on held-out OC20 surfaces. Sample by identity and geometry only."""

import io
import json
import lzma
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from common.runtime import configure_cpu

configure_cpu()

import numpy as np
from common import oc20
from common.geometry import describe, escn_predictions
from common.artifacts import OUTPUTS, write_json

OUT = OUTPUTS / "hypothesis"

SPLIT = "val_ood_both"
SEED = 606
N = 100
FOLDS = 5


def select():
    # Frozen exclusions from the energy pilot and geometry-pair study.
    used = set(json.loads((DATA / "excluded_systems.json").read_text()))
    packed, refs = oc20.shard(SPLIT)
    rows = []
    with lzma.open(io.BytesIO(packed), "rt") as f:
        for i, ref in enumerate(refs):
            sid = ref.split(",")[0]
            n = int(next(f))
            if "Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:" not in next(f):
                raise ValueError("Unexpected extxyz layout")
            atoms = [next(f).split() for _ in range(n)]
            if sid not in used and sorted(a[0] for a in atoms if a[5] == "2") == ["C", "H"]:
                rows.append(i)
                used.add(sid)
    print("Available CH systems", len(rows), flush=True)
    if len(rows) < FOLDS * N:
        raise ValueError("Insufficient distinct systems")
    np.random.default_rng(SEED).shuffle(rows)
    samples = oc20.read_rows(SPLIT, packed, refs, rows[: FOLDS * N])
    oc20.check_disjoint(samples)
    return samples


def features(atoms):
    f = describe(atoms)
    if (f.get("ads_C"), f.get("ads_H"), f["n_ads"]) != (1, 1, 2):
        raise ValueError("Expected a CH adsorbate")
    slab = np.flatnonzero(atoms.get_tags() != 2)
    distances = {}
    for i in np.flatnonzero(atoms.get_tags() == 2):
        distances[atoms[i].symbol] = atoms.get_distances(i, slab, mic=True)
    near = distances["C"].argsort()
    return {
        "surface": {k[8:]: v for k, v in f.items() if k.startswith("surface_")},
        "nearest": atoms[slab[near[0]]].symbol,
        "C_gap": round(float(distances["C"].min()), 4),
        "H_gap": round(float(distances["H"].min()), 4),
        "CH": f["ads_min_pair"],
        "contacts": int((distances["C"] < 3).sum()),
        "slab_Z": f["slab_mean_Z"],
    }


def make_rows(samples, pred):
    return [
        {
            "row": s.row,
            "sid": s.sid,
            "frame": s.frame,
            "geometry": oc20.geometry_key(s.geometry),
            "x": features(s.geometry),
            "gnn": p,
            "dft": s.target,
        }
        for s, p in zip(samples, pred, strict=True)
    ]


def prepare():
    samples = select()
    start = time.monotonic()
    pred = escn_predictions([s.geometry for s in samples], 42, cache_root=OUT / "cache")
    elapsed = time.monotonic() - start
    rows = make_rows(samples, pred)
    record = {
        "split": SPLIT,
        "seed": SEED,
        "weights": oc20.WEIGHTS_SHA,
        "shard": oc20.SHARDS[SPLIT][1],
        "escn_seed": 42,
        "rows": rows,
    }
    write_json(OUT / "pool.json", record)
    print("Seconds for predictions including cache reads", elapsed)
    print("eSCN quantiles", np.percentile(pred, [5, 25, 50, 75, 95]))


if __name__ == "__main__":
    prepare()
