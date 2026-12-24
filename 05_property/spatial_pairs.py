"""Positive control. Predict the lower DFT energy of two geometries of the same OC20 system."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from ase import Atoms

from common.oc20 import Sample, geometry_key, read_rows, shard
from common.geometry import structure
from replay import PILOT

PAIR_COUNT = 16  # per split
PAIR_BATCH = 4
PAIR_TASK = """Predict which of two CURRENT configurations of each anonymous adsorbate on a
catalyst has lower OC20 DFT energy. No tools, files, code or browsing. The unit cell,
atom identities and gas/slab reference are shared within each pair. Compare the given
configurations without relaxing them. Cell vectors and Cartesian positions in angstroms.
Atom rows: [element, tag, [xA,yA,zA], [xB,yB,zB]]. Tag 2 adsorbate, 1 surface, 0 subsurface.
Return a JSON object with one number per key: 0 if A has lower energy, 1 if B has lower
energy. Pick your best estimate for each pair.
"""


def separation(a: Atoms, b: Atoms) -> float:
    """RMS change of minimum-image distances from adsorbate atoms to slab atoms."""
    if not (np.array_equal(a.numbers, b.numbers) and np.array_equal(a.get_tags(), b.get_tags())
            and np.array_equal(a.pbc, b.pbc) and np.array_equal(a.cell.array, b.cell.array)):
        raise ValueError("Unmatched pair")
    ads = np.flatnonzero(a.get_tags() == 2)
    slab = np.flatnonzero(a.get_tags() != 2)
    delta = np.array([a.get_distances(i, slab, mic=True) - b.get_distances(i, slab, mic=True)
                      for i in ads])
    return float(np.sqrt(np.mean(delta ** 2)))


def select_pairs() -> list[tuple[Sample, Sample, float]]:
    """Take the most distinct pairs per split by geometry only. Never rank by energies."""
    pilot = json.loads(PILOT.read_text())
    skip = {r["sid"] for r in pilot["training"] + pilot["rows"]}
    pairs = []
    for split in ("val_id", "val_ood_both"):
        packed, refs = shard(split)
        by_system = defaultdict(list)
        if split == "val_id":
            skip.add(refs[0].split(",")[0])
        for row, line in enumerate(refs):
            sid, frame, _ = line.split(",")
            if sid not in skip:
                by_system[sid].append((int(frame.removeprefix("frame")), row))
        rows = []
        for frames in by_system.values():
            if len(frames) > 1:
                rows.extend([min(frames)[1], max(frames)[1]])
        samples = read_rows(split, packed, refs, rows)
        choices = []
        for a, b in zip(samples[::2], samples[1::2], strict=True):
            if a.sid != b.sid or refs[a.row].split(",")[2] != refs[b.row].split(",")[2]:
                raise ValueError("Different OC20 system or reference energy")
            distance = separation(a.geometry, b.geometry)
            if distance > 0:
                choices.append((a, b, distance))
        choices.sort(key=lambda x: (-x[2], x[0].row))
        if len(choices) < PAIR_COUNT:
            raise ValueError("Too few geometrically distinct pairs")
        pairs.extend(choices[:PAIR_COUNT])
    if (len({a.sid for a, _, _ in pairs}) != len(pairs)
            or len({geometry_key(s.geometry) for a, b, _ in pairs for s in (a, b)}) != 2 * len(pairs)):
        raise ValueError("Repeated system or geometry among pairs")
    rng = np.random.default_rng([pilot["config"]["seed"], 7])
    rng.shuffle(pairs)
    return [(a, b, d) if rng.integers(2) else (b, a, d) for a, b, d in pairs]


def pair_prompt(batch: list[tuple[Atoms, Atoms]], reverse: bool) -> str:
    items = {}
    for i, (a, b) in enumerate(batch, 1):
        if reverse:
            a, b = b, a
        items[f"q{i}"] = {
            "cell": a.cell.array.tolist(), "pbc": a.pbc.tolist(),
            "atoms": [[x.symbol, int(x.tag), x.position.tolist(), y.position.tolist()]
                      for x, y in zip(a, b, strict=True)],
        }
    return PAIR_TASK + json.dumps(items, allow_nan=False, separators=(",", ":"))


def pair_batches(pairs):
    """Mirror presentation order without exposing system identity, times, or labels."""
    for start in range(0, len(pairs), PAIR_BATCH):
        batch = [(a.geometry, b.geometry) for a, b, _ in pairs[start:start + PAIR_BATCH]]
        for reverse in (False, True):
            yield start, len(batch), reverse, pair_prompt(batch, reverse)


def pair_manifest(pairs):
    return [{"split": a.split, "rows": [a.row, b.row], "system": a.sid} for a, b, _ in pairs]


def verify_pairs(record, pairs, cli):
    from common.codex import EFFORT, MODEL
    from codex_predict import request_spec

    if record["manifest"] != pair_manifest(pairs):
        raise ValueError("Pair selection changed")
    for batch, call in zip(pair_batches(pairs), record["calls"], strict=True):
        start, count, reverse, prompt = batch
        key = request_spec(prompt, count, cli).key
        if (start, count, reverse, key, cli, MODEL, EFFORT) != tuple(
                call[k] for k in ("start", "count", "reverse", "request_sha256", "cli", "model", "effort")):
            raise ValueError("Changed pair request")
    if any(len(record[key]) != len(pairs) for key in ("forward", "reverse")):
        raise ValueError("Incomplete pair choices")
    if any(v not in (0, 1) for key in ("forward", "reverse") for v in record[key]):
        raise ValueError("Expected binary choices")
    if len(record["escn"]) != len(pairs) * 2 or not np.isfinite(record["escn"]).all():
        raise ValueError("Expected two finite eSCN values per pair")


def run_pairs(pairs, seed, cli, cache_root):
    from codex_predict import run_batch
    from common.geometry import escn_predictions

    record = {"manifest": pair_manifest(pairs), "forward": [], "reverse": [], "calls": []}
    for start, count, reverse, prompt in pair_batches(pairs):
        values, meta = run_batch(prompt, count, cli, cache_root=cache_root)
        if any(v not in (0, 1) for v in values):
            raise ValueError("Codex returned a choice outside {0,1}")
        key = "reverse" if reverse else "forward"
        record[key].extend(int(v) for v in values)
        record["calls"].append({"start": start, "count": count, "reverse": reverse, **meta})
        print(f"Pair order {key} {start + count}/{len(pairs)}", flush=True)
    geometries = [s.geometry for a, b, _ in pairs for s in (a, b)]
    record["escn"] = escn_predictions(geometries, seed, cache_root=cache_root)
    return record


def pair_rows(pairs, record):
    rows = []
    for i, (a, b, rms) in enumerate(pairs):
        energies = [a.target, b.target]
        escn = record["escn"][2*i:2*i+2]
        rows.append({
            "id": f"P{i+1:02d}", "split": a.split, "distance_rms_angstrom": rms,
            "dft_A": a.target, "dft_B": b.target,
            "escn_A": escn[0], "escn_B": escn[1],
            "dft": None if energies[0] == energies[1] else int(energies[1] < energies[0]),
            "escn": None if escn[0] == escn[1] else int(escn[1] < escn[0]),
            "forward": record["forward"][i],
            # Convert B/A prompts back into canonical A/B labels.
            "reverse": 1 - record["reverse"][i],
            "atoms": [structure(s.geometry)["atoms"] for s in (a, b)],
        })
    return rows


def pair_score(rows):
    valid = [r for r in rows if r["dft"] is not None]
    if not valid:
        raise ValueError("No pairs with distinct DFT energies")
    return {
        "n": len(valid), "ties": len(rows) - len(valid),
        "median_gap_eV": float(np.median([abs(r["dft_A"] - r["dft_B"]) for r in valid])),
        "forward": sum(r["forward"] == r["dft"] for r in valid),
        "reverse": sum(r["reverse"] == r["dft"] for r in valid),
        "both_correct": sum(r["forward"] == r["reverse"] == r["dft"] for r in valid),
        "same_choice": sum(r["forward"] == r["reverse"] for r in valid),
        "escn_correct": sum(r["escn"] == r["dft"] for r in valid),
    }
