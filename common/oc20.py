"""Pinned OC20 shards, geometry-only inputs and frozen Meta eSCN inference."""

from __future__ import annotations

import hashlib
import io
import lzma
import os
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from .artifacts import OUTPUTS

OUTPUT = OUTPUTS / "property"
CACHE = OUTPUT / "cache"
BASE = "https://dl.fbaipublicfiles.com/opencatalystproject"
CHECKPOINT = "escn_l4_m2_lay12_2M_s2ef.pt"
WEIGHTS_SHA = "fc77c932e3d3373132303fa2cf9e0d02f0cef44ccdb1ebbca315831196177eff"
# The first complete extxyz + reference pair in each archive fits in 10 MiB.
PREFIX_SIZE = 10 * 1024**2
SHARDS = {
    "train_200K": (0, "e7b3a8df556c2be29676dc8c1261862a0460bdb5f376d22433f34f8cd79d7b14"),
    "val_id": (16, "d30a83383b525e1ed3c2bf8c5640d784f21edaaad0909da4bf8cee7319e962de"),
    "val_ood_both": (0, "cf5f252a6f9c5a8af388702804e99dcf46fb701b721f48e2c3df0be8c180428d"),
}


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA256 mismatch for {path.name} ({actual})")


def asset(path: Path, url: str, digest: str, prefix: int | None = None) -> Path:
    if path.exists():
        verify(path, digest)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Range": f"bytes=0-{prefix - 1}"} if prefix else {}
    request = urllib.request.Request(url, headers=headers)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            remaining = prefix
            while remaining is None or remaining > 0:
                chunk = response.read(min(1024**2, remaining or 1024**2))
                if not chunk:
                    break
                out.write(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
        verify(partial, digest)
        partial.replace(path)
    return path


def shard(split: str) -> tuple[bytes, list[str]]:
    index, digest = SHARDS[split]
    path = asset(CACHE / f"oc_05_{split}.tar", f"{BASE}/data/s2ef_{split}.tar", digest, PREFIX_SIZE)
    xyz, labels = f"{index}.extxyz.xz", f"{index}.txt.xz"
    members = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in (xyz, labels):
                members[name] = archive.extractfile(member).read()
            if len(members) == 2:  # Stop before the intentionally truncated next shard.
                break
    refs = lzma.decompress(members[labels]).decode("ascii").splitlines()
    if len(refs) != 5000:
        raise ValueError("Unexpected OC20 reference count")
    return members[xyz], refs


@dataclass(frozen=True)
class Sample:
    split: str
    row: int
    sid: str
    frame: str
    geometry: Atoms
    target: float


def parse_frame(block: str, split: str, row: int, meta: str) -> Sample:
    sid, frame, reference = meta.split(",")
    source = read(io.StringIO(block), format="extxyz")
    energy = float(source.get_potential_energy()) - float(reference)
    # Copy an allowlist. No calculator, total energy, forces, references or metadata.
    atoms = Atoms(
        numbers=source.numbers,
        positions=source.positions,
        tags=source.get_tags(),
        cell=source.cell,
        pbc=source.pbc,
    )
    if not np.isfinite(energy) or not np.isfinite(atoms.positions).all():
        raise ValueError("Nonfinite OC20 observation")
    if 2 not in atoms.get_tags() or not (atoms.get_tags() != 2).any():
        raise ValueError("Missing adsorbate or catalyst")
    return Sample(split, row, sid, frame, atoms, energy)


def select_rows(refs: list[str], count: int, seed: int, split: str) -> list[int]:
    """Choose systems without looking at labels, preserving nested subsets."""
    if not 0 <= count <= len(refs):
        raise ValueError("Requested sample size exceeds shard size")
    # Reserve the entire system used for the manual checkpoint smoke test.
    seen = {refs[0].split(",", 1)[0]} if split == "val_id" else set()
    rng = np.random.default_rng([seed, list(SHARDS).index(split)])
    selected = []
    for index in rng.permutation(len(refs)):
        if len(selected) == count:
            break
        sid = refs[index].split(",", 1)[0]
        if sid not in seen:
            selected.append(int(index))
            seen.add(sid)
    if len(selected) != count:
        raise ValueError(f"Too few distinct {split} systems")
    return selected


def sample(split: str, count: int, seed: int) -> list[Sample]:
    if count == 0:
        return []
    packed, refs = shard(split)
    rows = select_rows(refs, count, seed, split)
    return read_rows(split, packed, refs, rows)


def read_rows(split: str, packed: bytes, refs: list[str], rows: list[int]) -> list[Sample]:
    """Decode selected rows, preserving their requested order."""
    wanted = set(rows)
    found = {}
    with lzma.open(io.BytesIO(packed), "rt", encoding="ascii") as lines:
        for row, header in enumerate(lines):
            block = "".join(islice(lines, int(header) + 1))
            if row in wanted:
                found[row] = parse_frame(header + block, split, row, refs[row])
                if len(found) == len(rows):
                    break
    return [found[row] for row in rows]


def geometry_key(atoms: Atoms) -> str:
    digest = hashlib.sha256()
    for data in (atoms.numbers, atoms.get_tags(), atoms.cell.array, atoms.pbc, atoms.positions):
        digest.update(data.tobytes())
    return digest.hexdigest()


def check_disjoint(samples: list[Sample]) -> None:
    if len({s.sid for s in samples}) != len(samples):
        raise ValueError("Repeated system ID across samples")
    if len({geometry_key(s.geometry) for s in samples}) != len(samples):
        raise ValueError("Repeated geometry across samples")


def dataset(training_size: int, per_split: int, seed: int) -> tuple[list[Sample], list[Sample]]:
    pool = sample("train_200K", training_size, seed)
    test = sample("val_id", per_split, seed) + sample("val_ood_both", per_split, seed)
    check_disjoint(pool + test)
    np.random.default_rng([seed, 3]).shuffle(test)
    return pool, test


class FrozenESCN:
    """OC20 S2EF 2M checkpoint. No fitting, relaxation, forces or target fields."""

    def __init__(self, seed: int):
        os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "mpl"))
        import torch
        from fairchem.core.models.escn import eSCN
        from fairchem.core.preprocessing import AtomsToGraphs

        torch.set_num_threads(4)
        path = asset(CACHE / CHECKPOINT, f"{BASE}/models/2023_03/s2ef/{CHECKPOINT}", WEIGHTS_SHA)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model = eSCN(**state["config"]["model_attributes"])
        weights = {k.removeprefix("module.module."): v for k, v in state["state_dict"].items()}
        self.model.load_state_dict(weights, strict=True)
        self.model.eval().requires_grad_(False)
        norm = state["normalizers"]["target"]
        self.std, self.mean = float(norm["std"]), float(norm["mean"])
        self.convert = AtomsToGraphs(
            r_edges=False, r_energy=False, r_forces=False, r_fixed=False, r_pbc=True
        ).convert
        self.seed = seed

    def predict(self, atoms: Atoms) -> float:
        import torch
        from torch_geometric.data import Batch

        with torch.no_grad():
            # eSCN samples local edge frames. Fix the draw independently of run order.
            torch.manual_seed(self.seed)
            graph = Batch.from_data_list([self.convert(atoms)])
            result = self.model(graph)["energy"].item() * self.std + self.mean
        if not np.isfinite(result):
            raise ValueError("Nonfinite eSCN prediction")
        return result
