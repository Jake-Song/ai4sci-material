"""Roost-style Composition-Process Graph Neural Network (GNN) prior in pure PyTorch.

Models a 3-component material as a complete weighted graph over component nodes (A, B, C):
- Node features: fixed physical element descriptors + molar fraction x_i
- Edge features: pairwise descriptor differences/products + mixing term x_i * x_j + (T, t)
- Message passing: stoichiometry-weighted attention layers (2 hops)
- Global readout: fraction-weighted node pooling fused with annealing process (T, t)

Scientific honesty: the GNN is pre-trained ONLY on an approximate computational proxy
(`dft_proxy_performance`) that has realistic Sim-to-Real bias (composition shift, temperature
offset, scale bias, and missing experimental failure physics). It NEVER trains on the true
experimental oracle (`evaluate_true_physics`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from lab import SYSTEMS, MaterialSystem
from schema import TEMP_MAX, TEMP_MIN, TIME_MAX, TIME_MIN, Recipe

DTYPE = torch.float32

# Fixed physical-style element descriptors for components A, B, C:
# [ionic_radius_norm, electronegativity_norm, valence_norm, cohesive_energy_norm]
ELEMENT_DESCRIPTORS: dict[str, list[list[float]]] = {
    "search": [
        [0.72, 0.35, 0.25, 0.60],  # Component A
        [0.48, 0.78, 0.50, 0.45],  # Component B
        [0.86, 0.55, 0.75, 0.85],  # Component C
    ],
    "sealed": [
        [0.52, 0.80, 0.50, 0.50],  # Component A (distinct chemistry)
        [0.76, 0.32, 0.25, 0.65],  # Component B
        [0.82, 0.60, 0.75, 0.80],  # Component C
    ],
}


@dataclass(frozen=True)
class DFTProxyBias:
    """Realistic Sim-to-Real discrepancies between computational theory and lab reality."""

    comp_shift: tuple[float, float]
    temp_shift: float
    time_shift: float
    scale: float
    offset: float


PROXY_BIASES: dict[str, DFTProxyBias] = {
    # Theory gets the rough chemical basin right, but misses the exact peak by ~0.07 comp & ~45C
    # and ignores experimental phase-separation / cracking failures.
    "search": DFTProxyBias(
        comp_shift=(-0.085, 0.075),
        temp_shift=-55.0,
        time_shift=14.0,
        scale=0.88,
        offset=0.06,
    ),
    "sealed": DFTProxyBias(
        comp_shift=(0.060, -0.055),
        temp_shift=42.0,
        time_shift=-10.0,
        scale=0.86,
        offset=0.07,
    ),
}


def dft_proxy_performance(recipe: Recipe, system_key: str) -> float:
    """Approximate theoretical score (Sim-to-Real biased proxy used to pre-train the GNN)."""
    system: MaterialSystem = SYSTEMS[system_key]
    bias = PROXY_BIASES[system_key]

    xa, xb, xc = recipe.x_a, recipe.x_b, recipe.x_c
    temp, hold = recipe.temperature, recipe.hold_time

    pa = min(0.95, max(0.05, system.primary_comp[0] + bias.comp_shift[0]))
    pb = min(0.95 - pa, max(0.05, system.primary_comp[1] + bias.comp_shift[1]))
    d_comp1 = ((xa - pa) / 0.25) ** 2 + ((xb - pb) / 0.25) ** 2
    t_opt = system.primary_temp_base + bias.temp_shift
    d_temp1 = ((temp - t_opt) / 125.0) ** 2
    d_time1 = ((hold - (system.primary_time_base + bias.time_shift)) / 48.0) ** 2
    peak1 = system.primary_amp * math.exp(-0.5 * (d_comp1 + d_temp1 + d_time1))

    la, lb = system.local_comp
    d_comp2 = ((xa - la) / 0.24) ** 2 + ((xb - lb) / 0.24) ** 2
    d_temp2 = ((temp - (system.local_temp + 0.5 * bias.temp_shift)) / 120.0) ** 2
    peak2 = 0.90 * system.local_amp * math.exp(-0.5 * (d_comp2 + d_temp2))

    # Theory uses ideal mixing entropy and misses experimental phase-separation cliffs.
    entropy = -sum(x * math.log(x) for x in (xa, xb, xc) if x > 1e-9) / math.log(3.0)
    raw = bias.scale * (peak1 + peak2 + 0.05 * entropy) + bias.offset
    return max(0.0, min(1.0, raw))


class StoichiometryGNNLayer(nn.Module):
    """One stoichiometry-weighted attention message-passing layer on a 3-node material graph."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attn = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.node_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: Tensor, edge_feat: Tensor, frac: Tensor) -> Tensor:
        # h: (B, 3, H), edge_feat: (B, 3, 3, E), frac: (B, 3)
        bsz, n_nodes, _ = h.shape
        hi = h.unsqueeze(2).expand(bsz, n_nodes, n_nodes, -1)
        hj = h.unsqueeze(1).expand(bsz, n_nodes, n_nodes, -1)
        pair = torch.cat([hi, hj, edge_feat], dim=-1)

        messages = self.edge_mlp(pair)
        # Stoichiometry-weighted soft attention (Roost style): absent components send ~0 weight.
        logits = self.attn(pair).squeeze(-1) + torch.log(frac.unsqueeze(1).clamp_min(1e-4))
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
        agg = (weights * messages).sum(dim=2)
        return h + 0.5 * self.node_update(torch.cat([h, agg], dim=-1))


class CompositionProcessGNN(nn.Module):
    """2-layer GNN predicting material property prior from composition graph + annealing (T, t)."""

    def __init__(self, elem_dim: int = 4, hidden_dim: int = 24) -> None:
        super().__init__()
        # Node input: element descriptors (4) + molar fraction (1)
        self.node_embed = nn.Sequential(
            nn.Linear(elem_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Edge input: |d_i - d_j| (4) + d_i*d_j (4) + x_i*x_j (1) + (T_norm, t_norm) (2) = 11
        edge_dim = 2 * elem_dim + 3
        self.layer1 = StoichiometryGNNLayer(hidden_dim, edge_dim)
        self.layer2 = StoichiometryGNNLayer(hidden_dim, edge_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.to(DTYPE)

    def forward(self, frac: Tensor, proc: Tensor, elem_desc: Tensor) -> Tensor:
        # frac: (B, 3), proc: (B, 2), elem_desc: (3, 4)
        bsz = frac.shape[0]
        desc = elem_desc.unsqueeze(0).expand(bsz, -1, -1)  # (B, 3, 4)
        node_in = torch.cat([desc, frac.unsqueeze(-1)], dim=-1)
        h = self.node_embed(node_in)

        di = desc.unsqueeze(2).expand(bsz, 3, 3, -1)
        dj = desc.unsqueeze(1).expand(bsz, 3, 3, -1)
        mix = (frac.unsqueeze(2) * frac.unsqueeze(1)).unsqueeze(-1)
        proc_grid = proc[:, None, None, :].expand(bsz, 3, 3, -1)
        edge_feat = torch.cat([(di - dj).abs(), di * dj, mix, proc_grid], dim=-1)

        h = self.layer1(h, edge_feat, frac)
        h = self.layer2(h, edge_feat, frac)

        # Stoichiometry-weighted global pooling over component nodes
        pooled = (frac.unsqueeze(-1) * h).sum(dim=1)
        return self.readout(torch.cat([pooled, proc], dim=-1)).squeeze(-1)


class GNNPriorModel:
    """Wrapper managing deterministic pre-training and fast batch inference of CompositionProcessGNN."""

    def __init__(self, system_key: str = "search", train_samples: int = 260, pretrain_seed: int = 2026) -> None:
        if system_key not in ELEMENT_DESCRIPTORS:
            raise ValueError(f"Unknown system_key for GNN prior: {system_key!r}")
        self.system_key = system_key
        self.elem_desc = torch.tensor(ELEMENT_DESCRIPTORS[system_key], dtype=DTYPE)
        self.model = CompositionProcessGNN(elem_dim=4, hidden_dim=24)
        self.train_mae: float = 0.0
        self._pretrain(train_samples=train_samples, seed=pretrain_seed)

    def _pretrain(self, train_samples: int, seed: int) -> None:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        fracs: list[list[float]] = []
        procs: list[list[float]] = []
        targets: list[float] = []
        for _ in range(train_samples):
            a, b = float(rng.random()), float(rng.random())
            if a + b > 1.0:
                a, b = 1.0 - a, 1.0 - b
            c = max(0.0, 1.0 - a - b)
            t_n, h_n = float(rng.random()), float(rng.random())
            rec = Recipe(
                x_a=a,
                x_b=b,
                x_c=c,
                temperature=TEMP_MIN + t_n * (TEMP_MAX - TEMP_MIN),
                hold_time=TIME_MIN + h_n * (TIME_MAX - TIME_MIN),
            )
            # Add small computational convergence noise (~0.015) to DFT proxy training labels
            y = dft_proxy_performance(rec, self.system_key) + float(rng.normal(0.0, 0.015))
            fracs.append([a, b, c])
            procs.append([t_n, h_n])
            targets.append(max(0.0, min(1.0, y)))

        x_frac = torch.tensor(fracs, dtype=DTYPE)
        x_proc = torch.tensor(procs, dtype=DTYPE)
        y_tgt = torch.tensor(targets, dtype=DTYPE)

        opt = torch.optim.Adam(self.model.parameters(), lr=0.006, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[320], gamma=0.3)
        self.model.train()
        for _ in range(420):
            opt.zero_grad()
            pred = self.model(x_frac, x_proc, self.elem_desc)
            loss = torch.nn.functional.mse_loss(pred, y_tgt)
            loss.backward()
            opt.step()
            scheduler.step()

        self.model.eval()
        with torch.no_grad():
            pred = self.model(x_frac, x_proc, self.elem_desc)
            self.train_mae = float((pred - y_tgt).abs().mean().item())

    def predict_vectors(self, unit_vectors: list[list[float]]) -> np.ndarray:
        """Predict prior scores for 4-D unit vectors [x_a, x_b, t_norm, time_norm]."""
        if not unit_vectors:
            return np.zeros(0, dtype=np.float64)
        arr = np.asarray(unit_vectors, dtype=np.float64)
        xa = np.clip(arr[:, 0], 0.0, 1.0)
        xb = np.clip(arr[:, 1], 0.0, 1.0)
        xc = np.clip(1.0 - xa - xb, 0.0, 1.0)
        frac = torch.tensor(np.stack([xa, xb, xc], axis=-1), dtype=DTYPE)
        proc = torch.tensor(arr[:, 2:4], dtype=DTYPE)
        with torch.no_grad():
            return self.model(frac, proc, self.elem_desc).clamp(0.0, 1.0).numpy().astype(np.float64)

    def predict_recipes(self, recipes: list[Recipe]) -> np.ndarray:
        return self.predict_vectors([r.to_unit_vector() for r in recipes])


_GNN_CACHE: dict[str, GNNPriorModel] = {}


def get_gnn_prior(system_key: str = "search") -> GNNPriorModel:
    """Return a cached pre-trained GNNPriorModel for the requested system."""
    if system_key not in _GNN_CACHE:
        _GNN_CACHE[system_key] = GNNPriorModel(system_key=system_key)
    return _GNN_CACHE[system_key]
