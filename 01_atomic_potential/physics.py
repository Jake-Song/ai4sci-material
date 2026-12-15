"""Two-dimensional periodic NVE dynamics in reduced units (m = sigma = epsilon = 1)."""
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

SWITCH = 2.0
CUTOFF = 2.5
R_MIN = 0.85  # Lower bound of the learned potential's training domain.
DTYPE = torch.float64


def taper(r: Tensor) -> tuple[Tensor, Tensor]:
    """Quintic switch S and dS/dr, with flat ends."""
    x = ((r - SWITCH) / (CUTOFF - SWITCH)).clamp(0, 1)
    s = 1 - x**3 * (10 - 15 * x + 6 * x**2)
    return s, -30 * x**2 * (1 - x)**2 / (CUTOFF - SWITCH)


def lennard_jones(r: Tensor) -> tuple[Tensor, Tensor]:
    """Pair energy and signed radial force, including the cutoff derivative."""
    inv6 = r.pow(-6)
    energy = 4 * inv6 * (inv6 - 1)
    force = 24 * inv6 * (2 * inv6 - 1) / r
    s, ds = taper(r)
    return s * energy, s * force - ds * energy


class PairMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)
        ).to(DTYPE)

    def forward(self, r: Tensor) -> Tensor:
        x = 3 * (r.reciprocal() - 0.8)
        return self.net(x.unsqueeze(-1)).squeeze(-1) * taper(r)[0]

    def predict(self, distances: Tensor, training=False) -> tuple[Tensor, Tensor]:
        r = distances.detach().requires_grad_()
        u = self(r)
        force = -torch.autograd.grad(u.sum(), r, create_graph=training)[0]
        return (u, force) if training else (u.detach(), force)


class Cell:
    def __init__(self, count: int, length: float):
        if length <= 2 * CUTOFF:
            raise ValueError("Box must exceed twice the cutoff")
        self.length = length
        self.i, self.j = torch.triu_indices(count, count, offset=1)

    def wrap_delta(self, delta: Tensor) -> Tensor:
        return delta - self.length * torch.round(delta / self.length)

    def pairs(self, pos: Tensor):
        delta = self.wrap_delta(pos[self.i] - pos[self.j])
        r2 = delta.square().sum(dim=1)
        mask = r2 < CUTOFF**2
        return self.i[mask], self.j[mask], delta[mask], r2[mask].sqrt()

    def evaluate(self, pos: Tensor, model: PairMLP | None = None) -> tuple[Tensor, Tensor]:
        """Each unique pair contributes equal and opposite Cartesian forces."""
        i, j, delta, r = self.pairs(pos)
        if not torch.isfinite(pos).all() or (r < R_MIN).any():
            raise ValueError("Nonfinite coordinates or r < 0.85. Reduce temperature or time step.")
        u, radial = lennard_jones(r) if model is None else model.predict(r)
        pair_force = delta * (radial / r)[:, None]
        forces = torch.zeros_like(pos)
        forces.index_add_(0, i, pair_force)
        forces.index_add_(0, j, -pair_force)
        return u.sum(), forces


@dataclass
class State:
    pos: Tensor
    vel: Tensor
    potential: Tensor
    forces: Tensor

    def kinetic(self):
        return 0.5 * self.vel.square().sum().item()

    def energy(self):
        return self.potential.item() + self.kinetic()


def initial(side: int, density: float, temperature: float, seed: int):
    rng = torch.Generator().manual_seed(seed)
    spacing = 1 / math.sqrt(density)
    cell = Cell(side**2, side * spacing)
    axis = torch.arange(side, dtype=DTYPE) + 0.5
    lattice = torch.cartesian_prod(axis, axis)
    jitter = torch.rand(lattice.shape, dtype=DTYPE, generator=rng) - 0.5
    pos = spacing * (lattice + 0.06 * jitter)
    vel = torch.randn(pos.shape, dtype=DTYPE, generator=rng)
    vel -= vel.mean(dim=0)
    vel *= math.sqrt(temperature * (vel.numel() - 2) / vel.square().sum().item())
    return cell, pos, vel


def verlet(cell: Cell, state: State, dt: float, model: PairMLP | None = None) -> State:
    half = state.vel + 0.5 * dt * state.forces
    pos = (state.pos + dt * half).remainder(cell.length)
    u, forces = cell.evaluate(pos, model)
    return State(pos, half + 0.5 * dt * forces, u, forces)
