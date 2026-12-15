"""Supervise a shared pair potential with energies and radial forces."""
import torch

from physics import CUTOFF, DTYPE, R_MIN, PairMLP, initial, lennard_jones


def training_distances(seed: int):
    rng = torch.Generator().manual_seed(seed)
    # Dimers cover rare short contacts. Independent lattices supply typical neighbors.
    grid = torch.linspace(R_MIN, CUTOFF, 512, dtype=DTYPE)
    samples = [grid]
    for idx, density in enumerate((0.45, 0.60, 0.75, 0.90)):
        cell, pos, _ = initial(10, density, 0, seed + idx)
        r = cell.pairs(pos)[-1]
        samples.append(r[torch.randperm(len(r), generator=rng)[:128]])
    return torch.cat(samples)


def fit(r, iterations, seed):
    torch.manual_seed(seed)
    model = PairMLP()
    u, f = lennard_jones(r)
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=iterations, tolerance_change=1e-14,
        tolerance_grad=1e-10, line_search_fn="strong_wolfe",
    )
    losses = []

    def closure():
        optimizer.zero_grad()
        pred_u, pred_f = model.predict(r, training=True)
        # Keep the repulsive wall from dominating the fit near equilibrium.
        energy_loss = ((pred_u - u) / (1 + u.abs())).square().mean()
        force_loss = ((pred_f - f) / (5 + f.abs())).square().mean()
        loss = energy_loss + force_loss
        loss.backward()
        losses.append(loss.item())
        return loss

    optimizer.step(closure)
    return model.eval().requires_grad_(False), losses
