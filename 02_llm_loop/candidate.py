"""The only editable file: learn a pair energy u(r) from samples of energy and radial force."""
import torch
from torch import nn

WIDTH = 16
DEPTH = 2
ACTIVATION = "Tanh"
ITERATIONS = 800
HISTORY = 100
FORCE_WEIGHT = 1.0


class PairModel(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = [1] + [WIDTH] * DEPTH
        layers = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), getattr(nn, ACTIVATION)()]
        self.net = nn.Sequential(*layers, nn.Linear(WIDTH, 1)).double()

    def forward(self, r):
        # Quintic switch: energy and force must vanish smoothly at the cutoff r = 2.5.
        x = ((r - 2.0) / 0.5).clamp(0, 1)
        switch = 1 - x**3 * (10 - 15 * x + 6 * x**2)
        features = 3 * (1 / r - 0.8)
        return self.net(features.unsqueeze(-1)).squeeze(-1) * switch


def fit(r, u, f, seed):
    """Return a module mapping distances to energies. The harness derives forces from it."""
    torch.manual_seed(seed)
    model = PairModel()
    r = r.clone().requires_grad_()
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=ITERATIONS, history_size=HISTORY,
        tolerance_change=1e-14, tolerance_grad=1e-10, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        pred_u = model(r)
        pred_f = -torch.autograd.grad(pred_u.sum(), r, create_graph=True)[0]
        energy_loss = ((pred_u - u) / (1 + u.abs())).square().mean()
        force_loss = ((pred_f - f) / (5 + f.abs())).square().mean()
        loss = energy_loss + FORCE_WEIGHT * force_loss
        loss.backward()
        return loss

    optimizer.step(closure)
    return model
