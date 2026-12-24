"""Gaussian process and acquisition for log lifetime maximization."""

import math

import numpy as np
import torch

DTYPE = torch.float64


class HeteroscedasticGP:
    """Exact ARD Matern-5/2 Gaussian Process regression in pure PyTorch (float64, CPU)."""

    def __init__(self) -> None:
        self.x_train: torch.Tensor | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.lengthscales: torch.Tensor | None = None
        self.outputscale: float = 1.0
        self.chol: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None

    @staticmethod
    def _matern52(
        x1: torch.Tensor, x2: torch.Tensor, ls: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        diff = (x1[:, None, :] - x2[None, :, :]) / ls[None, None, :]
        dist = torch.sqrt(diff.square().sum(dim=-1).clamp_min(1e-12))
        s5 = math.sqrt(5.0) * dist
        return scale * (1.0 + s5 + (5.0 / 3.0) * dist.square()) * torch.exp(-s5)

    def fit(self, x: list[list[float]], y: list[float], noise_var: list[float]) -> None:
        xt = torch.tensor(x, dtype=DTYPE)
        yt = torch.tensor(y, dtype=DTYPE)
        vt = torch.tensor(noise_var, dtype=DTYPE).clamp_min(1e-6)

        self.x_train = xt
        self.y_mean = float(yt.mean().item())
        std = float(yt.std(unbiased=False).item())
        self.y_std = std if std > 1e-4 else 0.15
        y_norm = (yt - self.y_mean) / self.y_std
        v_norm = vt / (self.y_std**2)

        log_ls = torch.full((xt.shape[1],), math.log(0.28), dtype=DTYPE, requires_grad=True)
        log_scale = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
        log_extra_noise = torch.tensor(math.log(0.01), dtype=DTYPE, requires_grad=True)

        eye = torch.eye(len(xt), dtype=DTYPE)
        opt = torch.optim.Adam([log_ls, log_scale, log_extra_noise], lr=0.08)

        for _ in range(45):
            opt.zero_grad()
            ls = log_ls.clamp(math.log(0.06), math.log(1.5)).exp()
            scale = log_scale.clamp(-3.0, 2.5).exp()
            extra = log_extra_noise.clamp(math.log(1e-5), math.log(0.25)).exp()
            k_mat = self._matern52(xt, xt, ls, scale) + torch.diag(v_norm + extra) + 1e-6 * eye
            try:
                chol = torch.linalg.cholesky(k_mat)
            except RuntimeError:
                chol = torch.linalg.cholesky(k_mat + 1e-3 * eye)
            alpha = torch.cholesky_solve(y_norm[:, None], chol).squeeze(-1)
            nll = 0.5 * (y_norm @ alpha) + chol.diagonal().log().sum()
            # Mild regularizing priors to keep small-N hyperparameters physically smooth
            prior = (
                0.35 * ((log_ls - math.log(0.25)) ** 2).sum()
                + 0.25 * (log_scale**2)
                + 0.20 * ((log_extra_noise - math.log(0.01)) ** 2)
            )
            loss = nll + prior
            loss.backward()
            opt.step()

        with torch.no_grad():
            self.lengthscales = log_ls.clamp(math.log(0.06), math.log(1.5)).exp().detach()
            self.outputscale = float(log_scale.clamp(-3.0, 2.5).exp().item())
            extra = float(log_extra_noise.clamp(math.log(1e-5), math.log(0.25)).exp().item())
            k_mat = (
                self._matern52(xt, xt, self.lengthscales, torch.tensor(self.outputscale, dtype=DTYPE))
                + torch.diag(v_norm + extra)
                + 1e-6 * eye
            )
            self.chol = torch.linalg.cholesky(k_mat)
            self.alpha = torch.cholesky_solve(y_norm[:, None], self.chol).squeeze(-1)

    def predict(self, x_cand: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        assert self.x_train is not None and self.lengthscales is not None
        assert self.chol is not None and self.alpha is not None
        with torch.no_grad():
            xc = torch.tensor(x_cand, dtype=DTYPE)
            scale = torch.tensor(self.outputscale, dtype=DTYPE)
            k_star = self._matern52(xc, self.x_train, self.lengthscales, scale)
            mean_norm = k_star @ self.alpha
            v = torch.linalg.solve_triangular(self.chol, k_star.T, upper=False)
            var_norm = (self.outputscale - v.square().sum(dim=0)).clamp_min(1e-8)
            mean = self.y_mean + self.y_std * mean_norm
            std = self.y_std * var_norm.sqrt()
            return mean.numpy(), std.numpy()


def gaussian_ei(mean: np.ndarray, std: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    """Analytical Gaussian Expected Improvement using pure math.erf (no SciPy needed)."""
    ei = np.zeros_like(mean, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i in range(len(mean)):
        s = float(std[i])
        if s <= 1e-9:
            continue
        imp = float(mean[i]) - best - xi
        z = imp / s
        cdf = 0.5 * (1.0 + math.erf(z * inv_sqrt2))
        pdf = inv_sqrt2pi * math.exp(-0.5 * z * z)
        ei[i] = max(0.0, imp * cdf + s * pdf)
    return ei
