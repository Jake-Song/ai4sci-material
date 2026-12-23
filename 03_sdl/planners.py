"""Pluggable SDL planners (Random, Sobol, Constrained GP-BO, Uncalibrated BO ablation, Hybrid).

Every planner only ever receives public observation dictionaries (`obs.public_dict()`), never
hidden oracle values (`true_value`, `true_feasible`, `true_drift`).
"""
from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np
import torch

from gnn_prior import GNNPriorModel, get_gnn_prior
from safety import DEFAULT_POLICY, SafetyPolicy, is_recipe_safe
from schema import ACTION_COSTS, Action, LabStatus, Recipe

DTYPE = torch.float64


def unit_to_simplex_recipe(u: list[float], fidelity: str = "fast") -> Recipe:
    """Map a 4-D point in [0, 1]^4 uniformly onto (x_a, x_b, x_c) simplex + (T, t)."""
    a, b, t_norm, time_norm = (float(v) for v in u)
    # Exact area-preserving triangle fold: maps [0, 1]^2 uniformly to simplex {a>=0, b>=0, a+b<=1}.
    if a + b > 1.0:
        a, b = 1.0 - a, 1.0 - b
    return Recipe.from_unit_vector([a, b, t_norm, time_norm], fidelity=fidelity)  # type: ignore[arg-type]


def _can_afford_recipe(recipe: Recipe, status: LabStatus) -> bool:
    if ACTION_COSTS[recipe.fidelity] > status.budget_remaining + 1e-9:
        return False
    return (
        recipe.x_a <= status.inventory.get("A", 0.0) + 1e-9
        and recipe.x_b <= status.inventory.get("B", 0.0) + 1e-9
        and recipe.x_c <= status.inventory.get("C", 0.0) + 1e-9
    )


def _sample_safe_candidates(
    n: int,
    status: LabStatus,
    rng: np.random.Generator,
    centers: list[list[float]] | None = None,
    policy: SafetyPolicy = DEFAULT_POLICY,
) -> list[Recipe]:
    """Generate a diverse pool of safe, inventory-feasible recipes (global + local around centers)."""
    recipes: list[Recipe] = []
    # Local perturbations around promising observed points
    if centers:
        per_center = max(12, n // (3 * len(centers)))
        for c in centers:
            for _ in range(per_center * 2):
                if len(recipes) >= n // 2:
                    break
                scale = float(rng.choice([0.03, 0.07, 0.14]))
                xa = c[0] + float(rng.normal(0.0, scale))
                xb = c[1] + float(rng.normal(0.0, scale))
                xc = 1.0 - xa - xb
                if xa < 0.0 or xb < 0.0 or xc < 0.0:
                    continue
                t_n = float(np.clip(c[2] + rng.normal(0.0, scale), 0.0, 1.0))
                h_n = float(np.clip(c[3] + rng.normal(0.0, scale), 0.0, 1.0))
                rec = Recipe.from_unit_vector([xa, xb, t_n, h_n], "fast")
                if is_recipe_safe(rec, policy) and _can_afford_recipe(rec, status):
                    recipes.append(rec)

    # Global uniform simplex + process coverage
    attempts = 0
    while len(recipes) < n and attempts < n * 6:
        attempts += 1
        u = rng.random(4).tolist()
        rec = unit_to_simplex_recipe(u, "fast")
        if is_recipe_safe(rec, policy) and _can_afford_recipe(rec, status):
            recipes.append(rec)
    return recipes


def extract_debiased_dataset(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract executed experiments from public history with online drift estimation.

    Uses calibration offsets measured on reference standards to retroactively de-bias
    observations within completed calibration segments and estimate drift uncertainty
    for the current uncalibrated segment.
    """
    segments: list[tuple[list[dict[str, Any]], float | None]] = []
    current: list[dict[str, Any]] = []
    drift_rates: list[float] = []

    for obs in history:
        if obs["action_kind"] == "calibrate" and obs["status"] == "CALIBRATED":
            offset = obs.get("calibration_offset_measured")
            segments.append((current, offset))
            if offset is not None:
                drift_steps = max(1, len(current) - 3)
                if len(current) > 3 and offset > 0.0:
                    drift_rates.append(offset / drift_steps)
            current = []
        elif obs["action_kind"] == "experiment" and obs["status"] != "SAFETY_REJECTED":
            current.append(obs)
    segments.append((current, None))

    est_drift_rate = float(np.mean(drift_rates)) if drift_rates else 0.015

    x_ok: list[list[float]] = []
    y_ok: list[float] = []
    var_ok: list[float] = []
    recipes_ok: list[Recipe] = []
    fidelities_ok: list[str] = []

    x_all: list[list[float]] = []
    feas_all: list[float] = []

    for seg, closing_offset in segments:
        n_seg = len(seg)
        for idx, obs in enumerate(seg):
            rec_dict = obs.get("executed_recipe") or obs.get("target_recipe")
            if rec_dict is None:
                continue
            rec = Recipe.from_dict(rec_dict)
            vec = rec.to_unit_vector()
            is_ok = obs["status"] == "OK" and obs.get("measured_value") is not None
            x_all.append(vec)
            feas_all.append(1.0 if is_ok else 0.0)
            if not is_ok:
                continue

            runs_after_grace = max(0, (idx + 1) - 3)
            if closing_offset is not None:
                total_after_grace = max(1, n_seg - 3)
                est_bias = closing_offset * (runs_after_grace / total_after_grace) if n_seg > 3 else 0.0
                drift_var = (0.012 * (runs_after_grace / total_after_grace)) ** 2 if n_seg > 3 else 0.0
            else:
                est_bias = est_drift_rate * runs_after_grace
                drift_var = (0.018 * runs_after_grace) ** 2

            base_std = float(obs.get("measured_std_est") or 0.06)
            y_corr = float(obs["measured_value"]) - est_bias
            x_ok.append(vec)
            y_ok.append(y_corr)
            var_ok.append(base_std**2 + drift_var)
            recipes_ok.append(rec)
            fidelities_ok.append(rec.fidelity)

    return {
        "x_ok": x_ok,
        "y_ok": y_ok,
        "var_ok": var_ok,
        "recipes_ok": recipes_ok,
        "fidelities_ok": fidelities_ok,
        "x_all": x_all,
        "feas_all": feas_all,
        "est_drift_rate": est_drift_rate,
    }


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
    def _matern52(x1: torch.Tensor, x2: torch.Tensor, ls: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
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


class FeasibilityClassifier:
    """Kernel logistic regression estimating P(feasible | x) from OK/FAILED history."""

    def __init__(self, lengthscale: float = 0.30, prior_prob: float = 0.80) -> None:
        self.lengthscale = lengthscale
        self.prior_logit = math.log(prior_prob / (1.0 - prior_prob))
        self.x_train: torch.Tensor | None = None
        self.weights: torch.Tensor | None = None
        self.bias: float = self.prior_logit

    def _rbf(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        d2 = (x1[:, None, :] - x2[None, :, :]).square().sum(dim=-1)
        return torch.exp(-0.5 * d2 / (self.lengthscale**2))

    def fit(self, x_all: list[list[float]], feas_all: list[float]) -> None:
        if not x_all or all(v > 0.5 for v in feas_all) or all(v < 0.5 for v in feas_all):
            self.x_train = None
            rate = (sum(feas_all) + 2.0 * 0.80) / (len(feas_all) + 2.0)
            rate = min(0.97, max(0.05, rate))
            self.bias = math.log(rate / (1.0 - rate))
            return

        xt = torch.tensor(x_all, dtype=DTYPE)
        yt = torch.tensor(feas_all, dtype=DTYPE)
        k_mat = self._rbf(xt, xt)
        w = torch.zeros(len(xt), dtype=DTYPE, requires_grad=True)
        b = torch.tensor(self.prior_logit, dtype=DTYPE, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = k_mat @ w + b
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="sum")
            reg = 0.08 * (w @ (k_mat @ w) + 0.05 * w.square().sum()) + 0.05 * (b - self.prior_logit) ** 2
            loss = bce + reg
            loss.backward()
            return loss

        opt.step(closure)
        self.x_train = xt
        self.weights = w.detach()
        self.bias = float(b.detach().item())

    def predict_proba(self, x_cand: list[list[float]]) -> np.ndarray:
        if self.x_train is None or self.weights is None:
            p = 1.0 / (1.0 + math.exp(-self.bias))
            return np.full(len(x_cand), p, dtype=np.float64)
        with torch.no_grad():
            xc = torch.tensor(x_cand, dtype=DTYPE)
            logits = self._rbf(xc, self.x_train) @ self.weights + self.bias
            return torch.sigmoid(logits).numpy()


def _expected_improvement(mean: np.ndarray, std: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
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


class Planner(Protocol):
    name: str

    def propose(
        self,
        history: list[dict[str, Any]],
        status: LabStatus,
        batch_size: int = 1,
    ) -> list[Action]: ...


class RandomPlanner:
    """Uniform random safe baseline without calibration (exposes drift vulnerability)."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "random"
        self.rng = np.random.default_rng(seed)

    def propose(self, history: list[dict[str, Any]], status: LabStatus, batch_size: int = 1) -> list[Action]:
        cands = _sample_safe_candidates(max(batch_size * 4, 8), status, self.rng)
        actions: list[Action] = []
        rem = status.budget_remaining
        for rec in cands:
            if len(actions) >= batch_size:
                break
            if ACTION_COSTS[rec.fidelity] <= rem + 1e-9:
                actions.append(
                    Action(
                        kind="experiment",
                        recipe=rec,
                        hypothesis="Uniform random baseline sample",
                        rationale="Random safe exploration",
                        risk="Ignores drift and prior outcomes",
                    )
                )
                rem -= ACTION_COSTS[rec.fidelity]
        return actions


class SobolPlanner:
    """Quasi-random Sobol baseline with fixed-interval calibration and final precise check."""

    def __init__(self, seed: int = 0, calibration_interval: int | None = 8) -> None:
        self.name = "sobol"
        self.seed = seed
        self.calibration_interval = calibration_interval
        self.engine = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=seed)
        self.rng = np.random.default_rng(seed + 17)
        self._confirmed = False

    def propose(self, history: list[dict[str, Any]], status: LabStatus, batch_size: int = 1) -> list[Action]:
        if (
            self.calibration_interval is not None
            and status.runs_since_calibration >= self.calibration_interval
            and status.budget_remaining >= ACTION_COSTS["calibrate"] + 1.0 - 1e-9
        ):
            return [
                Action(
                    kind="calibrate",
                    hypothesis="Periodic sensor recalibration",
                    rationale=f"runs_since_calibration={status.runs_since_calibration}",
                    risk="Consumes 2 cost units",
                )
            ]

        # When budget is near the end, re-measure the best de-biased recipe in precise mode once.
        if not self._confirmed and 4.0 <= status.budget_remaining <= 6.0:
            data = extract_debiased_dataset(history)
            if data["y_ok"]:
                best_idx = int(np.argmax(data["y_ok"]))
                rec = data["recipes_ok"][best_idx]
                precise_rec = Recipe(
                    rec.x_a, rec.x_b, rec.x_c, rec.temperature, rec.hold_time, fidelity="precise"
                )
                if is_recipe_safe(precise_rec) and _can_afford_recipe(precise_rec, status):
                    self._confirmed = True
                    return [
                        Action(
                            kind="experiment",
                            recipe=precise_rec,
                            hypothesis="Confirm best Sobol candidate with precise measurement",
                            rationale="Low remaining budget confirmation",
                            risk="Uses 4 cost units",
                        )
                    ]

        actions: list[Action] = []
        rem = status.budget_remaining
        for _ in range(batch_size * 25):
            if len(actions) >= batch_size:
                break
            u = self.engine.draw(1).squeeze(0).tolist()
            rec = unit_to_simplex_recipe(u, "fast")
            if is_recipe_safe(rec) and _can_afford_recipe(rec, status) and ACTION_COSTS["fast"] <= rem + 1e-9:
                actions.append(
                    Action(
                        kind="experiment",
                        recipe=rec,
                        hypothesis="Space-filling quasi-random exploration",
                        rationale="Sobol low-discrepancy sequence on simplex + process space",
                        risk="No adaptive exploitation of high-performing regions",
                    )
                )
                rem -= ACTION_COSTS["fast"]
        return actions


class ConstrainedBOPlanner:
    """Drift-aware Constrained GP-BO planner with multi-fidelity confirmation."""

    def __init__(
        self,
        seed: int = 0,
        warmup_runs: int = 8,
        calibration_interval: int | None = 7,
        pool_size: int = 450,
        name: str = "bo",
    ) -> None:
        self.name = name
        self.seed = seed
        self.warmup_runs = warmup_runs
        self.calibration_interval = calibration_interval
        self.pool_size = pool_size
        self.sobol = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=seed)
        self.rng = np.random.default_rng(seed + 101)

    def _should_calibrate(self, status: LabStatus, data: dict[str, Any]) -> bool:
        if self.calibration_interval is None:
            return False
        if status.budget_remaining < ACTION_COSTS["calibrate"] + 1.0 - 1e-9:
            return False
        est_drift = data["est_drift_rate"] * max(0, status.runs_since_calibration - 3)
        # Calibrate before final precise confirmation if drift is non-trivial
        if 6.0 <= status.budget_remaining <= 7.5 and status.runs_since_calibration >= 4:
            return True
        return status.runs_since_calibration >= self.calibration_interval or est_drift >= 0.085

    def recommend_candidates(
        self,
        history: list[dict[str, Any]],
        status: LabStatus,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score a candidate pool with GP + feasibility classifier (used by BO and Hybrid LLM)."""
        data = extract_debiased_dataset(history)
        if len(data["x_ok"]) < 3:
            return []

        gp = HeteroscedasticGP()
        gp.fit(data["x_ok"], data["y_ok"], data["var_ok"])
        clf = FeasibilityClassifier()
        clf.fit(data["x_all"], data["feas_all"])

        # Center local search around top observed de-biased points
        order = np.argsort(data["y_ok"])[::-1][:4]
        centers = [data["x_ok"][int(i)] for i in order]
        pool = _sample_safe_candidates(self.pool_size, status, self.rng, centers=centers)
        if not pool:
            return []

        x_pool = [r.to_unit_vector() for r in pool]
        mean, std = gp.predict(x_pool)
        p_feas = clf.predict_proba(x_pool)

        # Robust incumbent: max posterior mean among observed feasible points
        obs_mean, _ = gp.predict(data["x_ok"])
        best_f = float(np.max(obs_mean))
        xi = 0.016 if status.budget_remaining > 0.45 * status.budget_total else 0.004
        ei = _expected_improvement(mean, std, best_f, xi=xi)
        # Strongly discourage sampling regions already predicted to fail synthesis
        feas_weight = np.where(p_feas >= 0.35, p_feas**2, 0.05 * (p_feas**2))
        cei = ei * feas_weight

        # Penalize candidates too close to already-evaluated points when exploring
        top_indices = np.argsort(cei)[::-1]
        selected: list[dict[str, Any]] = []
        chosen_vecs: list[np.ndarray] = []
        for idx in top_indices:
            vec = np.array(x_pool[int(idx)], dtype=np.float64)
            if any(float(np.linalg.norm(vec - prev)) < 0.045 for prev in chosen_vecs):
                continue
            chosen_vecs.append(vec)
            selected.append({
                "recipe": pool[int(idx)],
                "pred_mean": float(mean[int(idx)]),
                "pred_std": float(std[int(idx)]),
                "p_feasible": float(p_feas[int(idx)]),
                "cei": float(cei[int(idx)]),
                "best_pred": best_f,
            })
            if len(selected) >= top_k:
                break
        return selected

    def propose(self, history: list[dict[str, Any]], status: LabStatus, batch_size: int = 1) -> list[Action]:
        data = extract_debiased_dataset(history)

        # 1) Calibration check
        if self._should_calibrate(status, data):
            return [
                Action(
                    kind="calibrate",
                    hypothesis="Reset accumulated sensor drift before it creates false optima",
                    rationale=(
                        f"runs_since_calibration={status.runs_since_calibration}, "
                        f"est_drift_rate={data['est_drift_rate']:.3f}/run"
                    ),
                    risk="Spends 2 cost units without sampling a new recipe",
                )
            ]

        # 2) Initial space-filling warm-up
        if len(data["x_all"]) < self.warmup_runs or len(data["x_ok"]) < 3:
            actions: list[Action] = []
            rem = status.budget_remaining
            for _ in range(batch_size * 25):
                if len(actions) >= batch_size:
                    break
                u = self.sobol.draw(1).squeeze(0).tolist()
                rec = unit_to_simplex_recipe(u, "fast")
                if is_recipe_safe(rec) and _can_afford_recipe(rec, status) and ACTION_COSTS["fast"] <= rem + 1e-9:
                    actions.append(
                        Action(
                            kind="experiment",
                            recipe=rec,
                            hypothesis="Initial space-filling design for GP & failure boundary warmup",
                            rationale=f"Warmup sample {len(data['x_all']) + len(actions) + 1}/{self.warmup_runs}",
                            risk="May hit unknown synthesis failure region",
                        )
                    )
                    rem -= ACTION_COSTS["fast"]
            return actions

        # 3) Final precise confirmation when budget is down to its final exploitation slot
        if 4.0 <= status.budget_remaining <= 5.5:
            gp = HeteroscedasticGP()
            gp.fit(data["x_ok"], data["y_ok"], data["var_ok"])
            clf = FeasibilityClassifier()
            clf.fit(data["x_all"], data["feas_all"])
            order = np.argsort(data["y_ok"])[::-1][:3]
            centers = [data["x_ok"][int(i)] for i in order]
            pool = _sample_safe_candidates(250, status, self.rng, centers=centers) + list(data["recipes_ok"])
            x_pool = [r.to_unit_vector() for r in pool]
            mean, std = gp.predict(x_pool)
            p_feas = clf.predict_proba(x_pool)
            # Conservative lower confidence bound weighted by feasibility for final verification
            score = (mean - 0.35 * std) * (p_feas**2)
            for idx in np.argsort(score)[::-1]:
                base = pool[int(idx)]
                rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, "precise")
                if is_recipe_safe(rec) and _can_afford_recipe(rec, status):
                    return [
                        Action(
                            kind="experiment",
                            recipe=rec,
                            hypothesis="Verify highest-confidence feasible optimum with precise measurement",
                            rationale=(
                                f"pred_mean={mean[int(idx)]:.3f}, std={std[int(idx)]:.3f}, "
                                f"p_feas={p_feas[int(idx)]:.2f}"
                            ),
                            risk="Final 4-cost verification; fails if boundary shifted",
                        )
                    ]

        # 4) Constrained Expected Improvement batch selection
        recs = self.recommend_candidates(history, status, top_k=max(batch_size, 3))
        actions = []
        rem = status.budget_remaining
        for item in recs:
            if len(actions) >= batch_size:
                break
            base: Recipe = item["recipe"]
            # Opportunistic mid-campaign precise measurement for very strong, uncertain high-feasibility peak
            use_precise = (
                len(actions) == 0
                and status.budget_remaining >= 10.0
                and status.runs_since_calibration <= 3
                and item["pred_mean"] >= item["best_pred"] + 0.025
                and item["p_feasible"] >= 0.88
                and status.total_experiments >= 14
                and data["fidelities_ok"].count("precise") < 2
            )
            fidelity = "precise" if use_precise else "fast"
            rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, fidelity)
            if not _can_afford_recipe(rec, status) or ACTION_COSTS[fidelity] > rem + 1e-9:
                rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, "fast")
            if _can_afford_recipe(rec, status) and ACTION_COSTS[rec.fidelity] <= rem + 1e-9:
                actions.append(
                    Action(
                        kind="experiment",
                        recipe=rec,
                        hypothesis="Maximize constrained expected improvement over feasible region",
                        rationale=(
                            f"pred={item['pred_mean']:.3f}+-{item['pred_std']:.3f}, "
                            f"P(feas)={item['p_feasible']:.2f}, cEI={item['cei']:.4f}"
                        ),
                        risk=(
                            "Near failure boundary" if item["p_feasible"] < 0.75
                            else "Possible local optimum exploitation"
                        ),
                    )
                )
                rem -= ACTION_COSTS[rec.fidelity]
        return actions


def fit_prior_calibration(prior_vals: np.ndarray, y_vals: np.ndarray) -> tuple[float, float]:
    """Fit regularized linear alignment y ~ a * prior + b with safe shrinkage toward (0.85, 0.0)."""
    if len(y_vals) < 3:
        return 0.85, 0.0
    x = np.column_stack([prior_vals, np.ones_like(prior_vals)])
    lam = np.diag([1.5, 0.5])
    prior_theta = np.array([0.85, 0.0], dtype=np.float64)
    theta = np.linalg.solve(x.T @ x + lam, x.T @ y_vals + lam @ prior_theta)
    a = float(np.clip(theta[0], 0.0, 1.3))
    b = float(np.clip(theta[1], -0.4, 0.4))
    return a, b


class ResidualGNNBOPlanner(ConstrainedBOPlanner):
    """Layer 1 (GNN Prior) + Layer 2 (Residual Constrained GP-BO) planner.

    Uses a pre-trained Roost-style Composition-Process GNN as a fast prior mean and learns
    the Sim-to-Real residual `y_lab - (a * y_gnn + b)` online with a Heteroscedastic GP.
    """

    def __init__(
        self,
        system_key: str = "search",
        seed: int = 0,
        warmup_runs: int = 8,
        calibration_interval: int | None = 7,
        pool_size: int = 450,
        name: str = "gnn_bo",
        hypothesis_author: Any | None = None,
    ) -> None:
        super().__init__(
            seed=seed,
            warmup_runs=warmup_runs,
            calibration_interval=calibration_interval,
            pool_size=pool_size,
            name=name,
        )
        self.system_key = system_key
        self.gnn: GNNPriorModel = get_gnn_prior(system_key)
        self.hypothesis_author = hypothesis_author

    def _finalize_action(
        self,
        action: Action,
        history: list[dict[str, Any]],
        status: LabStatus,
        surrogate_meta: dict[str, Any],
    ) -> Action:
        if self.hypothesis_author is None:
            return action
        return self.hypothesis_author.author(action, history, status, surrogate_meta)

    def _fit_residual_gp(
        self,
        data: dict[str, Any],
    ) -> tuple[HeteroscedasticGP, float, float]:
        prior_ok = self.gnn.predict_vectors(data["x_ok"])
        y_arr = np.asarray(data["y_ok"], dtype=np.float64)
        a, b = fit_prior_calibration(prior_ok, y_arr)
        residuals = (y_arr - (a * prior_ok + b)).tolist()
        gp = HeteroscedasticGP()
        gp.fit(data["x_ok"], residuals, data["var_ok"])
        return gp, a, b

    def predict_surrogate(
        self,
        gp: HeteroscedasticGP,
        a: float,
        b: float,
        x_vecs: list[list[float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prior_raw = self.gnn.predict_vectors(x_vecs)
        res_mean, std = gp.predict(x_vecs)
        total_mean = (a * prior_raw + b) + res_mean
        return total_mean, std, prior_raw

    def top_gnn_prior_candidates(
        self,
        status: LabStatus,
        top_k: int = 4,
        exclude_vecs: list[list[float]] | None = None,
    ) -> list[dict[str, Any]]:
        """Screen safe recipes with the pre-trained GNN prior (zero lab cost)."""
        pool = _sample_safe_candidates(320, status, self.rng)
        if not pool:
            return []
        vecs = [r.to_unit_vector() for r in pool]
        scores = self.gnn.predict_vectors(vecs)
        existing = [np.asarray(v, dtype=np.float64) for v in (exclude_vecs or [])]
        chosen: list[dict[str, Any]] = []
        for idx in np.argsort(scores)[::-1]:
            vec = np.asarray(vecs[int(idx)], dtype=np.float64)
            if any(float(np.linalg.norm(vec - prev)) < 0.14 for prev in existing):
                continue
            existing.append(vec)
            chosen.append({"recipe": pool[int(idx)], "gnn_prior": float(scores[int(idx)])})
            if len(chosen) >= top_k:
                break
        return chosen

    def recommend_candidates(
        self,
        history: list[dict[str, Any]],
        status: LabStatus,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        data = extract_debiased_dataset(history)
        if len(data["x_ok"]) < 3:
            return []

        gp, a, b = self._fit_residual_gp(data)
        clf = FeasibilityClassifier()
        clf.fit(data["x_all"], data["feas_all"])

        order = np.argsort(data["y_ok"])[::-1][:4]
        centers = [data["x_ok"][int(i)] for i in order]
        # Also seed candidate pool near top GNN-predicted basins so Sim-to-Real shifts stay covered
        gnn_seeds = [item["recipe"].to_unit_vector() for item in self.top_gnn_prior_candidates(status, top_k=2)]
        pool = _sample_safe_candidates(self.pool_size, status, self.rng, centers=centers + gnn_seeds)
        if not pool:
            return []

        x_pool = [r.to_unit_vector() for r in pool]
        mean, std, prior_raw = self.predict_surrogate(gp, a, b, x_pool)
        p_feas = clf.predict_proba(x_pool)

        obs_mean, _, _ = self.predict_surrogate(gp, a, b, data["x_ok"])
        best_f = float(np.max(obs_mean))
        xi = 0.015 if status.budget_remaining > 0.45 * status.budget_total else 0.004
        ei = _expected_improvement(mean, std, best_f, xi=xi)
        feas_weight = np.where(p_feas >= 0.35, p_feas**2, 0.05 * (p_feas**2))
        cei = ei * feas_weight

        top_indices = np.argsort(cei)[::-1]
        selected: list[dict[str, Any]] = []
        chosen_vecs: list[np.ndarray] = []
        for idx in top_indices:
            vec = np.array(x_pool[int(idx)], dtype=np.float64)
            if any(float(np.linalg.norm(vec - prev)) < 0.045 for prev in chosen_vecs):
                continue
            chosen_vecs.append(vec)
            selected.append({
                "recipe": pool[int(idx)],
                "pred_mean": float(mean[int(idx)]),
                "pred_std": float(std[int(idx)]),
                "gnn_prior": float(prior_raw[int(idx)]),
                "prior_scale": a,
                "p_feasible": float(p_feas[int(idx)]),
                "cei": float(cei[int(idx)]),
                "best_pred": best_f,
            })
            if len(selected) >= top_k:
                break
        return selected

    def propose(self, history: list[dict[str, Any]], status: LabStatus, batch_size: int = 1) -> list[Action]:
        data = extract_debiased_dataset(history)

        if self._should_calibrate(status, data):
            act = Action(kind="calibrate")
            meta = {
                "stage": "calibrate",
                "runs_since_calibration": status.runs_since_calibration,
                "est_drift_rate": round(float(data["est_drift_rate"]), 4),
            }
            return [self._finalize_action(act, history, status, meta)]

        # Warm-up: first half Sobol (coverage), second half GNN-screened diverse high-prior regions
        n_seen = len(data["x_all"])
        if n_seen < self.warmup_runs or len(data["x_ok"]) < 3:
            if n_seen < max(3, self.warmup_runs // 2):
                actions: list[Action] = []
                rem = status.budget_remaining
                for _ in range(batch_size * 25):
                    if len(actions) >= batch_size:
                        break
                    u = self.sobol.draw(1).squeeze(0).tolist()
                    rec = unit_to_simplex_recipe(u, "fast")
                    if is_recipe_safe(rec) and _can_afford_recipe(rec, status) and ACTION_COSTS["fast"] <= rem + 1e-9:
                        gnn_score = float(self.gnn.predict_recipes([rec])[0])
                        act = self._finalize_action(
                            Action(kind="experiment", recipe=rec),
                            history,
                            status,
                            {
                                "stage": "sobol_warmup",
                                "warmup_index": n_seen + len(actions) + 1,
                                "warmup_total": self.warmup_runs,
                                "gnn_prior": round(gnn_score, 4),
                            },
                        )
                        actions.append(act)
                        rem -= ACTION_COSTS["fast"]
                return actions

            picks = self.top_gnn_prior_candidates(status, top_k=batch_size, exclude_vecs=data["x_all"])
            actions = []
            rem = status.budget_remaining
            for item in picks:
                rec = item["recipe"]
                if ACTION_COSTS[rec.fidelity] <= rem + 1e-9:
                    act = self._finalize_action(
                        Action(kind="experiment", recipe=rec),
                        history,
                        status,
                        {
                            "stage": "gnn_warmup",
                            "gnn_prior": round(float(item["gnn_prior"]), 4),
                            "warmup_index": n_seen + len(actions) + 1,
                            "warmup_total": self.warmup_runs,
                        },
                    )
                    actions.append(act)
                    rem -= ACTION_COSTS[rec.fidelity]
            if actions:
                return actions
            return []

        # Final precise confirmation using Residual GNN+GP posterior LCB
        if 4.0 <= status.budget_remaining <= 5.5:
            gp, a, b = self._fit_residual_gp(data)
            clf = FeasibilityClassifier()
            clf.fit(data["x_all"], data["feas_all"])
            order = np.argsort(data["y_ok"])[::-1][:3]
            centers = [data["x_ok"][int(i)] for i in order]
            pool = _sample_safe_candidates(250, status, self.rng, centers=centers) + list(data["recipes_ok"])
            x_pool = [r.to_unit_vector() for r in pool]
            mean, std, prior_raw = self.predict_surrogate(gp, a, b, x_pool)
            p_feas = clf.predict_proba(x_pool)
            score = (mean - 0.35 * std) * (p_feas**2)
            for idx in np.argsort(score)[::-1]:
                base = pool[int(idx)]
                rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, "precise")
                if is_recipe_safe(rec) and _can_afford_recipe(rec, status):
                    act = self._finalize_action(
                        Action(kind="experiment", recipe=rec),
                        history,
                        status,
                        {
                            "stage": "final_precise_confirmation",
                            "pred_mean": round(float(mean[int(idx)]), 4),
                            "pred_std": round(float(std[int(idx)]), 4),
                            "gnn_prior": round(float(prior_raw[int(idx)]), 4),
                            "p_feasible": round(float(p_feas[int(idx)]), 4),
                        },
                    )
                    return [act]

        recs = self.recommend_candidates(history, status, top_k=max(batch_size, 3))
        actions = []
        rem = status.budget_remaining
        for item in recs:
            if len(actions) >= batch_size:
                break
            base = item["recipe"]
            use_precise = (
                len(actions) == 0
                and status.budget_remaining >= 10.0
                and status.runs_since_calibration <= 3
                and item["pred_mean"] >= item["best_pred"] + 0.025
                and item["p_feasible"] >= 0.88
                and status.total_experiments >= 12
                and data["fidelities_ok"].count("precise") < 2
            )
            fidelity = "precise" if use_precise else "fast"
            rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, fidelity)
            if not _can_afford_recipe(rec, status) or ACTION_COSTS[fidelity] > rem + 1e-9:
                rec = Recipe(base.x_a, base.x_b, base.x_c, base.temperature, base.hold_time, "fast")
            if _can_afford_recipe(rec, status) and ACTION_COSTS[rec.fidelity] <= rem + 1e-9:
                act = self._finalize_action(
                    Action(kind="experiment", recipe=rec),
                    history,
                    status,
                    {
                        "stage": "residual_gnn_bo",
                        "pred_mean": round(float(item["pred_mean"]), 4),
                        "pred_std": round(float(item["pred_std"]), 4),
                        "gnn_prior": round(float(item["gnn_prior"]), 4),
                        "prior_scale": round(float(item["prior_scale"]), 3),
                        "p_feasible": round(float(item["p_feasible"]), 4),
                        "cei": round(float(item["cei"]), 5),
                        "best_pred": round(float(item["best_pred"]), 4),
                    },
                )
                actions.append(act)
                rem -= ACTION_COSTS[rec.fidelity]
        return actions


def make_planner(
    name: str,
    seed: int = 0,
    system_key: str = "search",
    hypothesis_provider: str | None = None,
    effort: str = "low",
    model: str | None = None,
    trace_path: Any | None = None,
) -> Planner:
    if name == "random":
        return RandomPlanner(seed=seed)
    if name == "sobol":
        return SobolPlanner(seed=seed, calibration_interval=8)
    if name == "bo":
        return ConstrainedBOPlanner(seed=seed, calibration_interval=7, name="bo")
    if name == "bo_uncalibrated":
        return ConstrainedBOPlanner(seed=seed, calibration_interval=None, name="bo_uncalibrated")
    if name == "gnn_bo":
        author = None
        if hypothesis_provider and hypothesis_provider != "none":
            from llm_agent import HYPOTHESIS_JSON_SCHEMA, LLMHypothesisAuthor, make_llm_backend

            backend = make_llm_backend(
                provider=hypothesis_provider,
                model=model,
                effort=effort,
                seed=seed,
                json_schema=HYPOTHESIS_JSON_SCHEMA,
            )
            author = LLMHypothesisAuthor(backend=backend, trace_path=trace_path)
        return ResidualGNNBOPlanner(
            system_key=system_key,
            seed=seed,
            calibration_interval=7,
            name="gnn_bo",
            hypothesis_author=author,
        )
    if name == "hybrid_llm":
        from llm_agent import HybridLLMPlanner

        return HybridLLMPlanner(system_key=system_key, seed=seed, provider="mock", trace_path=trace_path)
    if name in ("hybrid_agy", "hybrid_claude", "hybrid_codex"):
        from llm_agent import HybridLLMPlanner

        provider = name.split("_", 1)[1]
        return HybridLLMPlanner(
            system_key=system_key,
            seed=seed,
            provider=provider,
            model=model,
            effort=effort,
            trace_path=trace_path,
        )
    raise ValueError(
        f"Unknown planner: {name!r}. Choose from random, sobol, bo, bo_uncalibrated, "
        "gnn_bo, hybrid_llm, hybrid_agy, hybrid_claude, hybrid_codex."
    )
