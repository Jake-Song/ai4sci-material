"""Hardware Abstraction Layer (HAL) and physics-inspired VirtualLab simulator.

The VirtualLab models realistic closed-loop experimentation challenges:
- Coupled composition (simplex) + annealing (T, t) multi-modal property landscape
- Unknown synthesis failure boundaries (phase separation, thermal cracking, incomplete reaction)
- Dispensing / thermal actuation jitter (executed recipe differs slightly from target)
- Multi-fidelity heteroscedastic measurement noise (fast vs precise)
- Cumulative sensor drift that creates false optima unless periodically calibrated
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from schema import (
    ACTION_COSTS,
    DEFAULT_BUDGET,
    DEFAULT_INVENTORY,
    TEMP_MAX,
    TEMP_MIN,
    TIME_MAX,
    TIME_MIN,
    LabStatus,
    Recipe,
)


@dataclass(frozen=True)
class ExecutionResult:
    """Raw output returned by any LabBackend implementation."""

    status: str
    executed_recipe: Recipe | None
    measured_value: float | None
    measured_std_est: float | None
    cost: float
    calibration_offset_measured: float | None = None
    # Hidden oracle diagnostics (None on real hardware).
    true_value: float | None = None
    true_feasible: bool | None = None
    true_drift: float | None = None


class LabBackend(Protocol):
    """Hardware Abstraction Layer implemented by both VirtualLab and real lab drivers."""

    def status(self) -> LabStatus: ...

    def execute_experiment(self, recipe: Recipe) -> ExecutionResult: ...

    def calibrate(self) -> ExecutionResult: ...


@dataclass(frozen=True)
class MaterialSystem:
    """Hidden ground-truth physics parameters for a synthetic ternary materials system."""

    name: str
    # Primary global peak: (x_a, x_b, T_base, t_base, amp, widths...)
    primary_comp: tuple[float, float]
    primary_temp_base: float
    primary_temp_slope: tuple[float, float]
    primary_time_base: float
    primary_amp: float
    # Deceptive local peak (safe, easy to hit, lower ceiling)
    local_comp: tuple[float, float]
    local_temp: float
    local_time: float
    local_amp: float
    # Unknown phase-separation ridge center & radius (sits right beside the primary optimum)
    phase_sep_center: tuple[float, float]
    phase_sep_radius: float
    phase_sep_temp_slope: float
    # Brittle cracking boundary for high x_c + high T + long t
    crack_xc_threshold: float
    crack_temp_threshold: float
    # Drift rate per experiment after grace period
    drift_rate: float
    drift_cap: float = 0.28


SYSTEMS: dict[str, MaterialSystem] = {
    # Development / search system ("Alpha")
    "search": MaterialSystem(
        name="alpha_ternary",
        primary_comp=(0.48, 0.27),  # x_c = 0.25
        primary_temp_base=395.0,
        primary_temp_slope=(95.0, -75.0),
        primary_time_base=48.0,
        primary_amp=0.86,
        local_comp=(0.20, 0.50),  # x_c = 0.30
        local_temp=265.0,
        local_time=75.0,
        local_amp=0.56,
        phase_sep_center=(0.66, 0.24),  # encroaches close to primary peak
        phase_sep_radius=0.145,
        phase_sep_temp_slope=0.00018,
        crack_xc_threshold=0.58,
        crack_temp_threshold=465.0,
        drift_rate=0.024,
    ),
    # Held-out unseen system ("Beta") for one-shot sealed benchmark evaluation
    "sealed": MaterialSystem(
        name="beta_ternary",
        primary_comp=(0.26, 0.51),  # x_c = 0.23
        primary_temp_base=345.0,
        primary_temp_slope=(-80.0, 90.0),
        primary_time_base=66.0,
        primary_amp=0.85,
        local_comp=(0.54, 0.18),  # x_c = 0.28
        local_temp=430.0,
        local_time=35.0,
        local_amp=0.55,
        phase_sep_center=(0.18, 0.69),
        phase_sep_radius=0.140,
        phase_sep_temp_slope=0.00016,
        crack_xc_threshold=0.55,
        crack_temp_threshold=450.0,
        drift_rate=0.026,
    ),
}


def evaluate_true_physics(recipe: Recipe, system: MaterialSystem) -> tuple[float, float, str | None]:
    """Evaluate noiseless true property and failure margin for a recipe.

    Returns:
        (true_performance, failure_probability, failure_reason_if_failed)
    """
    xa, xb, xc = recipe.x_a, recipe.x_b, recipe.x_c
    temp, hold = recipe.temperature, recipe.hold_time

    # 1) Unknown synthesis failure margins (> 0 means inside failure zone)
    # Incomplete reaction at very low thermal budget (Arrhenius-like kinetics)
    thermal_drive = (temp - 100.0) / 500.0 * math.log1p(hold / 10.0) / math.log1p(12.0)
    incomplete_margin = 0.13 - thermal_drive

    # Phase separation miscibility gap (shifts slightly with temperature)
    px, py = system.phase_sep_center
    eff_radius = max(0.05, system.phase_sep_radius - system.phase_sep_temp_slope * (temp - 300.0))
    dist_ps = math.hypot(xa - px, xb - py)
    phase_sep_margin = (eff_radius - dist_ps) / 0.04

    # Thermal cracking / melting degradation in brittle high-C region
    crack_margin = (
        (xc - system.crack_xc_threshold) / 0.08
        + (temp - system.crack_temp_threshold) / 55.0
        + (hold - 70.0) / 100.0
    ) - 0.35

    # Determine dominant failure mode & smooth stochastic transition near boundary
    margins = [
        (phase_sep_margin, "FAILED_PHASE_SEPARATION"),
        (crack_margin, "FAILED_THERMAL_CRACKING"),
        (incomplete_margin * 18.0, "FAILED_INCOMPLETE_SYNTHESIS"),
    ]
    worst_margin, dominant_reason = max(margins, key=lambda pair: pair[0])
    # Sigmoid probability: ~0.002 far outside, 0.5 on boundary, ~0.99+ deep inside
    fail_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 2.8 * worst_margin))))

    # 2) Coupled composition-process property landscape in [0, ~0.96]
    pa, pb = system.primary_comp
    d_comp1 = ((xa - pa) / 0.21) ** 2 + ((xb - pb) / 0.21) ** 2
    # Optimal annealing temperature depends linearly on composition deviations
    t_opt1 = system.primary_temp_base + system.primary_temp_slope[0] * (xa - pa) + system.primary_temp_slope[1] * (xb - pb)
    d_temp1 = ((temp - t_opt1) / 105.0) ** 2
    d_time1 = ((hold - system.primary_time_base) / 38.0) ** 2
    peak1 = system.primary_amp * math.exp(-0.5 * (d_comp1 + d_temp1 + d_time1))

    la, lb = system.local_comp
    d_comp2 = ((xa - la) / 0.22) ** 2 + ((xb - lb) / 0.22) ** 2
    d_temp2 = ((temp - system.local_temp) / 110.0) ** 2
    d_time2 = ((hold - system.local_time) / 42.0) ** 2
    peak2 = system.local_amp * math.exp(-0.5 * (d_comp2 + d_temp2 + d_time2))

    # Gentle physical background (mixing entropy + moderate thermal activation)
    entropy = 0.0
    for x in (xa, xb, xc):
        if x > 1e-9:
            entropy -= x * math.log(x)
    background = 0.06 * (entropy / math.log(3.0)) + 0.04 * math.sin(math.pi * (temp - TEMP_MIN) / (TEMP_MAX - TEMP_MIN))
    # High-temperature defect penalty
    defect_penalty = 0.09 * max(0.0, (temp - 500.0) / 100.0) ** 2
    # Mild edge penalty near failure boundary (pre-failure microstructure degradation)
    edge_penalty = 0.06 * fail_prob

    true_val = max(0.0, min(1.0, peak1 + peak2 + background - defect_penalty - edge_penalty))
    return true_val, fail_prob, dominant_reason if fail_prob > 0.5 else None


def estimate_system_optimum(system: MaterialSystem, grid_n: int = 35) -> tuple[float, Recipe]:
    """Compute a deterministic reference optimum over safe, low-failure recipes for regret scoring."""
    from safety import is_recipe_safe

    best_val = -1.0
    best_recipe = Recipe(1 / 3, 1 / 3, 1 / 3, 350.0, 50.0, "precise")
    # Coarse search + local refinement around known peaks
    xs = np.linspace(0.0, 1.0, grid_n)
    temps = np.linspace(TEMP_MIN, TEMP_MAX, 21)
    times = np.linspace(TIME_MIN, TIME_MAX, 11)
    for xa in xs:
        for xb in xs:
            xc = 1.0 - xa - xb
            if xc < -1e-9:
                continue
            xc = max(0.0, xc)
            for temp in temps:
                for hold in times:
                    rec = Recipe(float(xa), float(xb), float(xc), float(temp), float(hold), "precise")
                    if not is_recipe_safe(rec):
                        continue
                    val, fail_p, _ = evaluate_true_physics(rec, system)
                    if fail_p < 0.10 and val > best_val:
                        best_val = val
                        best_recipe = rec

    # Fine local grid around best point
    for dxa in np.linspace(-0.04, 0.04, 9):
        for dxb in np.linspace(-0.04, 0.04, 9):
            xa = best_recipe.x_a + float(dxa)
            xb = best_recipe.x_b + float(dxb)
            xc = 1.0 - xa - xb
            if xa < 0 or xb < 0 or xc < 0:
                continue
            for dt in np.linspace(-25.0, 25.0, 11):
                for dh in np.linspace(-12.0, 12.0, 7):
                    temp = min(TEMP_MAX, max(TEMP_MIN, best_recipe.temperature + float(dt)))
                    hold = min(TIME_MAX, max(TIME_MIN, best_recipe.hold_time + float(dh)))
                    rec = Recipe(xa, xb, xc, temp, hold, "precise")
                    if not is_recipe_safe(rec):
                        continue
                    val, fail_p, _ = evaluate_true_physics(rec, system)
                    if fail_p < 0.05 and val > best_val:
                        best_val = val
                        best_recipe = rec
    return best_val, best_recipe


class VirtualLab:
    """CPU-only reproducible virtual laboratory implementing LabBackend."""

    REFERENCE_STANDARD_TRUE = 0.500

    def __init__(
        self,
        system_key: str = "search",
        seed: int = 42,
        budget: float = DEFAULT_BUDGET,
        inventory: dict[str, float] | None = None,
        enable_drift: bool = True,
        enable_failures: bool = True,
    ):
        if system_key not in SYSTEMS:
            raise ValueError(f"Unknown material system: {system_key!r}. Choose from {list(SYSTEMS)}")
        self.system_key = system_key
        self.system = SYSTEMS[system_key]
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.budget_total = float(budget)
        self.budget_spent = 0.0
        self.inventory = dict(DEFAULT_INVENTORY if inventory is None else inventory)
        self.enable_drift = enable_drift
        self.enable_failures = enable_failures

        self.runs_since_calibration = 0
        self.total_experiments = 0
        self.total_calibrations = 0
        self.current_drift = 0.0
        self.last_calibration_offset: float | None = None

    def status(self) -> LabStatus:
        state = "BUDGET_EXHAUSTED" if self.budget_total - self.budget_spent < 1.0 - 1e-9 else "READY"
        return LabStatus(
            budget_total=self.budget_total,
            budget_spent=self.budget_spent,
            inventory=dict(self.inventory),
            runs_since_calibration=self.runs_since_calibration,
            total_experiments=self.total_experiments,
            total_calibrations=self.total_calibrations,
            last_calibration_offset=self.last_calibration_offset,
            state=state,
        )

    def _actuate(self, target: Recipe) -> Recipe:
        """Apply realistic dispensing and furnace control jitter."""
        xa = max(0.0, target.x_a + float(self.rng.normal(0.0, 0.004)))
        xb = max(0.0, target.x_b + float(self.rng.normal(0.0, 0.004)))
        xc = max(0.0, target.x_c + float(self.rng.normal(0.0, 0.004)))
        total = xa + xb + xc
        xa, xb, xc = xa / total, xb / total, xc / total
        temp = float(np.clip(target.temperature + self.rng.normal(0.0, 2.0), TEMP_MIN, TEMP_MAX))
        hold = float(np.clip(target.hold_time + self.rng.normal(0.0, 0.5), TIME_MIN, TIME_MAX))
        return Recipe(
            x_a=round(xa, 6),
            x_b=round(xb, 6),
            x_c=round(xc, 6),
            temperature=round(temp, 3),
            hold_time=round(hold, 3),
            fidelity=target.fidelity,
        )

    def execute_experiment(self, recipe: Recipe) -> ExecutionResult:
        cost = ACTION_COSTS[recipe.fidelity]
        self.budget_spent += cost
        self.inventory["A"] = max(0.0, self.inventory["A"] - recipe.x_a)
        self.inventory["B"] = max(0.0, self.inventory["B"] - recipe.x_b)
        self.inventory["C"] = max(0.0, self.inventory["C"] - recipe.x_c)
        self.total_experiments += 1
        self.runs_since_calibration += 1

        executed = self._actuate(recipe)
        true_val, fail_prob, fail_reason = evaluate_true_physics(executed, self.system)

        # Accumulate positive sensor drift after 3 uncalibrated runs
        if self.enable_drift and self.runs_since_calibration > 3:
            step_drift = self.system.drift_rate * float(self.rng.uniform(0.85, 1.15))
            self.current_drift = min(self.system.drift_cap, self.current_drift + step_drift)

        if self.enable_failures and float(self.rng.random()) < fail_prob:
            reason = fail_reason or "FAILED_PHASE_SEPARATION"
            return ExecutionResult(
                status=reason,
                executed_recipe=executed,
                measured_value=None,
                measured_std_est=None,
                cost=cost,
                true_value=round(true_val, 6),
                true_feasible=False,
                true_drift=round(self.current_drift, 6),
            )

        base_sigma = 0.06 if recipe.fidelity == "fast" else 0.012
        # Heteroscedastic noise rises near unstable phase boundaries
        sigma = base_sigma * (1.0 + 1.2 * fail_prob)
        measured = float(true_val + self.current_drift + self.rng.normal(0.0, sigma))
        return ExecutionResult(
            status="OK",
            executed_recipe=executed,
            measured_value=round(measured, 6),
            measured_std_est=round(base_sigma, 6),
            cost=cost,
            true_value=round(true_val, 6),
            true_feasible=True,
            true_drift=round(self.current_drift, 6),
        )

    def calibrate(self) -> ExecutionResult:
        cost = ACTION_COSTS["calibrate"]
        self.budget_spent += cost
        self.total_calibrations += 1
        observed_std = self.REFERENCE_STANDARD_TRUE + self.current_drift + float(self.rng.normal(0.0, 0.004))
        offset = round(observed_std - self.REFERENCE_STANDARD_TRUE, 6)
        drift_before = self.current_drift
        self.current_drift = 0.0
        self.runs_since_calibration = 0
        self.last_calibration_offset = offset
        return ExecutionResult(
            status="CALIBRATED",
            executed_recipe=None,
            measured_value=round(observed_std, 6),
            measured_std_est=0.004,
            cost=cost,
            calibration_offset_measured=offset,
            true_value=self.REFERENCE_STANDARD_TRUE,
            true_feasible=True,
            true_drift=round(drift_before, 6),
        )

    def to_state(self) -> dict[str, Any]:
        """Serialize complete lab state (including RNG) for crash-safe disk-backed campaigns."""
        return {
            "system_key": self.system_key,
            "seed": self.seed,
            "budget_total": self.budget_total,
            "budget_spent": self.budget_spent,
            "inventory": dict(self.inventory),
            "enable_drift": self.enable_drift,
            "enable_failures": self.enable_failures,
            "runs_since_calibration": self.runs_since_calibration,
            "total_experiments": self.total_experiments,
            "total_calibrations": self.total_calibrations,
            "current_drift": self.current_drift,
            "last_calibration_offset": self.last_calibration_offset,
            "rng_state": self.rng.bit_generator.state,
        }

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> VirtualLab:
        lab = cls(
            system_key=str(data["system_key"]),
            seed=int(data["seed"]),
            budget=float(data["budget_total"]),
            inventory=dict(data["inventory"]),
            enable_drift=bool(data["enable_drift"]),
            enable_failures=bool(data["enable_failures"]),
        )
        lab.budget_spent = float(data["budget_spent"])
        lab.runs_since_calibration = int(data["runs_since_calibration"])
        lab.total_experiments = int(data["total_experiments"])
        lab.total_calibrations = int(data["total_calibrations"])
        lab.current_drift = float(data["current_drift"])
        lab.last_calibration_offset = data.get("last_calibration_offset")
        lab.rng.bit_generator.state = data["rng_state"]
        return lab


class HardwareAdapterStub:
    """Reference adapter skeleton showing how a real instrument driver plugs into LabBackend."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def status(self) -> LabStatus:
        raise NotImplementedError(f"Connect to instrument endpoint {self.endpoint} to read status.")

    def execute_experiment(self, recipe: Recipe) -> ExecutionResult:
        raise NotImplementedError(f"Dispatch recipe {recipe} to {self.endpoint}.")

    def calibrate(self) -> ExecutionResult:
        raise NotImplementedError(f"Trigger calibration routine on {self.endpoint}.")
