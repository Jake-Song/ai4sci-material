"""Illustrative process model for the film replay lab, not a calibrated fabrication model.

Only the recipe and the coating-specific T80 reference come from the experiment.
All process settings, kinetics, spatial patterns and noise parameters are synthetic.
"""
from dataclasses import dataclass
import math

import numpy as np


COMPONENTS = ("K", "Rb", "Cs", "MA", "FA", "I")
STAGES = ("mix", "coat", "anneal", "age")
MODEL_VERSION = "film-v1"
JOINT_VERSION = "film-v2"


@dataclass(frozen=True)
class Process:
    method: str
    seed: int = 0
    mix_minutes: int = 10
    volume: int = 60
    rpm: int = 3000
    temperature: int = 110
    minutes: int = 20

    def __post_init__(self):
        if self.method not in ("drop", "spin"):
            raise ValueError("Unknown coating method")
        for key, low, high in (("seed", 0, 2**32-1), ("mix_minutes", 1, 30),
                               ("volume", 30, 90), ("rpm", 1000, 5000),
                               ("temperature", 70, 150), ("minutes", 5, 60)):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")


@dataclass(frozen=True)
class Disturbance:
    """Synthetic upstream changes. The undisturbed trajectory stays identical."""
    iodine_loss: float = 0.
    mixing_rate: float = 1.
    reaction_rate: float = 1.

    def __post_init__(self):
        if not (0 <= self.iodine_loss < 1 and 0 < self.mixing_rate <= 1
                and 0 < self.reaction_rate <= 1):
            raise ValueError("Invalid process disturbance")


def simulate(recipe, reference, sample_id, process, stage="age", *, version=MODEL_VERSION,
             disturbance=Disturbance()):
    """Recompute a deterministic prefix so changing downstream controls leaves upstream steps intact."""
    if version not in (MODEL_VERSION, JOINT_VERSION) or stage not in STAGES or not 1 <= sample_id <= 64:
        raise ValueError("Invalid stage or sample ID")
    p = process
    rng = np.random.default_rng([p.seed, sample_id])
    recipe = np.asarray(recipe, dtype=float)
    if recipe.shape != (6,) or not np.isfinite(recipe).all() or np.any(recipe < 0) or not recipe.any():
        raise ValueError("Expected six nonnegative molar amounts")
    # 1. Relative dispensing error and incomplete mixing, relative to fixed Pb=1.
    dispensed = recipe * rng.normal(1, .012, 6)
    dispensed[-1] *= 1 - disturbance.iodine_loss
    deviation = np.linalg.norm(dispensed - recipe) / np.linalg.norm(recipe)
    # Synthetic interactions, independent of the lifetime label. V1 stays reproducible.
    mix_tau, retention, activation_shift, sensitivity = 3., 1., 0., 1.
    if version == JOINT_VERSION:
        k, rb, cs, ma, fa, _ = dispensed
        mix_tau += 2 * (k + rb + cs + ma)
        retention += np.clip(.85 * (cs - ma) + .6 * (1 - fa), -.25, .35)
        activation_shift = np.clip(45 * (ma + rb - cs - k), -12, 12)
        sensitivity = math.exp(float(np.clip(3 * (cs + k - ma), -1, 1)))
    residual = math.exp(-p.mix_minutes * disturbance.mixing_rate / mix_tau)
    state = {"mix": {"target": recipe.tolist(), "actual": dispensed.round(5).tolist(),
                     "deviation": float(deviation), "uniformity": 1 - residual}}
    if stage == "mix":
        return state

    # 2. Synthetic 9 x 9 film, with edge buildup for drop casting and radial thinning for spin.
    x = np.linspace(-1, 1, 9)
    radius2 = x[:, None]**2 + x[None, :]**2
    spin = p.method == "spin"
    mean_nm = 500 * retention * (p.volume / 60) ** (.3 if spin else 1)
    if spin:
        mean_nm *= math.sqrt(3000 / p.rpm)
    # Under-dispensing reduces retained material and increases spatial scatter.
    mean_nm *= 1 - .5 * disturbance.iodine_loss
    gradient = (-.05 if spin else .22) * (radius2 - radius2.mean())
    scatter = .025 + .25 * residual + .4 * disturbance.iodine_loss
    thickness = mean_nm * (1 + gradient + rng.normal(0, scatter, radius2.shape))
    thickness = thickness.clip(min=1)
    cv = thickness.std() / thickness.mean()
    state["coat"] = {"nm": thickness.round(1).tolist(), "mean_nm": float(thickness.mean()),
                     "cv": float(cv)}
    if stage == "coat":
        return state

    # 3. Finite heating ramp, competing conversion and thermal damage, one-minute steps.
    setpoint = p.temperature + rng.normal(0, 1.2)
    temp, converted, damage = 25., np.zeros_like(thickness), 0.
    heating = [[0, temp, 0., 0.]]
    for minute in range(1, p.minutes + 1):
        temp += (setpoint - temp) * .45
        rate = .18 * math.exp((temp - 110 - activation_shift) / 23) * (500 / thickness)**.5
        rate *= disturbance.reaction_rate
        converted += (1 - disturbance.iodine_loss - converted) * (1 - np.exp(-rate))
        damage += (1 - damage) * (1 - math.exp(-.0008 * sensitivity * math.exp((temp - 110) / 10)))
        heating.append([minute, round(temp, 2), round(float(converted.mean()), 5), round(damage, 5)])
    state["anneal"] = {"heating": heating, "conversion": float(converted.mean()), "damage": damage}
    if stage == "anneal":
        return state

    # 4. Use the experimental mean only to set the scale of the degradation rate.
    # Each cell contributes to the absorption signal. Measure T80 by threshold crossing.
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Expected a positive reference T80")
    penalty = (1 + 4 * deviation + .8 * residual + 2 * cv**2
               + 2 * (thickness / 500 - 1)**2 + 2 * (1 - converted) + 4 * damage)
    rates = -math.log(.8) * penalty / reference
    signal = (1 - np.exp(-thickness / 500)) * converted * (1 - damage)
    weights = signal / signal.sum()
    # Sample at most two hours apart. The slowest cell sets an upper bound.
    dt = min(2., reference / 100)
    times = np.arange(0, math.ceil(reference / dt) + 2) * dt
    absorbance = (np.exp(-times[:, None] * rates.ravel()) * weights.ravel()).sum(axis=1)
    end = int(np.flatnonzero(absorbance <= .8)[0])
    fraction = (absorbance[end-1] - .8) / (absorbance[end-1] - absorbance[end])
    t80 = float(times[end-1] + dt * fraction)
    # Thin only the plotted series, preserving the exact crossing.
    points = np.unique(np.linspace(0, end-1, min(end, 90), dtype=int))
    curve = [[float(times[i]), float(absorbance[i])] for i in points] + [[t80, .8]]
    state["age"] = {"hours": t80, "curve": curve, "reference": float(reference)}
    return state
