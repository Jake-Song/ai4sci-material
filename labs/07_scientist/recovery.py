"""Single-fault thin-film lab with paid diagnostics, one repair and fresh verification."""

from copy import deepcopy
from math import sqrt

import numpy as np

POLICIES = {
    "random": "무작위",
    "random_probe": "무작위 점검 후 추론",
    "balanced": "고정 점검 순서",
    "info": "정보 이득 점검",
}
CAUSES = {
    "reagent": "시약 변질",
    "sensor": "센서 드리프트",
    "phase": "조성 B 상분리",
    "dispenser": "분주기 이상",
    "environment": "시간대별 환경 이상",
}
PROBES = {
    # Korean label, price, fault mechanisms bypassed by this control.
    "standard": ("표준판 판독", 1, ("reagent", "phase", "dispenser", "environment")),
    "control": ("대조 조성 A", 1, ("phase",)),
    "manual": ("수동 분주 B", 2, ("dispenser",)),
    "fresh": ("새 시약 시험 B", 2, ("reagent",)),
    "shift": ("다른 시간대 B", 2, ("environment",)),
    "repeat": ("원래 조건 B 재측정", 1, ()),
}
FIXES = {
    "fix_reagent": "시약 교체",
    "fix_sensor": "센서 교정",
    "fix_phase": "조성 B 공정 보정",
    "fix_dispenser": "분주기 정비",
    "fix_environment": "환경 제어 복원",
}
REPAIR = 4
VERIFY = 2
NORMAL = 100.0
NOISE = 5.0
LIMIT = 8.0
LABELS = {**{k: v[0] for k, v in PROBES.items()}, **FIXES, "verify": "새 시료 3개 검증"}
COSTS = {**{k: v[1] for k, v in PROBES.items()}, **dict.fromkeys(FIXES, REPAIR), "verify": VERIFY}


def _response(probe, cause, magnitude, index):
    """Public response model. Only the active cause and magnitude are hidden."""
    if cause is None or cause in PROBES[probe][2]:
        return NORMAL, NOISE
    if cause == "sensor":
        return NORMAL + magnitude * (1 + 0.05 * index), NOISE
    if cause == "dispenser":
        return NORMAL - magnitude * 0.5, sqrt(NOISE**2 + (magnitude * 0.65) ** 2)
    return NORMAL - magnitude, NOISE


# The planner approximates the continuous severity prior with five equally weighted bins.
HYPOTHESES = [(c, m) for c in CAUSES for m in (13.6, 16.8, 20, 23.2, 26.4)]


def _likelihood(action, index, y):
    means, sigmas = np.array([_response(action, c, m, index) for c, m in HYPOTHESES]).T
    return -np.log(sigmas) - 0.5 * ((y - means) / sigmas) ** 2


def _posterior(evidence):
    likelihood = sum(
        _likelihood(row["action"], i, row["values"][0]) for i, row in enumerate(evidence)
    )
    weights = np.exp(likelihood - likelihood.max())
    return (weights / weights.sum()).reshape(len(CAUSES), -1)


def _information(action, index, posterior):
    """Approximate I(cause; next reading), marginalizing the unknown severity."""
    grid = np.arange(0, 202, 2)[:, None]
    probability = np.exp(_likelihood(action, index, grid))
    probability /= probability.sum(axis=0)
    joint = (probability.reshape(len(grid), *posterior.shape) * posterior).sum(axis=2)
    independent = joint.sum(axis=1, keepdims=True) * posterior.sum(axis=1)
    return float((joint * (np.log(joint + 1e-200) - np.log(independent + 1e-200))).sum())


def _plan(policy, evidence, remaining, rng):
    # All baselines reserve one repair and one verification if affordable.
    available = remaining - REPAIR - VERIFY if remaining >= REPAIR else remaining
    probes = [k for k in PROBES if COSTS[k] <= available]
    if policy == "random" or (policy == "random_probe" and probes):
        return str(rng.choice(probes or list(FIXES)))
    posterior = _posterior(evidence)
    confidence = posterior.sum(axis=1)
    repair = "fix_" + list(CAUSES)[confidence.argmax()]
    if not probes:
        return repair
    if policy == "balanced":
        return probes[(len(evidence) - 2) % len(probes)]
    if remaining >= REPAIR and confidence.max() >= 0.90:
        return repair
    return max(probes, key=lambda k: _information(k, len(evidence), posterior) / COSTS[k])


class RecoveryLab:
    def __init__(self, seed=0, budget=12):
        if type(seed) is not int or seed < 0 or type(budget) is not int or not 1 <= budget <= 40:
            raise ValueError("Expected a nonnegative seed and a budget of 1–40")
        self._seed = seed
        self.budget = budget
        self._remaining = budget
        self._history = []
        self._diagnosis = None
        self._finished = False
        rng = np.random.default_rng([seed, 0])
        self._truth = str(rng.choice(list(CAUSES)))
        self._magnitude = float(rng.uniform(12, 28))
        for probe in ("control", "repeat", "repeat"):
            self._record(probe, "normal", 0, [self._read(probe, "normal", None)])
        for _ in range(2):
            self._record("repeat", "incident", 0, [self._read("repeat", "incident", self._truth)])

    @property
    def done(self):
        if self._finished or self._remaining == 0:
            return True
        return self._diagnosis is not None and self._remaining < VERIFY

    def _legal(self):
        if self.done:
            return []
        if self._diagnosis is not None:
            return ["verify"]
        return [k for k in (*PROBES, *FIXES) if COSTS[k] <= self._remaining]

    def _read(self, probe, phase, cause, sample=0):
        # Independent repeat streams. Each strategy sees the same verification noise.
        stream = ("normal", "incident", "diagnostic", "verify").index(phase) + 1
        occurrence = sum(r["phase"] == phase and r["action"] == probe for r in self._history)
        rng = np.random.default_rng(
            [self._seed, stream, list(PROBES).index(probe), occurrence, sample]
        )
        index = sum(r["phase"] in ("incident", "diagnostic") for r in self._history)
        mean, sigma = _response(probe, cause, self._magnitude, index + sample)
        return round(float(rng.normal(mean, sigma)), 2)

    def _record(self, key, phase, price, values):
        self._remaining -= price
        self._history.append({"action": key, "phase": phase, "cost": price, "values": values})

    def public(self):
        return {
            "budget": self.budget,
            "spent": self.budget - self._remaining,
            "remaining": self._remaining,
            "done": self.done,
            "diagnosis": self._diagnosis,
            "history": deepcopy(self._history),
            "actions": [{"action": k} for k in self._legal()],
            "labels": LABELS.copy(),
            "costs": COSTS.copy(),
            "causes": CAUSES.copy(),
            "model": {
                "normal": NORMAL,
                "noise_sd": NOISE,
                "verify_rms_limit": LIMIT,
                "bypassed_by_probe": {k: list(v[2]) for k, v in PROBES.items()},
                "effect": (
                    "Single fault, severity s uniform 12–28. Unless bypassed: sensor adds "
                    "s*(1+0.05*i) at reading index i from onset, dispenser subtracts s/2 "
                    "with extra SD 0.65*s, other faults subtract s. Probes are temporary."
                ),
            },
        }

    def choose(self, policy):
        if self.done or not isinstance(policy, str) or policy not in POLICIES:
            raise ValueError("Campaign closed or invalid policy")
        if self._diagnosis is not None:
            return {"action": "verify"}
        evidence = [r for r in self._history if r["phase"] in ("incident", "diagnostic")]
        rng = np.random.default_rng([self._seed, 5, len(evidence)])
        return {"action": _plan(policy, evidence, self._remaining, rng)}

    def step(self, action):
        if (
            not isinstance(action, dict)
            or set(action) != {"action"}
            or action["action"] not in self._legal()
        ):
            raise ValueError("Expected a legal diagnostic, one repair or verification")
        key = action["action"]
        if key in PROBES:
            self._record(
                key, "diagnostic", COSTS[key], [self._read(key, "diagnostic", self._truth)]
            )
        elif key in FIXES:
            # Freeze the proposed cause before any post-treatment data is generated.
            self._diagnosis = key.removeprefix("fix_")
            self._record(key, "repair", REPAIR, [])
        else:
            residual = None if self._diagnosis == self._truth else self._truth
            readings = [self._read("repeat", "verify", residual, sample=i) for i in range(3)]
            self._record(key, "verify", VERIFY, readings)
            self._finished = True
        return deepcopy(self._history[-1])

    def evaluate(self):
        self._finished = True
        correct = self._diagnosis == self._truth
        last = self._history[-1]
        rms = None
        if last["phase"] == "verify":
            rms = sqrt(sum((v - NORMAL) ** 2 for v in last["values"]) / len(last["values"]))
        recovered = correct and rms is not None and rms <= LIMIT
        return {
            "truth": self._truth,
            "diagnosis": self._diagnosis,
            "correct": correct,
            "rms": rms,
            "recovered": recovered,
            "recovery_cost": self.budget - self._remaining if recovered else None,
            "recovery_steps": len(self._history) - 5 if recovered else None,
        }
