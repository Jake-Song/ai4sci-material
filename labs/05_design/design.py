"""Paid single-observation replay of Lab 01's coating-specific lifetime tables."""

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "01_real_sdl" / "data"
COMPONENTS = ("K", "Rb", "Cs", "MA", "FA", "I")
POLICIES = {
    "random": "무작위 85°C",
    "bo": "조성 BO 85°C",
    "screen": "140°C 선별 후 확인",
    "kg85": "지식 기울기 85°C",
    "cost_bo": "비용 대비 기대 개선",
    "info": "비용 대비 정보 이득",
}
WARM = 4
PRICE = 10
NUGGET = 0.10
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(16)


def _load(method, temps):
    with (DATA / f"{method}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != list(range(1, 65)):
        raise ValueError("Expected ordered composition IDs 1–64")
    recipes = tuple(tuple(float(row[c]) for c in COMPONENTS) for row in rows)
    hours = {(i, t): float(r[f"hours_{t}"]) for i, r in enumerate(rows, 1) for t in temps}
    if not np.isfinite(recipes).all() or any(
        not math.isfinite(v) or v <= 0 for v in hours.values()
    ):
        raise ValueError("Invalid composition or lifetime")
    return recipes, hours


@lru_cache(maxsize=2)
def _prior(recipes, temps):
    """Only public compositions and temperatures enter this shared kernel."""
    x, t = np.asarray(recipes), np.asarray(temps)
    d = math.sqrt(5) * np.linalg.norm(x[:, None] - x[None, :], axis=2) / 0.12
    composition = (1 + d + d**2 / 3) * np.exp(-d)
    transfer = np.exp(-np.abs(t[:, None] - t[None, :]) / 60)
    # A temperature-specific intercept accounts for uncertain overall decay speed.
    k = np.kron(transfer, composition) + np.kron(np.eye(len(t)), np.ones_like(composition))
    return k + NUGGET * np.eye(len(k))


class _Posterior:
    """Condition the joint Gaussian distribution of the finite table on bought entries."""

    def __init__(self, recipes, temps, warm):
        self.n = len(recipes)
        self.temps = temps
        level = np.mean([math.log(row["hours"]) for row in warm])
        self.mean = np.repeat(level - math.log(2) * (np.asarray(temps) - 85) / 10, self.n)
        self.cov = _prior(recipes, temps).copy()

    def add(self, row):
        j = self.temps.index(row["temp"]) * self.n + row["id"] - 1
        col = self.cov[:, j].copy()
        gain = col / col[j]
        self.mean += gain * (math.log(row["hours"]) - self.mean[j])
        self.cov -= np.outer(gain, col)

    def choose(self, policy, costs, remaining, unseen):
        valid = np.array(
            [
                (i, t) in unseen
                and (t == 85 or (policy != "kg85" and remaining >= costs[t] + PRICE))
                for t in self.temps
                for i in range(1, self.n + 1)
            ]
        )
        targets = np.flatnonzero(valid[: self.n])
        actions = np.flatnonzero(valid)
        mean = self.mean[: self.n]
        variance = self.cov.diagonal()
        last_confirmation = len(actions) == len(targets) and remaining < 2 * PRICE
        if policy == "bo" or last_confirmation:
            # Last confirmation uses EI even if earlier choices gathered information.
            best = mean[~valid[: self.n]].max()
            std = np.sqrt(variance[targets])
            gap = mean[targets] - best
            z = gap / std
            cdf = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in z])
            ei = gap * cdf + std * np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
            return int(targets[ei.argmax()] + 1), 85

        cross = self.cov[np.ix_(targets, actions)]
        if policy == "info":
            # Sum of marginal information gains about latent 85°C log lifetimes.
            # The targets are the leading actions. Remove their own nugget.
            i = np.arange(len(targets))
            cross[i, i] -= NUGGET
            denom = (variance[targets, None] - NUGGET) * variance[actions]
            gains = -0.5 * np.log1p(-(cross**2) / denom).sum(axis=0)
        else:
            # Knowledge gradient. One hypothetical observation shifts all target
            # posterior means by correlated multiples of a single normal variate.
            slope = cross / np.sqrt(variance[actions])
            incumbent = mean[~valid[: self.n]].max()
            gains = np.zeros(len(actions))
            for z, w in zip(NODES, WEIGHTS):
                future = (mean[targets, None] + math.sqrt(2) * z * slope).max(axis=0)
                gains += w * (np.maximum(incumbent, future) - mean.max())
            gains /= math.sqrt(math.pi)

        price = np.repeat(list(costs.values()), self.n)[actions]
        temp, i = divmod(int(actions[np.argmax(gains / price)]), self.n)
        return i + 1, self.temps[temp]


class DesignLab:
    def __init__(self, method="drop", seed=0, budget=120, cost100=3, cost140=1):
        if method not in ("drop", "spin"):
            raise ValueError("Unknown coating")
        if type(seed) is not int or seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        if type(budget) is not int or budget < WARM * PRICE:
            raise ValueError("Initial four observations require 40 credits")
        if any(type(c) is not int or c < 1 for c in (cost100, cost140)):
            raise ValueError("Costs must be positive integers")
        self.method = method
        self.budget = budget
        self._costs = {85: PRICE}
        if method == "drop":
            self._costs[100] = cost100
        self._costs[140] = cost140
        self._recipes, self._hours = _load(method, self._costs)
        self._order = (np.random.default_rng(seed).permutation(len(self._recipes)) + 1).tolist()
        self._history = []
        self._unseen = set(self._hours)
        self._remaining = budget
        self._finished = False
        self._gp = None
        for i in self._order[:WARM]:
            self.step({"id": i, "temp": 85})

    @property
    def done(self):
        return (
            self._finished or self._remaining < PRICE or not any(t == 85 for _, t in self._unseen)
        )

    def public(self):
        return {
            "method": self.method,
            "budget": self.budget,
            "costs": {str(t): c for t, c in self._costs.items()},
            "recipes": [
                dict(id=i, **dict(zip(COMPONENTS, x))) for i, x in enumerate(self._recipes, 1)
            ],
            "history": [r.copy() for r in self._history],
            "spent": self.budget - self._remaining,
            "remaining": self._remaining,
            "done": self.done,
        }

    def step(self, action):
        if self.done:
            raise ValueError("Campaign closed")
        if not isinstance(action, dict) or set(action) != {"id", "temp"}:
            raise ValueError("Expected id and temp")
        i, t = action["id"], action["temp"]
        if type(i) is not int or type(t) is not int or (i, t) not in self._unseen:
            raise ValueError("Expected an untested, available composition and temperature")
        price = self._costs[t]
        if self._remaining < price + (PRICE if t != 85 else 0):
            raise ValueError("Reserve 10 credits for 85°C confirmation")
        row = {"id": i, "temp": t, "cost": price, "hours": self._hours[i, t]}
        self._remaining -= price
        self._unseen.remove((i, t))
        self._history.append(row)
        if self._gp is not None:
            self._gp.add(row)
        return row.copy()

    def choose(self, policy):
        if self.done or not isinstance(policy, str) or policy not in POLICIES:
            raise ValueError("Campaign closed or invalid policy")
        if policy in ("random", "screen"):
            choices = [i for i in self._order if (i, 85) in self._unseen]
            if policy == "screen":
                cap = (self.budget - WARM * PRICE) // 4
                paid = sum(r["cost"] for r in self._history if r["temp"] != 85)
                hot = [i for i in choices if (i, 140) in self._unseen]
                if hot and self._costs[140] <= min(cap - paid, self._remaining - PRICE):
                    return {"id": hot[0], "temp": 140}
                scores = {r["id"]: r["hours"] for r in self._history if r["temp"] == 140}
                choices.sort(key=lambda i: -scores.get(i, 0.0))
            return {"id": choices[0], "temp": 85}

        # Switching to the target-only baseline must not silently use hot data.
        if policy in ("bo", "kg85") and any(row["temp"] != 85 for row in self._history):
            gp = _Posterior(self._recipes, (85,), self._history[:WARM])
            for row in self._history:
                if row["temp"] == 85:
                    gp.add(row)
        else:
            if self._gp is None:
                self._gp = _Posterior(self._recipes, tuple(self._costs), self._history[:WARM])
                for row in self._history:
                    self._gp.add(row)
            gp = self._gp
        i, t = gp.choose(policy, self._costs, self._remaining, self._unseen)
        return {"id": i, "temp": t}

    def evaluate(self):
        """Disclosing the ranking closes the campaign, even on voluntary early stop."""
        self._finished = True
        ranked = sorted(self._order, key=lambda i: -self._hours[i, 85])
        peak = self._hours[ranked[0], 85]
        best = max((r for r in self._history if r["temp"] == 85), key=lambda r: r["hours"])
        return {
            "best": best["hours"],
            "best_id": best["id"],
            "peak": peak,
            "regret": peak - best["hours"],
            "hit": best["id"] in ranked[:3],
            "top": ranked[:3],
        }
