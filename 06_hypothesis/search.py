"""Policies only see public features, eSCN predictions and completed measurements."""

import math

import numpy as np
from pool import SEED, N
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

TARGET = -0.50
TOL = 0.05
START = 6
ROUNDS = 3
REPEATS = 2
FEATURES = ("C_gap", "H_gap", "CH", "contacts", "slab_Z")


def initial(fold, repeat):
    return np.random.default_rng([SEED, fold, repeat]).permutation(N)[:START].tolist()


def improvement(mu, sigma, incumbent):
    """E[max(incumbent - |E - TARGET|, 0)] for Gaussian E."""
    m = mu - TARGET
    if sigma < 1e-10:
        return max(0.0, incumbent - abs(m))
    a, b, c = ((v - m) / sigma for v in (-incumbent, 0.0, incumbent))

    def pdf(z):
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    def cdf(z):
        return 0.5 * math.erfc(-z / math.sqrt(2))

    return max(
        0.0,
        (incumbent + m) * (cdf(b) - cdf(a))
        + (incumbent - m) * (cdf(c) - cdf(b))
        + sigma * (pdf(a) + pdf(c) - 2 * pdf(b)),
    )


def rank(public, seen, gnn_only=False):
    prior = np.array([r["gnn"] for r in public])
    left = [i for i in range(len(public)) if i not in seen]
    if gnn_only:
        return sorted(left, key=lambda i: abs(prior[i] - TARGET)), prior
    x = np.array([[r["gnn"], *(r["x"][f] for f in FEATURES)] for r in public])
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
    indices = list(seen)
    gp = GaussianProcessRegressor(
        kernel=0.30**2 * Matern(length_scale=2.0, nu=2.5), alpha=0.12**2, optimizer=None
    )
    gp.fit(x[indices], np.array(list(seen.values())) - prior[indices])
    correction, std = gp.predict(x, return_std=True)
    mu = prior + correction
    incumbent = min(abs(y - TARGET) for y in seen.values())
    scores = {i: improvement(mu[i], math.hypot(std[i], 0.12), incumbent) for i in left}
    return sorted(left, key=lambda i: (-scores[i], abs(mu[i] - TARGET))), mu


def regions(public, ranked):
    """Expand outside the four BO finalists. Each option admits one feature tail."""
    rest = ranked[4:]
    options = {}
    for f in FEATURES:
        values = [public[i]["x"][f] for i in rest]
        for side, q in (("low", 20), ("high", 80)):
            boundary = float(np.percentile(values, q))
            ids = [
                i
                for i, value in zip(rest, values, strict=True)
                if (value <= boundary if side == "low" else value >= boundary)
            ]
            if len(ids) < len(rest):
                options[f + "_" + side] = {"cut": boundary, "ids": ids}
    return options


def describe(i, public, mu, seen):
    row = public[i]
    info = {"id": i, **row["x"], "gnn": round(row["gnn"], 5)}
    if i in seen:
        info["DFT"] = round(seen[i], 5)
        info["residual"] = round(seen[i] - row["gnn"], 5)
    else:
        info["BO_mean"] = round(float(mu[i]), 5)
    return info


def context(public, seen, ranked, mu, options, history):
    def view(i):
        return describe(i, public, mu, seen)

    return {
        "target": TARGET,
        "tolerance": TOL,
        "observations": [view(i) for i in seen],
        "BO_top4": [view(i) for i in ranked[:4]],
        "regions": {
            k: {"cut": round(v["cut"], 5), "size": len(v["ids"]), "nominee": view(v["ids"][0])}
            for k, v in options.items()
        },
        "past_tests": history,
    }


def campaign(rows, fold, repeat, arm, ask=None, draw=None):
    """Reveal one complete pair per round. No hidden labels cross into rank or ask."""
    public = [{"x": r["x"], "gnn": r["gnn"]} for r in rows]
    seen = {i: rows[i]["dft"] for i in initial(fold, repeat)}
    rounds, history = [], []
    for t in range(ROUNDS):
        ranked, mu = rank(public, seen, arm == "A")
        options = regions(public, ranked) if arm in ("D", "random") else {}
        action = {"shortlist": ranked[:4], "batch": ranked[:2]}
        if arm == "D":
            payload = context(public, seen, ranked, mu, options, history.copy())
            answer = ask(arm, payload)
            region = options[answer["region"]]
            action.update(proposal=answer, members=region["ids"], boundary=region["cut"])
            action["batch"] = [ranked[0], region["ids"][0]]
        elif arm == "random":
            rule = draw.choice(list(options))
            action["batch"] = [ranked[0], options[rule]["ids"][0]]
        a, b = action["batch"]
        if a == b or a in seen or b in seen:
            raise ValueError("Repeated query")
        seen.update({i: rows[i]["dft"] for i in (a, b)})
        if arm == "C":
            action["interpretation"] = ask(
                arm,
                {
                    "target": TARGET,
                    "tolerance": TOL,
                    "observations": [describe(i, public, mu, seen) for i in seen],
                },
            )["interpretation"]
        if arm == "D":
            history.append(
                {
                    "id": b,
                    "region": answer["region"],
                    "sign": answer["sign"],
                    "observed_residual": round(seen[b] - public[b]["gnn"], 5),
                    "hypothesis": answer["hypothesis"],
                }
            )
        rounds.append(action)
    return {
        "fold": fold,
        "repeat": repeat,
        "arm": arm,
        "initial": initial(fold, repeat),
        "rounds": rounds,
    }
