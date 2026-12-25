"""Policies for Lab 04: GNN, Vanilla BO, Batch BO (Kriging Believer), Random Region,
LLM Fixed-Slot Hypothesis (D1), and LLM Adaptive Gating + Residual Prior (D2)."""

from __future__ import annotations

import math

import numpy as np
from pool import N, SEED, fold_meta
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

TARGET = -0.50
TOL = 0.05
START = 6
ROUNDS = 4
REPEATS = 2
NOISE = 0.12
SIGNAL = 0.30
LENGTH_SCALE = 2.0

BO_FEATURES = (
    "min_gap",
    "mean_gap",
    "contacts",
    "slab_Z",
    "near_en",
    "near_d",
    "surf_en",
    "surf_d",
    "tm_frac",
)
REGION_1D_FEATURES = ("min_gap", "contacts", "near_en", "near_d", "surf_en", "slab_Z")
COMPOSITE_2D_PAIRS = (
    ("near_d", "contacts"),
    ("near_d", "min_gap"),
    ("near_en", "contacts"),
    ("near_en", "min_gap"),
)
STRENGTH_EV = {"small": 0.15, "medium": 0.30, "large": 0.50}
ARMS = ("A", "B1", "B2", "D1", "D2")


def initial(fold: int, repeat: int) -> list[int]:
    return np.random.default_rng([SEED, fold, repeat]).permutation(N)[:START].tolist()


def improvement(mu: float, sigma: float, incumbent: float) -> float:
    """E[max(incumbent - |E - TARGET|, 0)] for Gaussian E ~ N(mu, sigma^2)."""
    m = mu - TARGET
    if sigma < 1e-10:
        return max(0.0, incumbent - abs(m))
    a, b, c = ((v - m) / sigma for v in (-incumbent, 0.0, incumbent))

    def pdf(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    def cdf(z: float) -> float:
        return 0.5 * math.erfc(-z / math.sqrt(2))

    return max(
        0.0,
        (incumbent + m) * (cdf(b) - cdf(a))
        + (incumbent - m) * (cdf(c) - cdf(b))
        + sigma * (pdf(a) + pdf(c) - 2 * pdf(b)),
    )


def fit_gp(public: list[dict], seen: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Fit residual GP on (DFT - GNN) and return posterior (mu, total_std)."""
    prior = np.array([r["gnn"] for r in public], dtype=float)
    x = np.array([[r["gnn"], *(r["x"][f] for f in BO_FEATURES)] for r in public], dtype=float)
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
    indices = list(seen)
    gp = GaussianProcessRegressor(
        kernel=SIGNAL**2 * Matern(length_scale=LENGTH_SCALE, nu=2.5),
        alpha=NOISE**2,
        optimizer=None,
    )
    gp.fit(x[indices], np.array([seen[i] for i in indices], dtype=float) - prior[indices])
    correction, std = gp.predict(x, return_std=True)
    mu = prior + correction
    total_std = np.hypot(std, NOISE)
    return mu, total_std


def rank(
    public: list[dict], seen: dict[int, float], gnn_only: bool = False
) -> tuple[list[int], np.ndarray, np.ndarray]:
    prior = np.array([r["gnn"] for r in public], dtype=float)
    left = [i for i in range(len(public)) if i not in seen]
    if gnn_only:
        return sorted(left, key=lambda i: abs(prior[i] - TARGET)), prior, np.zeros_like(prior)
    mu, total_std = fit_gp(public, seen)
    incumbent = min(abs(y - TARGET) for y in seen.values())
    scores = {i: improvement(float(mu[i]), float(total_std[i]), incumbent) for i in left}
    ordered = sorted(left, key=lambda i: (-scores[i], abs(float(mu[i]) - TARGET)))
    return ordered, mu, total_std


def kriging_believer_second(public: list[dict], seen: dict[int, float], first: int, mu: np.ndarray) -> int:
    """Batch BO (Kriging Believer): fantasize y[first] = mu[first] to diversify slot 2."""
    virtual = {**seen, first: float(mu[first])}
    ranked_kb, _, _ = rank(public, virtual)
    return ranked_kb[0]


def select_with_prior(
    ids: list[int],
    mu: np.ndarray,
    total_std: np.ndarray,
    incumbent: float,
    delta: float,
) -> int:
    """Pick highest-EI candidate inside a region after applying a hypothesized residual shift."""
    return max(
        ids,
        key=lambda i: (
            improvement(float(mu[i]) + delta, float(total_std[i]), incumbent),
            -abs(float(mu[i]) + delta - TARGET),
        ),
    )


def regions(public: list[dict], ranked: list[int]) -> dict[str, dict]:
    """Build 1D chemical/geometric tails and 2D composite quadrants outside BO top-4."""
    rest = ranked[4:]
    options: dict[str, dict] = {}

    # 1D tails (25% / 75%)
    for f in REGION_1D_FEATURES:
        values = [public[i]["x"][f] for i in rest]
        for side, q, op in (("low", 25, "<="), ("high", 75, ">=")):
            cut = round(float(np.percentile(values, q)), 4)
            ids = [
                i
                for i, v in zip(rest, values, strict=True)
                if (v <= cut if side == "low" else v >= cut)
            ]
            if 4 <= len(ids) < len(rest):
                options[f"{f}_{side}"] = {
                    "kind": "1D",
                    "rule": f"{f} {op} {cut}",
                    "cut": cut,
                    "ids": ids,
                }

    # 2D composite median-split quadrants
    for fa, fb in COMPOSITE_2D_PAIRS:
        va = [public[i]["x"][fa] for i in rest]
        vb = [public[i]["x"][fb] for i in rest]
        ma = round(float(np.median(va)), 4)
        mb = round(float(np.median(vb)), 4)
        for sa, opa in (("low", "<="), ("high", ">=")):
            for sb, opb in (("low", "<="), ("high", ">=")):
                ids = [
                    i
                    for i, a, b in zip(rest, va, vb, strict=True)
                    if (a <= ma if sa == "low" else a >= ma)
                    and (b <= mb if sb == "low" else b >= mb)
                ]
                if 6 <= len(ids) <= 45 and len(ids) < len(rest):
                    key = f"{fa}_{sa}__{fb}_{sb}"
                    options[key] = {
                        "kind": "2D",
                        "rule": f"{fa} {opa} {ma} & {fb} {opb} {mb}",
                        "cut": [ma, mb],
                        "ids": ids,
                    }
    return options


def describe(i: int, public: list[dict], mu: np.ndarray, seen: dict[int, float]) -> dict:
    row = public[i]
    info = {"id": i, **row["x"], "gnn": round(row["gnn"], 4)}
    if i in seen:
        info["DFT"] = round(seen[i], 4)
        info["residual"] = round(seen[i] - row["gnn"], 4)
    else:
        info["BO_mean"] = round(float(mu[i]), 4)
    return info


def context(
    adsorbate: str,
    public: list[dict],
    seen: dict[int, float],
    ranked: list[int],
    mu: np.ndarray,
    total_std: np.ndarray,
    kb_second: int,
    options: dict[str, dict],
    history: list[dict],
    arm: str,
) -> dict:
    incumbent = min(abs(y - TARGET) for y in seen.values())

    def view(i: int) -> dict:
        return describe(i, public, mu, seen)

    reg_view = {}
    for name, info in options.items():
        entry = {
            "kind": info["kind"],
            "rule": info["rule"],
            "size": len(info["ids"]),
            "nominee": view(info["ids"][0]),
        }
        if arm == "D2":
            pos_id = select_with_prior(info["ids"], mu, total_std, incumbent, STRENGTH_EV["medium"])
            neg_id = select_with_prior(info["ids"], mu, total_std, incumbent, -STRENGTH_EV["medium"])
            entry["pos_prior_nominee"] = view(pos_id)
            entry["neg_prior_nominee"] = view(neg_id)
        reg_view[name] = entry

    payload = {
        "adsorbate": adsorbate,
        "target": TARGET,
        "tolerance": TOL,
        "best_distance": round(incumbent, 4),
        "observations": [view(i) for i in seen],
        "BO_top4": [view(i) for i in ranked[:4]],
        "regions": reg_view,
        "past_hypotheses": history,
    }
    if arm == "D2":
        payload["batch_bo_second"] = view(kb_second)
    return payload


def campaign(
    rows: list[dict],
    fold: int,
    repeat: int,
    arm: str,
    ask=None,
    draw=None,
) -> dict:
    adsorbate, local_fold = fold_meta(fold)
    public = [{"gnn": r["gnn"], "x": r["x"]} for r in rows]
    seen = {i: rows[i]["dft"] for i in initial(fold, repeat)}
    rounds, history = [], []

    for _ in range(ROUNDS):
        ranked, mu, total_std = rank(public, seen, gnn_only=(arm == "A"))
        incumbent = min(abs(y - TARGET) for y in seen.values())
        kb_second = (
            kriging_believer_second(public, seen, ranked[0], mu) if arm != "A" else ranked[1]
        )
        options = regions(public, ranked) if arm in ("D1", "D2", "random") else {}
        action: dict = {
            "shortlist": ranked[:4],
            "kb_second": kb_second,
            "batch": ranked[:2],
        }

        if arm == "B2":
            action["batch"] = [ranked[0], kb_second]
        elif arm == "random":
            rule = draw.choice(list(options))
            action["region"] = rule
            action["batch"] = [ranked[0], options[rule]["ids"][0]]
        elif arm == "D1":
            payload = context(
                adsorbate, public, seen, ranked, mu, total_std, kb_second, options, history.copy(), arm
            )
            answer = ask(arm, payload)
            region = options[answer["region"]]
            nominee = region["ids"][0]
            action.update(
                proposal=answer,
                members=region["ids"],
                rule=region["rule"],
                kind=region["kind"],
                override=True,
                batch=[ranked[0], nominee],
            )
        elif arm == "D2":
            payload = context(
                adsorbate, public, seen, ranked, mu, total_std, kb_second, options, history.copy(), arm
            )
            answer = ask(arm, payload)
            region = options[answer["region"]]
            override = bool(answer["override"])
            delta = (1 if answer["sign"] == "positive" else -1) * STRENGTH_EV[answer["strength"]]
            hyp_nominee = select_with_prior(region["ids"], mu, total_std, incumbent, delta)
            second = hyp_nominee if override else kb_second
            action.update(
                proposal=answer,
                members=region["ids"],
                rule=region["rule"],
                kind=region["kind"],
                hyp_nominee=hyp_nominee,
                override=override,
                delta=delta,
                batch=[ranked[0], second],
            )

        a, b = action["batch"]
        if a == b or a in seen or b in seen:
            raise ValueError(f"Repeated query in arm {arm}: {(a, b)}")
        seen.update({i: rows[i]["dft"] for i in (a, b)})

        if arm in ("D1", "D2"):
            eval_id = b if action["override"] else action["hyp_nominee"]
            history.append(
                {
                    "id": eval_id,
                    "measured": bool(action["override"]),
                    "region": answer["region"],
                    "rule": region["rule"],
                    "sign": answer["sign"],
                    "observed_residual": (
                        round(seen[eval_id] - public[eval_id]["gnn"], 4) if eval_id in seen else None
                    ),
                    "hypothesis": answer["hypothesis"],
                }
            )
        rounds.append(action)

    return {
        "adsorbate": adsorbate,
        "local_fold": local_fold,
        "fold": fold,
        "repeat": repeat,
        "arm": arm,
        "initial": initial(fold, repeat),
        "rounds": rounds,
    }
