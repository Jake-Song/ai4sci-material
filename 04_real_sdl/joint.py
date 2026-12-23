"""Search composition × process pairs. Only fabrication and final scoring read 85°C labels."""
from functools import lru_cache
from itertools import product

import numpy as np

from process_lab import JOINT_VERSION, Process, simulate
from replay import BASELINES, BATCH, LLMS, ROUNDS, fit_ei, hot_scores, request_selection

PAIR_SCHEMA = {
    "type": "object", "required": ["pairs"], "additionalProperties": False,
    "properties": {"pairs": {
        "type": "array", "minItems": BATCH, "maxItems": BATCH,
        "items": {"type": "object", "required": ["id", "profile"], "additionalProperties": False,
                  "properties": {"id": {"type": "integer"}, "profile": {"type": "integer"}}},
    }},
}
METRICS = ("mix_error", "uniformity", "thickness_nm", "cv", "conversion", "damage")


def profiles(method):
    """One-based profile numbers in prompts and reports. Drop has no RPM axis."""
    grid = dict(mix_minutes=(10, 6), volume=(60, 75))
    if method == "spin":
        grid["rpm"] = (3000, 4000)
    grid.update(temperature=(110, 125), minutes=(20, 12))
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def diagnostics(state):
    return dict(zip(METRICS, (state["mix"]["deviation"], state["mix"]["uniformity"],
                              state["coat"]["mean_nm"], state["coat"]["cv"],
                              state["anneal"]["conversion"], state["anneal"]["damage"])))


def joint_ei(pool, configs, history, transfer=False):
    """Predict intermediate measurements from completed trials, then rank pairs by EI."""
    n = len(configs)
    controls = np.array([list(c.values()) for c in configs], dtype=float)
    controls = (controls - controls.mean(0)) / np.ptp(controls, axis=0)
    features = np.column_stack([np.repeat(pool.recipe, n, axis=0),
                                np.tile(.15 * controls, (len(pool.recipe), 1))])
    indices = [i*n+p for i, p in history]
    measured = np.array([[row[k] for k in METRICS] for row in history.values()])
    # Center and scale by typical units. Ridge regression works even with four samples.
    z = (measured - measured.mean(0)) / [.015, .1, 100., .05, .2, .05]
    x = features - features[indices].mean(0)
    train = x[indices]
    predicted = x @ train.T @ np.linalg.solve(train @ train.T + .02*np.eye(len(train)), z)
    predicted[indices] = z
    features = np.column_stack([features, .06 * predicted])
    if transfer:
        hot = np.log(pool.hot)
        hot = (hot - hot.min(0)) / np.maximum(np.ptp(hot, axis=0), 1e-9)
        features = np.column_stack([features, np.repeat(hot, n, axis=0)])
    seen = dict(zip(indices, (row["hours"] for row in history.values())))
    return fit_ei(features, seen).reshape(-1, n)


def request_pairs(backend, pool, method, configs, aliases, history, scores, blind):
    labels = "A B C D E F" if blind else "K Rb Cs MA FA I"
    material = "coded film" if blind else "perovskite film (Pb=1)"
    lines = [
        f"Choose 4 untested (id, profile) pairs for {material}, coating={method}. "
        f"Maximize the best T80 at 85 C in hours. {ROUNDS-len(history)//BATCH} batches left. "
        "You may retest an id with a different profile. Higher-temperature proxies can mislead. "
        "Use prior fabrication results to adjust the process. Favor uniform mixing, low dispensing "
        "error and thickness CV, thickness near 500 nm, high conversion and low thermal damage. "
        "All diagnostic values except nm are fractions. Return JSON with key pairs containing "
        'four objects like {"id":1,"profile":2}.',
        "Profiles (minutes, microliters, rpm if spin, Celsius, minutes):",
        "profile " + " ".join(configs[0]),
    ]
    for p, config in enumerate(configs, 1):
        lines.append(" ".join(map(str, (p, *config.values()))))
    lines += ["Compositions (molar amounts x100), proxy lifetimes in hours:",
              f"id {labels} " + " ".join(f"T{t}" for t in pool.temps)]
    for j, i in enumerate(aliases, 1):
        lines.append(" ".join(map(str, (j, *np.rint(pool.recipe[i]*100).astype(int),
                                        *pool.hot[i].round(2)))))
    lines += ["Completed trials in order, four per batch:", "id profile " + " ".join(METRICS) + " T80"]
    for (i, p), row in history.items():
        lines.append(" ".join(map(str, (aliases.index(i)+1, p+1, *(round(row[k], 5) for k in METRICS),
                                        round(row["hours"], 2)))))
    if scores is not None:
        remaining = [(i, p) for i in aliases for p in range(len(configs)) if (i, p) not in history]
        ranked = sorted(remaining, key=lambda pair: -scores[pair])
        lines.append("Top 12 untested pairs by expected improvement (id/profile, best first):")
        lines.append(" ".join(f"{aliases.index(i)+1}/{p+1}" for i, p in ranked[:12]))

    def decode(reply):
        items = reply.get("pairs") if isinstance(reply, dict) and set(reply) == {"pairs"} else None
        if not isinstance(items, list) or len(items) != BATCH:
            return None
        batch = []
        for item in items:
            if not isinstance(item, dict) or set(item) != {"id", "profile"}:
                return None
            j, p = item["id"], item["profile"]
            if type(j) is not int or type(p) is not int or not (1 <= j <= len(aliases) and 1 <= p <= len(configs)):
                return None
            pair = aliases[j-1], p-1
            if pair in history or pair in batch:
                return None
            batch.append(pair)
        return batch

    return request_selection(backend, "\n".join(lines), decode,
                             "Return four distinct untested pairs using the listed ids and profiles.")


@lru_cache(maxsize=2)
def _leaders(method, seed, recipes, references):
    """Share the exhaustive post-run evaluation across strategies on the same data and seed."""
    results = []
    for p, settings in enumerate(profiles(method), 1):
        process = Process(method, seed, **settings)
        for i, (recipe, ref) in enumerate(zip(recipes, references), 1):
            state = simulate(recipe, ref, i, process, version=JOINT_VERSION)
            results.append((state["age"]["hours"], i, p))
    return tuple(sorted(results, reverse=True)[:3])


def campaign(pool, target, strategy, seed, backend=None, *, method):
    if strategy not in BASELINES + LLMS or (strategy in LLMS and backend is None):
        raise ValueError("Invalid strategy or missing CLI backend")
    configs = profiles(method)
    n = len(configs)
    aliases = np.random.default_rng([seed, 1]).permutation(len(target)).tolist()
    start = np.random.default_rng(seed).permutation(len(target))[:BATCH].tolist()
    rng = np.random.default_rng([seed, 2])
    # Two complementary pairs ensure both levels of every control are present.
    a, b = rng.choice(n//2, 2, replace=False).tolist()
    warm = list(zip(start, rng.permutation([a, n-1-a, b, n-1-b]).tolist()))
    universe = list(product(range(len(target)), range(n)))
    rng.shuffle(universe)
    history, rounds = {}, []
    for step in range(ROUNDS):
        calls = []
        remaining = [pair for pair in universe if pair not in history]
        if not step:
            batch = warm
        elif strategy == "random":
            batch = remaining[:BATCH]
        elif strategy == "hot":
            hot = hot_scores(pool)
            # One profile per high-ranked composition per round, breaking ties randomly.
            by_recipe = {}
            for pair in sorted(remaining, key=lambda pair: -hot[pair[0]]):
                if pair[0] not in {i for i, _ in history}:
                    by_recipe.setdefault(pair[0], pair)
            batch = list(by_recipe.values())[:BATCH]
        else:
            scores = None
            if strategy.endswith("bo"):
                scores = joint_ei(pool, configs, history, strategy == "mf_bo")
            if strategy in LLMS:
                batch, calls = request_pairs(backend, pool, method, configs, aliases, history,
                                             scores, strategy.startswith("blind"))
            else:
                batch = sorted(remaining, key=lambda pair: -scores[pair])[:BATCH]

        if len(batch) != BATCH or len(set(batch)) != BATCH or not set(batch) <= set(remaining):
            raise ValueError("Expected four distinct untested pairs")
        for i, p in batch:
            process = Process(method, seed, **configs[p])
            state = simulate(pool.recipe[i], target[i], i+1, process, version=JOINT_VERSION)
            history[i, p] = dict(diagnostics(state), hours=state["age"]["hours"])
        rounds.append({
            "ids": [i+1 for i, _ in batch], "profiles": [p+1 for _, p in batch],
            "process": [{k: history[pair][k] for k in METRICS} for pair in batch],
            "hours": [history[pair]["hours"] for pair in batch],
            "best": max(row["hours"] for row in history.values()), "calls": calls,
        })

    leaders = _leaders(method, seed, tuple(map(tuple, pool.recipe)), tuple(target))
    peak = leaders[0][0]
    best = rounds[-1]["best"]
    top = sorted(history, key=lambda pair: -history[pair]["hours"])[:3]
    reached = next((k*BATCH for k, r in enumerate(rounds, 1) if r["best"] >= .9*peak), None)
    return {"strategy": strategy, "seed": seed, "rounds": rounds,
            "recommended": [[i+1, p+1] for i, p in top],
            "ranking": {"peak": peak, "top": [[i, p] for _, i, p in leaders]},
            "hit": any((i-1, p-1) in history for _, i, p in leaders),
            "best": best, "regret": peak-best, "n_to_90pct": reached}
