"""Finite-pool replay. Only ReplayLab and post-campaign scoring see untested 85 C labels."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from process_lab import simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_sdl"))
from llm_agent import make_llm_backend
from planners import HeteroscedasticGP, _expected_improvement
sys.path.pop(0)

DATA = Path(__file__).parent / "data"
BATCH = 4
ROUNDS = 3
BASELINES = ("random", "hot", "bo", "mf_bo")
LLMS = ("llm", "llm_bo", "blind_llm", "blind_llm_bo")


@dataclass(frozen=True)
class Pool:
    recipe: np.ndarray
    temps: tuple[int, ...]
    hot: np.ndarray


def load(name):
    with (DATA / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != list(range(1, 65)):
        raise ValueError("Expected ordered IDs 1–64")
    temps = tuple(t for t in (100, 140) if f"hours_{t}" in rows[0])
    recipe = np.array([[float(r[k]) for k in ("K", "Rb", "Cs", "MA", "FA", "I")] for r in rows])
    hot = np.array([[float(r[f"hours_{t}"]) for t in temps] for r in rows])
    target = np.array([float(r["hours_85"]) for r in rows])
    if not all(np.isfinite(x).all() for x in (recipe, hot, target)) or min(hot.min(), target.min()) <= 0:
        raise ValueError("Expected finite features and positive lifetimes")
    return Pool(recipe, temps, hot), target


class ReplayLab:
    def __init__(self, target, pool=None, process=None):
        self._target = target
        self.pool = pool
        self.process = process
        self.records = {}
        self.seen = {}

    def observe(self, batch):
        if len(self.seen) >= BATCH * ROUNDS:
            raise ValueError("Budget exhausted")
        if len(batch) != BATCH or len(set(batch)) != BATCH or any(
            type(i) is not int or not 0 <= i < len(self._target) or i in self.seen for i in batch
        ):
            raise ValueError("Expected four distinct untested indices")
        if self.process is None:
            self.seen.update((i, float(self._target[i])) for i in batch)
            return
        measured = {i: simulate(self.pool.recipe[i], self._target[i], i+1, self.process) for i in batch}
        self.records.update(measured)
        self.seen.update((i, result["age"]["hours"]) for i, result in measured.items())

    def evaluation_values(self):
        if self.process is None:
            return self._target
        # Score against the same virtual process after all experimental decisions.
        return np.array([self.seen[i] if i in self.seen else
                         simulate(self.pool.recipe[i], ref, i+1, self.process)["age"]["hours"]
                         for i, ref in enumerate(self._target)])


def hot_scores(pool):
    # Equal weight for each temperature, irrespective of its absolute time scale.
    return np.argsort(np.argsort(pool.hot, axis=0), axis=0).mean(axis=1)


def expected_improvement(pool, seen, transfer=False):
    features = pool.recipe
    if transfer:
        aux = np.log(pool.hot)
        aux = (aux - aux.min(0)) / np.maximum(np.ptp(aux, axis=0), 1e-9)
        features = np.column_stack([features, aux])
    return fit_ei(features, seen)


def fit_ei(features, seen):
    y = np.log(list(seen.values()))
    gp = HeteroscedasticGP()
    gp.fit(features[list(seen)].tolist(), y.tolist(), [1e-4] * len(y))
    mean, std = gp.predict(features.tolist())
    return _expected_improvement(mean, std, y.max())


PROVIDERS = ("codex", "claude", "agy")
SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "integer"},
                           "minItems": BATCH, "maxItems": BATCH}},
    "required": ["ids"],
    "additionalProperties": False,
}


def cli_backend(provider, schema=SELECTION_SCHEMA):
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported CLI provider: {provider}")
    return make_llm_backend(provider, json_schema=schema)


def request_batch(backend, pool, seen, available, scores, blind):
    # Aliases are independent of both source IDs and warm-start order.
    labels = "A B C D E F" if blind else "K Rb Cs MA FA I"
    title = "coded material" if blind else "perovskite film (Pb=1)"
    fields = " ".join(f"T{t}" for t in pool.temps)
    prompt = (
        f"Select exactly 4 untested {title} IDs to maximize the best observed T85 (hours to 20% decay). "
        f"You have {(BATCH * ROUNDS - len(seen)) // BATCH} batches left including this one. "
        "Use the measured rows to infer which compositions work. Higher-temperature lifetimes "
        "are proxies and can mislead. Balance exploitation and diversity. "
        "Composition columns are molar amounts times 100. "
        "Return a JSON object with key ids containing four distinct untested IDs.\n"
        f"ID {labels} {fields} T85"
    )
    if scores is not None:
        prompt += " EI_rank (1=highest expected improvement from composition-only GP)"
    rows = []
    for j, i in enumerate(available, 1):
        values = [j, *np.rint(pool.recipe[i] * 100).astype(int), *np.round(pool.hot[i], 2)]
        values.append(round(seen[i], 2) if i in seen else "?")
        rows.append(" ".join(map(str, values)))
    choices = [j for j, i in enumerate(available, 1) if i not in seen]
    if scores is not None:
        ranked = sorted(choices, key=lambda j: -scores[available[j-1]])
        for rank, j in enumerate(ranked, 1):
            rows[j-1] += f" {rank}"
    prompt += "\nMeasured:\n" + "\n".join(r for j, r in enumerate(rows, 1) if j not in choices)
    prompt += "\nUntested:\n" + "\n".join(rows[j-1] for j in choices)

    def decode(reply):
        ids = reply.get("ids") if isinstance(reply, dict) else None
        if (isinstance(ids, list) and len(ids) == BATCH and
                all(type(j) is int and j in choices for j in ids) and len(set(ids)) == BATCH):
            return [available[j-1] for j in ids]

    return request_selection(backend, prompt, decode, "Return four unique untested IDs in the ids array.")


def request_selection(backend, prompt, decode, correction):
    system = "Choose the next experimental batch from the supplied table. Use only this data."
    calls = []
    for _ in range(3):
        context = json.dumps({"task": prompt}, ensure_ascii=False)
        start = time.perf_counter()
        raw = backend.complete(system, context)
        calls.append({"seconds": time.perf_counter() - start,
                      "usage": backend.last_metadata.get("usage"), "response": raw,
                      "prompt_sha256": hashlib.sha256((system + context).encode()).hexdigest(),
                      "backend": backend.provider})
        try:
            reply = json.loads(raw)
        except json.JSONDecodeError:
            reply = None
        batch = decode(reply)
        if batch is not None:
            return batch, calls
        prompt += "\nPrevious selection invalid. " + correction
    raise ValueError(f"Invalid model output after three attempts: {calls}")


def campaign(pool, target, strategy, seed, backend=None, *, process=None):
    if strategy not in BASELINES + LLMS:
        raise ValueError(strategy)
    if strategy in LLMS and backend is None:
        raise ValueError("LLM strategy requires a CLI backend")
    lab = ReplayLab(target, pool, process)
    order = np.random.default_rng(seed).permutation(len(target)).tolist()
    aliases = np.random.default_rng([seed, 1]).permutation(len(target)).tolist()
    trace = []
    for step in range(ROUNDS):
        calls = []
        seen = lab.seen.copy()
        remaining = [i for i in order if i not in seen]
        if not step or strategy == "random":
            batch = remaining[:BATCH]
        elif strategy in LLMS:
            scores = expected_improvement(pool, seen) if strategy.endswith("_bo") else None
            batch, calls = request_batch(backend, pool, seen, aliases, scores, strategy.startswith("blind"))
        else:
            scores = hot_scores(pool) if strategy == "hot" else expected_improvement(pool, seen, strategy == "mf_bo")
            batch = sorted(remaining, key=lambda i: -scores[i])[:BATCH]
        lab.observe(batch)
        trace.append({"ids": [i+1 for i in batch], "hours": [lab.seen[i] for i in batch],
                      "best": max(lab.seen.values()), "calls": calls})

        if process is not None:
            trace[-1]["process"] = [{
                "mix_error": lab.records[i]["mix"]["deviation"],
                "thickness_nm": lab.records[i]["coat"]["mean_nm"],
                "conversion": lab.records[i]["anneal"]["conversion"],
                "damage": lab.records[i]["anneal"]["damage"],
            } for i in batch]

    target = lab.evaluation_values()
    top = sorted(lab.seen, key=lab.seen.get, reverse=True)[:3]
    peak = float(target.max())
    best = lab.seen[top[0]]
    reached = next((BATCH * k for k, step in enumerate(trace, 1) if step["best"] >= 0.9 * peak), None)
    return {"strategy": strategy, "seed": seed, "rounds": trace, "recommended": [i+1 for i in top],
            "best": best, "regret": peak - best, "hit": best >= float(np.sort(target)[-3]),
            "n_to_90pct": reached}
