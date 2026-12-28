"""Lab 07 fault isolation with fresh Lab 01 film-v2 runs for each specimen."""

import csv
from dataclasses import asdict, replace
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np

from .recovery import CAUSES, COSTS, PROBES, REPAIR, VERIFY, RecoveryLab

film_lab = import_module("labs.01_real_sdl.process_lab")
DATA = Path(film_lab.__file__).parent / "data"
DEFAULT_ID = 46
CAUSE_KEYS = tuple(CAUSES)
# Five representative severities, shared by all possible faults.
STRENGTHS = (13.6, 16.8, 20., 23.2, 26.4)
FEATURES = ("deviation", "uniformity", "cv", "conversion")
# Approximate observation scales for the planner, not extra process noise.
SIGMA = np.array([6., .025, .06, .035, .065])


def configuration(film):
    if not isinstance(film, dict) or film.keys() - {
        "id", "method", "mix_minutes", "volume", "rpm", "temperature", "minutes"
    }:
        raise ValueError("Expected Lab 01 settings")
    sample_id = film.get("id", DEFAULT_ID)
    if type(sample_id) is not int or not 1 <= sample_id <= 64:
        raise ValueError("Invalid composition ID")
    return sample_id, film_lab.Process(
        **{"method": "spin", **{k: v for k, v in film.items() if k != "id"}}
    )


@lru_cache(maxsize=2)
def _recipes(method):
    with (DATA / f"{method}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != list(range(1, 65)):
        raise ValueError("Unexpected Lab 01 composition IDs")
    return tuple(
        (tuple(float(r[k]) for k in film_lab.COMPONENTS), float(r["hours_85"])) for r in rows
    )


def _fabricate(process, sample_id, cause=None, severity=0.):
    recipe, reference = _recipes(process.method)[sample_id - 1]
    # Humidity and aged reagent both inhibit conversion. A single film cannot
    # distinguish them. A fresh batch or a different shift breaks that ambiguity.
    disturbance = film_lab.Disturbance(
        iodine_loss=severity / 150 if cause == "dispenser" else 0.,
        mixing_rate=1 - severity / 34 if cause == "phase" else 1.,
        reaction_rate=1 - severity / 32 if cause in ("reagent", "environment") else 1.,
    )
    state = film_lab.simulate(recipe, reference, sample_id, process,
                              version=film_lab.JOINT_VERSION, disturbance=disturbance)
    mix, coat, heat = (state[k] for k in ("mix", "coat", "anneal"))
    return dict(id=sample_id, deviation=mix["deviation"], uniformity=mix["uniformity"],
                mean_nm=coat["mean_nm"], cv=coat["cv"], conversion=heat["conversion"],
                damage=heat["damage"], hours=state["age"]["hours"])


@lru_cache(maxsize=128)
def _baseline(process, sample_id):
    # Separate, pre-incident reference for each coating, composition and process.
    return float(np.mean([_fabricate(replace(process, seed=i), sample_id)["hours"]
                          for i in range(8)]))


def _vector(sample):
    return [sample["quality"], *(sample[k] for k in FEATURES)]


@lru_cache(maxsize=128)
def _templates(process, sample_id):
    """Public forward model at fixed calibration seeds, independent of the incident."""
    reference = _baseline(process, sample_id)

    def predict(cause=None, severity=0.):
        sample = _fabricate(process, sample_id, cause, severity)
        sample["quality"] = 100 * sample["hours"] / reference
        return _vector(sample)

    normal = np.array(predict())
    effects = np.array([[predict(c, s) for s in STRENGTHS] for c in CAUSE_KEYS])
    # Center templates on the calibrated mean instead of a particular noisy film.
    effects[:, :, 0] += 100 - normal[0]
    normal[0] = 100
    return normal, effects


def _drift(severity, index):
    return 1 + severity * (1 + .05 * index) / 100


class FilmRecoveryLab(RecoveryLab):
    def __init__(self, film, seed=0, budget=12):
        self.sample_id, self.process = configuration(film)
        self.control_id = 1 if self.sample_id != 1 else 2
        super().__init__(seed=seed, budget=budget)

    def _id(self, probe):
        return self.control_id if probe == "control" else self.sample_id

    def _read(self, probe, phase, cause, sample=0):
        # Independent streams keep repairs comparable across diagnostic paths.
        stream = ("normal", "incident", "diagnostic", "verify").index(phase)
        n = sum(r["phase"] == phase and r["action"] == probe for r in self._history)
        index = sum(r["phase"] in ("incident", "diagnostic") for r in self._history)
        rng = np.random.default_rng([self._seed, 101 + stream, list(PROBES).index(probe), n, sample])
        if cause in PROBES[probe][2]:
            cause = None
        factor = _drift(self._magnitude, index + sample) if cause == "sensor" else 1.
        factor *= rng.normal(1, .018)
        if probe == "standard":
            return {"quality": round(100 * factor, 2)}
        sid = self._id(probe)
        p = replace(self.process, seed=int(rng.integers(2**32)))
        result = _fabricate(p, sid, cause, self._magnitude)
        # Only the instrument reading is public. The unobserved T80 is never sent.
        result["hours"] *= factor
        result["reference_h"] = _baseline(self.process, sid)
        result["quality"] = round(100 * result["hours"] / result["reference_h"], 2)
        return result

    def _record(self, key, phase, price, values):
        # Keep the original recovery scoring contract, including the empty repair.
        super()._record(key, phase, price, [s["quality"] for s in values])
        self._history[-1]["samples"] = values

    def public(self):
        state = super().public()
        settings = asdict(self.process)
        settings.pop("seed")
        state["film"] = dict(settings, id=self.sample_id, control_id=self.control_id,
                             version=film_lab.JOINT_VERSION)
        model = state["model"]
        model.pop("noise_sd")
        model["effect"] = (
            "Quality = 100 * measured T80 (hours) / healthy mean for the same recipe and process. "
            "Standard plate reads 100. Relative instrument noise SD 1.8%. One fault s uniform "
            "12-28. Dispenser loses fraction s/150 of iodine, lowering the conversion ceiling "
            "and mean thickness and increasing thickness scatter. B phase separation multiplies "
            "mixing rate by 1-s/34. Reagent and environment each multiply conversion rate by "
            "1-s/32. Sensor multiplies readings by 1+s*(1+0.05*i)/100 from incident index i=0. "
            "Probes bypass listed faults only for that measurement. Fractions use scale 0-1."
        )
        return state

    def _predictions(self, probe, index):
        if probe == "standard":
            means = np.full((len(CAUSES), len(STRENGTHS), 1), 100.)
        else:
            normal, template = _templates(self.process, self._id(probe))
            means = template.copy()
            for cause in PROBES[probe][2]:
                means[CAUSE_KEYS.index(cause)] = normal
        means[CAUSE_KEYS.index("sensor"), :, 0] *= _drift(np.array(STRENGTHS), index)
        return means

    def _posterior(self, evidence):
        logp = np.zeros((len(CAUSES), len(STRENGTHS)))
        for i, row in enumerate(evidence):
            probe = row["action"]
            y = row["values"] if probe == "standard" else _vector(row["samples"][0])
            sigma = 2. if probe == "standard" else SIGMA
            error = (self._predictions(probe, i) - y) / sigma
            logp -= .5 * (error**2).sum(axis=2)
        weights = np.exp(logp - logp.max())
        return weights / weights.sum()

    def _information(self, probe, index, posterior):
        # Approximate information gain from the next quality reading, marginalizing s.
        means = self._predictions(probe, index)[:, :, 0]
        grid = np.arange(0, 241, 2)[:, None, None]
        sigma = 2. if probe == "standard" else SIGMA[0]
        density = np.exp(-.5 * ((grid - means) / sigma) ** 2)
        joint = (density / density.sum(axis=0) * posterior).sum(axis=2)
        independent = joint.sum(axis=1, keepdims=True) * posterior.sum(axis=1)
        return float((joint * (np.log(joint + 1e-200) - np.log(independent + 1e-200))).sum())

    def choose(self, policy):
        if self.done or self._diagnosis is not None or policy == "random":
            return super().choose(policy)
        available = self._remaining - REPAIR - VERIFY if self._remaining >= REPAIR else self._remaining
        probes = [k for k in PROBES if COSTS[k] <= available]
        if probes and policy == "random_probe":
            return super().choose("random")
        evidence = [r for r in self._history if r["phase"] in ("incident", "diagnostic")]
        if probes and policy == "balanced":
            return {"action": probes[(len(evidence) - 2) % len(probes)]}
        posterior = self._posterior(evidence)
        confidence = posterior.sum(axis=1)
        if not probes or (self._remaining >= REPAIR and confidence.max() >= .90):
            return {"action": "fix_" + CAUSE_KEYS[confidence.argmax()]}
        return {"action": max(probes, key=lambda k: self._information(k, len(evidence), posterior)
                              / COSTS[k])}
