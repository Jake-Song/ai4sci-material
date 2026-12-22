"""Fixed evaluation: train a candidate on several seeds, score it, and decide acceptance.

Run as a script, this file is the worker for one seed. Candidate code only ever executes in
that subprocess and receives plain arrays, never the reference potential.
"""
import argparse
import ast
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHYSICS = ROOT.parent / "01_atomic_potential"

SEARCH_SEEDS = tuple(range(42, 50))
SEALED_SEEDS = tuple(range(1000, 1008))
# (density, temperature, trajectory seed). Sealed states are only used once, after the search.
SEARCH_STATES = ((0.70, 0.35, 142),)
SEALED_STATES = ((0.60, 0.50, 2001), (0.80, 0.45, 2002))
SPLITS = {"search": (SEARCH_SEEDS, SEARCH_STATES), "sealed": (SEALED_SEEDS, SEALED_STATES)}

DT = 0.002
REFERENCE_STEPS, REFERENCE_STRIDE = 3000, 30
MD_STEPS = 1000
WORKER_TIMEOUT = 90
GATES = {
    "max_abs_delta_E_per_atom": 1e-4,  # About 4x the drift of the reference dynamics.
    "train_cpu_seconds": 12.0,
    "time_over_lj": 4.0,
    "cutoff_residual": 1e-8,
    "batch_dependence": 1e-9,
}
ALLOWED_IMPORTS = {"torch", "math"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "breakpoint", "input"}
FORBIDDEN_ATTRIBUTES = {"load", "save", "hub", "package", "multiprocessing", "distributed",
                        "utils", "os", "sys"}


def check_source(source: str) -> str | None:
    """Catch accidental escapes from the rules. This is a lint, not a security sandbox."""
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        return f"syntax error: {err}"
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."] + [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] not in ALLOWED_IMPORTS or FORBIDDEN_ATTRIBUTES & set(parts[1:]):
                return f"import not allowed: {name}"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"name not allowed: {node.id}"
        if isinstance(node, ast.Attribute) and (
            node.attr in FORBIDDEN_ATTRIBUTES
            or (node.attr.startswith("__") and node.attr != "__init__")
        ):
            return f"attribute not allowed: {node.attr}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "fit" for n in tree.body):
        return "fit(r, u, f, seed) is missing"
    return None


def worker(path: Path, seed: int, states) -> dict:
    sys.path.insert(0, str(PHYSICS))
    import torch
    from learn import training_distances
    from physics import CUTOFF, R_MIN, State, initial, lennard_jones, verlet

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("candidate", path)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)

    r = training_distances(seed)
    u, f = lennard_jones(r)
    start = time.process_time()
    module = candidate.fit(r.clone(), u.clone(), f.clone(), seed)
    train_seconds = time.process_time() - start
    module = module.eval().requires_grad_(False)

    class Conservative:
        """Forces always come from the energy, whatever the candidate defines."""
        def predict(self, distances):
            x = distances.detach().requires_grad_()
            energy = module(x)
            if energy.shape != x.shape or energy.dtype != x.dtype:
                raise ValueError("model must map float64 distances to energies of the same shape")
            return energy.detach(), -torch.autograd.grad(energy.sum(), x)[0]

    model = Conservative()
    end_u, end_f = model.predict(torch.tensor([CUTOFF], dtype=r.dtype))
    probe = torch.linspace(R_MIN, CUTOFF, 101, dtype=r.dtype)
    batch = (model.predict(probe)[0][::7] - model.predict(probe[::7])[0]).abs().max().item()

    energy_errors, force_errors, drifts, ratios = [], [], [], []
    for density, temperature, traj_seed in states:
        cell, pos, vel = initial(10, density, temperature, traj_seed)
        n = len(pos)
        start_state = ref = State(pos, vel, *cell.evaluate(pos))
        frames = [ref]
        for step in range(1, REFERENCE_STEPS + 1):
            ref = verlet(cell, ref, DT)
            if step % REFERENCE_STRIDE == 0:
                frames.append(ref)
        timing = {"lj": [], "model": []}
        for frame in frames:
            t0 = time.process_time_ns()
            cell.evaluate(frame.pos)
            t1 = time.process_time_ns()
            pred_u, pred_f = cell.evaluate(frame.pos, model)
            timing["lj"].append(t1 - t0)
            timing["model"].append(time.process_time_ns() - t1)
            energy_errors.append(abs((pred_u - frame.potential).item()) / n)
            force_errors.append((pred_f - frame.forces).abs().mean().item())
        ratios.append(statistics.median(timing["model"]) / statistics.median(timing["lj"]))
        state = State(start_state.pos, start_state.vel, *cell.evaluate(start_state.pos, model))
        e0 = state.energy()
        for _ in range(MD_STEPS):
            state = verlet(cell, state, DT, model)
            drifts.append(abs(state.energy() - e0) / n)
    result = {
        "force_mae": statistics.mean(force_errors),
        "energy_mae": statistics.mean(energy_errors),
        "max_abs_delta_E_per_atom": max(drifts),
        "train_cpu_seconds": train_seconds,
        "time_over_lj": max(ratios),
        "cutoff_residual": max(end_u.abs().item(), end_f.abs().item()),
        "batch_dependence": batch,
        "parameters": sum(p.numel() for p in module.parameters()),
    }
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError(f"nonfinite metric: {result}")
    return result


def run_worker(path: Path, seed: int, split: str) -> dict:
    # Candidate code does not need credentials, so it gets a minimal environment.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
    env |= {"OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, str(ROOT / "harness.py"), str(path), str(seed), split]
    try:
        done = subprocess.run(command, capture_output=True, text=True, env=env,
                              timeout=WORKER_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {WORKER_TIMEOUT} s"}
    if done.returncode:
        return {"error": "\n".join(done.stderr.strip().splitlines()[-4:])[-600:]}
    return json.loads(done.stdout.strip().splitlines()[-1])


def evaluate(path: Path, split: str = "search", workers: int = 8) -> dict:
    """Score a candidate. `failure` is None only if every seed runs and passes every gate."""
    problem = check_source(path.read_text())
    if problem:
        return {"failure": problem}
    seeds, _ = SPLITS[split]
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(lambda seed: run_worker(path, seed, split), seeds))
    errors = [f"seed {s}: {r['error']}" for s, r in zip(seeds, runs) if "error" in r]
    if errors:
        return {"failure": f"{len(errors)}/{len(seeds)} seeds failed. {errors[0]}"}
    force = [run["force_mae"] for run in runs]
    summary = {
        "force_mae_median": statistics.median(force),
        "force_mae_min": min(force), "force_mae_max": max(force), "force_mae_by_seed": force,
        "energy_mae_median": statistics.median(run["energy_mae"] for run in runs),
        "parameters": runs[0]["parameters"],
    }
    worst = {key: max(run[key] for run in runs) for key in GATES}
    broken = [f"{k}={worst[k]:.3g} > {limit:g}" for k, limit in GATES.items() if worst[k] > limit]
    return summary | {"worst": worst, "failure": "gate: " + ", ".join(broken) if broken else None}


def decide(best: dict, new: dict) -> tuple[bool, str]:
    """Accept if the mean paired log error ratio is below zero by two standard errors."""
    if new["failure"]:
        return False, new["failure"]
    logs = [math.log(b / a) for a, b in zip(best["force_mae_by_seed"], new["force_mae_by_seed"])]
    mean = statistics.mean(logs)
    error = statistics.stdev(logs) / math.sqrt(len(logs))
    text = (f"force MAE x{math.exp(mean):.3f} vs best "
            f"(2 SE range x{math.exp(mean - 2 * error):.3f} to x{math.exp(mean + 2 * error):.3f})")
    return mean + 2 * error < 0, text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate one seed and print JSON")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("split", choices=SPLITS)
    args = parser.parse_args()
    print(json.dumps(worker(args.candidate, args.seed, SPLITS[args.split][1])))
