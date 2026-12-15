"""Train, test, and compare the two dynamics runs on a single CPU thread."""
import argparse
import csv
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch

from learn import fit, training_distances
from physics import CUTOFF, DTYPE, R_MIN, SWITCH, State, initial, lennard_jones, verlet


def write_rows(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def benchmark(cell, positions, model):
    # Alternate order and use identical snapshots for both methods.
    methods = {"lj": None, "mlp": model}
    timings = {name: [] for name in methods}
    for repeat in range(8):
        for name in (list(methods) if repeat % 2 else reversed(methods)):
            start = time.perf_counter_ns()
            for pos in positions:
                cell.evaluate(pos, methods[name])
            if repeat:
                timings[name].append((time.perf_counter_ns() - start) / len(positions) / 1000)
    return {name: statistics.median(times) for name, times in timings.items()}


def simulate(args, model, out):
    n = args.side**2
    cell, pos, vel = initial(args.side, args.density, args.temperature, args.seed + 100)
    ref = State(pos, vel, *cell.evaluate(pos))
    ml = State(pos, vel, *cell.evaluate(pos, model))
    ref0, ml0 = ref.energy(), ml.energy()
    energy_errors, force_errors, frames, positions = [], [], [], []
    history = []
    for step in range(args.steps + 1):
        if step:
            ref = verlet(cell, ref, args.dt)
            ml = verlet(cell, ml, args.dt, model)
        # The LJ energy on the learned trajectory separates model error from NVE drift.
        true_ml_energy = cell.evaluate(ml.pos)[0].item() + ml.kinetic()
        rmsd = cell.wrap_delta(ml.pos - ref.pos).square().sum(dim=1).mean().sqrt().item()
        history.append([
            step, step * args.dt, ref.potential.item(), ref.kinetic(),
            ml.potential.item(), ml.kinetic(), (ref.energy() - ref0) / n,
            (ml.energy() - ml0) / n, (true_ml_energy - ref0) / n, rmsd,
        ])
        if step % args.stride == 0 or step == args.steps:
            positions.append(ref.pos)
            u, f = cell.evaluate(ref.pos, model)
            energy_errors.append((u - ref.potential).item() / n)
            force_errors.append(f - ref.forces)
            frames.append({
                "step": step,
                "lj": ref.pos.round(decimals=5).tolist(),
                "mlp": ml.pos.round(decimals=5).tolist(),
            })
    write_rows(out / "dynamics.csv", [
        "step", "time", "lj_U", "lj_K", "mlp_U", "mlp_K", "lj_delta_E_per_atom",
        "mlp_delta_E_per_atom", "lj_on_mlp_delta_E_per_atom", "position_rmsd",
    ], history)
    (out / "trajectory.json").write_text(json.dumps(frames, separators=(",", ":")))
    forces = torch.stack(force_errors)
    indices = torch.linspace(0, len(positions) - 1, 64).round().long().tolist()
    timings = benchmark(cell, [positions[idx] for idx in indices], model)
    metrics = {
        "box_length": cell.length, "test_frames": len(frames),
        "energy_mae_per_atom": statistics.mean(map(abs, energy_errors)),
        "force_component_mae": forces.abs().mean().item(),
        "force_component_rmse": forces.square().mean().sqrt().item(),
        "max_abs_delta_E_per_atom": {
            key: max(abs(row[col]) for row in history)
            for key, col in (("lj", 6), ("mlp", 7), ("lj_on_mlp", 8))
        },
        "final_position_rmsd": history[-1][-1],
        "median_us_per_evaluation": timings,
        "mlp_over_lj_time": timings["mlp"] / timings["lj"],
    }
    return metrics, frames, history


def run(args):
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    r = training_distances(args.seed)
    write_rows(out / "training.csv", ["r", "energy", "force"], zip(
        r.tolist(), *(v.tolist() for v in lennard_jones(r))))
    start = time.perf_counter()
    model, losses = fit(r, args.iterations, args.seed)
    train_seconds = time.perf_counter() - start
    torch.save(model.state_dict(), out / "model.pt")
    write_rows(out / "loss.csv", ["closure_call", "loss"], enumerate(losses, start=1))
    grid = torch.linspace(R_MIN, CUTOFF, 501, dtype=DTYPE)
    curves = torch.stack((grid, *lennard_jones(grid), *model.predict(grid)), dim=1).tolist()
    write_rows(out / "pair.csv", ["r", "lj_U", "lj_F", "mlp_U", "mlp_F"], curves)
    metrics, frames, history = simulate(args, model, out)
    summary = {
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "torch": torch.__version__, "python": platform.python_version(),
        "device": "cpu", "threads": torch.get_num_threads(),
        "r_min": R_MIN, "switch": SWITCH, "cutoff": CUTOFF,
        "train_pairs": len(r), "train_seconds": train_seconds,
        "loss_evaluations": len(losses), **metrics,
    }
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(result + "\n")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    data = {
        "summary": summary, "frames": frames, "curves": curves,
        "drift": [[row[0], row[6], row[7], row[8]] for row in history],
    }
    report = template.replace("__EXPERIMENT__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    (out / "report.html").write_text(report, encoding="utf-8")
    print(result)
    print((out / "report.html").resolve())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=10, help="Atoms along each side")
    parser.add_argument("--density", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=0.35, help="Initial reduced temperature")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--stride", type=int, default=10, help="Frame and test sampling interval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=800, help="L-BFGS iteration limit")
    parser.add_argument("--output", type=Path, default=Path("outputs/lj"))
    args = parser.parse_args(argv)
    if min(args.steps, args.side, args.stride, args.iterations) < 1:
        parser.error("steps, side, stride and iterations must be positive")
    if not all(map(math.isfinite, (args.temperature, args.density, args.dt))):
        parser.error("parameters must be finite")
    if args.temperature < 0 or args.density <= 0 or args.dt <= 0:
        parser.error("expected temperature >= 0, density > 0 and dt > 0")
    if args.side / math.sqrt(args.density) <= 2 * CUTOFF:
        parser.error("box must exceed twice the cutoff, increase --side or reduce --density")
    return args


if __name__ == "__main__":
    run(parse_args())
