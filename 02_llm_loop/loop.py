"""Evaluate one proposed change at a time, then keep or revert it.

An LLM agent session edits RUN/workspace/candidate.py and calls `step`. `random` runs the same
rule with random hyperparameters, and `final` compares finished runs on the sealed set.
"""
import argparse
import hashlib
import json
import random
import re
import shutil
import time
from pathlib import Path

from harness import PHYSICS, ROOT, SPLITS, decide, evaluate

FIXED_FILES = [ROOT / n for n in ("harness.py", "loop.py", "program.md", "candidate.py")] + [
    PHYSICS / n for n in ("physics.py", "learn.py")]
PROPOSAL_FIELDS = ("hypothesis", "change", "risk")
SPACE = {
    "WIDTH": lambda rng: rng.choice([8, 16, 24, 32, 48]),
    "DEPTH": lambda rng: rng.choice([1, 2, 3]),
    "ACTIVATION": lambda rng: rng.choice(["Tanh", "SiLU", "GELU", "Softplus"]),
    "ITERATIONS": lambda rng: rng.choice([400, 800, 1200, 1600, 2000]),
    "HISTORY": lambda rng: rng.choice([10, 20, 50, 100]),
    "FORCE_WEIGHT": lambda rng: round(10 ** rng.uniform(-1, 1), 3),
}


def fingerprint() -> str:
    digest = hashlib.sha256()
    for path in FIXED_FILES:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def describe(trials: list[dict]) -> str:
    lines = []
    for t in trials:
        res = t["result"]
        lines.append(f"## Trial {t['trial']}: {'KEPT' if t['accepted'] else 'REVERTED'}")
        lines += [f"- {k}: {v}" for k, v in t["proposal"].items()]
        lines.append(f"- outcome: {t['reason']}")
        if "force_mae_median" in res:
            lines.append(
                f"- force MAE median {res['force_mae_median']:.3g} "
                f"(range {res['force_mae_min']:.3g} to {res['force_mae_max']:.3g}), "
                f"parameters {res['parameters']}, worst over seeds: "
                + ", ".join(f"{k} {v:.2g}" for k, v in res["worst"].items()))
    return "\n".join(lines)


class Run:
    """A search whose whole state is on disk, so every step can be a separate command."""

    def __init__(self, out: Path):
        self.out = out
        self.live, self.best = out / "workspace" / "candidate.py", out / "best.py"
        self.log, self.lock = out / "log.jsonl", out / "fixed.sha256"

    def trials(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def start(self) -> None:
        if self.out.exists():
            raise SystemExit(f"{self.out} exists. Choose another folder.")
        self.live.parent.mkdir(parents=True)
        shutil.copy(ROOT / "candidate.py", self.live)
        shutil.copy(self.live, self.best)
        self.lock.write_text(fingerprint())
        begin = time.time()
        result = evaluate(self.live)
        if result["failure"]:
            raise SystemExit(f"baseline failed: {result['failure']}")
        self.record(0, dict.fromkeys(PROPOSAL_FIELDS, "baseline"), result, True, "baseline", begin)

    def step(self, proposal: dict) -> None:
        """Score the edited workspace once. Every call uses up a trial, including failures."""
        if fingerprint() != self.lock.read_text():
            raise SystemExit("Harness, rules or baseline changed since this run started.")
        if [p.name for p in self.live.parent.iterdir()] != ["candidate.py"]:
            raise SystemExit("The workspace may only contain candidate.py.")
        if self.live.read_bytes() == self.best.read_bytes():
            raise SystemExit("candidate.py is identical to the current best.")
        trials, begin = self.trials(), time.time()
        result = evaluate(self.live)
        kept = [t["result"] for t in trials if t["accepted"]][-1]
        accepted, reason = decide(kept, result)
        self.record(len(trials), proposal, result, accepted, reason, begin)
        shutil.copy(*((self.live, self.best) if accepted else (self.best, self.live)))

    def record(self, number, proposal, result, accepted, reason, begin) -> None:
        shutil.copy(self.live, self.out / f"trial_{number:02d}.py")
        trial = {"trial": number, "accepted": accepted, "reason": reason, "proposal": proposal,
                 "result": result, "seconds": time.time() - begin}
        with self.log.open("a") as stream:
            stream.write(json.dumps(trial, ensure_ascii=False) + "\n")
        print(describe([trial]), flush=True)


def randomize(path: Path, rng: random.Random) -> dict:
    values = {name: draw(rng) for name, draw in SPACE.items()}
    source = (ROOT / "candidate.py").read_text()
    for name, value in values.items():
        source, count = re.subn(rf"(?m)^{name} = .*$", f"{name} = {json.dumps(value)}", source)
        assert count == 1, name
    path.write_text(source)
    return {"hypothesis": "random search", "change": json.dumps(values), "risk": "not stated"}


def sealed(args) -> None:
    """Compare final candidates once on unseen training seeds and thermodynamic states."""
    if args.output.exists():
        raise SystemExit(f"{args.output} exists. The sealed set is meant to be used once.")
    files = {"baseline": ROOT / "candidate.py"} | {
        str(p): p / "best.py" if p.is_dir() else p for p in args.runs}
    results = {name: evaluate(path, "sealed") for name, path in files.items()}
    if results["baseline"]["failure"]:
        raise SystemExit(f"baseline failed: {results['baseline']['failure']}")
    report = {}
    for name, result in results.items():
        verdict = decide(results["baseline"], result) if name != "baseline" else (None, "baseline")
        report[name] = {"better_than_baseline": verdict[0], "comparison": verdict[1]} | result
        median = result.get("force_mae_median")
        print(f"{name}: {f'{median:.3e}' if median else '-'}  {verdict[1]}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"seeds": SPLITS["sealed"][0], "states": SPLITS["sealed"][1], "results": report}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("start", "history"):
        sub.add_parser(mode).add_argument("run", type=Path)
    p = sub.add_parser("step", help="score the edited workspace, then keep or revert it")
    p.add_argument("run", type=Path)
    for field in PROPOSAL_FIELDS:
        p.add_argument(f"--{field}", required=True)
    p = sub.add_parser("random")
    p.add_argument("run", type=Path)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--search-seed", type=int, default=0)
    p = sub.add_parser("final")
    p.add_argument("runs", type=Path, nargs="+", help="run folders or trial files")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "final":
        return sealed(args)
    run = Run(args.run)
    if args.mode == "start":
        run.start()
    elif args.mode == "history":
        print(describe(run.trials()))
    elif args.mode == "step":
        run.step({field: getattr(args, field) for field in PROPOSAL_FIELDS})
    else:
        run.start()
        rng = random.Random(args.search_seed)
        for _ in range(args.trials):
            run.step(randomize(run.live, rng))


if __name__ == "__main__":
    main()
