"""Run matched AI Scientist campaigns. By default no network or model calls."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scientist.blind import blind_state
from scientist.metrics import summarize
from scientist.planner import (
    ANSWERS,
    SCHEMA,
    SYSTEM,
    Planner,
    context,
    final_request,
    options,
    request_key,
)

from common.artifacts import OUTPUTS, ROOT, write_json, write_text
from common.llm import PROVIDERS, reasoning_effort
from common.runtime import configure_cpu
from common.sdl import TASKS, domain, new_lab

# Only the predefined bundles participate in the aggregate score.
TRACK = {
    "random": "random",
    "screen": "balanced",
    "balanced": "balanced",
    "cost_bo": "active",
    "info": "active",
}


def fingerprint(tasks, film=None, blind=False):
    paths = [Path(domain(t).__file__) for t in tasks]
    paths += [Path(__file__).resolve().with_name(name) for name in ("metrics.py", "planner.py")]
    if blind:
        paths.append(Path(__file__).resolve().with_name("blind.py"))
    if film is not None:
        if film.get("method") not in ("drop", "spin"):
            raise ValueError("Unknown film coating")
        paths += [Path(__file__).resolve().with_name("film_recovery.py"),
                  Path(__file__).resolve().with_name("process_lab.py"),
                  Path(__file__).resolve().with_name("data") / (film["method"] + ".csv")]
    if "design" in tasks:
        paths += [domain("design").DATA / f"{m}.csv" for m in ("drop", "spin")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def jobs(spec):
    for task in spec["selected"]:
        module = domain(task)
        policies = dict(module.POLICIES)
        for provider in spec["providers"]:
            for mode in ("llm", "hybrid"):
                policies[f"{provider}/{mode}"] = f"{provider} · {mode}"
        for method in ("drop", "spin") if task == "design" else (None,):
            for policy, label in policies.items():
                track = policy if "/" in policy else TRACK.get(policy)
                if task == "design" and policy == "info":
                    track = None
                for seed in range(spec["seeds"]):
                    settings = {"seed": seed, "budget": spec["budgets"][task]}
                    if task == "recovery" and "film" in spec:
                        settings["film"] = spec["film"]
                    if method:
                        settings.update(
                            method=method,
                            cost100=spec["costs"]["100"],
                            cost140=spec["costs"]["140"],
                        )
                    job = {
                        "task": task,
                        "settings": settings,
                        "policy": policy,
                        "label": label,
                        "track": track,
                    }
                    if "/" in policy:
                        job["identity"] = spec["providers"][policy.split("/")[0]]
                        if task == "recovery" and spec.get("blind"):
                            job["blind"] = True
                    yield job


def campaign(job, planners, *, replay=None):
    task, policy = job["task"], job["policy"]
    lab = new_lab(task, job["settings"])
    actions, requests = [], []
    agent = "/" in policy
    if agent:
        provider, mode = policy.split("/")
        base = "cost_bo" if task == "design" else "info"
    if replay is not None and any(replay[k] != v for k, v in job.items()):
        raise ValueError("Campaign settings mismatch")
    while not lab.done:
        i = len(actions)
        if replay is not None and i >= len(replay["actions"]):
            raise ValueError("Incomplete campaign")
        if agent:
            advice = lab.choose(base) if mode == "hybrid" else None
            visible = blind_state(lab.public()) if job.get("blind") else lab.public()
            if replay is None:
                action, key = planners[provider].select(task, visible, advice)
            else:
                choices = options(task, visible)
                action = replay["actions"][i]
                if action not in choices:
                    raise ValueError("Invalid recorded choice")
                key = None
                if len(choices) > 1:
                    prompt = context(task, visible, choices, advice)
                    key = request_key(job["identity"], SYSTEM, SCHEMA, prompt)
            requests.append({"key": key, "advice": advice})
        else:
            action = lab.choose(policy)
        lab.step(action)
        actions.append(action)
    # Seal the submitted hypothesis before the evaluation reveals the oracle.
    if agent and task in ANSWERS:
        if replay is None:
            answer, key = planners[provider].submit(task, lab.public(), mode == "hybrid")
        else:
            answer = replay["answer"]
            key = request_key(job["identity"], *final_request(task, lab.public(), mode == "hybrid"))
    score = lab.evaluate()
    state = lab.public()
    record = dict(
        job,
        actions=actions,
        requests=requests,
        history=state["history"],
        spent=state["spent"],
        score=score,
    )
    if agent and task in ANSWERS:
        record.update(answer=answer, answer_key=key, direct=lab.grade_submission(answer))
        if replay is None:
            planners[provider].remember(key, answer)
    if task == "discovery":
        record["scenario"] = state["level"]
    if task == "recovery":
        record["scenario"] = state["causes"][score["truth"]]
    if replay is not None and replay != record:
        raise ValueError(f"Campaign replay mismatch for {job}")
    return record


def encode(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def run(args):
    with reasoning_effort(args.effort):
        return _run(args)


def _run(args):
    root = args.out
    path = root / "runs.jsonl"
    if args.replay:
        with path.open(encoding="utf-8") as f:
            spec = json.loads(next(f))
            if args.film and args.film != spec.get("film"):
                raise ValueError("Requested film does not match archive")
            if args.blind and not spec.get("blind"):
                raise ValueError("Expected a blind archive")
            sources = fingerprint(spec["selected"], spec.get("film"), spec.get("blind", False))
            if spec["version"] != 1 or sources != spec["sources"]:
                raise ValueError("Engine or data changed since run")
            runs = [
                campaign(job, {}, replay=json.loads(line))
                for job, line in zip(jobs(spec), f, strict=True)
            ]
    else:
        planners = {p: Planner(p, root / "cache") for p in args.providers}
        spec = {
            "version": 1,
            "seeds": args.seeds,
            "selected": args.tasks,
            "sources": fingerprint(args.tasks, args.film, args.blind),
            **({"blind": True} if args.blind else {}),
            **({"film": args.film} if args.film else {}),
            "providers": {p: a.identity for p, a in planners.items()},
            "budgets": {t: getattr(args, t + "_budget") for t in args.tasks},
            "costs": {"85": 10, "100": args.cost100, "140": args.cost140},
        }
        runs = []
        for job in jobs(spec):
            if job["settings"]["seed"] == 0:
                print(job["task"], job["settings"].get("method", ""), job["policy"], flush=True)
            runs.append(campaign(job, planners))
    summary = summarize(spec, runs)
    if not args.replay:
        write_text(path, encode(spec) + "".join(map(encode, runs)))
    write_json(root / "summary.json", summary)
    print(f"{len(runs)} campaigns · {root / 'summary.json'}")
    for row in summary["leaderboard"]:
        print(
            f"{row['label']:15} {row['total']:.2f}  ",
            "  ".join(f"{k} {v:.2f}" for k, v in row["scores"].items()),
        )
    return summary


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument(
        "--seeds", type=int, help="Default 250 numerical seeds or 1 with live providers"
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=PROVIDERS,
        default=[],
        help="Also run live CLI planners, both llm and hybrid, on every seed",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--effort", choices=("low", "high"), help="Reasoning effort for all CLI calls")
    parser.add_argument("--blind", action="store_true",
                        help="Hide fault equations and probe effects from film recovery planners")
    parser.add_argument("--film", choices=("drop", "spin"),
                        help="Use Lab 01 film-v2 for recovery instead of the index model")
    parser.add_argument("--film-id", type=int, choices=range(1, 65), metavar="1..64")
    parser.add_argument("--cost100", type=int, default=3)
    parser.add_argument("--cost140", type=int, default=1)
    for task, (_, _, default) in TASKS.items():
        parser.add_argument(f"--{task}-budget", type=int, default=default)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Recheck archived actions and outcomes without inference",
    )
    args = parser.parse_args(argv)
    if args.film_id is not None and not args.film:
        parser.error("--film-id requires --film")
    if args.film:
        if "recovery" not in args.tasks:
            parser.error("--film requires the recovery task")
        args.film = {"method": args.film, "id": args.film_id or 46}
    if args.blind and not args.replay and not (args.film and args.providers):
        parser.error("--blind requires --film and --providers for live recovery")
    if args.blind and args.out is None:
        args.out = OUTPUTS / "scientist_film_blind"
    if args.out is None:
        args.out = OUTPUTS / ("scientist_film" if args.film else "scientist")
    if args.seeds is None:
        args.seeds = 1 if args.providers else 250
    if args.seeds < 1 or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use positive --seeds and select each task once")
    if len(set(args.providers)) != len(args.providers) or (args.providers and args.replay):
        parser.error("Use unique providers only when running live")
    return args


if __name__ == "__main__":
    configure_cpu()
    run(arguments())
