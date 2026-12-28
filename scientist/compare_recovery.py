"""Compare validated Full/Blind archives without invoking providers or changing runs."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scientist import benchmark as bench
from common.artifacts import write_json, write_text
from common.sdl import domain


def load(root, blind):
    with (root / "runs.jsonl").open(encoding="utf-8") as stream:
        spec = json.loads(next(stream))
        if (spec["version"] != 1 or spec.get("blind", False) != blind or not spec.get("film")
                or "recovery" not in spec["selected"] or not spec["providers"]):
            raise ValueError("Expected a film recovery archive with the specified disclosure")
        if bench.fingerprint(spec["selected"], spec["film"], blind) != spec["sources"]:
            raise ValueError("Engine or data changed")
        runs = {}
        keys = set()
        for job, line in zip(bench.jobs(spec), stream, strict=True):
            if job["task"] != "recovery":
                continue
            record = bench.campaign(job, {}, replay=json.loads(line))
            for request in record["requests"]:
                if request["key"]:
                    keys.add(request["key"])
            runs[job["policy"], job["settings"]["seed"]] = record
    return spec, runs, keys


def detail(r):
    labels = domain("recovery").LABELS
    return {
        "spent": r["spent"],
        "probes": sum(h["phase"] == "diagnostic" for h in r["history"]),
        "recovered": r["score"]["recovered"],
        "correct": r["score"]["correct"],
        "calls": sum(bool(req["key"]) for req in r["requests"]),
        "path": " → ".join(labels[a["action"]] for a in r["actions"]),
    }


def compare(full_dir, blind_dir):
    full, original, old_keys = load(full_dir, False)
    blind, current, new_keys = load(blind_dir, True)
    if original.keys() != current.keys() or old_keys & new_keys:
        raise ValueError("Different campaign sets or overlapping model prompts")
    for field in ("film", "seeds", "providers"):
        if full[field] != blind[field]:
            raise ValueError(f"Different {field}")
    pairs = []
    for (policy, seed), old in original.items():
        new = current[policy, seed]
        if "/" not in policy:
            if old != new:
                raise ValueError("Changed numerical control")
            continue
        if (new["settings"] != old["settings"] or new["history"][:5] != old["history"][:5]
                or new["score"]["truth"] != old["score"]["truth"]):
            raise ValueError("Mismatched initial state")
        pairs.append(dict(policy=policy, seed=seed, cause=old["scenario"],
                          full=detail(old), blind=detail(new)))
    rows = []
    for policy in dict.fromkeys(p["policy"] for p in pairs):
        subset = [p for p in pairs if p["policy"] == policy]
        delta = [p["blind"]["spent"] - p["full"]["spent"] for p in subset]
        row = dict(policy=policy, delta=mean(delta), higher=sum(d > 0 for d in delta),
                   lower=sum(d < 0 for d in delta))
        for side in ("full", "blind"):
            group = [p[side] for p in subset]
            row[side] = {k: sum(r[k] for r in group) for k in ("recovered", "correct", "calls")}
            row[side].update({k: mean(r[k] for r in group) for k in ("spent", "probes")})
        rows.append(row)
    scenarios = Counter(cause for cause in {p["seed"]: p["cause"] for p in pairs}.values())
    return dict(rows=rows, pairs=pairs, scenarios=dict(scenarios), seeds=blind["seeds"],
                providers=blind["providers"], film=blind["film"], budget=blind["budgets"]["recovery"],
                full_keys=len(old_keys), blind_keys=len(new_keys))


def markdown(result):
    n, film = result["seeds"], result["film"]
    lines = [
        "# 박막 공정 복구 실험 · Full과 Blind 비교", "",
        f"{film['method']} #{film['id']} · 시드 {n}개 · 실험당 예산 {result['budget']}",
        " / ".join(f"{name} · {p['model']} ({p['effort']})" for name, p in result["providers"].items()),
        "", "Full은 고장별 수식과 점검 효과를 공개합니다. Blind는 모델에 공정 조건, 관측 기록, 행동과 비용만 제공합니다. "
        "두 조건 모두 Hybrid에는 공정 모형을 아는 수치 전략의 다음 행동 추천 한 건을 추가합니다.",
        "", "## 조건별 결과", "",
        "각 칸은 Full → Blind 순서입니다. 비용은 가상 실험 예산이며 변화량은 Blind에서 Full을 뺀 값입니다.",
        "", "| 전략 | 복구 성공 | 평균 비용 | 비용 변화 | 평균 점검 횟수 | 유효 응답 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in result["rows"]:
        a, b = r["full"], r["blind"]
        lines.append(f"| {r['policy']} | {a['recovered']}/{n} → {b['recovered']}/{n} | "
                     f"{a['spent']:.1f} → {b['spent']:.1f} | {r['delta']:+.1f} | "
                     f"{a['probes']:.1f} → {b['probes']:.1f} | {a['calls']} → {b['calls']} |")
    lines += ["", "고장 구성은 " + ", ".join(f"{c} {k}건" for c, k in result["scenarios"].items())
              + "입니다. 이 표본으로 다른 고장이나 공정의 성능을 추정하기 어렵습니다.",
              "", "두 기록에서 초기 관측, 고장 원인, 모델 설정과 수치 대조군이 일치합니다. "
              "모든 복구 기록을 재생했고 두 조건 사이에 중복된 모델 요청 키가 없습니다.",
              "", "## 시드별 행동"]
    for p in sorted(result["pairs"], key=lambda p: (p["seed"], p["policy"])):
        lines += ["", f"### 시드 {p['seed']} · {p['cause']} · {p['policy']}", ""]
        for name in ("full", "blind"):
            s = p[name]
            ok = "성공" if s["recovered"] else "실패"
            lines.append(f"- {name.title()} · 비용 {s['spent']} · {ok} · {s['path']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("blind", type=Path)
    args = parser.parse_args()
    result = compare(args.full, args.blind)
    result["summary_sha256"] = hashlib.sha256((args.blind / "summary.json").read_bytes()).hexdigest()
    write_json(args.blind / "comparison.json", result)
    write_text(args.blind / "comparison.md", markdown(result))
    print(markdown(result).split("## 시드별")[0])
