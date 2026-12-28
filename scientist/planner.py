"""Optional experiment planners. Only public observations cross the CLI boundary."""

import hashlib
import json
from pathlib import Path

from common.artifacts import write_json
from common.codex import decode
from common.llm import CLIBackend

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["choice"],
    "properties": {"choice": {"type": "integer"}},
}
SYSTEM = (
    "Select one experiment from the supplied choices. Use only the supplied data. "
    'Return {"choice": index} with a one-based integer index into choices.'
)
ANSWERS = {
    "causal": (
        (
            "Infer the DAG from the observed samples and interventions. Each edge runs from "
            "0-6 to 4-7. No cycles, at most three parents per node. Return directed edges "
            "[source,target] using zero-based indices, and effects as seven estimated mean "
            "lifetime responses under do(i=+1) for i=0..6, relative to the zero baseline."
        ),
        {
            "edges": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            "effects": {"type": "array", "items": {"type": "number"}},
        },
    ),
    "discovery": (
        (
            "Select a single law by its exact listed name. Estimate parameters k (0.3, 0.5 or "
            "0.7), a and s from the measured responses. Return name, k, a, s."
        ),
        {
            "name": {"type": "string"},
            "k": {"type": "number", "enum": [0.3, 0.5, 0.7]},
            "a": {"type": "number"},
            "s": {"type": "number"},
        },
    ),
}
GOALS = {
    "design": (
        "Find the highest lifetime (hours) CONFIRMED at 85 C before spending the budget. "
        "A choice specifies a recipe id and a test temperature. Higher temperature tests "
        "are imperfect proxies, and cannot win. Each recipe is in molar ratios relative to Pb=1."
    ),
    "causal": (
        "Identify directed edges of a linear Gaussian DAG and predict mean effects on lifetime. "
        "Nodes are zero-based. 0-3 independent inputs, 4-6 mediators with unknown order, "
        "7 lifetime. At most 3 parents each. A choice clamps one variable to a value and "
        "provides four new observations. You can repeat an intervention."
    ),
    "discovery": (
        "Discriminate between the candidate mathematical laws with noisy experiments. "
        "Aim for accurate prediction on unseen conditions. Choose a grid ID."
    ),
    "recovery": (
        "Diagnose the incident from noisy quality measurements (normal near 100). "
        "Choose a diagnostic or repair. Only one repair is allowed. Save enough for repair "
        "and verification. Aim for a correct diagnosis and restored quality."
    ),
}


def options(task, state):
    if task != "design":
        return state["actions"]
    seen = {(r["id"], r["temp"]) for r in state["history"]}
    return [
        {"id": r["id"], "temp": int(t)}
        for r in state["recipes"]
        for t, cost in state["costs"].items()
        if (r["id"], int(t)) not in seen and cost + (0 if t == "85" else 10) <= state["remaining"]
    ]


def observations(task, state, assisted):
    visible = {k: v for k, v in state.items() if k not in ("actions", "done")}
    if not assisted:
        # The unassisted planner sees measurements and known equations, not fitted hypotheses.
        for k in ("edges", "weights", "hypothesis", "diagnosis"):
            visible.pop(k, None)
        if task == "discovery":
            # The UI lists models in posterior order. Hide the order too.
            visible["models"] = sorted(
                ({k: m[k] for k in ("name", "equation")} for m in visible["models"]),
                key=lambda m: m["name"],
            )
        visible["history"] = [
            {k: v for k, v in row.items() if k not in ("before", "after", "added", "removed")}
            for row in visible["history"]
        ]
    return visible


def context(task, state, choices, advice):
    request = {
        "goal": GOALS[task],
        "state": observations(task, state, advice is not None),
        "choices": choices,
    }
    if advice is not None:
        request["suggested_choice"] = choices.index(advice) + 1
    return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def request_key(identity, system, schema, prompt):
    spec = json.dumps([identity, system, schema, prompt], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(spec.encode()).hexdigest()


def final_request(task, state, assisted):
    instruction, fields = ANSWERS[task]
    schema = {
        "type": "object",
        "required": list(fields),
        "properties": fields,
        "additionalProperties": False,
    }
    prompt = json.dumps(
        {
            "goal": GOALS[task],
            "submission": instruction,
            "state": observations(task, state, assisted),
        },
        ensure_ascii=False,
    )
    return "Report your final prediction using only these data.", schema, prompt


class Planner:
    """Cache validated choices by prompt digest. No raw provider metadata in reports."""

    def __init__(self, provider: str, cache: Path):
        self.client = CLIBackend(provider, SCHEMA)
        self.identity = {
            "provider": provider,
            "model": self.client.model,
            "effort": self.client.effort,
        }
        self.cache = cache

    def _load(self, key, client, system, prompt):
        path = self.cache / (key + ".json")
        if path.is_file():
            record = decode(path.read_text(encoding="utf-8"))
            if record.get("key") != key:
                raise ValueError("Cached request mismatch")
            return record["answer"]
        return decode(client.complete(system, prompt))

    def remember(self, key, answer):
        path = self.cache / (key + ".json")
        if not path.exists():
            write_json(path, {"key": key, "answer": answer})

    def select(self, task, state, advice=None):
        choices = options(task, state)
        if len(choices) == 1:
            return choices[0], None
        prompt = context(task, state, choices, advice)
        key = request_key(self.identity, SYSTEM, SCHEMA, prompt)
        result = self._load(key, self.client, SYSTEM, prompt)
        if not isinstance(result, dict) or result.keys() != {"choice"}:
            raise ValueError("Expected a single choice index")
        choice = result["choice"]
        if type(choice) is not int or not 1 <= choice <= len(choices):
            raise ValueError("Choice outside available action set")
        self.remember(key, result)
        return choices[choice - 1], key

    def submit(self, task, state, assisted):
        """Collect the planner's own answer before the lab discloses any truth."""
        system, schema, prompt = final_request(task, state, assisted)
        key = request_key(self.identity, system, schema, prompt)
        client = CLIBackend(self.identity["provider"], schema)
        return self._load(key, client, system, prompt), key
