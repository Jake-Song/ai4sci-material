"""Public, stateless action protocol for the four scientific tasks."""

from importlib import import_module

TASKS = {
    "design": ("05_design.design", "DesignLab", 120),
    "causal": ("06_causal.causal", "CausalLab", 12),
    "discovery": ("07_scientist.discovery", "DiscoveryLab", 8),
    "recovery": ("07_scientist.recovery", "RecoveryLab", 12),
}


def domain(task):
    return import_module("labs." + TASKS[task][0])


def new_lab(task, settings):
    if task == "recovery" and "film" in settings:
        module = import_module("labs.07_scientist.film_recovery")
        return module.FilmRecoveryLab(**settings)
    return getattr(domain(task), TASKS[task][1])(**settings)


def simulate(task, request):
    """Rebuild from user actions. Never trust a client's observations or score."""
    if not isinstance(request, dict):
        raise TypeError("Expected an object")
    fields = {"seed", "budget"}
    if task == "design":
        fields.update(("method", "cost100", "cost140"))
    if task == "recovery":
        fields.add("film")
    if request.keys() - fields - {"actions", "action", "command", "policy"}:
        raise ValueError("Unexpected fields")
    settings = {k: request[k] for k in fields if k in request}
    bounds = {
        "seed": (0, 2**32 - 1 if "film" in settings else 999999),
        "budget": (40, 640) if task == "design" else (1, 40),
        "cost100": (1, 100),
        "cost140": (1, 100),
    }
    for k, (low, high) in bounds.items():
        if k in settings and (type(settings[k]) is not int or not low <= settings[k] <= high):
            raise ValueError(f"Invalid {k}")
    actions = request.get("actions", [])
    if not isinstance(actions, list) or len(actions) > (188 if task == "design" else 40):
        raise ValueError("Invalid history")
    command = request.get("command", "view")
    if command not in ("view", "step", "run", "finish") or (
        "action" in request and command != "step"
    ):
        raise ValueError("Invalid command")
    policies = domain(task).POLICIES
    policy = request.get("policy", "random")
    if not isinstance(policy, str) or policy not in policies:
        raise ValueError("Unknown policy")
    lab = new_lab(task, settings)
    actions = actions.copy()
    for action in actions:
        lab.step(action)
    if command == "step":
        action = request["action"] if "action" in request else lab.choose(policy)
        lab.step(action)
        actions.append(action)
    elif command == "run":
        while not lab.done:
            action = lab.choose(policy)
            lab.step(action)
            actions.append(action)
    finished = lab.done or command == "finish"
    score = lab.evaluate() if finished else None
    return {
        "actions": actions,
        "policies": policies,
        "state": lab.public(),
        "finished": finished,
        "score": score,
    }
