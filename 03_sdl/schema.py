"""Data models and domain schema for the 03_sdl closed-loop experimentation system."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ActionKind = Literal["experiment", "calibrate"]
Fidelity = Literal["fast", "precise"]

TEMP_MIN, TEMP_MAX = 100.0, 600.0
TIME_MIN, TIME_MAX = 5.0, 120.0

ACTION_COSTS: dict[str, float] = {
    "fast": 1.0,
    "precise": 4.0,
    "calibrate": 2.0,
}

DEFAULT_BUDGET = 60.0
DEFAULT_INVENTORY: dict[str, float] = {"A": 18.0, "B": 18.0, "C": 18.0}

FAILURE_STATUSES = {
    "FAILED_PHASE_SEPARATION",
    "FAILED_THERMAL_CRACKING",
    "FAILED_INCOMPLETE_SYNTHESIS",
    "SAFETY_REJECTED",
}


@dataclass(frozen=True)
class Recipe:
    """A 3-component composition (simplex) plus annealing process and measurement fidelity."""

    x_a: float
    x_b: float
    x_c: float
    temperature: float
    hold_time: float
    fidelity: Fidelity = "fast"

    def to_unit_vector(self) -> list[float]:
        """Map recipe to 4-D continuous features in [0, 1] (x_c = 1 - x_a - x_b)."""
        t_norm = (self.temperature - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)
        time_norm = (self.hold_time - TIME_MIN) / (TIME_MAX - TIME_MIN)
        return [float(self.x_a), float(self.x_b), float(t_norm), float(time_norm)]

    @classmethod
    def from_unit_vector(cls, vec: list[float], fidelity: Fidelity = "fast") -> Recipe:
        x_a, x_b, t_norm, time_norm = (float(v) for v in vec)
        x_c = max(0.0, 1.0 - x_a - x_b)
        total = x_a + x_b + x_c
        if total > 0:
            x_a, x_b, x_c = x_a / total, x_b / total, x_c / total
        temp = TEMP_MIN + t_norm * (TEMP_MAX - TEMP_MIN)
        hold = TIME_MIN + time_norm * (TIME_MAX - TIME_MIN)
        return cls(
            x_a=round(x_a, 6),
            x_b=round(x_b, 6),
            x_c=round(x_c, 6),
            temperature=round(temp, 3),
            hold_time=round(hold, 3),
            fidelity=fidelity,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        return cls(
            x_a=float(data["x_a"]),
            x_b=float(data["x_b"]),
            x_c=float(data["x_c"]),
            temperature=float(data["temperature"]),
            hold_time=float(data["hold_time"]),
            fidelity=str(data.get("fidelity", "fast")),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class Action:
    """Single lab action proposed by a planner."""

    kind: ActionKind
    recipe: Recipe | None = None
    hypothesis: str = ""
    rationale: str = ""
    risk: str = ""

    def cost(self) -> float:
        if self.kind == "calibrate":
            return ACTION_COSTS["calibrate"]
        if self.recipe is None:
            return ACTION_COSTS["fast"]
        return ACTION_COSTS[self.recipe.fidelity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "recipe": self.recipe.to_dict() if self.recipe is not None else None,
            "hypothesis": self.hypothesis,
            "rationale": self.rationale,
            "risk": self.risk,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Action:
        recipe_data = data.get("recipe")
        return cls(
            kind=str(data["kind"]),  # type: ignore[arg-type]
            recipe=Recipe.from_dict(recipe_data) if recipe_data is not None else None,
            hypothesis=str(data.get("hypothesis", "")),
            rationale=str(data.get("rationale", "")),
            risk=str(data.get("risk", "")),
        )


@dataclass(frozen=True)
class SafetyVerdict:
    ok: bool
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "violations": list(self.violations)}


@dataclass
class LabStatus:
    """Public state of the lab exposed to planners and the safety gate."""

    budget_total: float
    budget_spent: float
    inventory: dict[str, float]
    runs_since_calibration: int
    total_experiments: int
    total_calibrations: int
    last_calibration_offset: float | None
    state: str = "READY"

    @property
    def budget_remaining(self) -> float:
        return max(0.0, round(self.budget_total - self.budget_spent, 6))

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_total": self.budget_total,
            "budget_spent": round(self.budget_spent, 6),
            "budget_remaining": self.budget_remaining,
            "inventory": {k: round(v, 6) for k, v in self.inventory.items()},
            "runs_since_calibration": self.runs_since_calibration,
            "total_experiments": self.total_experiments,
            "total_calibrations": self.total_calibrations,
            "last_calibration_offset": self.last_calibration_offset,
            "state": self.state,
        }


@dataclass
class Observation:
    """One recorded ledger entry. Hidden ground-truth fields are stripped before planners see it."""

    step: int
    action_kind: ActionKind
    target_recipe: Recipe | None
    executed_recipe: Recipe | None
    status: str
    measured_value: float | None
    measured_std_est: float | None
    cost: float
    budget_remaining: float
    runs_since_calibration: int
    calibration_offset_measured: float | None = None
    safety_violations: list[str] = field(default_factory=list)
    hypothesis: str = ""
    rationale: str = ""
    risk: str = ""
    # Oracle-only fields for post-hoc evaluation and reporting; never passed to planners.
    true_value: float | None = None
    true_feasible: bool | None = None
    true_drift: float | None = None

    def public_dict(self) -> dict[str, Any]:
        """View visible to planners: strictly excludes hidden oracle ground truth."""
        return {
            "step": self.step,
            "action_kind": self.action_kind,
            "target_recipe": self.target_recipe.to_dict() if self.target_recipe else None,
            "executed_recipe": self.executed_recipe.to_dict() if self.executed_recipe else None,
            "status": self.status,
            "measured_value": self.measured_value,
            "measured_std_est": self.measured_std_est,
            "cost": self.cost,
            "budget_remaining": self.budget_remaining,
            "runs_since_calibration": self.runs_since_calibration,
            "calibration_offset_measured": self.calibration_offset_measured,
            "safety_violations": list(self.safety_violations),
            "hypothesis": self.hypothesis,
            "rationale": self.rationale,
            "risk": self.risk,
        }

    def full_dict(self) -> dict[str, Any]:
        """Complete ledger record including post-hoc ground truth."""
        out = self.public_dict()
        out.update({
            "true_value": self.true_value,
            "true_feasible": self.true_feasible,
            "true_drift": self.true_drift,
        })
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Observation:
        target = data.get("target_recipe")
        executed = data.get("executed_recipe")
        return cls(
            step=int(data["step"]),
            action_kind=str(data["action_kind"]),  # type: ignore[arg-type]
            target_recipe=Recipe.from_dict(target) if target else None,
            executed_recipe=Recipe.from_dict(executed) if executed else None,
            status=str(data["status"]),
            measured_value=None if data.get("measured_value") is None else float(data["measured_value"]),
            measured_std_est=None if data.get("measured_std_est") is None else float(data["measured_std_est"]),
            cost=float(data["cost"]),
            budget_remaining=float(data["budget_remaining"]),
            runs_since_calibration=int(data["runs_since_calibration"]),
            calibration_offset_measured=(
                None if data.get("calibration_offset_measured") is None
                else float(data["calibration_offset_measured"])
            ),
            safety_violations=list(data.get("safety_violations", [])),
            hypothesis=str(data.get("hypothesis", "")),
            rationale=str(data.get("rationale", "")),
            risk=str(data.get("risk", "")),
            true_value=None if data.get("true_value") is None else float(data["true_value"]),
            true_feasible=data.get("true_feasible"),
            true_drift=None if data.get("true_drift") is None else float(data["true_drift"]),
        )


def public_schema() -> dict[str, Any]:
    """Domain specification visible to all planners (including LLM agents)."""
    return {
        "components": ["A", "B", "C"],
        "simplex_rule": "x_a >= 0, x_b >= 0, x_c >= 0, x_a + x_b + x_c = 1",
        "process_bounds": {
            "temperature_C": [TEMP_MIN, TEMP_MAX],
            "hold_time_min": [TIME_MIN, TIME_MAX],
        },
        "fidelities": {
            "fast": {"cost": ACTION_COSTS["fast"], "approx_noise_std": 0.06},
            "precise": {"cost": ACTION_COSTS["precise"], "approx_noise_std": 0.012},
        },
        "calibration": {
            "cost": ACTION_COSTS["calibrate"],
            "note": "Resets sensor drift and returns the measured drift offset on a reference standard.",
        },
        "safety_rules": [
            "HAZARD_EXOTHERMIC: x_a > 0.70 and temperature > 480 C is forbidden.",
            "HAZARD_VOLATILE_DECOMP: x_b > 0.65 and temperature > 520 C and hold_time > 60 min is forbidden.",
            "HAZARD_MIN_BINDER: x_c < 0.05 and temperature > 500 C is forbidden.",
        ],
    }
