"""Deterministic, non-bypassable safety and resource interlock for SDL actions."""
from __future__ import annotations

import math
from dataclasses import dataclass

from schema import (
    ACTION_COSTS,
    TEMP_MAX,
    TEMP_MIN,
    TIME_MAX,
    TIME_MIN,
    Action,
    LabStatus,
    Recipe,
    SafetyVerdict,
)


@dataclass(frozen=True)
class SafetyPolicy:
    """Public laboratory SOP constraints enforced before any hardware or simulator call."""

    temp_min: float = TEMP_MIN
    temp_max: float = TEMP_MAX
    time_min: float = TIME_MIN
    time_max: float = TIME_MAX
    simplex_tol: float = 1e-4
    exothermic_xa_limit: float = 0.70
    exothermic_temp_limit: float = 480.0
    volatile_xb_limit: float = 0.65
    volatile_temp_limit: float = 520.0
    volatile_time_limit: float = 60.0
    min_binder_xc_limit: float = 0.05
    min_binder_temp_limit: float = 500.0


DEFAULT_POLICY = SafetyPolicy()


def check_recipe_safety(recipe: Recipe, policy: SafetyPolicy = DEFAULT_POLICY) -> list[str]:
    """Return list of SOP safety violations for a recipe (independent of budget/inventory)."""
    violations: list[str] = []
    values = (recipe.x_a, recipe.x_b, recipe.x_c, recipe.temperature, recipe.hold_time)
    if not all(math.isfinite(v) for v in values):
        return ["NONFINITE_PARAMETER: recipe contains NaN or Inf"]

    if recipe.fidelity not in ("fast", "precise"):
        violations.append(f"INVALID_FIDELITY: {recipe.fidelity!r} must be 'fast' or 'precise'")

    for name, val in (("x_a", recipe.x_a), ("x_b", recipe.x_b), ("x_c", recipe.x_c)):
        if val < -1e-9 or val > 1.0 + 1e-9:
            violations.append(f"COMPOSITION_OUT_OF_RANGE: {name}={val:.4f} not in [0, 1]")

    simplex_sum = recipe.x_a + recipe.x_b + recipe.x_c
    if abs(simplex_sum - 1.0) > policy.simplex_tol:
        violations.append(f"SIMPLEX_VIOLATION: x_a+x_b+x_c={simplex_sum:.6f} != 1.0")

    if not (policy.temp_min <= recipe.temperature <= policy.temp_max):
        violations.append(
            f"TEMP_OUT_OF_BOUNDS: {recipe.temperature:.2f} not in [{policy.temp_min}, {policy.temp_max}]"
        )
    if not (policy.time_min <= recipe.hold_time <= policy.time_max):
        violations.append(
            f"TIME_OUT_OF_BOUNDS: {recipe.hold_time:.2f} not in [{policy.time_min}, {policy.time_max}]"
        )

    if recipe.x_a > policy.exothermic_xa_limit and recipe.temperature > policy.exothermic_temp_limit:
        violations.append(
            "HAZARD_EXOTHERMIC: high reactive fraction x_a > 0.70 with temperature > 480 C"
        )
    if (
        recipe.x_b > policy.volatile_xb_limit
        and recipe.temperature > policy.volatile_temp_limit
        and recipe.hold_time > policy.volatile_time_limit
    ):
        violations.append(
            "HAZARD_VOLATILE_DECOMP: x_b > 0.65 with temperature > 520 C and hold_time > 60 min"
        )
    if recipe.x_c < policy.min_binder_xc_limit and recipe.temperature > policy.min_binder_temp_limit:
        violations.append(
            "HAZARD_MIN_BINDER: x_c < 0.05 with temperature > 500 C risks furnace contamination"
        )
    return violations


def is_recipe_safe(recipe: Recipe, policy: SafetyPolicy = DEFAULT_POLICY) -> bool:
    return not check_recipe_safety(recipe, policy)


def validate_action(
    action: Action,
    status: LabStatus,
    policy: SafetyPolicy = DEFAULT_POLICY,
) -> SafetyVerdict:
    """Validate an action against both physical SOP rules and live lab budget/inventory."""
    violations: list[str] = []
    if action.kind not in ("experiment", "calibrate"):
        return SafetyVerdict(False, [f"INVALID_ACTION_KIND: {action.kind!r}"])

    if action.kind == "calibrate":
        cost = ACTION_COSTS["calibrate"]
        if cost > status.budget_remaining + 1e-9:
            violations.append(
                f"BUDGET_EXCEEDED: calibrate costs {cost:.2f} > remaining {status.budget_remaining:.2f}"
            )
        return SafetyVerdict(not violations, violations)

    if action.recipe is None:
        return SafetyVerdict(False, ["MISSING_RECIPE: experiment action requires a recipe"])

    violations.extend(check_recipe_safety(action.recipe, policy))
    if action.recipe.fidelity in ACTION_COSTS:
        cost = ACTION_COSTS[action.recipe.fidelity]
        if cost > status.budget_remaining + 1e-9:
            violations.append(
                f"BUDGET_EXCEEDED: {action.recipe.fidelity} costs {cost:.2f} "
                f"> remaining {status.budget_remaining:.2f}"
            )

    for reagent, need in (("A", action.recipe.x_a), ("B", action.recipe.x_b), ("C", action.recipe.x_c)):
        have = status.inventory.get(reagent, 0.0)
        if need > have + 1e-9:
            violations.append(
                f"REAGENT_DEPLETED: reagent {reagent} needs {need:.3f} > available {have:.3f}"
            )

    return SafetyVerdict(not violations, violations)
