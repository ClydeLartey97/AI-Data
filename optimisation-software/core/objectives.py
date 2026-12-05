"""Named optimisation objectives, mapped onto the planner's weights.

`core/planner.py` takes `cost_weight`, `carbon_weight` and `delay_weight`.
Operators think in policies rather than weights, so this module names the
common policies and converts each to weights. The planner's search is
unchanged; only its scoring inputs differ.

`MAX_RENEWABLE` cannot be expressed as weights because it needs on-site
generation data from `core/energy.py`. It is listed so the UI can offer it,
and it points to the module that handles it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Objective(str, Enum):
    MIN_COST = "min_cost"
    MIN_CARBON = "min_carbon"
    MAX_RENEWABLE = "max_renewable"
    BALANCED = "balanced"
    CUSTOM = "custom"


@dataclass(frozen=True)
class ObjectiveWeights:
    """What the planner is actually asked to minimise."""

    cost_weight: float
    carbon_weight: float
    delay_weight: float

    def __post_init__(self) -> None:
        for name in ("cost_weight", "carbon_weight", "delay_weight"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.cost_weight + self.carbon_weight + self.delay_weight <= 0:
            raise ValueError("at least one weight must be positive")


@dataclass(frozen=True)
class ObjectiveSpec:
    objective: Objective
    label: str
    description: str
    weights: ObjectiveWeights | None
    #: Set when the objective needs machinery outside the planner's weights.
    handled_by: str = ""

    @property
    def expressible_as_weights(self) -> bool:
        return self.weights is not None


CATALOGUE: dict[Objective, ObjectiveSpec] = {
    Objective.MIN_COST: ObjectiveSpec(
        objective=Objective.MIN_COST,
        label="Lowest electricity cost",
        description="Place work in the cheapest windows the deadline allows. "
                    "On 392 days of GB data this misses the carbon target "
                    "41% of the time: the cheapest 10% of half-hours are the "
                    "lowest-carbon only 59% of the time.",
        weights=ObjectiveWeights(1.0, 0.0, 0.0),
    ),
    Objective.MIN_CARBON: ObjectiveSpec(
        objective=Objective.MIN_CARBON,
        label="Lowest carbon emissions",
        description="Place work in the lowest-carbon windows. This can cost "
                    "more than running immediately, and the planner shows "
                    "the extra cost.",
        weights=ObjectiveWeights(0.0, 1.0, 0.0),
    ),
    Objective.BALANCED: ObjectiveSpec(
        objective=Objective.BALANCED,
        label="Balanced cost and carbon",
        description="Equal weight on cost and carbon. The default when no "
                    "policy is set.",
        weights=ObjectiveWeights(0.5, 0.5, 0.0),
    ),
    Objective.MAX_RENEWABLE: ObjectiveSpec(
        objective=Objective.MAX_RENEWABLE,
        label="Maximum use of on-site renewable energy",
        description="Match load to the site's own generation rather than to "
                    "the grid signal. Needs declared generation: with no "
                    "on-site sources this objective has nothing to maximise.",
        weights=None,
        handled_by="core.energy.dispatch_energy with dispatch priority "
                   "'renewable', over a site declared in core.site_profile",
    ),
    Objective.CUSTOM: ObjectiveSpec(
        objective=Objective.CUSTOM,
        label="Custom weighted objective",
        description="Supply cost, carbon and delay weights directly.",
        weights=None,
        handled_by="caller-supplied weights via resolve(..., custom=...)",
    ),
}


class ObjectiveUnavailable(ValueError):
    """This objective cannot be served with what has been provided."""


def resolve(objective: Objective | str,
            custom: ObjectiveWeights | None = None) -> ObjectiveWeights:
    """The weights to give the planner, or an error explaining why not.

    "Maximum renewable" is not approximated as "minimum carbon": grid carbon
    and on-site generation are different signals.
    """
    if isinstance(objective, str):
        try:
            objective = Objective(objective)
        except ValueError as error:
            raise ObjectiveUnavailable(
                f"unknown objective {objective!r}; known objectives are "
                f"{[o.value for o in Objective]}") from error
    spec = CATALOGUE[objective]
    if objective is Objective.CUSTOM:
        if custom is None:
            raise ObjectiveUnavailable(
                "the custom objective needs explicit cost, carbon and delay "
                "weights")
        return custom
    if spec.weights is None:
        raise ObjectiveUnavailable(
            f"{spec.label} cannot be expressed as planner weights. "
            f"It is served by {spec.handled_by}. Approximating it with "
            f"weights would answer a different question.")
    return spec.weights


def catalogue() -> list[dict]:
    """Every objective, shaped for a selector."""
    return [
        {
            "objective": spec.objective.value,
            "label": spec.label,
            "description": spec.description,
            "weights": (None if spec.weights is None else {
                "cost": spec.weights.cost_weight,
                "carbon": spec.weights.carbon_weight,
                "delay": spec.weights.delay_weight,
            }),
            "expressible_as_weights": spec.expressible_as_weights,
            "handled_by": spec.handled_by,
        }
        for spec in CATALOGUE.values()
    ]
