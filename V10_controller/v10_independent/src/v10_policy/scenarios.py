"""Factorized evaluation scenarios for V10 mechanism and policy studies.

The legacy ``hard/medium/easy`` labels changed capability, attention, and
trajectory speed at the same time.  These definitions keep those factors
separate so a controller response can be attributed to one declared change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any


@dataclass(frozen=True)
class EvaluationScenario:
    name: str
    ability: float
    engagement_level: float
    attention_level: float
    trajectory_period_seconds: float
    changed_factor: str
    factor_level: str

    def reset_options(self) -> dict[str, float]:
        return {
            "ability": self.ability,
            "engagement_level": self.engagement_level,
            "attention_level": self.attention_level,
            "trajectory_period_seconds": self.trajectory_period_seconds,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ABILITY_LEVELS = {
    "low": 0.20,
    "reference": 0.50,
    "high": 0.80,
}
ATTENTION_LEVELS = {
    "low": 0.20,
    "reference": 0.60,
    "high": 0.90,
}
ENGAGEMENT_LEVELS = {
    "low": 0.50,
    "reference": 0.70,
    "high": 0.95,
}
TRAJECTORY_PERIOD_LEVELS = {
    "fast": 6.0,
    "reference": 8.0,
    "slow": 10.0,
}


def one_factor_scenarios() -> tuple[EvaluationScenario, ...]:
    """Return one-factor-at-a-time scenarios around one shared reference."""

    reference = EvaluationScenario(
        name="reference",
        ability=ABILITY_LEVELS["reference"],
        engagement_level=ENGAGEMENT_LEVELS["reference"],
        attention_level=ATTENTION_LEVELS["reference"],
        trajectory_period_seconds=TRAJECTORY_PERIOD_LEVELS["reference"],
        changed_factor="none",
        factor_level="reference",
    )
    return (
        reference,
        EvaluationScenario(
            name="ability_low",
            ability=ABILITY_LEVELS["low"],
            engagement_level=reference.engagement_level,
            attention_level=reference.attention_level,
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="ability",
            factor_level="low",
        ),
        EvaluationScenario(
            name="ability_high",
            ability=ABILITY_LEVELS["high"],
            engagement_level=reference.engagement_level,
            attention_level=reference.attention_level,
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="ability",
            factor_level="high",
        ),
        EvaluationScenario(
            name="engagement_low",
            ability=reference.ability,
            engagement_level=ENGAGEMENT_LEVELS["low"],
            attention_level=reference.attention_level,
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="engagement",
            factor_level="low",
        ),
        EvaluationScenario(
            name="engagement_high",
            ability=reference.ability,
            engagement_level=ENGAGEMENT_LEVELS["high"],
            attention_level=reference.attention_level,
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="engagement",
            factor_level="high",
        ),
        EvaluationScenario(
            name="attention_low",
            ability=reference.ability,
            engagement_level=reference.engagement_level,
            attention_level=ATTENTION_LEVELS["low"],
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="attention",
            factor_level="low",
        ),
        EvaluationScenario(
            name="attention_high",
            ability=reference.ability,
            engagement_level=reference.engagement_level,
            attention_level=ATTENTION_LEVELS["high"],
            trajectory_period_seconds=reference.trajectory_period_seconds,
            changed_factor="attention",
            factor_level="high",
        ),
        EvaluationScenario(
            name="task_speed_fast",
            ability=reference.ability,
            engagement_level=reference.engagement_level,
            attention_level=reference.attention_level,
            trajectory_period_seconds=TRAJECTORY_PERIOD_LEVELS["fast"],
            changed_factor="task_speed",
            factor_level="fast",
        ),
        EvaluationScenario(
            name="task_speed_slow",
            ability=reference.ability,
            engagement_level=reference.engagement_level,
            attention_level=reference.attention_level,
            trajectory_period_seconds=TRAJECTORY_PERIOD_LEVELS["slow"],
            changed_factor="task_speed",
            factor_level="slow",
        ),
    )


def ability_engagement_factorial_scenarios() -> tuple[EvaluationScenario, ...]:
    """Return all 3 x 3 ability-engagement combinations at matched context."""

    scenarios: list[EvaluationScenario] = []
    for ability_level, engagement_level in product(
        ABILITY_LEVELS,
        ENGAGEMENT_LEVELS,
    ):
        scenarios.append(
            EvaluationScenario(
                name=(
                    f"ability_{ability_level}"
                    f"__engagement_{engagement_level}"
                ),
                ability=ABILITY_LEVELS[ability_level],
                engagement_level=ENGAGEMENT_LEVELS[engagement_level],
                attention_level=ATTENTION_LEVELS["reference"],
                trajectory_period_seconds=(
                    TRAJECTORY_PERIOD_LEVELS["reference"]
                ),
                changed_factor="ability_engagement_factorial",
                factor_level=f"{ability_level}/{engagement_level}",
            )
        )
    return tuple(scenarios)


def ability_engagement_attention_factorial_scenarios(
) -> tuple[EvaluationScenario, ...]:
    """Return the 3 x 3 x 3 patient-state design at reference task speed."""

    scenarios: list[EvaluationScenario] = []
    for ability_level, engagement_level, attention_level in product(
        ABILITY_LEVELS,
        ENGAGEMENT_LEVELS,
        ATTENTION_LEVELS,
    ):
        scenarios.append(
            EvaluationScenario(
                name=(
                    f"ability_{ability_level}"
                    f"__engagement_{engagement_level}"
                    f"__attention_{attention_level}"
                ),
                ability=ABILITY_LEVELS[ability_level],
                engagement_level=ENGAGEMENT_LEVELS[engagement_level],
                attention_level=ATTENTION_LEVELS[attention_level],
                trajectory_period_seconds=(
                    TRAJECTORY_PERIOD_LEVELS["reference"]
                ),
                changed_factor="ability_engagement_attention_factorial",
                factor_level=(
                    f"{ability_level}/{engagement_level}/{attention_level}"
                ),
            )
        )
    return tuple(scenarios)


def full_factorial_scenarios() -> tuple[EvaluationScenario, ...]:
    """Return the 3 x 3 x 3 x 3 factorized patient-task design."""

    scenarios: list[EvaluationScenario] = []
    for ability_level, engagement_level, attention_level, period_level in product(
        ABILITY_LEVELS,
        ENGAGEMENT_LEVELS,
        ATTENTION_LEVELS,
        TRAJECTORY_PERIOD_LEVELS,
    ):
        scenarios.append(
            EvaluationScenario(
                name=(
                    f"ability_{ability_level}__attention_{attention_level}"
                    f"__engagement_{engagement_level}"
                    f"__task_speed_{period_level}"
                ),
                ability=ABILITY_LEVELS[ability_level],
                engagement_level=ENGAGEMENT_LEVELS[engagement_level],
                attention_level=ATTENTION_LEVELS[attention_level],
                trajectory_period_seconds=TRAJECTORY_PERIOD_LEVELS[
                    period_level
                ],
                changed_factor="full_factorial",
                factor_level=(
                    f"{ability_level}/{engagement_level}/"
                    f"{attention_level}/{period_level}"
                ),
            )
        )
    return tuple(scenarios)


def scenarios_for_design(design: str) -> tuple[EvaluationScenario, ...]:
    if design == "one_factor":
        return one_factor_scenarios()
    if design == "ability_engagement_factorial":
        return ability_engagement_factorial_scenarios()
    if design == "ability_engagement_attention_factorial":
        return ability_engagement_attention_factorial_scenarios()
    if design == "full_factorial":
        return full_factorial_scenarios()
    raise ValueError(f"unknown evaluation design: {design}")
