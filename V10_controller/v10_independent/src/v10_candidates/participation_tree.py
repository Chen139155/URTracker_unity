"""Deterministic task-participation tree candidate for mechanism audits.

This module is intentionally isolated from :mod:`v10_env`.  It contains no
transition probability, random generator, reward, or robot-assistance input.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np


class ParticipationState(str, Enum):
    HIGH = "high"
    LOW = "low"


class LowParticipationOutcome(str, Enum):
    RECOVER = "recover"
    REMAIN_LOW = "remain_low"


@dataclass(frozen=True)
class ParticipationBranchResult:
    previous_state: ParticipationState
    outcome: LowParticipationOutcome
    next_state: ParticipationState


@dataclass(frozen=True)
class PatientTorqueResult:
    participation_state: ParticipationState
    goal_joint_torque_n_m: np.ndarray
    active_joint_torque_n_m: np.ndarray
    ability_scaled_limit_n_m: np.ndarray
    relative_task_demand: float
    capacity_limited: bool


def _finite_vector(values: Sequence[float], *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite two-dimensional vector")
    return vector


def _ability_scaled_limit(
    maximum_active_joint_torque_n_m: Sequence[float],
    ability: float,
) -> np.ndarray:
    limits = _finite_vector(
        maximum_active_joint_torque_n_m,
        name="maximum_active_joint_torque_n_m",
    )
    if np.any(limits <= 0.0):
        raise ValueError("maximum active joint-torque limits must be positive")
    if not np.isfinite(ability) or not 0.0 <= ability <= 1.0:
        raise ValueError("ability must be finite and inside [0, 1]")
    return limits * float(ability)


def patient_relative_task_demand(
    goal_joint_torque_n_m: Sequence[float],
    *,
    maximum_active_joint_torque_n_m: Sequence[float],
    ability: float,
) -> float:
    """Return peak joint demand divided by ability-scaled physical capacity."""

    goal = _finite_vector(goal_joint_torque_n_m, name="goal_joint_torque_n_m")
    capacity = _ability_scaled_limit(maximum_active_joint_torque_n_m, ability)
    if np.allclose(goal, 0.0):
        return 0.0
    ratios = np.divide(
        np.abs(goal),
        capacity,
        out=np.full(2, np.inf, dtype=np.float64),
        where=capacity > 0.0,
    )
    return float(np.max(ratios))


def recruit_goal_directed_torque(
    goal_joint_torque_n_m: Sequence[float],
    *,
    maximum_active_joint_torque_n_m: Sequence[float],
    ability: float,
    participation_state: ParticipationState,
    low_participation_recruitment_fraction: float = 0.0,
) -> PatientTorqueResult:
    """Recruit task torque from the declared participation endpoint.

    Robot assistance is intentionally not an argument.  It can affect later
    task error through plant dynamics, but cannot directly command replacement
    force from this patient candidate.
    """

    goal = _finite_vector(goal_joint_torque_n_m, name="goal_joint_torque_n_m")
    capacity = _ability_scaled_limit(maximum_active_joint_torque_n_m, ability)
    demand = patient_relative_task_demand(
        goal,
        maximum_active_joint_torque_n_m=maximum_active_joint_torque_n_m,
        ability=ability,
    )
    low_fraction = float(low_participation_recruitment_fraction)
    if not np.isfinite(low_fraction) or not 0.0 <= low_fraction < 1.0:
        raise ValueError(
            "low participation recruitment fraction must be inside [0, 1)"
        )
    if participation_state is ParticipationState.HIGH:
        requested = goal
    elif participation_state is ParticipationState.LOW:
        requested = low_fraction * goal
    else:
        raise ValueError("participation_state must be HIGH or LOW")
    limited = bool(np.any(np.abs(requested) > capacity))
    active = np.clip(requested, -capacity, capacity)
    return PatientTorqueResult(
        participation_state=participation_state,
        goal_joint_torque_n_m=goal.copy(),
        active_joint_torque_n_m=active,
        ability_scaled_limit_n_m=capacity,
        relative_task_demand=demand,
        capacity_limited=limited,
    )


class ParticipationTreeCandidate:
    """Resolve explicitly supplied branches without assigning probabilities."""

    def __init__(
        self,
        initial_state: ParticipationState = ParticipationState.HIGH,
    ) -> None:
        if not isinstance(initial_state, ParticipationState):
            raise TypeError("initial_state must be a ParticipationState")
        self._state = initial_state

    @property
    def state(self) -> ParticipationState:
        return self._state

    def declare_lapse(self) -> ParticipationState:
        """Declare an externally specified HIGH-to-LOW event."""

        self._state = ParticipationState.LOW
        return self._state

    def resolve_low_participation(
        self,
        outcome: LowParticipationOutcome,
    ) -> ParticipationBranchResult:
        if self._state is not ParticipationState.LOW:
            raise RuntimeError(
                "a low-participation outcome can be resolved only from LOW"
            )
        if not isinstance(outcome, LowParticipationOutcome):
            raise TypeError("outcome must be a LowParticipationOutcome")
        previous = self._state
        self._state = (
            ParticipationState.HIGH
            if outcome is LowParticipationOutcome.RECOVER
            else ParticipationState.LOW
        )
        return ParticipationBranchResult(
            previous_state=previous,
            outcome=outcome,
            next_state=self._state,
        )
