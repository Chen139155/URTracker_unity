"""Deterministic virtual-patient behavior profiles for coverage audits.

The profiles enumerate *possible* task-participation histories.  They do not
estimate how common a history is in a clinical population and contain no
random sampling or transition probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Iterable, Sequence

import numpy as np

from .participation_tree import ParticipationState


class ParticipationExpression(str, Enum):
    """Observable expression of the shared task-participation state."""

    GAZE = "gaze"
    MOTOR = "motor"


@dataclass(frozen=True)
class ParticipationTransition:
    time_seconds: float
    next_state: ParticipationState

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_seconds) or self.time_seconds <= 0.0:
            raise ValueError("transition time must be finite and positive")
        if not isinstance(self.next_state, ParticipationState):
            raise TypeError("next_state must be a ParticipationState")


@dataclass(frozen=True)
class DeterministicParticipationProfile:
    """One patient-response history with time-aligned gaze and motor channels.

    A participation transition is expressed immediately through gaze.  Its
    motor expression may follow after a declared non-negative delay.  This is
    a scenario definition, not a fitted patient-probability model.
    """

    name: str
    initial_state: ParticipationState
    transitions: tuple[ParticipationTransition, ...] = ()
    motor_expression_delay_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("profile name must not be empty")
        if not isinstance(self.initial_state, ParticipationState):
            raise TypeError("initial_state must be a ParticipationState")
        if (
            not np.isfinite(self.motor_expression_delay_seconds)
            or self.motor_expression_delay_seconds < 0.0
        ):
            raise ValueError("motor expression delay must be finite and non-negative")
        times = [transition.time_seconds for transition in self.transitions]
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            raise ValueError("transition times must be strictly increasing")
        state = self.initial_state
        for transition in self.transitions:
            if transition.next_state is state:
                raise ValueError("a transition must change participation state")
            state = transition.next_state

    def state_at(
        self,
        time_seconds: float,
        *,
        expression: ParticipationExpression,
    ) -> ParticipationState:
        if not np.isfinite(time_seconds) or time_seconds < 0.0:
            raise ValueError("time_seconds must be finite and non-negative")
        if not isinstance(expression, ParticipationExpression):
            raise TypeError("expression must be a ParticipationExpression")
        delay = (
            self.motor_expression_delay_seconds
            if expression is ParticipationExpression.MOTOR
            else 0.0
        )
        state = self.initial_state
        for transition in self.transitions:
            if time_seconds + 1e-12 < transition.time_seconds + delay:
                break
            state = transition.next_state
        return state

    @property
    def lapse_times_seconds(self) -> tuple[float, ...]:
        state = self.initial_state
        lapses: list[float] = []
        for transition in self.transitions:
            if (
                state is ParticipationState.HIGH
                and transition.next_state is ParticipationState.LOW
            ):
                lapses.append(transition.time_seconds)
            state = transition.next_state
        return tuple(lapses)


@dataclass(frozen=True)
class PatientCoverageCase:
    """One ability x task-demand x behavior-tree coverage case."""

    case_id: str
    ability: float
    relative_task_demand: float
    behavior: DeterministicParticipationProfile


def build_behavior_archetypes(
    *,
    lapse_onset_seconds: float,
    recover_after_seconds: float,
    recurrent_gap_seconds: float,
    motor_expression_delay_seconds: float,
) -> tuple[DeterministicParticipationProfile, ...]:
    """Build five named histories without assigning their relative frequency."""

    values = np.asarray(
        [
            lapse_onset_seconds,
            recover_after_seconds,
            recurrent_gap_seconds,
            motor_expression_delay_seconds,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("behavior timing values must be finite")
    if lapse_onset_seconds <= 0.0:
        raise ValueError("lapse onset must be positive")
    if recover_after_seconds <= 0.0 or recurrent_gap_seconds <= 0.0:
        raise ValueError("recovery and recurrent gaps must be positive")
    if motor_expression_delay_seconds < 0.0:
        raise ValueError("motor expression delay must be non-negative")

    first_recovery = lapse_onset_seconds + recover_after_seconds
    second_lapse = first_recovery + recurrent_gap_seconds
    second_recovery = second_lapse + recover_after_seconds
    return (
        DeterministicParticipationProfile(
            name="stable_high_participation",
            initial_state=ParticipationState.HIGH,
        ),
        DeterministicParticipationProfile(
            name="stable_low_participation",
            initial_state=ParticipationState.LOW,
        ),
        DeterministicParticipationProfile(
            name="single_lapse_then_recovery",
            initial_state=ParticipationState.HIGH,
            transitions=(
                ParticipationTransition(lapse_onset_seconds, ParticipationState.LOW),
                ParticipationTransition(first_recovery, ParticipationState.HIGH),
            ),
            motor_expression_delay_seconds=motor_expression_delay_seconds,
        ),
        DeterministicParticipationProfile(
            name="single_lapse_then_persistent_low",
            initial_state=ParticipationState.HIGH,
            transitions=(
                ParticipationTransition(lapse_onset_seconds, ParticipationState.LOW),
            ),
            motor_expression_delay_seconds=motor_expression_delay_seconds,
        ),
        DeterministicParticipationProfile(
            name="recurrent_lapse_and_recovery",
            initial_state=ParticipationState.HIGH,
            transitions=(
                ParticipationTransition(lapse_onset_seconds, ParticipationState.LOW),
                ParticipationTransition(first_recovery, ParticipationState.HIGH),
                ParticipationTransition(second_lapse, ParticipationState.LOW),
                ParticipationTransition(second_recovery, ParticipationState.HIGH),
            ),
            motor_expression_delay_seconds=motor_expression_delay_seconds,
        ),
    )


def enumerate_patient_coverage(
    *,
    abilities: Iterable[float],
    relative_task_demands: Iterable[float],
    behaviors: Sequence[DeterministicParticipationProfile],
) -> tuple[PatientCoverageCase, ...]:
    """Return a Cartesian coverage set; no sampling weight is attached."""

    ability_values = tuple(float(value) for value in abilities)
    demand_values = tuple(float(value) for value in relative_task_demands)
    if not ability_values or not demand_values or not behaviors:
        raise ValueError("coverage axes must not be empty")
    if any(not np.isfinite(value) or not 0.0 < value <= 1.0 for value in ability_values):
        raise ValueError("abilities must be finite and inside (0, 1]")
    if any(not np.isfinite(value) or value <= 0.0 for value in demand_values):
        raise ValueError("relative task demands must be finite and positive")
    cases = []
    for ability, demand, behavior in product(
        ability_values,
        demand_values,
        tuple(behaviors),
    ):
        cases.append(
            PatientCoverageCase(
                case_id=(
                    f"ability_{ability:.2f}__demand_{demand:.2f}"
                    f"__{behavior.name}"
                ),
                ability=ability,
                relative_task_demand=demand,
                behavior=behavior,
            )
        )
    return tuple(cases)


def goal_torque_for_relative_demand(
    direction: Sequence[float],
    *,
    maximum_active_joint_torque_n_m: Sequence[float],
    ability: float,
    relative_task_demand: float,
) -> np.ndarray:
    """Construct a two-joint goal whose peak capacity ratio equals ``q``."""

    vector = np.asarray(direction, dtype=np.float64)
    limits = np.asarray(maximum_active_joint_torque_n_m, dtype=np.float64)
    if vector.shape != (2,) or limits.shape != (2,):
        raise ValueError("direction and torque limits must be two-dimensional")
    if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(limits)):
        raise ValueError("direction and torque limits must be finite")
    if np.allclose(vector, 0.0) or np.any(limits <= 0.0):
        raise ValueError("direction must be nonzero and torque limits positive")
    if not np.isfinite(ability) or not 0.0 < ability <= 1.0:
        raise ValueError("ability must be inside (0, 1]")
    if not np.isfinite(relative_task_demand) or relative_task_demand <= 0.0:
        raise ValueError("relative task demand must be positive")
    normalized = vector / np.max(np.abs(vector))
    return (
        normalized
        * limits
        * float(ability)
        * float(relative_task_demand)
    )
