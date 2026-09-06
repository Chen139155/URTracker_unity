from __future__ import annotations

import inspect

import pytest

from v10_candidates.participation_profiles import (
    ParticipationExpression,
    build_behavior_archetypes,
    enumerate_patient_coverage,
    goal_torque_for_relative_demand,
)
from v10_candidates.participation_tree import (
    ParticipationState,
    patient_relative_task_demand,
)


MAX_TORQUE = (3.5, 2.5)


@pytest.fixture
def archetypes():
    return build_behavior_archetypes(
        lapse_onset_seconds=2.0,
        recover_after_seconds=1.0,
        recurrent_gap_seconds=1.5,
        motor_expression_delay_seconds=0.08,
    )


def test_library_contains_stable_recovery_persistent_and_recurrent_profiles(
    archetypes,
) -> None:
    assert {profile.name for profile in archetypes} == {
        "stable_high_participation",
        "stable_low_participation",
        "single_lapse_then_recovery",
        "single_lapse_then_persistent_low",
        "recurrent_lapse_and_recovery",
    }


def test_gaze_transition_precedes_delayed_motor_expression(archetypes) -> None:
    profile = next(
        item for item in archetypes if item.name == "single_lapse_then_recovery"
    )
    assert profile.state_at(
        2.0, expression=ParticipationExpression.GAZE
    ) is ParticipationState.LOW
    assert profile.state_at(
        2.0, expression=ParticipationExpression.MOTOR
    ) is ParticipationState.HIGH
    assert profile.state_at(
        2.08, expression=ParticipationExpression.MOTOR
    ) is ParticipationState.LOW


def test_recovery_and_persistent_low_are_distinct_deterministic_histories(
    archetypes,
) -> None:
    recover = next(
        item for item in archetypes if item.name == "single_lapse_then_recovery"
    )
    persistent = next(
        item
        for item in archetypes
        if item.name == "single_lapse_then_persistent_low"
    )
    assert recover.state_at(
        3.2, expression=ParticipationExpression.MOTOR
    ) is ParticipationState.HIGH
    assert persistent.state_at(
        3.2, expression=ParticipationExpression.MOTOR
    ) is ParticipationState.LOW


def test_recurrent_profile_contains_two_lapses(archetypes) -> None:
    recurrent = next(
        item for item in archetypes if item.name == "recurrent_lapse_and_recovery"
    )
    assert recurrent.lapse_times_seconds == pytest.approx((2.0, 4.5))


def test_coverage_is_cartesian_and_has_no_probability_or_weight(archetypes) -> None:
    cases = enumerate_patient_coverage(
        abilities=(0.2, 0.5, 0.8),
        relative_task_demands=(0.5, 1.0, 1.5),
        behaviors=archetypes,
    )
    assert len(cases) == 45
    assert len({case.case_id for case in cases}) == 45
    signature = inspect.signature(enumerate_patient_coverage)
    assert "probability" not in signature.parameters
    assert "weight" not in signature.parameters
    assert all(not hasattr(case, "probability") for case in cases)
    assert all(not hasattr(case, "weight") for case in cases)


@pytest.mark.parametrize("ability", (0.2, 0.5, 0.8))
@pytest.mark.parametrize("demand", (0.5, 1.0, 1.5))
def test_constructed_goal_reproduces_declared_relative_demand(
    ability: float,
    demand: float,
) -> None:
    goal = goal_torque_for_relative_demand(
        (1.0, -0.6),
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=ability,
        relative_task_demand=demand,
    )
    actual = patient_relative_task_demand(
        goal,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=ability,
    )
    assert actual == pytest.approx(demand)
