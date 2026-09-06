from __future__ import annotations

import inspect

import numpy as np
import pytest

from v10_candidates.participation_tree import (
    LowParticipationOutcome,
    ParticipationState,
    ParticipationTreeCandidate,
    patient_relative_task_demand,
    recruit_goal_directed_torque,
)


MAX_TORQUE = np.array([3.5, 2.5])


def test_low_participation_can_recover_or_remain_low_without_probability() -> None:
    recover = ParticipationTreeCandidate(ParticipationState.LOW)
    recovered = recover.resolve_low_participation(
        LowParticipationOutcome.RECOVER
    )
    assert recovered.previous_state is ParticipationState.LOW
    assert recovered.next_state is ParticipationState.HIGH

    persist = ParticipationTreeCandidate(ParticipationState.LOW)
    persisted = persist.resolve_low_participation(
        LowParticipationOutcome.REMAIN_LOW
    )
    assert persisted.next_state is ParticipationState.LOW
    assert not hasattr(persist, "transition_probability")
    assert not hasattr(persist, "rng")


def test_branch_sequence_is_explicit_and_deterministic() -> None:
    tree = ParticipationTreeCandidate()
    assert tree.declare_lapse() is ParticipationState.LOW
    assert tree.resolve_low_participation(
        LowParticipationOutcome.REMAIN_LOW
    ).next_state is ParticipationState.LOW
    assert tree.resolve_low_participation(
        LowParticipationOutcome.RECOVER
    ).next_state is ParticipationState.HIGH
    with pytest.raises(RuntimeError, match="only from LOW"):
        tree.resolve_low_participation(LowParticipationOutcome.RECOVER)


def test_low_endpoint_does_not_automatically_replace_robot_assistance() -> None:
    signature = inspect.signature(recruit_goal_directed_torque)
    assert "robot_force" not in signature.parameters
    assert "robot_assistance" not in signature.parameters
    result = recruit_goal_directed_torque(
        [1.6, 1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.LOW,
    )
    np.testing.assert_allclose(result.active_joint_torque_n_m, [0.0, 0.0])
    assert not result.capacity_limited


def test_recovery_recruits_goal_torque_not_withdrawn_robot_force() -> None:
    result = recruit_goal_directed_torque(
        [1.6, -1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.HIGH,
    )
    np.testing.assert_allclose(result.active_joint_torque_n_m, [1.6, -1.2])
    assert not result.capacity_limited


def test_binary_low_state_can_have_a_declared_nonzero_motor_recruitment() -> None:
    result = recruit_goal_directed_torque(
        [1.6, -1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.LOW,
        low_participation_recruitment_fraction=0.5,
    )
    np.testing.assert_allclose(result.active_joint_torque_n_m, [0.8, -0.6])
    assert result.participation_state is ParticipationState.LOW


def test_low_recruitment_fraction_must_remain_below_high_endpoint() -> None:
    with pytest.raises(ValueError, match="inside"):
        recruit_goal_directed_torque(
            [1.0, 1.0],
            maximum_active_joint_torque_n_m=MAX_TORQUE,
            ability=0.8,
            participation_state=ParticipationState.LOW,
            low_participation_recruitment_fraction=1.0,
        )


def test_same_task_reaches_capacity_earlier_for_lower_ability() -> None:
    goal = [1.6, 1.2]
    low = recruit_goal_directed_torque(
        goal,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.2,
        participation_state=ParticipationState.HIGH,
    )
    high = recruit_goal_directed_torque(
        goal,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.HIGH,
    )
    assert low.capacity_limited
    assert not high.capacity_limited
    np.testing.assert_allclose(low.active_joint_torque_n_m, [0.7, 0.5])
    np.testing.assert_allclose(high.active_joint_torque_n_m, goal)
    assert low.relative_task_demand > high.relative_task_demand


def test_patient_relative_task_demand_has_physical_capacity_boundary() -> None:
    capacity = MAX_TORQUE * 0.8
    assert patient_relative_task_demand(
        0.5 * capacity,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
    ) == pytest.approx(0.5)
    assert patient_relative_task_demand(
        capacity,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
    ) == pytest.approx(1.0)
    assert patient_relative_task_demand(
        1.5 * capacity,
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
    ) == pytest.approx(1.5)


def test_zero_ability_reports_infinite_nonzero_task_demand() -> None:
    assert np.isinf(
        patient_relative_task_demand(
            [0.1, 0.0],
            maximum_active_joint_torque_n_m=MAX_TORQUE,
            ability=0.0,
        )
    )
