import pytest

from v10_env.mechanical_state import assess_mechanical_state


def test_good_position_does_not_hide_robot_dominated_motion() -> None:
    assessment = assess_mechanical_state(
        error_m=0.005,
        error_rate_mps=-0.002,
        sensed_force_motion_n=0.1,
        sensed_force_correction_n=0.0,
        robot_force_motion_n=1.0,
        robot_force_correction_n=0.0,
    )
    assert assessment.trajectory_adequate
    assert not assessment.patient_contribution_adequate
    assert not assessment.mechanical_state_qualified
    assert assessment.state == "assisted_completion"
    assert assessment.force_need_score > assessment.tracking_need_score


def test_patient_dominated_support_can_be_mechanically_qualified() -> None:
    assessment = assess_mechanical_state(
        error_m=0.005,
        error_rate_mps=-0.002,
        sensed_force_motion_n=1.2,
        sensed_force_correction_n=0.1,
        robot_force_motion_n=0.3,
        robot_force_correction_n=0.0,
    )
    assert assessment.trajectory_adequate
    assert assessment.patient_contribution_adequate
    assert assessment.mechanical_state_qualified
    assert assessment.state == "active_completion"
    assert assessment.task_support_basis == "motion"
    assert assessment.patient_support_share == pytest.approx(0.8)


def test_nonorthogonal_force_projections_are_not_double_counted() -> None:
    assessment = assess_mechanical_state(
        error_m=0.005,
        error_rate_mps=-0.002,
        sensed_force_motion_n=1.0,
        sensed_force_correction_n=1.0,
        robot_force_motion_n=0.25,
        robot_force_correction_n=0.25,
    )
    assert assessment.task_support_basis == "motion"
    assert assessment.patient_task_support_n == pytest.approx(1.0)
    assert assessment.robot_task_support_n == pytest.approx(0.25)


def test_outside_tolerance_uses_correction_support() -> None:
    assessment = assess_mechanical_state(
        error_m=0.03,
        error_rate_mps=0.005,
        sensed_force_motion_n=2.0,
        sensed_force_correction_n=0.6,
        robot_force_motion_n=1.0,
        robot_force_correction_n=0.2,
    )
    assert assessment.task_support_basis == "correction"
    assert assessment.patient_task_support_n == pytest.approx(0.6)
    assert assessment.robot_task_support_n == pytest.approx(0.2)


def test_attention_is_not_part_of_mechanical_state_interface() -> None:
    assessment = assess_mechanical_state(
        error_m=0.03,
        error_rate_mps=0.01,
        sensed_force_motion_n=2.0,
        sensed_force_correction_n=0.0,
        robot_force_motion_n=0.2,
        robot_force_correction_n=0.0,
    )
    assert not assessment.trajectory_adequate
    assert not assessment.mechanical_state_qualified
    assert assessment.state == "effortful_incomplete"


def test_unhelpful_force_and_bad_tracking_is_insufficient_or_obstructive() -> None:
    assessment = assess_mechanical_state(
        error_m=0.03,
        error_rate_mps=0.01,
        sensed_force_motion_n=-1.0,
        sensed_force_correction_n=-0.5,
        robot_force_motion_n=0.2,
        robot_force_correction_n=0.0,
    )
    assert assessment.state == "insufficient_or_obstructive"
    assert not assessment.patient_contribution_adequate
