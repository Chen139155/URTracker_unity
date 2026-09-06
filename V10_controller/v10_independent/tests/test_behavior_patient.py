import numpy as np

from v10_env.behavior import (
    BehaviorProfile,
    ParticipationBehaviorTree,
    ParticipationState,
)
from v10_env.dynamics import PlanarTwoLinkArm
from v10_env.patient import PatientConfig, VirtualPatient


def test_gaze_grade_drives_participation_without_a_fixed_time_schedule() -> None:
    tree = ParticipationBehaviorTree(BehaviorProfile.RECURRENT_LAPSE)
    states = []
    for index, gaze_state in enumerate(("normal", "mild", "mild", "normal")):
        states.append(
            tree.step(
                index * 0.02,
                dt_seconds=0.02,
                gaze_attention_state=gaze_state,
            ).value
        )
    assert states == ["high", "low", "low", "high"]
    assert tree.transition_count == 2
    assert tree.gaze_event_count == 1


def test_participation_recovers_only_after_gaze_returns_to_normal() -> None:
    tree = ParticipationBehaviorTree(BehaviorProfile.TRANSIENT_LAPSE)
    assert tree.step(
        5.0,
        dt_seconds=0.02,
        gaze_attention_state="severe",
    ) is ParticipationState.LOW
    assert tree.step(
        20.0,
        dt_seconds=0.02,
        gaze_attention_state="severe",
    ) is ParticipationState.LOW
    assert tree.step(
        20.02,
        dt_seconds=0.02,
        gaze_attention_state="normal",
        gaze_event_recovery=True,
    ) is ParticipationState.HIGH
    assert tree.challenge_recovery_occurred
    assert tree.transition_count == 2


def test_low_participation_recruits_declared_fraction_before_ability_limit() -> None:
    config = PatientConfig(base_motor_noise_n_m=0.0)
    high = VirtualPatient(np.random.default_rng(4), config=config)
    low = VirtualPatient(np.random.default_rng(4), config=config)
    high.reset(ability=0.8, behavior_profile=BehaviorProfile.STABLE_ATTENTIVE)
    low.reset(
        ability=0.8,
        behavior_profile=BehaviorProfile.SUSTAINED_LAPSE,
        low_participation_recruitment_fraction=0.25,
    )
    high_arm = PlanarTwoLinkArm()
    low_arm = PlanarTwoLinkArm()
    high_arm.reset([-1.0, 1.2])
    low_arm.reset([-1.0, 1.2])
    target = np.array([-0.99, 1.19])
    for step in range(1_000):
        high_output = high.compute(
            arm=high_arm,
            target_joint_position_rad=target,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="normal",
        )
        low_output = low.compute(
            arm=low_arm,
            target_joint_position_rad=target,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="severe",
        )
    assert np.isclose(low_output.recruitment_fraction, 0.25, atol=2.0e-4)
    np.testing.assert_allclose(
        low_output.active_joint_torque_n_m,
        0.25 * high_output.active_joint_torque_n_m,
        atol=5.0e-5,
    )


def test_participation_scales_ability_bounded_torque_under_high_demand() -> None:
    config = PatientConfig(base_motor_noise_n_m=0.0)
    high = VirtualPatient(np.random.default_rng(6), config=config)
    low = VirtualPatient(np.random.default_rng(6), config=config)
    high.reset(
        ability=0.8,
        behavior_profile=BehaviorProfile.STABLE_ATTENTIVE,
    )
    low.reset(
        ability=0.8,
        behavior_profile=BehaviorProfile.SUSTAINED_LAPSE,
        low_participation_recruitment_fraction=0.5,
    )
    high_arm = PlanarTwoLinkArm()
    low_arm = PlanarTwoLinkArm()
    high_arm.reset([-1.0, 1.2])
    low_arm.reset([-1.0, 1.2])
    target = np.array([0.5, -0.5])
    for step in range(1_000):
        high_output = high.compute(
            arm=high_arm,
            target_joint_position_rad=target,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="normal",
        )
        low_output = low.compute(
            arm=low_arm,
            target_joint_position_rad=target,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="severe",
        )
    assert np.isclose(low_output.recruitment_fraction, 0.5, atol=2.0e-4)
    np.testing.assert_allclose(
        low_output.active_joint_torque_n_m,
        0.5 * high_output.active_joint_torque_n_m,
        atol=5.0e-4,
    )


def test_ability_limits_force_without_becoming_a_participation_state() -> None:
    config = PatientConfig(base_motor_noise_n_m=0.0)
    low = VirtualPatient(np.random.default_rng(5), config=config)
    high = VirtualPatient(np.random.default_rng(5), config=config)
    low.reset(ability=0.2, behavior_profile=BehaviorProfile.STABLE_ATTENTIVE)
    high.reset(ability=0.8, behavior_profile=BehaviorProfile.STABLE_ATTENTIVE)
    low_arm = PlanarTwoLinkArm()
    high_arm = PlanarTwoLinkArm()
    low_arm.reset([-1.0, 1.2])
    high_arm.reset([-1.0, 1.2])
    target = np.array([0.5, -0.5])
    low_output = low.compute(
        arm=low_arm,
        target_joint_position_rad=target,
        outer_dt_seconds=0.02,
    )
    high_output = high.compute(
        arm=high_arm,
        target_joint_position_rad=target,
        outer_dt_seconds=0.02,
    )
    assert low_output.participation_state == high_output.participation_state == "high"
    assert low_output.capacity_limited
    assert np.linalg.norm(low_output.active_joint_torque_n_m) < np.linalg.norm(
        high_output.active_joint_torque_n_m
    )
