from dataclasses import replace

import numpy as np
import pytest

from v10_env.dynamics import PlanarTwoLinkArm
from v10_env.gaze_generator import GazeConfig, GazeGenerator
from v10_env.patient import PatientConfig, VirtualPatient


def test_patient_has_no_independent_attention_or_engagement_state() -> None:
    patient = VirtualPatient(np.random.default_rng(10))
    patient.reset(ability=0.8, behavior_profile="stable_high_participation")
    assert not hasattr(patient, "attention")
    assert not hasattr(patient, "engagement")

def test_legacy_gaze_generator_uses_measured_task_coordinate_distribution() -> None:
    cfg = GazeConfig()
    cfg = replace(cfg, mode="legacy_measured_iid_v1")
    assert cfg.task_radius_units == 4.0
    generator = GazeGenerator(np.random.default_rng(123), cfg)
    samples = [
        generator.sample(attention_level=1.0, trial_progress=0.0)
        for _ in range(20000)
    ]
    errors = np.asarray([sample.error_xy_task for sample in samples])
    burst_fraction = np.mean(
        [sample.burst_occurred for sample in samples]
    )
    assert np.std(errors[:, 1]) > np.std(errors[:, 0])
    assert abs(
        burst_fraction
        - cfg.natural_burst_probability_per_sample
    ) < 0.015


def test_legacy_gaze_progress_changes_noise_under_matched_attention() -> None:
    cfg = replace(GazeConfig(), mode="legacy_measured_iid_v1")
    early = GazeGenerator(np.random.default_rng(456), cfg)
    late = GazeGenerator(np.random.default_rng(456), cfg)
    early_errors = [
        early.sample(attention_level=0.7, trial_progress=0.0).relative_error
        for _ in range(5000)
    ]
    late_errors = [
        late.sample(attention_level=0.7, trial_progress=1.0).relative_error
        for _ in range(5000)
    ]
    assert np.mean(late_errors) > np.mean(early_errors)


def test_legacy_gaze_is_invariant_to_latent_attention_and_engagement() -> None:
    cfg = replace(GazeConfig(), mode="legacy_measured_iid_v1")
    high = GazeGenerator(np.random.default_rng(789), cfg)
    low = GazeGenerator(np.random.default_rng(789), cfg)
    high_errors = [
        high.sample(
            attention_level=0.7,
            engagement_level=0.9,
            trial_progress=0.5,
        ).relative_error
        for _ in range(10000)
    ]
    low_errors = [
        low.sample(
            attention_level=0.7,
            engagement_level=0.1,
            trial_progress=0.5,
        ).relative_error
        for _ in range(10000)
    ]
    assert np.array_equal(high_errors, low_errors)


def test_stateful_gaze_updates_at_25_hz_under_50_hz_calls() -> None:
    generator = GazeGenerator(np.random.default_rng(101))
    initial = generator.reset(attention_level=0.6)
    initial_source_index = generator.source_sample_index
    held = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.02,
    )
    held_source_index = generator.source_sample_index
    updated = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.02,
    )
    updated_source_index = generator.source_sample_index
    held_again = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.02,
    )
    held_again_source_index = generator.source_sample_index

    assert not held.sample_updated
    np.testing.assert_array_equal(held.error_xy_task, initial.error_xy_task)
    assert updated.sample_updated
    assert held_source_index == initial_source_index
    assert updated_source_index == initial_source_index + 1
    assert held_again_source_index == updated_source_index
    assert not held_again.sample_updated
    np.testing.assert_array_equal(
        held_again.error_xy_task,
        updated.error_xy_task,
    )


def test_measured_gaze_emits_contiguous_samples_before_grading() -> None:
    sequence = np.column_stack(
        (np.arange(10, dtype=np.float64), -np.arange(10, dtype=np.float64))
    )
    config = replace(
        GazeConfig(),
        minimum_contiguous_seconds=0.40,
    )
    generator = GazeGenerator(
        np.random.default_rng(17),
        config,
        empirical_sequences=(sequence,),
    )
    first = generator.reset(attention_level=0.7)
    second = generator.sample(
        attention_level=0.7,
        trial_progress=0.0,
        dt_seconds=0.04,
    )
    np.testing.assert_allclose(first.error_xy_task, sequence[0])
    np.testing.assert_allclose(second.error_xy_task, sequence[1])
    assert generator.source_start_index == 0
    assert generator.source_sample_index == 1


def test_measured_gaze_source_index_restarts_when_segment_is_exhausted() -> None:
    sequence = np.asarray([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    config = replace(GazeConfig(), minimum_contiguous_seconds=0.08)
    generator = GazeGenerator(
        np.random.default_rng(23),
        config,
        empirical_sequences=(sequence,),
    )

    first = generator.reset(attention_level=0.7)
    second = generator.sample(
        attention_level=0.7,
        trial_progress=0.0,
        dt_seconds=0.04,
    )
    restarted = generator.sample(
        attention_level=0.7,
        trial_progress=0.0,
        dt_seconds=0.04,
    )

    np.testing.assert_allclose(first.error_xy_task, sequence[0])
    np.testing.assert_allclose(second.error_xy_task, sequence[1])
    np.testing.assert_allclose(restarted.error_xy_task, sequence[0])
    assert generator.source_sequence_index == 0
    assert generator.source_start_index == 0
    assert generator.source_sample_index == 0


def test_controlled_audit_event_waits_for_next_gaze_update() -> None:
    generator = GazeGenerator(np.random.default_rng(102))
    generator.reset(attention_level=0.6)
    generator.force_deviation_event_on_next_update_for_audit()

    held = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.02,
    )
    onset = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.02,
    )
    continued = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.04,
    )

    assert not held.sample_updated
    assert not held.deviation_event_onset
    assert onset.sample_updated
    assert onset.deviation_event_onset
    assert onset.attention_state == "mild"
    assert onset.relative_error >= generator.config.mild_loss_threshold_relative_error
    assert onset.relative_error < generator.config.severe_loss_threshold_relative_error
    assert onset.event_onset_increment_relative_error == 0.0
    assert not continued.deviation_event_onset


def test_active_gaze_stream_is_generated_before_attention_or_support_inputs() -> None:
    first = GazeGenerator(np.random.default_rng(202))
    second = GazeGenerator(np.random.default_rng(202))
    first.reset(attention_level=0.2, engagement_level=0.1)
    second.reset(attention_level=0.9, engagement_level=0.9)
    for _ in range(200):
        low = first.sample(
            attention_level=0.2,
            engagement_level=0.1,
            trial_progress=0.5,
            dt_seconds=0.04,
            robot_task_support_n=0.0,
            patient_active_task_support_n=0.0,
            tracking_error_m=0.10,
        )
        high = second.sample(
            attention_level=0.9,
            engagement_level=0.9,
            trial_progress=0.5,
            dt_seconds=0.04,
            robot_task_support_n=20.0,
            patient_active_task_support_n=20.0,
            tracking_error_m=0.0,
        )
        np.testing.assert_array_equal(low.error_xy_task, high.error_xy_task)
        assert low.attention_state == high.attention_state


def test_three_grades_are_a_single_downstream_classification() -> None:
    generator = GazeGenerator(np.random.default_rng(303))
    assert generator._classify_relative_error(0.349) == "normal"
    assert generator._classify_relative_error(0.35) == "mild"
    assert generator._classify_relative_error(0.999) == "mild"
    assert generator._classify_relative_error(1.0) == "severe"


def test_one_non_normal_interval_has_one_onset_and_one_recovery() -> None:
    generator = GazeGenerator(
        np.random.default_rng(404),
        replace(
            GazeConfig(),
            classification_window_seconds=0.04,
            natural_sigma_task_xy=(1.0e-9, 1.0e-9),
            natural_burst_probability_per_sample=0.0,
            fatigue_drift_linear_coeff=0.0,
        ),
        empirical_sequences=(np.zeros((1000, 2), dtype=np.float64),),
    )
    generator.reset(attention_level=0.6)
    generator.force_deviation_event_on_next_update_for_audit("mild")
    onset = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.04,
    )
    recovery = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.04,
    )
    normal = generator.sample(
        attention_level=0.6,
        trial_progress=0.0,
        dt_seconds=0.04,
    )
    assert onset.attention_state == "mild"
    assert onset.deviation_event_onset
    assert recovery.attention_state == "normal"
    assert recovery.deviation_event_recovery
    assert not normal.deviation_event_onset
    assert not normal.deviation_event_recovery


def test_participation_state_changes_goal_torque_recruitment() -> None:
    arm_high = PlanarTwoLinkArm()
    arm_low = PlanarTwoLinkArm()
    arm_high.reset([-1.0, 1.2])
    arm_low.reset([-1.0, 1.2])
    target_q = np.array([-0.8, 1.0])
    config = PatientConfig(base_motor_noise_n_m=0.0)
    high_patient = VirtualPatient(np.random.default_rng(22), config=config)
    low_patient = VirtualPatient(np.random.default_rng(22), config=config)
    high_patient.reset(
        ability=0.8,
        behavior_profile="stable_attentive",
    )
    low_patient.reset(
        ability=0.8,
        behavior_profile="single_sustained_gaze_lapse",
        low_participation_recruitment_fraction=0.25,
    )
    for step in range(1_000):
        high = high_patient.compute(
            arm=arm_high,
            target_joint_position_rad=target_q,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="normal",
        )
        low = low_patient.compute(
            arm=arm_low,
            target_joint_position_rad=target_q,
            outer_dt_seconds=0.02,
            time_seconds=step * 0.02,
            gaze_attention_state="severe",
        )
    assert high.recruitment_fraction == 1.0
    assert np.isclose(low.recruitment_fraction, 0.25, atol=2.0e-4)
    assert np.linalg.norm(high.active_joint_torque_n_m) > np.linalg.norm(
        low.active_joint_torque_n_m
    )


def test_robot_assistance_is_not_a_patient_compute_input() -> None:
    import inspect

    parameters = inspect.signature(VirtualPatient.compute).parameters
    assert "recent_robot_force_n" not in parameters


def test_ability_changes_capacity_without_rescaling_unsaturated_feedback() -> None:
    config = PatientConfig(base_motor_noise_n_m=0.0)
    target_near = np.array([-0.99, 1.19])
    target_far = np.array([0.5, -0.5])

    low = VirtualPatient(np.random.default_rng(31), config=config)
    high = VirtualPatient(np.random.default_rng(31), config=config)
    low.reset(ability=0.4, behavior_profile="stable_high_participation")
    high.reset(ability=0.9, behavior_profile="stable_high_participation")

    low_arm = PlanarTwoLinkArm()
    high_arm = PlanarTwoLinkArm()
    low_arm.reset([-1.0, 1.2])
    high_arm.reset([-1.0, 1.2])
    low_near = low.compute(
        arm=low_arm,
        target_joint_position_rad=target_near,
        outer_dt_seconds=0.02,
    )
    high_near = high.compute(
        arm=high_arm,
        target_joint_position_rad=target_near,
        outer_dt_seconds=0.02,
    )
    np.testing.assert_allclose(
        low_near.active_joint_torque_n_m,
        high_near.active_joint_torque_n_m,
    )

    low.reset(ability=0.4, behavior_profile="stable_high_participation")
    high.reset(ability=0.9, behavior_profile="stable_high_participation")
    low_arm.reset([-1.0, 1.2])
    high_arm.reset([-1.0, 1.2])
    low_far = low.compute(
        arm=low_arm,
        target_joint_position_rad=target_far,
        outer_dt_seconds=0.02,
    )
    high_far = high.compute(
        arm=high_arm,
        target_joint_position_rad=target_far,
        outer_dt_seconds=0.02,
    )
    assert np.linalg.norm(high_far.active_joint_torque_n_m) > np.linalg.norm(
        low_far.active_joint_torque_n_m
    )
    assert low_far.active_torque_was_limited
    np.testing.assert_array_less(
        np.abs(low_far.active_joint_torque_n_m),
        np.asarray(config.maximum_active_joint_torque_n_m) * 0.4 + 1e-12,
    )
