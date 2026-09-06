"""Versioned simulation trace aligned with the planned real-robot evidence.

The serializer is deliberately outside the observation and reward paths.  It
records quantities that the simulator already computes; hidden patient fields
remain audit-only ground truth and are never returned as policy observations.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


SIMULATION_PAPER_TRACE_SCHEMA = "1.0-sim-real-task-frame-aligned"

# These planned real-robot measurements do not have a genuine simulator
# counterpart.  They are declared once in artifact metadata and are not filled
# with fabricated zeros or copied from another variable.
REAL_ONLY_UNAVAILABLE_FIELDS = (
    "unity_clock_seconds",
    "robot_clock_seconds",
    "force_sensor_clock_seconds",
    "tobii_clock_seconds",
    "policy_wall_clock_seconds",
    "left_eye_gaze_point_xy",
    "right_eye_gaze_point_xy",
    "left_eye_validity",
    "right_eye_validity",
    "fused_screen_gaze_point_xy",
    "raw_force_torque_sensor_wrench_6d",
)

SIMULATOR_AUDIT_ONLY_FIELDS = (
    "patient_nominal_ability",
    "behavior_profile",
    "participation_state",
    "patient_active_force_xy_n",
    "patient_passive_force_xy_n",
    "patient_active_joint_torque_n_m",
    "patient_passive_joint_torque_n_m",
    "patient_visual_motor_joint_torque_n_m",
    "patient_goal_joint_torque_n_m",
    "patient_recruitment_fraction",
    "patient_relative_task_demand",
    "patient_participation_loss_activation",
    "patient_capacity_limited",
    "patient_active_torque_limited",
    "patient_passive_torque_limited",
    "gaze_motor_patient_disturbance_xy_n",
    "patient_perceived_target_position_xy_m",
)


def _vector2(info: Mapping[str, Any], name: str) -> np.ndarray:
    value = np.asarray(info[name], dtype=np.float64)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite two-dimensional vector")
    return value


def _json_vector(value: Any) -> list[float]:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("paper trace vectors must be finite")
    return array.astype(float).tolist()


def _unit(value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    magnitude = float(np.linalg.norm(value))
    if magnitude > 1e-12:
        return value / magnitude
    fallback_magnitude = float(np.linalg.norm(fallback))
    if fallback_magnitude <= 1e-12:
        raise ValueError("cannot construct a task direction from zero vectors")
    return fallback / fallback_magnitude


def build_simulation_paper_trace_row(
    info: Mapping[str, Any],
    *,
    decision_index: int,
    sample_index_in_decision: int,
    dt_seconds: float,
) -> dict[str, Any]:
    """Serialize one physical simulator step without changing its dynamics."""

    endpoint_position = _vector2(info, "endpoint_position_m")
    target_position = _vector2(info, "target_position_m")
    endpoint_velocity = _vector2(info, "endpoint_velocity_mps")
    target_velocity = _vector2(info, "target_velocity_mps")
    error_vector = target_position - endpoint_position

    correction_unit = _unit(error_vector, target_velocity)
    target_motion_unit = _unit(target_velocity, correction_unit)
    tangent_candidate = np.asarray(
        [-correction_unit[1], correction_unit[0]], dtype=np.float64
    )
    task_tangent_unit = (
        tangent_candidate
        if float(np.dot(tangent_candidate, target_motion_unit)) >= 0.0
        else -tangent_candidate
    )

    interaction_force = _vector2(info, "interaction_force_n")
    robot_force = _vector2(info, "robot_command_force_n")
    patient_active_force = _vector2(info, "patient_active_endpoint_force_n")
    patient_passive_force = _vector2(info, "patient_passive_endpoint_force_n")

    time_seconds = float(info["time_seconds"])
    period_seconds = float(info["trajectory_period_seconds"])
    initial_phase_rad = float(info["initial_phase_rad"])
    phase_rad = float(
        (initial_phase_rad + 2.0 * math.pi * time_seconds / period_seconds)
        % (2.0 * math.pi)
    )
    raw_observation = info["raw_observation"]

    row = {
        "trace_schema": SIMULATION_PAPER_TRACE_SCHEMA,
        "source_domain": "simulation",
        "time_seconds": time_seconds,
        "physical_step_index": int(info["step_index"]),
        "decision_index": int(decision_index),
        "sample_index_in_decision": int(sample_index_in_decision),
        "dt_seconds": float(dt_seconds),
        "trajectory_phase_rad": phase_rad,
        "target_position_xy_m": target_position.astype(float).tolist(),
        "target_velocity_xy_mps": target_velocity.astype(float).tolist(),
        "target_acceleration_xy_mps2": _json_vector(
            info["target_acceleration_mps2"]
        ),
        "endpoint_position_xy_m": endpoint_position.astype(float).tolist(),
        "endpoint_velocity_xy_mps": endpoint_velocity.astype(float).tolist(),
        "endpoint_acceleration_xy_mps2": _json_vector(
            info["endpoint_acceleration_mps2"]
        ),
        "endpoint_acceleration_valid": bool(info["endpoint_acceleration_valid"]),
        "tracking_error_xy_m": error_vector.astype(float).tolist(),
        "tracking_error_m": float(np.linalg.norm(error_vector)),
        "tracking_error_rate_mps": float(raw_observation["e_rate_mps"]),
        "target_motion_unit_xy": target_motion_unit.astype(float).tolist(),
        "target_correction_unit_xy": correction_unit.astype(float).tolist(),
        "task_normal_unit_xy": correction_unit.astype(float).tolist(),
        "task_tangent_unit_xy": task_tangent_unit.astype(float).tolist(),
        "interaction_force_xy_n": interaction_force.astype(float).tolist(),
        "interaction_force_normal_n": float(
            np.dot(interaction_force, correction_unit)
        ),
        "interaction_force_tangent_n": float(
            np.dot(interaction_force, task_tangent_unit)
        ),
        "interaction_force_motion_n": float(
            np.dot(interaction_force, target_motion_unit)
        ),
        "patient_active_force_xy_n": patient_active_force.astype(float).tolist(),
        "patient_passive_force_xy_n": patient_passive_force.astype(float).tolist(),
        "patient_active_force_normal_n": float(
            np.dot(patient_active_force, correction_unit)
        ),
        "patient_active_force_tangent_n": float(
            np.dot(patient_active_force, task_tangent_unit)
        ),
        "patient_passive_force_normal_n": float(
            np.dot(patient_passive_force, correction_unit)
        ),
        "patient_passive_force_tangent_n": float(
            np.dot(patient_passive_force, task_tangent_unit)
        ),
        "patient_active_task_support_n": float(
            info["patient_active_task_support_n"]
        ),
        "patient_active_support_share": float(info["patient_active_support_share"]),
        "patient_active_task_power_w": float(info["patient_active_task_power_w"]),
        "robot_position_force_xy_n": _json_vector(info["robot_position_force_n"]),
        "robot_damping_force_xy_n": _json_vector(info["robot_damping_force_n"]),
        "robot_inertia_force_xy_n": _json_vector(info["robot_inertia_force_n"]),
        "robot_pre_limit_force_xy_n": _json_vector(info["robot_pre_limit_force_n"]),
        "robot_applied_force_xy_n": robot_force.astype(float).tolist(),
        "robot_applied_force_magnitude_n": float(np.linalg.norm(robot_force)),
        "robot_force_normal_n": float(np.dot(robot_force, correction_unit)),
        "robot_force_tangent_n": float(np.dot(robot_force, task_tangent_unit)),
        "robot_force_motion_n": float(np.dot(robot_force, target_motion_unit)),
        "robot_task_support_n": float(info["robot_instantaneous_task_support_n"]),
        "robot_task_power_w": float(info["robot_task_power_w"]),
        "robot_positive_work_increment_j": float(
            max(float(np.dot(robot_force, endpoint_velocity)), 0.0) * dt_seconds
        ),
        "robot_force_limited": bool(info["robot_force_limited"]),
        "robot_force_rate_limited": bool(info["robot_force_rate_limited"]),
        "safety_state": str(info["safety_state"]),
        "safety_trigger_reason": info["safety_trigger_reason"],
        "normalized_executed_policy_action": _json_vector(
            info["normalized_policy_action"]
        ),
        "executed_delta_k": _json_vector(info["policy_action"]),
        "effective_delta_k": _json_vector(info["effective_delta_k"]),
        "effective_delta_d": _json_vector(info["effective_delta_d"]),
        "effective_delta_m": _json_vector(info["effective_delta_m"]),
        "applied_k_n_per_m": _json_vector(info["applied_k"]),
        "applied_d_n_s_per_m": _json_vector(info["applied_d"]),
        "applied_m_kg": _json_vector(info["applied_m"]),
        "policy_command_suppressed": bool(info["policy_command_suppressed"]),
        "gaze_error_xy_task": _json_vector(info["gaze_error_xy_task"]),
        "gaze_radial_error_task": float(info["gaze_radial_error_task"]),
        "gaze_relative_error": float(info["gaze_relative_error"]),
        "gaze_sample_updated": bool(info["gaze_sample_updated"]),
        "gaze_attention_state": str(info["gaze_attention_state"]),
        "gaze_attention_level": float(info["gaze_attention_level"]),
        "gaze_engagement_level": float(info["gaze_engagement_level"]),
        "gaze_event_onset": bool(info["gaze_deviation_event_onset"]),
        "gaze_event_recovery": bool(info["gaze_deviation_event_recovery"]),
        "gaze_burst_occurred": bool(info["gaze_burst_occurred"]),
        "gaze_event_elapsed_seconds": float(info["gaze_event_elapsed_seconds"]),
        "gaze_event_remaining_seconds": float(
            info["gaze_event_remaining_seconds"]
        ),
        "gaze_event_rate_per_minute": float(info["gaze_event_rate_per_minute"]),
        "gaze_event_onset_baseline_relative_error": float(
            info["gaze_event_onset_baseline_relative_error"]
        ),
        "gaze_event_onset_increment_relative_error": float(
            info["gaze_event_onset_increment_relative_error"]
        ),
        "gaze_source_sequence_index": int(info["gaze_source_sequence_index"]),
        "gaze_source_start_index": int(info["gaze_source_start_index"]),
        "gaze_source_sample_index": int(info["gaze_source_sample_index"]),
        "gaze_motor_filtered_relative_error": float(
            info["gaze_motor_filtered_relative_error"]
        ),
        "gaze_motor_input_relative_error": float(
            info["gaze_motor_input_relative_error"]
        ),
        "gaze_motor_activation": float(info["gaze_motor_activation"]),
        "gaze_motor_instantaneous_event_activation": float(
            info["gaze_motor_instantaneous_event_activation"]
        ),
        "gaze_motor_event_activation": float(
            info["gaze_motor_event_activation"]
        ),
        "gaze_motor_extra_delay_seconds": float(
            info["gaze_motor_extra_delay_seconds"]
        ),
        "gaze_motor_target_offset_motion_normal_m": _json_vector(
            info["gaze_motor_target_offset_motion_normal_m"]
        ),
        "gaze_motor_target_offset_xy_m": _json_vector(
            info["gaze_motor_target_offset_xy_m"]
        ),
        "gaze_motor_patient_disturbance_xy_n": _json_vector(
            info["gaze_motor_patient_disturbance_xy_n"]
        ),
        "gaze_motor_pre_event_baseline_relative_error": float(
            info["gaze_motor_pre_event_baseline_relative_error"]
        ),
        "gaze_motor_increment_relative_error": float(
            info["gaze_motor_increment_relative_error"]
        ),
        "patient_perceived_target_position_xy_m": _json_vector(
            info["patient_perceived_target_position_m"]
        ),
        "gaze_recovery_clock_multiplier": float(
            info["gaze_recovery_clock_multiplier"]
        ),
        "gaze_assistance_withdrawal_fraction": float(
            info["gaze_assistance_withdrawal_fraction"]
        ),
        "gaze_patient_support_replacement_fraction": float(
            info["gaze_patient_support_replacement_fraction"]
        ),
        "controlled_interaction_force_xy_n": _json_vector(
            info["controlled_interaction_force_n"]
        ),
        "external_disturbance_force_xy_n": _json_vector(
            info["external_disturbance_force_n"]
        ),
        "patient_nominal_ability": float(info["patient_nominal_ability"]),
        "behavior_profile": str(info["behavior_profile"]),
        "participation_state": str(info["participation_state"]),
        "patient_recruitment_fraction": float(
            info["patient_recruitment_fraction"]
        ),
        "patient_relative_task_demand": float(info["patient_relative_task_demand"]),
        "patient_participation_loss_activation": float(
            info["patient_participation_loss_activation"]
        ),
        "patient_capacity_limited": bool(info["patient_capacity_limited"]),
        "patient_challenge_recovery_occurred": bool(
            info["patient_challenge_recovery_occurred"]
        ),
        "patient_reaction_delay_seconds": float(info["reaction_delay_seconds"]),
        "patient_active_torque_limited": bool(
            info["patient_active_torque_limited"]
        ),
        "patient_passive_torque_limited": bool(
            info["patient_passive_torque_limited"]
        ),
        "patient_active_joint_torque_n_m": _json_vector(
            info["patient_active_joint_torque_n_m"]
        ),
        "patient_passive_joint_torque_n_m": _json_vector(
            info["patient_passive_joint_torque_n_m"]
        ),
        "patient_visual_motor_joint_torque_n_m": _json_vector(
            info["patient_visual_motor_joint_torque_n_m"]
        ),
        "patient_goal_joint_torque_n_m": _json_vector(
            info["patient_goal_joint_torque_n_m"]
        ),
        "mechanical_state": str(info["state"]),
        "mechanical_task_support_basis": str(info["task_support_basis"]),
        "mechanical_patient_motion_support_n": float(
            info["patient_motion_support_n"]
        ),
        "mechanical_robot_motion_support_n": float(info["robot_motion_support_n"]),
        "mechanical_patient_correction_support_n": float(
            info["patient_correction_support_n"]
        ),
        "mechanical_robot_correction_support_n": float(
            info["robot_correction_support_n"]
        ),
        "mechanical_patient_effort_support_n": float(
            info["patient_effort_support_n"]
        ),
        "mechanical_patient_opposing_force_n": float(
            info["patient_opposing_force_n"]
        ),
        "r_tracking": float(info["r_tracking"]),
        "r_robot_contribution": float(info["r_robot_contribution"]),
        "r_action_smoothness": float(info["r_action_smoothness"]),
    }
    validate_simulation_paper_trace_row(row)
    return row


def validate_simulation_paper_trace_row(row: Mapping[str, Any]) -> None:
    """Reject incomplete or geometrically inconsistent physical trace rows."""

    required = (
        "time_seconds",
        "physical_step_index",
        "decision_index",
        "target_position_xy_m",
        "endpoint_position_xy_m",
        "tracking_error_xy_m",
        "task_normal_unit_xy",
        "task_tangent_unit_xy",
        "interaction_force_xy_n",
        "robot_applied_force_xy_n",
        "patient_active_force_xy_n",
        "gaze_error_xy_task",
        "executed_delta_k",
        "applied_k_n_per_m",
    )
    missing = [name for name in required if name not in row]
    if missing:
        raise ValueError(f"simulation paper trace is missing fields: {missing}")
    for name in (
        "target_position_xy_m",
        "endpoint_position_xy_m",
        "tracking_error_xy_m",
        "task_normal_unit_xy",
        "task_tangent_unit_xy",
        "interaction_force_xy_n",
        "robot_applied_force_xy_n",
        "patient_active_force_xy_n",
        "gaze_error_xy_task",
    ):
        value = np.asarray(row[name], dtype=np.float64)
        if value.shape != (2,) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be a finite two-dimensional vector")
    normal = np.asarray(row["task_normal_unit_xy"], dtype=np.float64)
    tangent = np.asarray(row["task_tangent_unit_xy"], dtype=np.float64)
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-8):
        raise ValueError("task normal must be unit length")
    if not np.isclose(np.linalg.norm(tangent), 1.0, atol=1e-8):
        raise ValueError("task tangent must be unit length")
    if not np.isclose(float(np.dot(normal, tangent)), 0.0, atol=1e-8):
        raise ValueError("task normal and tangent must be orthogonal")
