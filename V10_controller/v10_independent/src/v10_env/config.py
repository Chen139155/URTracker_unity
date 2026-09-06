"""Runtime configuration for the independent V10 simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import json
import yaml

from .patient import PatientConfig
from .gaze_generator import GazeConfig
from .gaze_motor import GazeMotorConfig


@dataclass(frozen=True)
class TrajectoryConfig:
    center_x_m: float = 0.32
    center_y_m: float = -0.20
    radius_m: float = 0.08
    period_seconds: float = 10.0
    training_period_range_seconds: tuple[float, float] = (6.0, 12.0)


@dataclass(frozen=True)
class DisturbanceConfig:
    trigger_probability_per_step: float = 0.0
    duration_steps: int = 15
    force_min_n: float = 4.0
    force_max_n: float = 10.0


@dataclass(frozen=True)
class ObservationScaleConfig:
    """Physical working ranges used by the shared observation contract."""

    e_m_m: float = 0.05
    e_c_m: float = 0.05
    e_current_m: float = 0.05
    e_bar_m: float = 0.05
    e_rate_mps: float = 0.02
    force_n: float = 30.0
    task_support_n: float = 10.850979408344735


@dataclass(frozen=True)
class V10EnvConfig:
    outer_hz: float = 50.0
    inner_hz: float = 500.0
    episode_seconds: float = 25.0
    motion_window_seconds: float = 1.0
    gaze_window_seconds: float = 1.0
    recent_error_window_seconds: float = 0.25
    mechanical_window_seconds: float = 1.0
    patient_response_window_seconds: float = 4.0
    observation_profile: str = (
        "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    action_profile: str = "kd_v1"
    base_k_n_per_m: float = 60.0
    base_d_n_s_per_m: float = 6.347507777144453
    base_m_kg: float = 0.16787856242045548
    axis_force_limit_n: float = 30.0
    axis_force_rate_limit_nps: float | None = None
    impedance_parameter_mapping: str = "training_multiplicative"
    simulation_safety_layer_enabled: bool = True
    reward_robot_force_scale_n: float = 10.850979408344735
    reward_robot_contribution_weight: float = 32.0
    reward_tracking_within_tolerance_weight: float = 0.70
    reward_tracking_excess_weight: float = 4.0
    reward_action_smoothness_weight: float = 0.1
    reward_discount_gamma_per_decision: float = 0.99
    # Retained for legacy physical-step artifacts and non-session utilities.
    reward_discount_gamma: float = 0.99
    mechanical_force_evidence_weight: float = 0.65
    mechanical_capable_patient_task_force_reference_n: float = 10.850979408344735
    mechanical_support_noise_floor_n: float = 0.5
    observation_scales: ObservationScaleConfig = field(
        default_factory=ObservationScaleConfig
    )
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    patient: PatientConfig = field(default_factory=PatientConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    visual_motor: GazeMotorConfig = field(default_factory=GazeMotorConfig)

    @property
    def outer_dt(self) -> float:
        return 1.0 / self.outer_hz

    @property
    def inner_dt(self) -> float:
        return 1.0 / self.inner_hz

    @property
    def inner_steps_per_outer(self) -> int:
        ratio = self.inner_hz / self.outer_hz
        rounded = int(round(ratio))
        if abs(ratio - rounded) > 1e-9:
            raise ValueError("inner_hz must be an integer multiple of outer_hz")
        return rounded

    @property
    def max_steps(self) -> int:
        return int(round(self.episode_seconds * self.outer_hz))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "V10EnvConfig":
        timing = mapping.get("timing", {})
        observation = mapping.get("observation", {})
        action = mapping.get("action", {})
        scales = observation.get("scales", {})
        impedance = mapping.get("impedance", {}).get("training_base", {})
        simulation = mapping.get("simulation", {})
        reward = mapping.get("reward", {})
        assistance_need = mapping.get(
            "mechanical_assessment",
            reward.get("assistance_need", {}),
        )
        trajectory = simulation.get("trajectory", {})
        disturbance = simulation.get("disturbance", {})
        patient = simulation.get("virtual_patient", {})
        visual_motor = simulation.get("gaze_motor_coupling", {})
        gaze_generation = mapping.get("gaze_generation", {})
        return cls(
            outer_hz=float(timing.get("outer_decision_hz", 50.0)),
            inner_hz=float(timing.get("inner_dynamics_hz", 500.0)),
            episode_seconds=float(timing.get("episode_seconds", 25.0)),
            motion_window_seconds=float(timing.get("motion_window_seconds", 1.0)),
            gaze_window_seconds=float(timing.get("gaze_window_seconds", 1.0)),
            recent_error_window_seconds=float(
                timing.get("recent_error_window_seconds", 0.25)
            ),
            mechanical_window_seconds=float(
                timing.get("mechanical_window_seconds", 1.0)
            ),
            patient_response_window_seconds=float(
                timing.get("patient_response_window_seconds", 4.0)
            ),
            observation_profile=str(
                observation.get("profile", "multimodal_direct_v1")
            ),
            action_profile=str(action.get("profile", "kd_v1")),
            base_k_n_per_m=float(
                impedance.get("K_n_per_m", 60.0)
            ),
            base_d_n_s_per_m=float(
                impedance.get("D_n_s_per_m", 6.347507777144453)
            ),
            base_m_kg=float(
                impedance.get("M_kg", 0.16787856242045548)
            ),
            axis_force_limit_n=float(
                simulation.get("axis_force_limit_n", 30.0)
            ),
            axis_force_rate_limit_nps=(
                None
                if simulation.get("axis_force_rate_limit_nps") is None
                else float(simulation["axis_force_rate_limit_nps"])
            ),
            impedance_parameter_mapping=str(
                mapping.get("impedance", {}).get(
                    "parameter_mapping", "training_multiplicative"
                )
            ),
            simulation_safety_layer_enabled=bool(
                simulation.get("safety_layer_enabled", True)
            ),
            reward_robot_force_scale_n=float(
                reward.get("robot_force_scale_n", 10.850979408344735)
            ),
            reward_robot_contribution_weight=float(
                reward.get("robot_contribution_weight", 32.0)
            ),
            reward_tracking_within_tolerance_weight=float(
                reward.get(
                    "tracking_within_tolerance_weight", 0.70
                )
            ),
            reward_tracking_excess_weight=float(
                reward.get(
                    "tracking_excess_weight", 4.0
                )
            ),
            reward_action_smoothness_weight=float(
                reward.get("action_smoothness_weight", 0.1)
            ),
            reward_discount_gamma_per_decision=float(
                reward.get(
                    "discount_gamma_per_decision",
                    reward.get("discount_gamma", 0.99),
                )
            ),
            reward_discount_gamma=float(
                reward.get("discount_gamma", 0.99)
            ),
            mechanical_force_evidence_weight=float(
                assistance_need.get("force_evidence_weight", 0.65)
            ),
            mechanical_capable_patient_task_force_reference_n=float(
                assistance_need.get(
                    "capable_patient_task_force_reference_n",
                    10.850979408344735,
                )
            ),
            mechanical_support_noise_floor_n=float(
                assistance_need.get(
                    "support_noise_floor_n",
                    0.5,
                )
            ),
            observation_scales=ObservationScaleConfig(
                e_m_m=float(scales.get("e_m_scale_m", 0.05)),
                e_c_m=float(scales.get("e_c_scale_m", 0.05)),
                e_current_m=float(scales.get("e_scale_m", 0.05)),
                e_bar_m=float(scales.get("e_bar_scale_m", 0.05)),
                e_rate_mps=float(scales.get("d_e_scale_mps", 0.02)),
                force_n=float(scales.get("force_scale_n", 30.0)),
                task_support_n=float(
                    scales.get(
                        "task_support_scale_n", 10.850979408344735
                    )
                ),
            ),
            trajectory=TrajectoryConfig(
                center_x_m=float(trajectory.get("center_x_m", 0.32)),
                center_y_m=float(trajectory.get("center_y_m", -0.20)),
                radius_m=float(trajectory.get("radius_m", 0.08)),
                period_seconds=float(trajectory.get("period_seconds", 10.0)),
                training_period_range_seconds=tuple(
                    trajectory.get(
                        "training_period_range_seconds", [6.0, 12.0]
                    )
                ),
            ),
            disturbance=DisturbanceConfig(
                trigger_probability_per_step=float(
                    disturbance.get("trigger_probability_per_step", 0.0)
                ),
                duration_steps=int(disturbance.get("duration_steps", 15)),
                force_min_n=float(disturbance.get("force_min_n", 4.0)),
                force_max_n=float(disturbance.get("force_max_n", 10.0)),
            ),
            patient=PatientConfig(
                ability_range=tuple(patient.get("ability_range", [0.0, 1.0])),
                proportional_gain_n_m_per_rad=tuple(
                    patient.get("proportional_gain_n_m_per_rad", [24.0, 18.0])
                ),
                derivative_gain_n_m_s_per_rad=tuple(
                    patient.get("derivative_gain_n_m_s_per_rad", [2.1, 1.5])
                ),
                maximum_active_joint_torque_n_m=tuple(
                    patient.get("maximum_active_joint_torque_n_m", [3.5, 2.5])
                ),
                passive_joint_stiffness_n_m_per_rad=tuple(
                    patient.get(
                        "passive_joint_stiffness_n_m_per_rad", [2.70, 1.80]
                    )
                ),
                passive_joint_damping_n_m_s_per_rad=tuple(
                    patient.get(
                        "passive_joint_damping_n_m_s_per_rad", [1.20, 0.84]
                    )
                ),
                maximum_passive_joint_torque_n_m=tuple(
                    patient.get("maximum_passive_joint_torque_n_m", [3.0, 2.0])
                ),
                base_motor_noise_n_m=float(
                    patient.get("base_motor_noise_n_m", 0.10)
                ),
                base_reaction_delay_seconds=float(
                    patient.get("base_reaction_delay_seconds", 0.04)
                ),
                minimum_noise_capability_factor=float(
                    patient.get("minimum_noise_capability_factor", 0.05)
                ),
                behavior_profile=str(
                    patient.get(
                        "behavior_profile",
                        "stable_attentive",
                    )
                ),
                low_participation_recruitment_fraction=float(
                    patient.get(
                        "low_participation_recruitment_fraction",
                        0.50,
                    )
                ),
                participation_response_half_time_seconds=float(
                    patient.get(
                        "participation_response_half_time_seconds", 1.625
                    )
                ),
                participation_recovery_half_time_seconds=float(
                    patient.get(
                        "participation_recovery_half_time_seconds", 1.625
                    )
                ),
            ),
            gaze=GazeConfig(
                mode=str(
                    gaze_generation.get(
                        "mode",
                        "measured_contiguous_error_then_grade_25hz_v1",
                    )
                ),
                task_radius_units=float(
                    gaze_generation.get("task_radius_units", 4.0)
                ),
                update_hz=float(gaze_generation.get("update_hz", 25.0)),
                classification_window_seconds=float(
                    gaze_generation.get(
                        "classification_window_seconds", 0.50
                    )
                ),
                mild_loss_threshold_relative_error=float(
                    gaze_generation.get(
                        "mild_loss_threshold_relative_error", 0.35
                    )
                ),
                severe_loss_threshold_relative_error=float(
                    gaze_generation.get(
                        "severe_loss_threshold_relative_error", 1.00
                    )
                ),
                source_trial_count=int(
                    gaze_generation.get("source_trials", 64)
                ),
                source_valid_sample_count=int(
                    gaze_generation.get("source_valid_samples", 409063)
                ),
                temporal_sequence_asset=str(
                    gaze_generation.get(
                        "temporal_sequence_asset",
                        "assets/gaze_error_sequences_25hz.npz",
                    )
                ),
                minimum_contiguous_seconds=float(
                    gaze_generation.get("minimum_contiguous_seconds", 25.0)
                ),
                natural_sigma_task_xy=tuple(
                    gaze_generation.get(
                        "natural_sigma_task_xy",
                        [0.48371956839305497, 0.7011995887717813],
                    )
                ),
                natural_burst_probability_per_sample=float(
                    gaze_generation.get(
                        "natural_burst_probability_per_sample",
                        0.11442406140931435,
                    )
                ),
                burst_sigma_multiplier_over_base=float(
                    gaze_generation.get(
                        "burst_sigma_multiplier_over_base",
                        1.0866284395272938,
                    )
                ),
                fatigue_drift_linear_coeff=float(
                    gaze_generation.get(
                        "fatigue_drift_linear_coeff", 1.1686635015145757
                    )
                ),
            ),
            visual_motor=GazeMotorConfig(
                enabled=bool(visual_motor.get("enabled", True)),
                mode=str(
                    visual_motor.get("mode", "graded_visual_target_v1")
                ),
                mild_offset_radius_fraction=float(
                    visual_motor.get("mild_offset_radius_fraction", 0.11)
                ),
                severe_offset_radius_fraction=float(
                    visual_motor.get("severe_offset_radius_fraction", 0.34)
                ),
                graded_response_half_time_seconds=float(
                    visual_motor.get(
                        "graded_response_half_time_seconds", 1.625
                    )
                ),
                graded_recovery_half_time_seconds=float(
                    visual_motor.get(
                        "graded_recovery_half_time_seconds", 1.625
                    )
                ),
                graded_maximum_offset_radius_fraction=float(
                    visual_motor.get(
                        "graded_maximum_offset_radius_fraction", 0.56
                    )
                ),
                event_sample_seconds=float(
                    visual_motor.get("event_sample_seconds", 0.10)
                ),
                event_baseline_seconds=float(
                    visual_motor.get("event_baseline_seconds", 0.50)
                ),
                event_onset_increment_relative_error=float(
                    visual_motor.get(
                        "event_onset_increment_relative_error",
                        0.10312053719971924,
                    )
                ),
                event_saturation_increment_relative_error=float(
                    visual_motor.get(
                        "event_saturation_increment_relative_error",
                        0.3500943704390429,
                    )
                ),
                event_decay_seconds=float(
                    visual_motor.get("event_decay_seconds", 0.50)
                ),
                event_effect_duration_seconds=float(
                    visual_motor.get("event_effect_duration_seconds", 0.50)
                ),
                event_reaction_delay_seconds=float(
                    visual_motor.get("event_reaction_delay_seconds", 0.08)
                ),
                motor_disturbance_std_n=float(
                    visual_motor.get("motor_disturbance_std_n", 0.0)
                ),
                motor_motion_scale=float(
                    visual_motor.get("motor_motion_scale", 1.0)
                ),
                motor_normal_scale=float(
                    visual_motor.get("motor_normal_scale", 1.0)
                ),
                motor_motion_normal_correlation=float(
                    visual_motor.get(
                        "motor_motion_normal_correlation", 0.0
                    )
                ),
                gaze_history_seconds=float(
                    visual_motor.get("gaze_history_seconds", 0.50)
                ),
                gaze_low_reference_relative_error=float(
                    visual_motor.get(
                        "gaze_low_reference_relative_error", 0.188
                    )
                ),
                gaze_saturation_relative_error=float(
                    visual_motor.get(
                        "gaze_saturation_relative_error", 0.220
                    )
                ),
                maximum_extra_delay_seconds=float(
                    visual_motor.get("maximum_extra_delay_seconds", 0.08)
                ),
                student_t_degrees_of_freedom=float(
                    visual_motor.get("student_t_degrees_of_freedom", 4.0)
                ),
                motion_noise_std_radius_fraction=float(
                    visual_motor.get(
                        "motion_noise_std_radius_fraction", 0.050
                    )
                ),
                normal_noise_std_radius_fraction=float(
                    visual_motor.get(
                        "normal_noise_std_radius_fraction", 0.040
                    )
                ),
                motion_normal_correlation=float(
                    visual_motor.get("motion_normal_correlation", 0.35)
                ),
                noise_refresh_seconds=float(
                    visual_motor.get("noise_refresh_seconds", 0.10)
                ),
                maximum_offset_radius_fraction=float(
                    visual_motor.get(
                        "maximum_offset_radius_fraction", 0.25
                    )
                ),
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "V10EnvConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            mapping = yaml.safe_load(handle)
        if not isinstance(mapping, Mapping):
            raise ValueError("V10 YAML config must contain a mapping")
        return cls.from_mapping(mapping)

    @classmethod
    def from_json(cls, path: str | Path) -> "V10EnvConfig":
        mapping = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(mapping, Mapping):
            raise ValueError("V10 JSON config must contain a mapping")
        # Exported model configs are dataclass-shaped rather than YAML-shaped.
        if "outer_hz" in mapping:
            mapping = dict(mapping)
            legacy_reference = mapping.pop(
                "mechanical_capable_patient_motion_force_reference_n",
                None,
            )
            if (
                legacy_reference is not None
                and "mechanical_capable_patient_task_force_reference_n"
                not in mapping
            ):
                mapping[
                    "mechanical_capable_patient_task_force_reference_n"
                ] = legacy_reference
            mapping.pop("mechanical_minimum_reference_fraction", None)
            mapping.pop("mechanical_patient_share_required", None)
            mapping.setdefault("reward_tracking_within_tolerance_weight", 0.0)
            mapping.setdefault("reward_tracking_excess_weight", 2.0)
            mapping.setdefault("reward_robot_contribution_weight", 0.8)
            mapping.setdefault("reward_action_smoothness_weight", 0.1)
            mapping.setdefault("reward_discount_gamma_per_decision", 0.99)
            mapping.setdefault("reward_discount_gamma", 0.99)
            for retired_reward_field in (
                "reward_gaze_conditioned_robot_penalty_enabled",
                "reward_gaze_conditioned_robot_contribution_weight",
                "reward_high_gaze_quality_relative_error",
                "reward_low_gaze_quality_relative_error",
                "reward_unrecruited_capacity_robot_penalty_enabled",
                "reward_unrecruited_capacity_robot_contribution_weight",
                "reward_potential_shaping_enabled",
            ):
                mapping.pop(retired_reward_field, None)
            mapping.pop("reward_robot_penalty_need_exponent", None)
            mapping.pop("reward_assistance_matching_weight", None)
            scale_mapping = mapping.pop("observation_scales", None)
            # Models exported before contract 0.3 used the original broad
            # ranges. Preserve those values when loading a legacy model rather
            # than silently changing its input transform.
            observation_scales = (
                ObservationScaleConfig(**scale_mapping)
                if scale_mapping is not None
                else ObservationScaleConfig(
                    e_m_m=0.35,
                    e_c_m=0.35,
                    e_current_m=0.35,
                    e_bar_m=0.35,
                    e_rate_mps=0.02,
                    force_n=30.0,
                    task_support_n=1.0,
                )
            )
            trajectory_mapping = dict(mapping.pop("trajectory"))
            trajectory_mapping["training_period_range_seconds"] = tuple(
                trajectory_mapping["training_period_range_seconds"]
            )
            trajectory = TrajectoryConfig(**trajectory_mapping)
            disturbance = DisturbanceConfig(**mapping.pop("disturbance"))
            visual_motor_mapping = mapping.pop("visual_motor", None)
            visual_motor = (
                GazeMotorConfig(**visual_motor_mapping)
                if visual_motor_mapping is not None
                else GazeMotorConfig(enabled=False)
            )
            gaze_mapping = mapping.pop("gaze", None)
            if gaze_mapping is None:
                gaze = GazeConfig(mode="legacy_measured_iid_v1")
            else:
                gaze_mapping = dict(gaze_mapping)
                for field_name in (
                    "natural_sigma_task_xy",
                ):
                    if field_name in gaze_mapping:
                        gaze_mapping[field_name] = tuple(
                            gaze_mapping[field_name]
                        )
                gaze = GazeConfig(**gaze_mapping)
            patient_mapping = mapping.pop("patient", None)
            if patient_mapping is None:
                patient = PatientConfig()
            else:
                patient_mapping = dict(patient_mapping)
                patient_mapping.pop("fatigue_rate_per_joule", None)
                patient_mapping.pop("minimum_fatigue_factor", None)
                patient_mapping.pop("inattentive_noise_multiplier", None)
                patient_mapping.pop("inattentive_extra_delay_seconds", None)
                for retired_timing_field in (
                    "first_lapse_seconds",
                    "first_recovery_seconds",
                    "second_lapse_seconds",
                    "second_recovery_seconds",
                ):
                    patient_mapping.pop(retired_timing_field, None)
                for field_name in (
                    "ability_range",
                    "proportional_gain_n_m_per_rad",
                    "derivative_gain_n_m_s_per_rad",
                    "maximum_active_joint_torque_n_m",
                    "passive_joint_stiffness_n_m_per_rad",
                    "passive_joint_damping_n_m_s_per_rad",
                    "maximum_passive_joint_torque_n_m",
                ):
                    if field_name in patient_mapping:
                        patient_mapping[field_name] = tuple(
                            patient_mapping[field_name]
                        )
                patient = PatientConfig(**patient_mapping)
            return cls(
                **mapping,
                observation_scales=observation_scales,
                trajectory=trajectory,
                disturbance=disturbance,
                patient=patient,
                gaze=gaze,
                visual_motor=visual_motor,
            )
        return cls.from_mapping(mapping)
