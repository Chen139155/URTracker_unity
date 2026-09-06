"""Gymnasium environment for V10 dynamics-coupled residual impedance learning."""

from __future__ import annotations

import math
from typing import Any, Mapping

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
    ObservationScales,
)
from v10_safety.safety_layer import (
    SafetyConfig,
    SafetyDecision,
    SafetyLayer,
    SafetyState,
)

from .config import V10EnvConfig
from .dynamics import PlanarTwoLinkArm
from .force_frame import ForceProjection, TaskForceFrame
from .gaze_generator import GazeGenerator
from .gaze_motor import GazeConditionedMotorCoupling, GazeMotorState
from .impedance import ImpedanceWrench, compute_impedance_wrench
from .kinematics import AdjacentStepKinematics
from .mechanical_state import (
    MechanicalAssessmentConfig,
    assess_mechanical_state,
)
from .patient import PatientOutput, VirtualPatient
from .reward import RewardConfig, RewardResult, compute_aan_reward
from .timebase import FixedRateTimebase, TimeWindowMean


class V10AssistEnv(gym.Env[np.ndarray, np.ndarray]):
    """Planar two-link patient-robot environment with a shared endpoint.

    The policy runs at the outer rate.  The inner loop integrates the
    shoulder-elbow dynamics at a higher rate while applying the mapped
    Cartesian impedance force.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: V10EnvConfig | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or V10EnvConfig()
        self.action_contract = ActionContract(
            self.cfg.action_profile,
            parameter_mapping=self.cfg.impedance_parameter_mapping,
        )
        self.observation_contract = ObservationContract(
            ObservationProfile(self.cfg.observation_profile),
            scales=ObservationScales(
                e_m_m=self.cfg.observation_scales.e_m_m,
                e_c_m=self.cfg.observation_scales.e_c_m,
                e_current_m=self.cfg.observation_scales.e_current_m,
                e_bar_m=self.cfg.observation_scales.e_bar_m,
                e_rate_mps=self.cfg.observation_scales.e_rate_mps,
                force_n=self.cfg.observation_scales.force_n,
                task_support_n=(
                    self.cfg.observation_scales.task_support_n
                ),
                target_center_x_m=self.cfg.trajectory.center_x_m,
                target_center_y_m=self.cfg.trajectory.center_y_m,
                target_radius_m=self.cfg.trajectory.radius_m,
                target_velocity_mps=(
                    2.0
                    * math.pi
                    * self.cfg.trajectory.radius_m
                    / min(self.cfg.trajectory.training_period_range_seconds)
                ),
            ),
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_contract.dimension,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.observation_contract.dimension,),
            dtype=np.float32,
        )
        self._initialize_components(seed)

    def _initialize_components(self, seed: int | None) -> None:
        seed_sequence = np.random.SeedSequence(seed)
        (
            environment_seed,
            patient_motor_seed,
            gaze_seed,
            visual_motor_seed,
        ) = seed_sequence.spawn(4)
        self.rng = np.random.default_rng(environment_seed)
        self.arm = PlanarTwoLinkArm()
        self.patient = VirtualPatient(
            np.random.default_rng(patient_motor_seed),
            config=self.cfg.patient,
        )
        self.gaze = GazeGenerator(
            np.random.default_rng(gaze_seed),
            config=self.cfg.gaze,
        )
        self.visual_motor = GazeConditionedMotorCoupling(
            np.random.default_rng(visual_motor_seed),
            config=self.cfg.visual_motor,
        )
        self.force_frame = TaskForceFrame()
        self.mechanical_assessment_config = MechanicalAssessmentConfig(
            capable_patient_task_force_reference_n=(
                self.cfg.mechanical_capable_patient_task_force_reference_n
            ),
            support_noise_floor_n=self.cfg.mechanical_support_noise_floor_n,
            force_evidence_weight=(
                self.cfg.mechanical_force_evidence_weight
            ),
        )
        self.timebase = FixedRateTimebase(self.cfg.outer_hz)
        self.endpoint_kinematics = AdjacentStepKinematics(2)
        self.target_kinematics = AdjacentStepKinematics(2)
        self.motion_window = TimeWindowMean(self.cfg.motion_window_seconds)
        self.gaze_window = TimeWindowMean(self.cfg.gaze_window_seconds)
        self.recent_error_window = TimeWindowMean(
            self.cfg.recent_error_window_seconds
        )
        self.sensed_motion_force_window = TimeWindowMean(
            self.cfg.mechanical_window_seconds
        )
        self.sensed_correction_force_window = TimeWindowMean(
            self.cfg.mechanical_window_seconds
        )
        self.robot_motion_force_window = TimeWindowMean(
            self.cfg.mechanical_window_seconds
        )
        self.robot_correction_force_window = TimeWindowMean(
            self.cfg.mechanical_window_seconds
        )
        self.response_error_window = TimeWindowMean(
            self.cfg.patient_response_window_seconds
        )
        self.response_patient_support_window = TimeWindowMean(
            self.cfg.patient_response_window_seconds
        )
        self.response_motion_force_window = TimeWindowMean(
            self.cfg.patient_response_window_seconds
        )
        self.response_correction_force_window = TimeWindowMean(
            self.cfg.patient_response_window_seconds
        )
        self.response_gaze_error_window = TimeWindowMean(
            self.cfg.patient_response_window_seconds
        )
        self.base_parameters = ImpedanceParameters(
            k=np.full(2, self.cfg.base_k_n_per_m),
            d=np.full(2, self.cfg.base_d_n_s_per_m),
            m=np.full(2, self.cfg.base_m_kg),
        )
        self._previous_inner_robot_command_force_n = np.zeros(2, dtype=np.float64)
        self.safety = (
            SafetyLayer(
                action_contract=self.action_contract,
                base_parameters=self.base_parameters,
                config=SafetyConfig(
                    force_threshold_n=30.0,
                    protect_hold_seconds=1.0,
                    recovery_seconds=0.5,
                    protective_stiffness_multiplier=4.0,
                ),
            )
            if self.cfg.simulation_safety_layer_enabled
            else None
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        reset_seed = (
            int(self.rng.integers(0, np.iinfo(np.int64).max))
            if seed is None
            else int(seed)
        )
        self._initialize_components(reset_seed)
        options = dict(options or {})

        self.time_seconds = 0.0
        self.step_index = 0
        self.previous_action = np.zeros(
            self.action_contract.dimension, dtype=np.float64
        )
        self._disturbance_steps_remaining = 0
        self._disturbance_force_n = np.zeros(2, dtype=np.float64)
        self._controlled_force_mode = options.get("controlled_force_mode")
        valid_force_modes = {
            None,
            "along_motion",
            "against_motion",
            "toward_target",
            "away_target",
        }
        if self._controlled_force_mode not in valid_force_modes:
            raise ValueError(
                f"unknown controlled_force_mode: {self._controlled_force_mode}"
            )
        self._controlled_force_magnitude_n = float(
            options.get("controlled_force_magnitude_n", 0.0)
        )
        if (
            not np.isfinite(self._controlled_force_magnitude_n)
            or self._controlled_force_magnitude_n < 0.0
        ):
            raise ValueError(
                "controlled_force_magnitude_n must be finite and non-negative"
            )
        self._controlled_force_start_seconds = float(
            options.get("controlled_force_start_seconds", 0.0)
        )
        self._controlled_force_end_seconds = float(
            options.get(
                "controlled_force_end_seconds",
                self.cfg.episode_seconds,
            )
        )
        if not (
            0.0
            <= self._controlled_force_start_seconds
            <= self._controlled_force_end_seconds
        ):
            raise ValueError("controlled-force time window is invalid")
        period_option = options.get("trajectory_period_seconds")
        if period_option is None:
            period_option = self.rng.uniform(
                *self.cfg.trajectory.training_period_range_seconds
            )
        self._episode_period_seconds = float(period_option)
        initial_phase_option = options.get("initial_phase_rad")
        self._episode_initial_phase_rad = float(
            self.rng.uniform(-math.pi, math.pi)
            if initial_phase_option is None
            else initial_phase_option
        )
        if not np.isfinite(self._episode_initial_phase_rad):
            raise ValueError("initial_phase_rad must be finite")

        target_position, target_velocity, _ = self._trajectory(0.0)
        target_q = self.arm.inverse_kinematics(target_position)
        initial_joint_noise = np.asarray(
            options.get(
                "initial_joint_offset_rad",
                self.rng.normal(0.0, 0.015, size=2),
            ),
            dtype=np.float64,
        )
        self.arm.reset(target_q + initial_joint_noise)
        self.patient.reset(
            ability=options.get("ability"),
            behavior_profile=options.get("behavior_profile"),
            low_participation_recruitment_fraction=options.get(
                "low_participation_recruitment_fraction"
            ),
        )
        self._episode_initial_ability = self.patient.nominal_ability
        self._episode_behavior_profile = self.patient.behavior.profile.value
        self._episode_initial_participation_state = (
            self.patient.participation_state.value
        )

        endpoint_position = self.arm.endpoint_position()
        endpoint_error = float(np.linalg.norm(target_position - endpoint_position))
        gaze_sample = self.gaze.reset(
            attention_level=1.0,
            engagement_level=1.0,
            trial_progress=0.0,
            behavior_profile=self.patient.behavior.profile,
            allowed_source_indices=options.get("allowed_gaze_source_indices"),
            response_window_seconds=self.cfg.patient_response_window_seconds,
            required_source_index=options.get("required_gaze_source_index"),
            required_start_index=options.get("required_gaze_start_index"),
        )
        segment_profile = self.gaze.segment_behavior_profile
        if (
            segment_profile is not None
            and segment_profile != self.patient.behavior.profile.value
        ):
            raise RuntimeError("measured gaze segment does not match patient profile")
        if gaze_sample.attention_state != self.patient.participation_state.value:
            # Reset classification begins in normal gaze and therefore high
            # participation. Compare explicit values below rather than relying
            # on enum names in later steps.
            if not (
                gaze_sample.attention_state == "normal"
                and self.patient.participation_state.value == "high"
            ):
                raise RuntimeError("gaze and participation reset are not aligned")
        self.last_gaze_sample = gaze_sample
        self.visual_motor.reset(
            initial_gaze_relative_error=gaze_sample.relative_error
        )
        self.last_visual_motor_state = GazeMotorState(
            input_gaze_relative_error=gaze_sample.relative_error,
            filtered_gaze_relative_error=gaze_sample.relative_error,
            activation=0.0,
            extra_delay_seconds=0.0,
            target_offset_motion_normal_m=np.zeros(2, dtype=np.float64),
            target_offset_xy_m=np.zeros(2, dtype=np.float64),
            perceived_target_position_m=target_position.copy(),
            pre_event_baseline_relative_error=gaze_sample.relative_error,
            gaze_increment_relative_error=0.0,
            instantaneous_event_activation=0.0,
            event_activation=0.0,
            patient_motor_disturbance_motion_normal_n=np.zeros(
                2, dtype=np.float64
            ),
            patient_motor_disturbance_xy_n=np.zeros(2, dtype=np.float64),
        )
        gaze_error = self._gaze_feature_value(gaze_sample)
        self.motion_window.append(0.0, endpoint_error)
        self.gaze_window.append(0.0, gaze_error)
        self.recent_error_window.append(0.0, endpoint_error)
        self.sensed_motion_force_window.append(0.0, 0.0)
        self.sensed_correction_force_window.append(0.0, 0.0)
        self.robot_motion_force_window.append(0.0, 0.0)
        self.robot_correction_force_window.append(0.0, 0.0)
        self.response_error_window.append(0.0, endpoint_error)
        self.response_patient_support_window.append(0.0, 0.0)
        self.response_motion_force_window.append(0.0, 0.0)
        self.response_correction_force_window.append(0.0, 0.0)
        self.response_gaze_error_window.append(0.0, gaze_error)
        first_time = self.timebase.update(0.0)
        self.endpoint_kinematics.update(endpoint_position, first_time)
        self.target_kinematics.update(target_position, first_time)
        # The digital impedance controller uses the most recent valid
        # outer-loop endpoint-acceleration estimate.  A zero value is used
        # only during the two-sample derivative warm-up after reset.
        self.controller_endpoint_acceleration_mps2 = np.zeros(
            2, dtype=np.float64
        )
        self.controller_endpoint_acceleration_valid = False
        self.previous_error_m = endpoint_error
        self.interaction_force_n = np.zeros(2, dtype=np.float64)
        self.last_robot_wrench = self._zero_wrench()
        self.last_patient_output = self._zero_patient_output()
        self.last_force_projection = self.force_frame.project(
            force_xy_n=self.interaction_force_n,
            endpoint_xy_m=endpoint_position,
            target_xy_m=target_position,
            target_velocity_xy_mps=target_velocity,
        )
        self.last_mechanical_assessment = assess_mechanical_state(
            error_m=endpoint_error,
            error_rate_mps=0.0,
            sensed_force_motion_n=0.0,
            sensed_force_correction_n=0.0,
            robot_force_motion_n=0.0,
            robot_force_correction_n=0.0,
            config=self.mechanical_assessment_config,
        )
        observation, raw_observation = self._build_observation(
            error_rate_mps=0.0,
            projection=self.last_force_projection,
            target_position=target_position,
            target_velocity=target_velocity,
            endpoint_position=endpoint_position,
        )
        info = self._base_info(raw_observation)
        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        current_timestamp = self.time_seconds
        time_step = self.timebase.update(
            current_timestamp + self.cfg.outer_dt
        )
        normalized_action = np.asarray(action, dtype=np.float64)
        residual_action = self.action_contract.normalized_to_residual(
            normalized_action
        )
        if self.safety is None:
            action_result = self.action_contract.process(
                residual_action,
                previous_action=self.previous_action,
                dt_seconds=self.cfg.outer_dt,
            )
            direct_parameters = self.action_contract.map_to_parameters(
                action_result.applied,
                self.base_parameters,
            )
            safety_decision = SafetyDecision(
                timestamp_seconds=current_timestamp,
                state=(
                    SafetyState.CLIPPED
                    if action_result.was_clipped or action_result.was_rate_limited
                    else SafetyState.NORMAL
                ),
                trigger_reason=(
                    "action_clipped"
                    if action_result.was_clipped
                    else (
                        "action_rate_limited"
                        if action_result.was_rate_limited
                        else ""
                    )
                ),
                force_magnitude_n=float(np.linalg.norm(self.interaction_force_n)),
                action=action_result,
                policy_parameters=direct_parameters,
                applied_parameters=direct_parameters,
                policy_command_suppressed=False,
                hold_remaining_seconds=0.0,
                recovery_progress=0.0,
            )
        else:
            safety_decision = self.safety.step(
                timestamp_seconds=current_timestamp,
                dt_seconds=self.cfg.outer_dt,
                measured_force_xy_n=self.interaction_force_n,
                raw_policy_action=residual_action,
            )
        parameters = safety_decision.applied_parameters

        target_position, target_velocity, _ = self._trajectory(current_timestamp)
        gaze_sample = self.gaze.sample(
            attention_level=1.0,
            engagement_level=1.0,
            trial_progress=(
                current_timestamp
                / max(self.cfg.episode_seconds, self.cfg.outer_dt)
            ),
            dt_seconds=self.cfg.outer_dt,
        )
        self.last_gaze_sample = gaze_sample
        visual_motor_state = self.visual_motor.step(
            gaze_relative_error=gaze_sample.relative_error,
            target_position_m=target_position,
            target_velocity_mps=target_velocity,
            trajectory_radius_m=self.cfg.trajectory.radius_m,
            dt_seconds=self.cfg.outer_dt,
            gaze_attention_state=gaze_sample.attention_state,
            gaze_event_onset=gaze_sample.deviation_event_onset,
        )
        perceived_target = visual_motor_state.perceived_target_position_m
        target_q = self.arm.inverse_kinematics(perceived_target)
        target_joint_velocity = np.linalg.lstsq(
            self.arm.jacobian(target_q), target_velocity, rcond=1e-5
        )[0]
        patient_output = self.patient.compute(
            arm=self.arm,
            target_joint_position_rad=target_q,
            target_joint_velocity_rad_s=target_joint_velocity,
            additional_reaction_delay_seconds=(
                visual_motor_state.extra_delay_seconds
            ),
            additional_endpoint_motor_force_n=(
                visual_motor_state.patient_motor_disturbance_xy_n
            ),
            outer_dt_seconds=self.cfg.outer_dt,
            time_seconds=current_timestamp,
            tracking_error_m=float(
                np.linalg.norm(target_position - self.arm.endpoint_position())
            ),
            trajectory_tolerance_m=(
                self.mechanical_assessment_config.trajectory_tolerance_m
            ),
            gaze_attention_state=gaze_sample.attention_state,
            gaze_event_onset=gaze_sample.deviation_event_onset,
            gaze_event_recovery=gaze_sample.deviation_event_recovery,
        )
        controlled_interaction_force = self._controlled_interaction_force(
            endpoint_position=self.arm.endpoint_position(),
            target_position=target_position,
            target_velocity=target_velocity,
        )
        disturbance_force = self._update_disturbance()
        controller_endpoint_acceleration = (
            self.controller_endpoint_acceleration_mps2.copy()
        )
        controller_endpoint_acceleration_valid = (
            self.controller_endpoint_acceleration_valid
        )

        last_wrench = self._zero_wrench()
        last_joint_acceleration = np.zeros(2, dtype=np.float64)
        for inner_index in range(self.cfg.inner_steps_per_outer):
            inner_time = (
                current_timestamp
                + (inner_index + 1) * self.cfg.inner_dt
            )
            target_position, target_velocity, target_acceleration = self._trajectory(
                inner_time
            )
            endpoint_position = self.arm.endpoint_position()
            endpoint_velocity = self.arm.endpoint_velocity()
            last_wrench = compute_impedance_wrench(
                parameters=parameters,
                target_position_m=target_position,
                endpoint_position_m=endpoint_position,
                target_velocity_mps=target_velocity,
                endpoint_velocity_mps=endpoint_velocity,
                target_acceleration_mps2=target_acceleration,
                endpoint_acceleration_mps2=controller_endpoint_acceleration,
                include_inertia=self.action_contract.includes_inertia,
                axis_force_limit_n=np.full(2, self.cfg.axis_force_limit_n),
                previous_applied_n=(
                    self._previous_inner_robot_command_force_n
                    if self.cfg.axis_force_rate_limit_nps is not None
                    else None
                ),
                max_force_rate_nps=(
                    self.cfg.axis_force_rate_limit_nps
                ),
                force_rate_dt_s=(
                    self.cfg.inner_dt
                    if self.cfg.axis_force_rate_limit_nps is not None
                    else None
                ),
            )
            self._previous_inner_robot_command_force_n = last_wrench.applied_n.copy()
            jacobian = self.arm.jacobian()
            robot_torque = jacobian.T @ last_wrench.applied_n
            controlled_interaction_torque = (
                jacobian.T @ controlled_interaction_force
            )
            disturbance_torque = jacobian.T @ disturbance_force
            total_torque = (
                patient_output.joint_torque_n_m
                + robot_torque
                + controlled_interaction_torque
                + disturbance_torque
            )
            last_joint_acceleration = self.arm.step(
                total_torque,
                self.cfg.inner_dt,
            )

        self.time_seconds = current_timestamp + self.cfg.outer_dt
        self.step_index += 1
        endpoint_position = self.arm.endpoint_position()
        endpoint_velocity = self.arm.endpoint_velocity()
        plant_endpoint_acceleration = self.arm.endpoint_acceleration(
            last_joint_acceleration
        )
        target_position, target_velocity, _ = self._trajectory(self.time_seconds)
        endpoint_estimate = self.endpoint_kinematics.update(
            endpoint_position, time_step
        )
        target_estimate = self.target_kinematics.update(target_position, time_step)
        if endpoint_estimate.acceleration_valid:
            self.controller_endpoint_acceleration_mps2 = (
                endpoint_estimate.acceleration_mps2.copy()
            )
            self.controller_endpoint_acceleration_valid = True

        # Reconstruct the virtual patient's endpoint contribution at the new
        # configuration. It remains separate from the robot command force.
        jacobian_transpose = self.arm.jacobian().T
        patient_endpoint_force = np.linalg.lstsq(
            jacobian_transpose,
            patient_output.joint_torque_n_m,
            rcond=1e-5,
        )[0]
        active_patient_endpoint_force = np.linalg.lstsq(
            jacobian_transpose,
            patient_output.active_joint_torque_n_m,
            rcond=1e-5,
        )[0]
        passive_patient_endpoint_force = np.linalg.lstsq(
            jacobian_transpose,
            patient_output.passive_joint_torque_n_m,
            rcond=1e-5,
        )[0]
        patient_endpoint_force = np.clip(patient_endpoint_force, -30.0, 30.0)
        self.active_patient_endpoint_force_n = np.clip(
            active_patient_endpoint_force,
            -30.0,
            30.0,
        )
        self.passive_patient_endpoint_force_n = np.clip(
            passive_patient_endpoint_force,
            -30.0,
            30.0,
        )
        # The force-sensor analogue contains forces transmitted through the
        # patient interface. Random external disturbance acts on the simulated
        # plant but is logged separately and is not re-labelled as patient
        # contribution.
        self.interaction_force_n = (
            patient_endpoint_force + controlled_interaction_force
        )
        projection = self.force_frame.project(
            force_xy_n=self.interaction_force_n,
            endpoint_xy_m=endpoint_position,
            target_xy_m=target_position,
            target_velocity_xy_mps=target_velocity,
        )

        error_m = float(np.linalg.norm(target_position - endpoint_position))
        previous_error_m = self.previous_error_m
        error_rate_mps = (error_m - previous_error_m) / self.cfg.outer_dt
        self.previous_error_m = error_m
        robot_force_motion_n = float(
            np.dot(last_wrench.applied_n, projection.motion_unit)
        )
        robot_force_correction_n = float(
            np.dot(last_wrench.applied_n, projection.correction_unit)
        )
        robot_task_support_n = max(
            0.0,
            robot_force_motion_n
            if error_m <= self.mechanical_assessment_config.trajectory_tolerance_m
            else robot_force_correction_n,
        )
        active_patient_projection = self.force_frame.project(
            force_xy_n=self.active_patient_endpoint_force_n,
            endpoint_xy_m=endpoint_position,
            target_xy_m=target_position,
            target_velocity_xy_mps=target_velocity,
        )
        patient_active_task_support_n = max(
            0.0,
            active_patient_projection.motion_n
            if error_m <= self.mechanical_assessment_config.trajectory_tolerance_m
            else active_patient_projection.correction_n,
        )
        self.last_visual_motor_state = visual_motor_state
        gaze_error = self._gaze_feature_value(gaze_sample)
        self.motion_window.append(self.time_seconds, error_m)
        self.gaze_window.append(self.time_seconds, gaze_error)
        self.response_gaze_error_window.append(self.time_seconds, gaze_error)
        self.recent_error_window.append(self.time_seconds, error_m)

        boundary_excess = np.clip(
            (np.abs(normalized_action) - 0.80) / 0.20,
            0.0,
            1.0,
        )
        action_saturation_fraction = float(
            np.mean(boundary_excess**2)
        )
        self.sensed_motion_force_window.append(
            self.time_seconds,
            projection.motion_n,
        )
        self.sensed_correction_force_window.append(
            self.time_seconds,
            projection.correction_n,
        )
        self.robot_motion_force_window.append(
            self.time_seconds,
            robot_force_motion_n,
        )
        self.robot_correction_force_window.append(
            self.time_seconds,
            robot_force_correction_n,
        )
        mechanical_assessment = assess_mechanical_state(
            error_m=self.motion_window.mean,
            error_rate_mps=error_rate_mps,
            sensed_force_motion_n=self.sensed_motion_force_window.mean,
            sensed_force_correction_n=(
                self.sensed_correction_force_window.mean
            ),
            robot_force_motion_n=self.robot_motion_force_window.mean,
            robot_force_correction_n=(
                self.robot_correction_force_window.mean
            ),
            config=self.mechanical_assessment_config,
        )
        self.response_error_window.append(self.time_seconds, error_m)
        self.response_patient_support_window.append(
            self.time_seconds,
            mechanical_assessment.patient_task_support_n,
        )
        self.response_motion_force_window.append(
            self.time_seconds,
            projection.motion_n,
        )
        self.response_correction_force_window.append(
            self.time_seconds,
            projection.correction_n,
        )
        truncated = self.step_index >= self.cfg.max_steps
        reward_result = compute_aan_reward(
            error_m=error_m,
            robot_command_force_n=last_wrench.applied_n,
            action=safety_decision.action.applied,
            previous_action=self.previous_action,
            config=RewardConfig(
                robot_force_scale_n=self.cfg.reward_robot_force_scale_n,
                w_robot_contribution=(
                    self.cfg.reward_robot_contribution_weight
                ),
                w_tracking_within_tolerance=(
                    self.cfg.reward_tracking_within_tolerance_weight
                ),
                w_tracking_excess=self.cfg.reward_tracking_excess_weight,
                w_action_smoothness=(
                    self.cfg.reward_action_smoothness_weight
                ),
            ),
        )
        self.previous_action = safety_decision.action.applied.copy()
        self.last_robot_wrench = last_wrench
        self.last_patient_output = patient_output
        self.last_force_projection = projection
        self.last_mechanical_assessment = mechanical_assessment

        observation, raw_observation = self._build_observation(
            error_rate_mps=error_rate_mps,
            projection=projection,
            target_position=target_position,
            target_velocity=target_velocity,
            endpoint_position=endpoint_position,
        )
        numerical_failure = not (
            np.all(np.isfinite(observation))
            and np.isfinite(reward_result.total)
            and np.all(np.isfinite(endpoint_position))
            and np.all(np.isfinite(endpoint_velocity))
        )
        terminated = bool(numerical_failure)
        reward = -100.0 if numerical_failure else reward_result.total
        info = self._step_info(
            raw_observation=raw_observation,
            reward_result=reward_result,
            safety_decision=safety_decision,
            endpoint_estimate=endpoint_estimate,
            target_estimate=target_estimate,
            controlled_interaction_force_n=(
                controlled_interaction_force
            ),
            disturbance_force_n=disturbance_force,
            controller_endpoint_acceleration_mps2=(
                controller_endpoint_acceleration
            ),
            controller_endpoint_acceleration_valid=(
                controller_endpoint_acceleration_valid
            ),
            plant_endpoint_acceleration_mps2=plant_endpoint_acceleration,
            patient_active_task_support_n=patient_active_task_support_n,
        )
        return observation, float(reward), terminated, truncated, info

    def _trajectory(
        self, time_seconds: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.cfg.trajectory
        period = getattr(self, "_episode_period_seconds", cfg.period_seconds)
        omega = 2.0 * math.pi / period
        initial_phase = getattr(self, "_episode_initial_phase_rad", 0.0)
        phase = initial_phase + omega * time_seconds
        direction = np.array([math.cos(phase), math.sin(phase)])
        tangent = np.array([-math.sin(phase), math.cos(phase)])
        center = np.array([cfg.center_x_m, cfg.center_y_m])
        position = center + cfg.radius_m * direction
        velocity = cfg.radius_m * omega * tangent
        acceleration = -(cfg.radius_m * omega**2) * direction
        return position, velocity, acceleration

    def _controlled_interaction_force(
        self,
        *,
        endpoint_position: np.ndarray,
        target_position: np.ndarray,
        target_velocity: np.ndarray,
    ) -> np.ndarray:
        """Return a declared patient-interface force for direction probes."""

        if (
            self._controlled_force_mode is not None
            and self._controlled_force_start_seconds
            <= self.time_seconds
            < self._controlled_force_end_seconds
        ):
            basis = self.force_frame.project(
                force_xy_n=np.zeros(2),
                endpoint_xy_m=endpoint_position,
                target_xy_m=target_position,
                target_velocity_xy_mps=target_velocity,
            )
            directions = {
                "along_motion": basis.motion_unit,
                "against_motion": -basis.motion_unit,
                "toward_target": basis.correction_unit,
                "away_target": -basis.correction_unit,
            }
            return (
                self._controlled_force_magnitude_n
                * directions[self._controlled_force_mode]
            )
        return np.zeros(2, dtype=np.float64)

    def _update_disturbance(self) -> np.ndarray:
        """Return an unmeasured external load acting on the simulated plant."""

        cfg = self.cfg.disturbance
        if self._disturbance_steps_remaining <= 0:
            if self.rng.random() < cfg.trigger_probability_per_step:
                angle = self.rng.uniform(-math.pi, math.pi)
                magnitude = self.rng.uniform(cfg.force_min_n, cfg.force_max_n)
                self._disturbance_force_n = magnitude * np.array(
                    [math.cos(angle), math.sin(angle)]
                )
                self._disturbance_steps_remaining = cfg.duration_steps
            else:
                self._disturbance_force_n = np.zeros(2)
        if self._disturbance_steps_remaining > 0:
            self._disturbance_steps_remaining -= 1
        return self._disturbance_force_n.copy()

    def _build_observation(
        self,
        *,
        error_rate_mps: float,
        projection: ForceProjection,
        target_position: np.ndarray,
        target_velocity: np.ndarray,
        endpoint_position: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        raw = {
            "e_m_m": self.motion_window.mean,
            "e_current_m": self.previous_error_m,
            "e_bar_m": self.recent_error_window.mean,
            "e_rate_mps": error_rate_mps,
            "rho": min(1.0, self.step_index / max(self.cfg.max_steps, 1)),
            "is_active": 1.0,
            "f_motion_n": projection.motion_n,
            "f_correction_n": projection.correction_n,
        }
        if self.observation_contract.profile in (
            ObservationProfile.MULTIMODAL_V3,
            ObservationProfile.MECHANICAL_V3,
            ObservationProfile.MULTIMODAL_V4,
            ObservationProfile.MECHANICAL_V4,
            ObservationProfile.MULTIMODAL_DIRECT_V1,
            ObservationProfile.MECHANICAL_DIRECT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
            ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
            ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
        ):
            raw["patient_task_support_n"] = (
                self.last_mechanical_assessment.patient_task_support_n
            )
            if self.observation_contract.profile not in (
                ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
                ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1,
                ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
                ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
                ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
            ):
                raw["robot_task_support_n"] = (
                    self.last_mechanical_assessment.robot_task_support_n
                )
            if self.observation_contract.profile in (
                ObservationProfile.MULTIMODAL_V3,
                ObservationProfile.MECHANICAL_V3,
                ObservationProfile.MULTIMODAL_V4,
                ObservationProfile.MECHANICAL_V4,
            ):
                raw["assistance_need_score"] = (
                    self.last_mechanical_assessment.assistance_need_score
                )
            if self.observation_contract.profile in (
                ObservationProfile.MULTIMODAL_V4,
                ObservationProfile.MECHANICAL_V4,
            ):
                robot_support_ratio = float(
                    np.clip(
                        self.last_mechanical_assessment.robot_task_support_n
                        / self.cfg.mechanical_capable_patient_task_force_reference_n,
                        0.0,
                        1.0,
                    )
                )
                raw["assistance_gap_score"] = (
                    self.last_mechanical_assessment.assistance_need_score
                    - robot_support_ratio
                )
        if self.observation_contract.profile in (
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
            ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
            ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
        ):
            raw.update(
                {
                    "response_e_mean_m": self.response_error_window.mean,
                    "response_e_std_m": self.response_error_window.std,
                    "response_patient_support_mean_n": (
                        self.response_patient_support_window.mean
                    ),
                    "response_patient_support_std_n": (
                        self.response_patient_support_window.std
                    ),
                    "response_f_motion_mean_n": (
                        self.response_motion_force_window.mean
                    ),
                    "response_f_motion_std_n": (
                        self.response_motion_force_window.std
                    ),
                    "response_f_correction_mean_n": (
                        self.response_correction_force_window.mean
                    ),
                    "response_f_correction_std_n": (
                        self.response_correction_force_window.std
                    ),
                }
            )
            if (
                self.observation_contract.profile
                in (
                    ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
                    ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K,
                    ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
                    ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
                )
            ):
                raw.update(
                    {
                        "response_gaze_mean_relative": (
                            self.response_gaze_error_window.mean
                        ),
                        "response_gaze_std_relative": (
                            self.response_gaze_error_window.std
                        ),
                    }
                )
        if self.observation_contract.profile is ObservationProfile.MULTIMODAL_V1:
            raw["e_c_m"] = self.gaze_window.mean
        elif (
            self.observation_contract.profile
            is ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K
        ):
            raw["e_c_relative"] = self._gaze_feature_value(self.last_gaze_sample)
        elif (
            self.observation_contract.profile
            in (
                ObservationProfile.MULTIMODAL_V2,
                ObservationProfile.MULTIMODAL_V3,
                ObservationProfile.MULTIMODAL_V4,
                ObservationProfile.MULTIMODAL_DIRECT_V1,
                ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
                ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
                ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
                ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K,
                ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
                ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
            )
        ):
            raw["e_c_relative"] = self.gaze_window.mean
        if self.observation_contract.profile in (
            ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
        ):
            raw["current_delta_k_norm"] = float(
                self.action_contract.residual_to_normalized(
                    self.previous_action
                )[0]
            )
        if (
            self.observation_contract.profile
            in (
                ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
                ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
                ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
                ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
            )
        ):
            signed_error = target_position - endpoint_position
            raw.update(
                {
                    "target_x_m": float(target_position[0]),
                    "target_y_m": float(target_position[1]),
                    "target_vx_mps": float(target_velocity[0]),
                    "target_vy_mps": float(target_velocity[1]),
                    "error_x_m": float(signed_error[0]),
                    "error_y_m": float(signed_error[1]),
                }
            )
        if self.observation_contract.profile in (
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
        ):
            raw.update(
                {
                    "robot_force_motion_n": float(
                        np.dot(
                            self.last_robot_wrench.applied_n,
                            projection.motion_unit,
                        )
                    ),
                    "robot_force_correction_n": float(
                        np.dot(
                            self.last_robot_wrench.applied_n,
                            projection.correction_unit,
                        )
                    ),
                }
            )
        return self.observation_contract.normalize(raw), raw

    def _base_info(self, raw_observation: Mapping[str, float]) -> dict[str, Any]:
        return {
            "raw_observation": dict(raw_observation),
            "observation_profile": self.observation_contract.profile.value,
            "action_profile": self.action_contract.profile,
            "patient_nominal_ability": self.patient.nominal_ability,
            "episode_initial_ability": self._episode_initial_ability,
            "behavior_profile": self.patient.behavior.profile.value,
            "episode_behavior_profile": self._episode_behavior_profile,
            "gaze_segment_behavior_profile": (
                self.gaze.segment_behavior_profile
            ),
            "participation_state": self.patient.participation_state.value,
            "episode_initial_participation_state": (
                self._episode_initial_participation_state
            ),
            "low_participation_recruitment_fraction": (
                self.patient.low_participation_recruitment_fraction
            ),
            "trajectory_period_seconds": self._episode_period_seconds,
            "initial_phase_rad": self._episode_initial_phase_rad,
        }

    def _step_info(
        self,
        *,
        raw_observation: Mapping[str, float],
        reward_result: RewardResult,
        safety_decision: Any,
        endpoint_estimate: Any,
        target_estimate: Any,
        controlled_interaction_force_n: np.ndarray,
        disturbance_force_n: np.ndarray,
        controller_endpoint_acceleration_mps2: np.ndarray,
        controller_endpoint_acceleration_valid: bool,
        plant_endpoint_acceleration_mps2: np.ndarray,
        patient_active_task_support_n: float,
    ) -> dict[str, Any]:
        patient = self.last_patient_output
        instantaneous_error_m = float(
            np.linalg.norm(
                target_estimate.position_m - self.arm.endpoint_position()
            )
        )
        task_support_basis = (
            "motion"
            if instantaneous_error_m
            <= self.mechanical_assessment_config.trajectory_tolerance_m
            else "correction"
        )
        task_direction_unit = (
            self.last_force_projection.motion_unit
            if task_support_basis == "motion"
            else self.last_force_projection.correction_unit
        )
        endpoint_task_speed = float(
            np.dot(endpoint_estimate.velocity_mps, task_direction_unit)
        )
        patient_active_task_force_signed = float(
            np.dot(self.active_patient_endpoint_force_n, task_direction_unit)
        )
        robot_task_force_signed = float(
            np.dot(self.last_robot_wrench.applied_n, task_direction_unit)
        )
        robot_instantaneous_task_support = max(0.0, robot_task_force_signed)
        active_support_total = (
            patient_active_task_support_n + robot_instantaneous_task_support
        )
        patient_active_support_share = (
            0.0
            if active_support_total
            < self.mechanical_assessment_config.support_noise_floor_n
            else patient_active_task_support_n / active_support_total
        )
        useful_task_speed = max(0.0, endpoint_task_speed)
        return {
            **self._base_info(raw_observation),
            **reward_result.as_dict(),
            "time_seconds": self.time_seconds,
            "step_index": self.step_index,
            "endpoint_position_m": self.arm.endpoint_position().copy(),
            "endpoint_velocity_mps": endpoint_estimate.velocity_mps.copy(),
            "endpoint_acceleration_mps2": endpoint_estimate.acceleration_mps2.copy(),
            "endpoint_acceleration_valid": endpoint_estimate.acceleration_valid,
            "plant_endpoint_acceleration_mps2": (
                plant_endpoint_acceleration_mps2.copy()
            ),
            "controller_endpoint_acceleration_mps2": (
                controller_endpoint_acceleration_mps2.copy()
            ),
            "controller_endpoint_acceleration_valid": (
                controller_endpoint_acceleration_valid
            ),
            "target_position_m": target_estimate.position_m.copy(),
            "target_velocity_mps": target_estimate.velocity_mps.copy(),
            "target_acceleration_mps2": target_estimate.acceleration_mps2.copy(),
            "interaction_force_n": self.interaction_force_n.copy(),
            "force_motion_n": self.last_force_projection.motion_n,
            "force_correction_n": self.last_force_projection.correction_n,
            "robot_force_motion_n": (
                self.last_mechanical_assessment.robot_motion_support_n
            ),
            "robot_position_force_n": self.last_robot_wrench.position_term_n.copy(),
            "robot_damping_force_n": self.last_robot_wrench.damping_term_n.copy(),
            "robot_inertia_force_n": self.last_robot_wrench.inertia_term_n.copy(),
            "robot_pre_limit_force_n": self.last_robot_wrench.pre_limit_n.copy(),
            "robot_command_force_n": self.last_robot_wrench.applied_n.copy(),
            "robot_force_limited": self.last_robot_wrench.was_limited,
            "robot_force_rate_limited": self.last_robot_wrench.was_rate_limited,
            "policy_action": safety_decision.action.applied.copy(),
            "normalized_policy_action": self.action_contract.residual_to_normalized(
                safety_decision.action.applied
            ),
            "policy_k": safety_decision.policy_parameters.k.copy(),
            "policy_d": safety_decision.policy_parameters.d.copy(),
            "policy_m": safety_decision.policy_parameters.m.copy(),
            "effective_delta_k": (
                safety_decision.policy_parameters.k / self.base_parameters.k
                - 1.0
            ),
            "effective_delta_d": (
                safety_decision.policy_parameters.d / self.base_parameters.d
                - 1.0
            ),
            "effective_delta_m": (
                safety_decision.policy_parameters.m / self.base_parameters.m
                - 1.0
            ),
            "applied_k": safety_decision.applied_parameters.k.copy(),
            "applied_d": safety_decision.applied_parameters.d.copy(),
            "applied_m": safety_decision.applied_parameters.m.copy(),
            "safety_state": safety_decision.state.value,
            "safety_trigger_reason": safety_decision.trigger_reason,
            "policy_command_suppressed": safety_decision.policy_command_suppressed,
            "gaze_attention_state": self.last_gaze_sample.attention_state,
            "gaze_error_xy_task": (
                self.last_gaze_sample.error_xy_task.copy()
            ),
            "gaze_radial_error_task": (
                self.last_gaze_sample.radial_error_task
            ),
            "gaze_relative_error": self.last_gaze_sample.relative_error,
            "gaze_burst_occurred": self.last_gaze_sample.burst_occurred,
            "gaze_attention_level": self.last_gaze_sample.attention_level,
            "gaze_engagement_level": self.last_gaze_sample.engagement_level,
            "gaze_trial_progress": self.last_gaze_sample.trial_progress,
            "gaze_source_sequence_index": self.gaze.source_sequence_index,
            "gaze_source_start_index": self.gaze.source_start_index,
            "gaze_source_sample_index": self.gaze.source_sample_index,
            "gaze_sample_updated": self.last_gaze_sample.sample_updated,
            "gaze_deviation_event_onset": (
                self.last_gaze_sample.deviation_event_onset
            ),
            "gaze_deviation_event_recovery": (
                self.last_gaze_sample.deviation_event_recovery
            ),
            "gaze_event_rate_per_minute": (
                self.last_gaze_sample.event_rate_per_minute
            ),
            "gaze_event_elapsed_seconds": (
                self.last_gaze_sample.event_elapsed_seconds
            ),
            "gaze_event_remaining_seconds": (
                self.last_gaze_sample.event_remaining_seconds
            ),
            "gaze_event_onset_baseline_relative_error": (
                self.last_gaze_sample.event_onset_baseline_relative_error
            ),
            "gaze_event_onset_increment_relative_error": (
                self.last_gaze_sample.event_onset_increment_relative_error
            ),
            "gaze_recovery_clock_multiplier": (
                self.last_gaze_sample.recovery_clock_multiplier
            ),
            "gaze_assistance_withdrawal_fraction": (
                self.last_gaze_sample.assistance_withdrawal_fraction
            ),
            "gaze_patient_support_replacement_fraction": (
                self.last_gaze_sample.patient_support_replacement_fraction
            ),
            "task_direction_unit_xy": task_direction_unit.copy(),
            "task_direction_endpoint_speed_mps": endpoint_task_speed,
            "patient_active_task_force_signed_n": (
                patient_active_task_force_signed
            ),
            "robot_task_force_signed_n": robot_task_force_signed,
            "patient_active_task_support_n": patient_active_task_support_n,
            "robot_instantaneous_task_support_n": (
                robot_instantaneous_task_support
            ),
            "patient_active_support_share": patient_active_support_share,
            "patient_active_task_power_w": (
                patient_active_task_support_n * useful_task_speed
            ),
            "robot_task_power_w": (
                robot_instantaneous_task_support * useful_task_speed
            ),
            "participation_state": patient.participation_state,
            "patient_recruitment_fraction": patient.recruitment_fraction,
            "patient_participation_loss_activation": (
                patient.participation_loss_activation
            ),
            "patient_relative_task_demand": patient.relative_task_demand,
            "patient_capacity_limited": patient.capacity_limited,
            "patient_challenge_recovery_occurred": (
                patient.challenge_recovery_occurred
            ),
            "reaction_delay_seconds": patient.reaction_delay_seconds,
            "gaze_motor_enabled": self.cfg.visual_motor.enabled,
            "gaze_motor_input_relative_error": (
                self.last_visual_motor_state.input_gaze_relative_error
            ),
            "gaze_motor_filtered_relative_error": (
                self.last_visual_motor_state.filtered_gaze_relative_error
            ),
            "gaze_motor_activation": self.last_visual_motor_state.activation,
            "gaze_motor_extra_delay_seconds": (
                self.last_visual_motor_state.extra_delay_seconds
            ),
            "gaze_motor_target_offset_motion_normal_m": (
                self.last_visual_motor_state.target_offset_motion_normal_m.copy()
            ),
            "gaze_motor_target_offset_xy_m": (
                self.last_visual_motor_state.target_offset_xy_m.copy()
            ),
            "gaze_motor_pre_event_baseline_relative_error": (
                self.last_visual_motor_state.pre_event_baseline_relative_error
            ),
            "gaze_motor_increment_relative_error": (
                self.last_visual_motor_state.gaze_increment_relative_error
            ),
            "gaze_motor_instantaneous_event_activation": (
                self.last_visual_motor_state.instantaneous_event_activation
            ),
            "gaze_motor_event_activation": (
                self.last_visual_motor_state.event_activation
            ),
            "gaze_motor_patient_disturbance_motion_normal_n": (
                self.last_visual_motor_state
                .patient_motor_disturbance_motion_normal_n.copy()
            ),
            "gaze_motor_patient_disturbance_xy_n": (
                self.last_visual_motor_state.patient_motor_disturbance_xy_n.copy()
            ),
            "patient_perceived_target_position_m": (
                self.last_visual_motor_state.perceived_target_position_m.copy()
            ),
            "patient_active_torque_limited": patient.active_torque_was_limited,
            "patient_passive_torque_limited": patient.passive_torque_was_limited,
            "patient_active_joint_torque_n_m": (
                patient.active_joint_torque_n_m.copy()
            ),
            "patient_passive_joint_torque_n_m": (
                patient.passive_joint_torque_n_m.copy()
            ),
            "patient_visual_motor_joint_torque_n_m": (
                patient.visual_motor_joint_torque_n_m.copy()
            ),
            "patient_goal_joint_torque_n_m": (
                patient.goal_joint_torque_n_m.copy()
            ),
            "patient_active_endpoint_force_n": (
                self.active_patient_endpoint_force_n.copy()
            ),
            "patient_passive_endpoint_force_n": (
                self.passive_patient_endpoint_force_n.copy()
            ),
            "controlled_interaction_force_n": (
                controlled_interaction_force_n.copy()
            ),
            "external_disturbance_force_n": disturbance_force_n.copy(),
            # Compatibility alias for existing evaluation artifacts.
            "disturbance_force_n": disturbance_force_n.copy(),
            **self.last_mechanical_assessment.as_dict(),
        }

    @staticmethod
    def _zero_wrench() -> ImpedanceWrench:
        zero = np.zeros(2, dtype=np.float64)
        return ImpedanceWrench(zero, zero, zero, zero, zero, False)

    def _zero_patient_output(self) -> PatientOutput:
        zero = np.zeros(2, dtype=np.float64)
        return PatientOutput(
            joint_torque_n_m=zero,
            active_joint_torque_n_m=zero,
            passive_joint_torque_n_m=zero,
            visual_motor_joint_torque_n_m=zero,
            goal_joint_torque_n_m=zero,
            endpoint_force_n=zero,
            active_endpoint_force_n=zero,
            passive_endpoint_force_n=zero,
            nominal_ability=1.0,
            behavior_profile=self.patient.behavior.profile.value,
            participation_state=self.patient.participation_state.value,
            recruitment_fraction=1.0,
            participation_loss_activation=0.0,
            relative_task_demand=0.0,
            capacity_limited=False,
            challenge_recovery_occurred=False,
            reaction_delay_seconds=0.0,
            active_torque_was_limited=False,
            passive_torque_was_limited=False,
        )

    def _gaze_feature_value(self, gaze_sample: Any) -> float:
        if self.observation_contract.profile in (
            ObservationProfile.MULTIMODAL_V2,
            ObservationProfile.MECHANICAL_V2,
            ObservationProfile.MULTIMODAL_V3,
            ObservationProfile.MECHANICAL_V3,
            ObservationProfile.MULTIMODAL_V4,
            ObservationProfile.MECHANICAL_V4,
            ObservationProfile.MULTIMODAL_DIRECT_V1,
            ObservationProfile.MECHANICAL_DIRECT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
            ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
            ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
        ):
            return float(gaze_sample.relative_error)
        # Legacy V1 models used a metre-labelled gaze field. Preserve a
        # task-plane equivalent for compatibility without changing V2
        # semantics; new experiments must use V2 or later.
        return float(gaze_sample.radial_error_task * 0.02)

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None
