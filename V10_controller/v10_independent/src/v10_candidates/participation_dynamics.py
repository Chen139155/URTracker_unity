"""Isolated two-link dynamics adapter for deterministic participation profiles.

Nothing in this module is imported by the active :mod:`v10_env` package.
Patient behavior is declared by a profile; force, tracking, and action return
remain outputs of the existing two-link human--robot dynamics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from v10_env.env import V10AssistEnv
from v10_env.gaze_generator import GazeGenerator
from v10_env.gaze_motor import GazeMotorState
from v10_env.patient import PatientOutput, VirtualPatient

from .participation_profiles import (
    DeterministicParticipationProfile,
    ParticipationExpression,
)
from .participation_tree import recruit_goal_directed_torque


HIGH_GAZE_RATE_LEVEL = 0.90
LOW_GAZE_RATE_LEVEL = 0.20
GAZE_MILD_LOSS_THRESHOLD = 0.35
GAZE_SEVERE_LOSS_THRESHOLD = 1.00


@dataclass(frozen=True)
class CandidateVisualTargetEstimateProfile:
    """Graded motor response after a threshold-crossing gaze deviation.

    Fractions are normalized by trajectory radius.  The profile specifies
    possible response cases and assigns no population probability.
    """

    name: str
    mild_offset_radius_fraction: float
    severe_offset_radius_fraction: float
    response_half_time_seconds: float = 1.625
    recovery_half_time_seconds: float = 1.625
    maximum_offset_radius_fraction: float = 0.56

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.mild_offset_radius_fraction,
                self.severe_offset_radius_fraction,
                self.response_half_time_seconds,
                self.recovery_half_time_seconds,
                self.maximum_offset_radius_fraction,
            ],
            dtype=np.float64,
        )
        if not self.name.strip() or not np.all(np.isfinite(values)):
            raise ValueError("visual-target profile must be named and finite")
        if not (
            0.0 < self.mild_offset_radius_fraction
            < self.severe_offset_radius_fraction
            <= self.maximum_offset_radius_fraction
        ):
            raise ValueError("graded visual-target offsets must be ordered")
        if self.response_half_time_seconds <= 0.0:
            raise ValueError("response half-time must be positive")
        if self.recovery_half_time_seconds <= 0.0:
            raise ValueError("recovery half-time must be positive")

    def event_offset_radius_fraction(self, severity: str) -> float:
        if severity == "mild":
            return float(self.mild_offset_radius_fraction)
        if severity == "severe":
            return float(self.severe_offset_radius_fraction)
        raise ValueError("visual response severity must be mild or severe")


def build_visual_target_estimate_profiles(
) -> tuple[CandidateVisualTargetEstimateProfile, ...]:
    """Return graded response cases from formal03/formal04 anchors."""

    common = {
        "response_half_time_seconds": 1.625,
        "recovery_half_time_seconds": 1.625,
        "maximum_offset_radius_fraction": 0.56,
    }
    return (
        CandidateVisualTargetEstimateProfile(
            name="graded_typical_visual_response",
            mild_offset_radius_fraction=0.11,
            severe_offset_radius_fraction=0.34,
            **common,
        ),
        CandidateVisualTargetEstimateProfile(
            name="graded_upper_visual_response",
            mild_offset_radius_fraction=0.11,
            severe_offset_radius_fraction=0.56,
            **common,
        ),
    )


class CandidateObservationOnlyGazeCoupling:
    """Keep candidate gaze observable without adding a second motor path."""

    def reset(self, *, initial_gaze_relative_error: float) -> None:
        initial = float(initial_gaze_relative_error)
        if not np.isfinite(initial) or initial < 0.0:
            raise ValueError("initial gaze error must be finite and non-negative")

    def step(
        self,
        *,
        gaze_relative_error: float,
        target_position_m: np.ndarray,
        target_velocity_mps: np.ndarray,
        trajectory_radius_m: float,
        dt_seconds: float,
        gaze_attention_state: str | None = None,
        gaze_event_onset: bool = False,
    ) -> GazeMotorState:
        del target_velocity_mps, trajectory_radius_m, dt_seconds
        gaze_error = float(gaze_relative_error)
        target = np.asarray(target_position_m, dtype=np.float64)
        if (
            not np.isfinite(gaze_error)
            or gaze_error < 0.0
            or target.shape != (2,)
            or not np.all(np.isfinite(target))
        ):
            raise ValueError("candidate gaze inputs must be finite and valid")
        if gaze_attention_state not in {
            None,
            "normal",
            "mild",
            "severe",
            "deviated",
        }:
            raise ValueError("candidate gaze state is invalid")
        zero = np.zeros(2, dtype=np.float64)
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=gaze_error,
            activation=0.0,
            extra_delay_seconds=0.0,
            target_offset_motion_normal_m=zero.copy(),
            target_offset_xy_m=zero.copy(),
            perceived_target_position_m=target.copy(),
            pre_event_baseline_relative_error=gaze_error,
            gaze_increment_relative_error=0.0,
            instantaneous_event_activation=float(bool(gaze_event_onset)),
            event_activation=0.0,
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )


class CandidateDelayedGazeEventTargetUncertainty:
    """Turn a gaze event into delayed, zero-mean perceived-target uncertainty.

    Gaze-event magnitude controls the uncertainty scale, not its direction.
    The resulting endpoint and interaction-force changes are produced by the
    existing patient/robot dynamics rather than by direct force injection.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        event_baseline_seconds: float,
        motor_expression_delay_seconds: float,
        gaze_saturation_relative_error: float,
        motion_noise_std_radius_fraction: float,
        normal_noise_std_radius_fraction: float,
        motion_normal_correlation: float,
        noise_refresh_seconds: float,
        student_t_degrees_of_freedom: float,
        maximum_offset_radius_fraction: float,
    ) -> None:
        values = np.asarray(
            [
                event_baseline_seconds,
                motor_expression_delay_seconds,
                gaze_saturation_relative_error,
                motion_noise_std_radius_fraction,
                normal_noise_std_radius_fraction,
                motion_normal_correlation,
                noise_refresh_seconds,
                student_t_degrees_of_freedom,
                maximum_offset_radius_fraction,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("candidate gaze-event parameters must be finite")
        if event_baseline_seconds <= 0.0:
            raise ValueError("event baseline duration must be positive")
        if motor_expression_delay_seconds < 0.0:
            raise ValueError("motor-expression delay must be non-negative")
        if gaze_saturation_relative_error <= 0.0:
            raise ValueError("gaze saturation error must be positive")
        if (
            motion_noise_std_radius_fraction < 0.0
            or normal_noise_std_radius_fraction < 0.0
        ):
            raise ValueError("target-uncertainty scales must be non-negative")
        if not -1.0 < motion_normal_correlation < 1.0:
            raise ValueError("motion-normal correlation must lie in (-1, 1)")
        if noise_refresh_seconds <= 0.0:
            raise ValueError("noise refresh duration must be positive")
        if student_t_degrees_of_freedom <= 2.0:
            raise ValueError("Student-t degrees of freedom must exceed two")
        if maximum_offset_radius_fraction <= 0.0:
            raise ValueError("maximum offset fraction must be positive")
        self.rng = rng
        self.event_baseline_seconds = float(event_baseline_seconds)
        self.motor_expression_delay_seconds = float(
            motor_expression_delay_seconds
        )
        self.gaze_saturation_relative_error = float(
            gaze_saturation_relative_error
        )
        self.motion_noise_std_radius_fraction = float(
            motion_noise_std_radius_fraction
        )
        self.normal_noise_std_radius_fraction = float(
            normal_noise_std_radius_fraction
        )
        self.motion_normal_correlation = float(motion_normal_correlation)
        self.noise_refresh_seconds = float(noise_refresh_seconds)
        self.student_t_degrees_of_freedom = float(
            student_t_degrees_of_freedom
        )
        self.maximum_offset_radius_fraction = float(
            maximum_offset_radius_fraction
        )
        self._normal_history: deque[float] = deque()
        self._delay_queue: deque[tuple[str, float, float]] = deque()
        self._latched_baseline_relative_error = 0.0
        self._unit_innovation_motion_normal = np.zeros(2, dtype=np.float64)
        self._seconds_until_refresh = 0.0
        self.last_uncapped_offset_xy_m = np.zeros(2, dtype=np.float64)

    def reset(self, *, initial_gaze_relative_error: float) -> None:
        initial = float(initial_gaze_relative_error)
        if not np.isfinite(initial) or initial < 0.0:
            raise ValueError("initial gaze error must be finite and non-negative")
        self._normal_history.clear()
        self._delay_queue.clear()
        self._latched_baseline_relative_error = initial
        self._unit_innovation_motion_normal.fill(0.0)
        self._seconds_until_refresh = 0.0
        self.last_uncapped_offset_xy_m.fill(0.0)

    def _normal_baseline(self) -> float:
        if not self._normal_history:
            return self._latched_baseline_relative_error
        return float(np.median(np.asarray(self._normal_history)))

    def _draw_correlated_student_t(self) -> np.ndarray:
        correlation = self.motion_normal_correlation
        covariance = np.array(
            [[1.0, correlation], [correlation, 1.0]], dtype=np.float64
        )
        gaussian = np.linalg.cholesky(covariance) @ self.rng.normal(size=2)
        chi_square = self.rng.chisquare(self.student_t_degrees_of_freedom)
        student = gaussian / np.sqrt(
            chi_square / self.student_t_degrees_of_freedom
        )
        unit_variance_scale = np.sqrt(
            (self.student_t_degrees_of_freedom - 2.0)
            / self.student_t_degrees_of_freedom
        )
        return student * unit_variance_scale

    def step(
        self,
        *,
        gaze_relative_error: float,
        target_position_m: np.ndarray,
        target_velocity_mps: np.ndarray,
        trajectory_radius_m: float,
        dt_seconds: float,
        gaze_attention_state: str | None = None,
        gaze_event_onset: bool = False,
    ) -> GazeMotorState:
        gaze_error = float(gaze_relative_error)
        target = np.asarray(target_position_m, dtype=np.float64)
        velocity = np.asarray(target_velocity_mps, dtype=np.float64)
        radius = float(trajectory_radius_m)
        dt = float(dt_seconds)
        if gaze_attention_state not in {
            "normal",
            "mild",
            "severe",
            "deviated",
        }:
            raise ValueError("directional candidate requires a gaze state")
        if (
            not np.isfinite(gaze_error)
            or gaze_error < 0.0
            or target.shape != (2,)
            or velocity.shape != (2,)
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(velocity))
            or not np.isfinite(radius)
            or radius <= 0.0
            or not np.isfinite(dt)
            or dt <= 0.0
        ):
            raise ValueError("candidate gaze-direction inputs are invalid")

        baseline_samples = max(1, int(round(self.event_baseline_seconds / dt)))
        if gaze_attention_state == "normal":
            self._normal_history.append(gaze_error)
            while len(self._normal_history) > baseline_samples:
                self._normal_history.popleft()
        if gaze_event_onset:
            self._latched_baseline_relative_error = self._normal_baseline()

        self._delay_queue.append(
            (
                gaze_attention_state,
                gaze_error,
                self._latched_baseline_relative_error,
            )
        )
        delay_steps = int(round(self.motor_expression_delay_seconds / dt))
        if not np.isclose(
            delay_steps * dt,
            self.motor_expression_delay_seconds,
            atol=1e-12,
        ):
            raise ValueError("motor-expression delay must align with outer dt")
        if len(self._delay_queue) > delay_steps:
            delayed_state, delayed_error, delayed_baseline = self._delay_queue.popleft()
        else:
            delayed_state = "normal"
            delayed_error = 0.0
            delayed_baseline = 0.0

        event_increment = (
            max(0.0, delayed_error - delayed_baseline)
            if delayed_state != "normal"
            else 0.0
        )
        activation = (
            float(
                np.clip(
                    delayed_error / self.gaze_saturation_relative_error,
                    0.0,
                    1.0,
                )
            )
            if delayed_state != "normal"
            else 0.0
        )
        if activation > 0.0:
            self._seconds_until_refresh -= dt
            if self._seconds_until_refresh <= 0.0:
                self._unit_innovation_motion_normal = (
                    self._draw_correlated_student_t()
                )
                self._seconds_until_refresh += self.noise_refresh_seconds
        else:
            self._unit_innovation_motion_normal.fill(0.0)
            self._seconds_until_refresh = 0.0

        task_offset = (
            radius
            * activation
            * np.array(
                [
                    self.motion_noise_std_radius_fraction,
                    self.normal_noise_std_radius_fraction,
                ],
                dtype=np.float64,
            )
            * self._unit_innovation_motion_normal
        )
        speed = float(np.linalg.norm(velocity))
        motion_unit = (
            velocity / speed
            if speed > 1e-12
            else np.array([1.0, 0.0], dtype=np.float64)
        )
        normal_unit = np.array([-motion_unit[1], motion_unit[0]], dtype=np.float64)
        uncapped_offset = (
            task_offset[0] * motion_unit + task_offset[1] * normal_unit
        )
        maximum_offset = radius * self.maximum_offset_radius_fraction
        offset = uncapped_offset.copy()
        offset_norm = float(np.linalg.norm(offset))
        if offset_norm > maximum_offset:
            offset *= maximum_offset / offset_norm

        applied_task_offset = np.asarray(
            [np.dot(offset, motion_unit), np.dot(offset, normal_unit)],
            dtype=np.float64,
        )
        zero = np.zeros(2, dtype=np.float64)
        self.last_uncapped_offset_xy_m = uncapped_offset.copy()
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=gaze_error,
            activation=activation,
            extra_delay_seconds=0.0,
            target_offset_motion_normal_m=applied_task_offset,
            target_offset_xy_m=offset,
            perceived_target_position_m=target + offset,
            pre_event_baseline_relative_error=float(
                delayed_baseline
            ),
            gaze_increment_relative_error=event_increment,
            instantaneous_event_activation=float(bool(gaze_event_onset)),
            event_activation=float(delayed_state != "normal"),
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )


class CandidateStatefulVisualTargetEstimate:
    """Maintain a patient-perceived target during a graded gaze-loss event.

    Gaze itself is supplied by the measured-data generator.  Its normal, mild,
    or severe state directly selects the visual response; no second increment
    threshold is applied.  The closed-eye pilot anchors only response magnitude
    and time constants, not gaze generation or event incidence.
    """

    _LOG_TWO = float(np.log(2.0))

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        profile: CandidateVisualTargetEstimateProfile,
        mild_loss_threshold_relative_error: float = GAZE_MILD_LOSS_THRESHOLD,
        severe_loss_threshold_relative_error: float = GAZE_SEVERE_LOSS_THRESHOLD,
    ) -> None:
        if not isinstance(profile, CandidateVisualTargetEstimateProfile):
            raise TypeError("profile must be a visual-target estimate profile")
        self.rng = rng
        self.profile = profile
        self.mild_loss_threshold_relative_error = float(
            mild_loss_threshold_relative_error
        )
        self.severe_loss_threshold_relative_error = float(
            severe_loss_threshold_relative_error
        )
        if (
            not np.isfinite(self.mild_loss_threshold_relative_error)
            or not np.isfinite(self.severe_loss_threshold_relative_error)
            or not 0.0 < self.mild_loss_threshold_relative_error
            < self.severe_loss_threshold_relative_error
        ):
            raise ValueError("gaze-event threshold settings must be positive")
        self._previous_gaze_state = "normal"
        self._response_event_active = False
        self.last_response_severity = "normal"
        self._event_goal_motion_normal_fraction = np.zeros(2, dtype=np.float64)
        self._offset_motion_normal_fraction = np.zeros(2, dtype=np.float64)

    def reset(self, *, initial_gaze_relative_error: float) -> None:
        initial = float(initial_gaze_relative_error)
        if not np.isfinite(initial) or initial < 0.0:
            raise ValueError("initial gaze error must be finite and non-negative")
        self._previous_gaze_state = "normal"
        self._response_event_active = False
        self.last_response_severity = "normal"
        self._event_goal_motion_normal_fraction.fill(0.0)
        self._offset_motion_normal_fraction.fill(0.0)

    @staticmethod
    def _first_order_fraction(dt: float, half_time: float) -> float:
        return float(1.0 - np.exp(-CandidateStatefulVisualTargetEstimate._LOG_TWO * dt / half_time))

    def _start_event(self, severity: str) -> None:
        direction_angle = float(self.rng.uniform(-np.pi, np.pi))
        magnitude = self.profile.event_offset_radius_fraction(severity)
        self._event_goal_motion_normal_fraction = magnitude * np.asarray(
            [np.cos(direction_angle), np.sin(direction_angle)],
            dtype=np.float64,
        )

    def _update_event_grade(self, severity: str) -> None:
        magnitude = self.profile.event_offset_radius_fraction(severity)
        goal_norm = float(np.linalg.norm(self._event_goal_motion_normal_fraction))
        if goal_norm <= 1e-12:
            self._start_event(severity)
            return
        self._event_goal_motion_normal_fraction *= magnitude / goal_norm

    def step(
        self,
        *,
        gaze_relative_error: float,
        target_position_m: np.ndarray,
        target_velocity_mps: np.ndarray,
        trajectory_radius_m: float,
        dt_seconds: float,
        gaze_attention_state: str | None = None,
        gaze_event_onset: bool = False,
    ) -> GazeMotorState:
        gaze_error = float(gaze_relative_error)
        target = np.asarray(target_position_m, dtype=np.float64)
        velocity = np.asarray(target_velocity_mps, dtype=np.float64)
        radius = float(trajectory_radius_m)
        dt = float(dt_seconds)
        if gaze_attention_state not in {"normal", "mild", "severe", "deviated"}:
            raise ValueError("stateful visual estimate requires a graded gaze state")
        if (
            not np.isfinite(gaze_error)
            or gaze_error < 0.0
            or target.shape != (2,)
            or velocity.shape != (2,)
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(velocity))
            or not np.isfinite(radius)
            or radius <= 0.0
            or not np.isfinite(dt)
            or dt <= 0.0
        ):
            raise ValueError("stateful visual-target inputs are invalid")

        non_normal = gaze_attention_state != "normal"
        transitioned_to_event = non_normal and self._previous_gaze_state == "normal"
        event_onset = bool(non_normal and (gaze_event_onset or transitioned_to_event))
        current_severity = gaze_attention_state
        if current_severity == "deviated":
            current_severity = (
                "severe"
                if gaze_error >= self.severe_loss_threshold_relative_error
                else "mild"
                if gaze_error >= self.mild_loss_threshold_relative_error
                else "normal"
            )
        if event_onset:
            self.last_response_severity = current_severity
            self._response_event_active = (
                self.last_response_severity != "normal"
            )
            if self._response_event_active:
                self._start_event(self.last_response_severity)
        elif (
            non_normal
            and self._response_event_active
            and current_severity in {"mild", "severe"}
            and current_severity != self.last_response_severity
        ):
            self.last_response_severity = current_severity
            self._update_event_grade(current_severity)

        if non_normal and self._response_event_active:
            blend = self._first_order_fraction(
                dt,
                self.profile.response_half_time_seconds,
            )
            self._offset_motion_normal_fraction += blend * (
                self._event_goal_motion_normal_fraction
                - self._offset_motion_normal_fraction
            )
        else:
            if gaze_attention_state == "normal":
                self._response_event_active = False
                self.last_response_severity = "normal"
            blend = self._first_order_fraction(
                dt,
                self.profile.recovery_half_time_seconds,
            )
            self._offset_motion_normal_fraction *= 1.0 - blend
            if np.linalg.norm(self._offset_motion_normal_fraction) < 1e-12:
                self._offset_motion_normal_fraction.fill(0.0)
        fraction_norm = float(np.linalg.norm(self._offset_motion_normal_fraction))
        maximum_fraction = self.profile.maximum_offset_radius_fraction
        if fraction_norm > maximum_fraction:
            self._offset_motion_normal_fraction *= maximum_fraction / fraction_norm
            fraction_norm = maximum_fraction

        speed = float(np.linalg.norm(velocity))
        motion_unit = (
            velocity / speed
            if speed > 1e-12
            else np.asarray([1.0, 0.0], dtype=np.float64)
        )
        normal_unit = np.asarray([-motion_unit[1], motion_unit[0]], dtype=np.float64)
        task_offset = radius * self._offset_motion_normal_fraction
        offset_xy = task_offset[0] * motion_unit + task_offset[1] * normal_unit
        goal_norm = float(np.linalg.norm(self._event_goal_motion_normal_fraction))
        activation = (
            float(np.clip(fraction_norm / goal_norm, 0.0, 1.0))
            if goal_norm > 1e-12
            else 0.0
        )
        zero = np.zeros(2, dtype=np.float64)
        self._previous_gaze_state = gaze_attention_state
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=gaze_error,
            activation=activation,
            extra_delay_seconds=0.0,
            target_offset_motion_normal_m=task_offset.copy(),
            target_offset_xy_m=offset_xy.copy(),
            perceived_target_position_m=(target + offset_xy).copy(),
            pre_event_baseline_relative_error=0.0,
            gaze_increment_relative_error=0.0,
            instantaneous_event_activation=float(event_onset),
            event_activation=float(
                self._response_event_active or fraction_norm > 1e-12
            ),
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )


class CandidateScheduledGazeGenerator(GazeGenerator):
    """Express a declared gaze state without mechanics-conditioned recovery."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._candidate_deviation_latched = False
        self._candidate_onset_pending = False
        self._candidate_recovery_pending = False

    def reset(self, *args, **kwargs):
        sample = super().reset(*args, **kwargs)
        self._candidate_deviation_latched = False
        self._candidate_onset_pending = False
        self._candidate_recovery_pending = False
        return sample

    def force_deviation_for_candidate(self) -> None:
        self._candidate_deviation_latched = True
        self._candidate_onset_pending = True
        self._candidate_recovery_pending = False

    def sample(
        self,
        *,
        attention_level: float,
        engagement_level: float = 1.0,
        trial_progress: float,
        dt_seconds: float | None = None,
        robot_task_support_n: float = 0.0,
        patient_active_task_support_n: float = 0.0,
        tracking_error_m: float = 0.0,
        patient_capacity_limited: bool = False,
    ):
        del (
            robot_task_support_n,
            patient_active_task_support_n,
            tracking_error_m,
            patient_capacity_limited,
        )
        sample = super().sample(
            attention_level=attention_level,
            engagement_level=engagement_level,
            trial_progress=trial_progress,
            dt_seconds=dt_seconds,
            robot_task_support_n=0.0,
            patient_active_task_support_n=0.0,
            tracking_error_m=0.0,
            patient_capacity_limited=False,
        )
        if not sample.sample_updated:
            return sample
        if self._candidate_deviation_latched:
            relative_error = 0.5 * (
                self.config.mild_loss_threshold_relative_error
                + self.config.severe_loss_threshold_relative_error
            )
            radial = relative_error * self.config.task_radius_units
            sample = replace(
                sample,
                error_xy_task=np.asarray([radial, 0.0], dtype=np.float64),
                radial_error_task=radial,
                relative_error=relative_error,
                attention_state="mild",
                deviation_event_onset=self._candidate_onset_pending,
                deviation_event_recovery=False,
            )
            self._candidate_onset_pending = False
            self._attention_state = "mild"
        elif self._candidate_recovery_pending:
            sample = replace(
                sample,
                attention_state="normal",
                deviation_event_onset=False,
                deviation_event_recovery=True,
            )
            self._candidate_recovery_pending = False
            self._attention_state = "normal"
        self._last_sample = sample
        return sample

    def force_recovery_for_candidate(self) -> None:
        self._candidate_deviation_latched = False
        self._candidate_onset_pending = False
        self._candidate_recovery_pending = self._attention_state != "normal"


class DeterministicParticipationPatient(VirtualPatient):
    """Use a declared participation history without robot-force replacement."""

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        profile: DeterministicParticipationProfile,
        motor_profile: DeterministicParticipationProfile | None = None,
        ability: float,
        low_participation_recruitment_fraction: float = 0.0,
        config,
    ) -> None:
        super().__init__(rng, config=config)
        if not np.isfinite(ability) or not 0.0 < ability <= 1.0:
            raise ValueError("candidate ability must be inside (0, 1]")
        self.profile = profile
        self.gaze_profile = profile
        self.motor_profile = motor_profile or profile
        self.fixed_ability = float(ability)
        low_fraction = float(low_participation_recruitment_fraction)
        if not np.isfinite(low_fraction) or not 0.0 <= low_fraction < 1.0:
            raise ValueError(
                "low participation recruitment fraction must be inside [0, 1)"
            )
        self.low_participation_recruitment_fraction = low_fraction
        self.elapsed_seconds = 0.0

    @staticmethod
    def _binary_level(state) -> float:
        return 1.0 if state.value == "high" else 0.0

    @staticmethod
    def _gaze_level(state) -> float:
        return (
            HIGH_GAZE_RATE_LEVEL
            if state.value == "high"
            else LOW_GAZE_RATE_LEVEL
        )

    def reset(
        self,
        *,
        ability: float | None = None,
        behavior_profile=None,
        low_participation_recruitment_fraction: float | None = None,
    ) -> None:
        del ability, behavior_profile, low_participation_recruitment_fraction
        self.elapsed_seconds = 0.0
        gaze_state = self.gaze_profile.state_at(
            0.0,
            expression=ParticipationExpression.GAZE,
        )
        motor_state = self.motor_profile.state_at(
            0.0,
            expression=ParticipationExpression.MOTOR,
        )
        super().reset(
            ability=self.fixed_ability,
            behavior_profile="stable_high_participation",
            low_participation_recruitment_fraction=(
                self.low_participation_recruitment_fraction
            ),
        )

    def compute(
        self,
        *,
        arm,
        target_joint_position_rad: Sequence[float],
        target_joint_velocity_rad_s: Sequence[float] = (0.0, 0.0),
        additional_reaction_delay_seconds: float = 0.0,
        additional_endpoint_motor_force_n: Sequence[float] = (0.0, 0.0),
        outer_dt_seconds: float,
        time_seconds: float = 0.0,
        tracking_error_m: float = 0.0,
        trajectory_tolerance_m: float = 0.02,
        gaze_attention_state: str = "normal",
        gaze_event_onset: bool = False,
        gaze_event_recovery: bool = False,
    ) -> PatientOutput:
        del gaze_attention_state, gaze_event_onset, gaze_event_recovery
        extra_delay = float(additional_reaction_delay_seconds)
        motor_force = np.asarray(
            additional_endpoint_motor_force_n,
            dtype=np.float64,
        )
        if abs(extra_delay) > 1e-12 or not np.allclose(motor_force, 0.0):
            raise RuntimeError(
                "candidate participation dynamics accept gaze as observation "
                "only; motor timing is owned by the participation profile"
            )
        gaze_state = self.gaze_profile.state_at(
            self.elapsed_seconds,
            expression=ParticipationExpression.GAZE,
        )
        motor_state = self.motor_profile.state_at(
            self.elapsed_seconds,
            expression=ParticipationExpression.MOTOR,
        )

        # Keep the inherited calculation deterministic and fully recruited so
        # it supplies only delayed goal torque and passive mechanics. Its
        # assistance-complement active torque is discarded below.
        inherited = super().compute(
            arm=arm,
            target_joint_position_rad=target_joint_position_rad,
            target_joint_velocity_rad_s=target_joint_velocity_rad_s,
            additional_reaction_delay_seconds=0.0,
            additional_endpoint_motor_force_n=np.zeros(2, dtype=np.float64),
            outer_dt_seconds=outer_dt_seconds,
            time_seconds=time_seconds,
            tracking_error_m=tracking_error_m,
            trajectory_tolerance_m=trajectory_tolerance_m,
        )
        if not np.allclose(inherited.visual_motor_joint_torque_n_m, 0.0):
            raise RuntimeError(
                "candidate participation dynamics do not permit a direct "
                "gaze-conditioned motor-force injection"
            )

        recruitment = recruit_goal_directed_torque(
            inherited.goal_joint_torque_n_m,
            maximum_active_joint_torque_n_m=(
                self.config.maximum_active_joint_torque_n_m
            ),
            ability=self.fixed_ability,
            participation_state=motor_state,
            low_participation_recruitment_fraction=(
                self.low_participation_recruitment_fraction
            ),
        )
        active_torque = recruitment.active_joint_torque_n_m
        passive_torque = inherited.passive_joint_torque_n_m
        total_torque = active_torque + passive_torque
        jacobian_transpose = arm.jacobian().T
        active_endpoint_force = np.linalg.lstsq(
            jacobian_transpose,
            active_torque,
            rcond=1e-5,
        )[0]
        passive_endpoint_force = np.linalg.lstsq(
            jacobian_transpose,
            passive_torque,
            rcond=1e-5,
        )[0]
        endpoint_force = active_endpoint_force + passive_endpoint_force

        motor_level = self._binary_level(motor_state)
        self.elapsed_seconds += float(outer_dt_seconds)
        return replace(
            inherited,
            joint_torque_n_m=total_torque,
            active_joint_torque_n_m=active_torque,
            passive_joint_torque_n_m=passive_torque,
            visual_motor_joint_torque_n_m=np.zeros(2, dtype=np.float64),
            endpoint_force_n=np.clip(endpoint_force, -30.0, 30.0),
            active_endpoint_force_n=np.clip(
                active_endpoint_force,
                -30.0,
                30.0,
            ),
            passive_endpoint_force_n=np.clip(
                passive_endpoint_force,
                -30.0,
                30.0,
            ),
            nominal_ability=self.fixed_ability,
            behavior_profile=self.motor_profile.name,
            participation_state=motor_state.value,
            recruitment_fraction=(
                1.0
                if motor_state.value == "high"
                else self.low_participation_recruitment_fraction
            ),
            relative_task_demand=recruitment.relative_task_demand,
            capacity_limited=recruitment.capacity_limited,
            challenge_recovery_occurred=False,
            active_torque_was_limited=recruitment.capacity_limited,
        )


class CandidateParticipationDynamicsEnv(V10AssistEnv):
    """V10 plant with an isolated scheduled-participation patient."""

    def __init__(
        self,
        config,
        *,
        profile: DeterministicParticipationProfile,
        motor_profile: DeterministicParticipationProfile | None = None,
        ability: float,
        low_participation_recruitment_fraction: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.candidate_profile = profile
        self.candidate_motor_profile = motor_profile or profile
        self.candidate_ability = float(ability)
        self.candidate_low_participation_recruitment_fraction = float(
            low_participation_recruitment_fraction
        )
        self._scheduled_transition_index = 0
        self._initial_low_event_pending = False
        super().__init__(config, seed=seed)

    def _initialize_components(self, seed: int | None) -> None:
        super()._initialize_components(seed)
        seed_sequence = np.random.SeedSequence(seed)
        patient_seed, gaze_seed = seed_sequence.spawn(2)
        self.patient = DeterministicParticipationPatient(
            np.random.default_rng(patient_seed),
            profile=self.candidate_profile,
            motor_profile=self.candidate_motor_profile,
            ability=self.candidate_ability,
            low_participation_recruitment_fraction=(
                self.candidate_low_participation_recruitment_fraction
            ),
            config=self.cfg.patient,
        )
        self.gaze = CandidateScheduledGazeGenerator(
            np.random.default_rng(gaze_seed),
            config=self.cfg.gaze,
        )
        self.visual_motor = CandidateObservationOnlyGazeCoupling()

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self._scheduled_transition_index = 0
        self._initial_low_event_pending = (
            self.candidate_profile.initial_state.value == "low"
        )
        return observation, info

    def step(self, action):
        next_time = self.time_seconds + self.cfg.outer_dt
        if self._initial_low_event_pending:
            self.gaze.force_deviation_for_candidate()
            self._initial_low_event_pending = False
        transitions = self.candidate_profile.transitions
        while self._scheduled_transition_index < len(transitions):
            transition = transitions[self._scheduled_transition_index]
            if transition.time_seconds > next_time + 1e-12:
                break
            if transition.time_seconds >= self.time_seconds - 1e-12:
                if transition.next_state.value == "low":
                    if self.gaze.attention_state == "normal":
                        self.gaze.force_deviation_for_candidate()
                else:
                    self.gaze.force_recovery_for_candidate()
            self._scheduled_transition_index += 1
        return super().step(action)


class CandidateGazeEventTargetUncertaintyEnv(
    CandidateParticipationDynamicsEnv
):
    """Candidate behavior tree with delayed gaze-conditioned target uncertainty."""

    def _initialize_components(self, seed: int | None) -> None:
        super()._initialize_components(seed)
        uncertainty_seed = np.random.SeedSequence(seed).spawn(3)[2]
        self.visual_motor = CandidateDelayedGazeEventTargetUncertainty(
            np.random.default_rng(uncertainty_seed),
            event_baseline_seconds=self.cfg.visual_motor.event_baseline_seconds,
            motor_expression_delay_seconds=(
                self.candidate_profile.motor_expression_delay_seconds
            ),
            gaze_saturation_relative_error=(
                self.cfg.visual_motor.gaze_saturation_relative_error
            ),
            motion_noise_std_radius_fraction=(
                self.cfg.visual_motor.motion_noise_std_radius_fraction
            ),
            normal_noise_std_radius_fraction=(
                self.cfg.visual_motor.normal_noise_std_radius_fraction
            ),
            motion_normal_correlation=(
                self.cfg.visual_motor.motion_normal_correlation
            ),
            noise_refresh_seconds=self.cfg.visual_motor.noise_refresh_seconds,
            student_t_degrees_of_freedom=(
                self.cfg.visual_motor.student_t_degrees_of_freedom
            ),
            maximum_offset_radius_fraction=(
                self.cfg.visual_motor.maximum_offset_radius_fraction
            ),
        )


class CandidateStatefulVisualTargetEstimateEnv(
    CandidateParticipationDynamicsEnv
):
    """Original gaze generator plus threshold-triggered patient response."""

    def __init__(
        self,
        config,
        *,
        visual_estimate_profile: CandidateVisualTargetEstimateProfile,
        profile: DeterministicParticipationProfile,
        motor_profile: DeterministicParticipationProfile | None = None,
        ability: float,
        low_participation_recruitment_fraction: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.candidate_visual_estimate_profile = visual_estimate_profile
        super().__init__(
            config,
            profile=profile,
            motor_profile=motor_profile,
            ability=ability,
            low_participation_recruitment_fraction=(
                low_participation_recruitment_fraction
            ),
            seed=seed,
        )

    def _initialize_components(self, seed: int | None) -> None:
        super()._initialize_components(seed)
        _, gaze_seed, visual_estimate_seed = np.random.SeedSequence(seed).spawn(3)
        self.gaze = GazeGenerator(
            np.random.default_rng(gaze_seed),
            config=self.cfg.gaze,
        )
        self.visual_motor = CandidateStatefulVisualTargetEstimate(
            np.random.default_rng(visual_estimate_seed),
            profile=self.candidate_visual_estimate_profile,
        )

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self._scheduled_transition_index = 0
        self._initial_low_event_pending = False
        return observation, info

    def step(self, action):
        return V10AssistEnv.step(self, action)
