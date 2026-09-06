"""Gaze-conditioned visual-motor perturbation for the virtual patient."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GazeMotorConfig:
    """Evidence-calibrated visual-motor coupling parameters.

    Gaze error is dimensionless relative to the visual-task radius. Motor
    offsets are expressed relative to the robot trajectory radius, so no
    screen-coordinate-to-metre reinterpretation is required.
    """

    enabled: bool = True
    mode: str = "graded_visual_target_v1"
    mild_offset_radius_fraction: float = 0.11
    severe_offset_radius_fraction: float = 0.34
    graded_response_half_time_seconds: float = 1.625
    graded_recovery_half_time_seconds: float = 1.625
    graded_maximum_offset_radius_fraction: float = 0.56
    event_sample_seconds: float = 0.10
    event_baseline_seconds: float = 0.50
    event_onset_increment_relative_error: float = 0.10312053719971924
    event_saturation_increment_relative_error: float = 0.3500943704390429
    event_decay_seconds: float = 0.50
    event_effect_duration_seconds: float = 0.50
    event_reaction_delay_seconds: float = 0.08
    motor_disturbance_std_n: float = 0.0
    motor_motion_scale: float = 1.0
    motor_normal_scale: float = 1.0
    motor_motion_normal_correlation: float = 0.0
    gaze_history_seconds: float = 0.50
    gaze_low_reference_relative_error: float = 0.188
    gaze_saturation_relative_error: float = 0.220
    maximum_extra_delay_seconds: float = 0.08
    student_t_degrees_of_freedom: float = 4.0
    motion_noise_std_radius_fraction: float = 0.050
    normal_noise_std_radius_fraction: float = 0.040
    motion_normal_correlation: float = 0.35
    noise_refresh_seconds: float = 0.10
    maximum_offset_radius_fraction: float = 0.25


@dataclass(frozen=True)
class GazeMotorState:
    input_gaze_relative_error: float
    filtered_gaze_relative_error: float
    activation: float
    extra_delay_seconds: float
    target_offset_motion_normal_m: np.ndarray
    target_offset_xy_m: np.ndarray
    perceived_target_position_m: np.ndarray
    pre_event_baseline_relative_error: float
    gaze_increment_relative_error: float
    instantaneous_event_activation: float
    event_activation: float
    patient_motor_disturbance_motion_normal_n: np.ndarray
    patient_motor_disturbance_xy_n: np.ndarray


class GazeConditionedMotorCoupling:
    """Map measured-style gaze deviation to a perturbed perceived target.

    The mapping has two evidence-supported effects: a non-negative transient
    target delay and zero-mean, heavy-tailed target uncertainty. It does not
    inject force or alter the robot controller directly.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        config: GazeMotorConfig | None = None,
    ) -> None:
        self.rng = rng
        self.config = config or GazeMotorConfig()
        self._validate_config()
        self._filtered_gaze_error = (
            self.config.gaze_low_reference_relative_error
        )
        self._unit_innovation = np.zeros(2, dtype=np.float64)
        self._seconds_until_refresh = 0.0
        self._event_gaze_history: deque[float] = deque()
        self._event_activation = 0.0
        self._instantaneous_event_activation = 0.0
        self._event_baseline = self.config.gaze_low_reference_relative_error
        self._event_increment = 0.0
        self._seconds_until_event_sample = 0.0
        self._event_seconds_remaining = 0.0
        self._graded_previous_state = "normal"
        self._graded_event_active = False
        self._graded_goal_motion_normal_fraction = np.zeros(2, dtype=np.float64)
        self._graded_offset_motion_normal_fraction = np.zeros(2, dtype=np.float64)

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.mode not in {
            "graded_visual_target_v1",
            "gaze_state_delay_v2",
            "binary_event_delay_v1",
            "event_motor_command_v1",
            "legacy_perceived_target_v1",
        }:
            raise ValueError(f"unknown gaze-motor mode: {cfg.mode}")
        if not (
            0.0
            < cfg.mild_offset_radius_fraction
            < cfg.severe_offset_radius_fraction
            <= cfg.graded_maximum_offset_radius_fraction
        ):
            raise ValueError("graded visual-target offsets must be ordered")
        if (
            cfg.graded_response_half_time_seconds <= 0.0
            or cfg.graded_recovery_half_time_seconds <= 0.0
        ):
            raise ValueError("graded visual-target half-times must be positive")
        if cfg.event_sample_seconds <= 0.0:
            raise ValueError("event_sample_seconds must be positive")
        if cfg.event_baseline_seconds < cfg.event_sample_seconds:
            raise ValueError(
                "event_baseline_seconds must cover at least one event sample"
            )
        if not (
            0.0
            <= cfg.event_onset_increment_relative_error
            < cfg.event_saturation_increment_relative_error
        ):
            raise ValueError("event increment references must be ordered")
        if cfg.event_decay_seconds <= 0.0:
            raise ValueError("event_decay_seconds must be positive")
        if cfg.event_effect_duration_seconds <= 0.0:
            raise ValueError("event_effect_duration_seconds must be positive")
        if cfg.event_reaction_delay_seconds < 0.0:
            raise ValueError("event_reaction_delay_seconds must be non-negative")
        if cfg.motor_disturbance_std_n < 0.0:
            raise ValueError("motor_disturbance_std_n must be non-negative")
        if cfg.motor_motion_scale < 0.0 or cfg.motor_normal_scale < 0.0:
            raise ValueError("motor disturbance scales must be non-negative")
        if not -1.0 < cfg.motor_motion_normal_correlation < 1.0:
            raise ValueError(
                "motor_motion_normal_correlation must lie in (-1, 1)"
            )
        if cfg.gaze_history_seconds <= 0.0:
            raise ValueError("gaze_history_seconds must be positive")
        if not (
            0.0
            <= cfg.gaze_low_reference_relative_error
            < cfg.gaze_saturation_relative_error
        ):
            raise ValueError("gaze references must be finite and ordered")
        if cfg.maximum_extra_delay_seconds < 0.0:
            raise ValueError("maximum_extra_delay_seconds must be non-negative")
        if cfg.student_t_degrees_of_freedom <= 2.0:
            raise ValueError("student_t_degrees_of_freedom must exceed two")
        if cfg.motion_noise_std_radius_fraction < 0.0:
            raise ValueError("motion noise scale must be non-negative")
        if cfg.normal_noise_std_radius_fraction < 0.0:
            raise ValueError("normal noise scale must be non-negative")
        if not -1.0 < cfg.motion_normal_correlation < 1.0:
            raise ValueError("motion-normal correlation must lie in (-1, 1)")
        if cfg.noise_refresh_seconds <= 0.0:
            raise ValueError("noise_refresh_seconds must be positive")
        if cfg.maximum_offset_radius_fraction <= 0.0:
            raise ValueError("maximum_offset_radius_fraction must be positive")

    def reset(self, *, initial_gaze_relative_error: float) -> None:
        initial = float(initial_gaze_relative_error)
        if not np.isfinite(initial) or initial < 0.0:
            raise ValueError("initial gaze error must be finite and non-negative")
        self._filtered_gaze_error = initial
        self._unit_innovation.fill(0.0)
        self._seconds_until_refresh = 0.0
        self._event_gaze_history.clear()
        self._event_activation = 0.0
        self._instantaneous_event_activation = 0.0
        self._event_baseline = initial
        self._event_increment = 0.0
        self._seconds_until_event_sample = 0.0
        self._event_seconds_remaining = 0.0
        self._graded_previous_state = "normal"
        self._graded_event_active = False
        self._graded_goal_motion_normal_fraction.fill(0.0)
        self._graded_offset_motion_normal_fraction.fill(0.0)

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
            raise ValueError("gaze-motor inputs must be finite and physically valid")

        cfg = self.config
        if cfg.mode == "graded_visual_target_v1":
            if gaze_attention_state not in {
                "normal",
                "mild",
                "severe",
                "deviated",
            }:
                raise ValueError(
                    "graded_visual_target_v1 requires a graded gaze state"
                )
            return self._step_graded_visual_target(
                gaze_error=gaze_error,
                target=target,
                velocity=velocity,
                radius=radius,
                dt=dt,
                gaze_attention_state=gaze_attention_state,
                gaze_event_onset=bool(gaze_event_onset),
            )
        if cfg.mode == "gaze_state_delay_v2":
            if gaze_attention_state not in {
                "normal",
                "mild",
                "severe",
                "deviated",
            }:
                raise ValueError(
                    "gaze_state_delay_v2 requires a graded gaze state"
                )
            return self._step_gaze_state_delay(
                gaze_error=gaze_error,
                target=target,
                gaze_attention_state=gaze_attention_state,
                gaze_event_onset=bool(gaze_event_onset),
            )
        if cfg.mode == "binary_event_delay_v1":
            return self._step_binary_event_delay(
                gaze_error=gaze_error,
                target=target,
                dt=dt,
            )
        if cfg.mode == "event_motor_command_v1":
            return self._step_event_motor_command(
                gaze_error=gaze_error,
                target=target,
                velocity=velocity,
                dt=dt,
            )

        history_alpha = 1.0 - np.exp(-dt / cfg.gaze_history_seconds)
        self._filtered_gaze_error += history_alpha * (
            gaze_error - self._filtered_gaze_error
        )
        normalized = (
            self._filtered_gaze_error
            - cfg.gaze_low_reference_relative_error
        ) / (
            cfg.gaze_saturation_relative_error
            - cfg.gaze_low_reference_relative_error
        )
        clipped = float(np.clip(normalized, 0.0, 1.0))
        activation = clipped * clipped * (3.0 - 2.0 * clipped)

        self._seconds_until_refresh -= dt
        if self._seconds_until_refresh <= 0.0:
            self._unit_innovation = self._draw_correlated_student_t()
            self._seconds_until_refresh += cfg.noise_refresh_seconds

        speed = float(np.linalg.norm(velocity))
        motion_unit = (
            velocity / speed
            if speed > 1e-9
            else np.array([1.0, 0.0], dtype=np.float64)
        )
        normal_unit = np.array(
            [-motion_unit[1], motion_unit[0]], dtype=np.float64
        )
        scale = radius * activation * np.array(
            [
                cfg.motion_noise_std_radius_fraction,
                cfg.normal_noise_std_radius_fraction,
            ],
            dtype=np.float64,
        )
        task_offset = scale * self._unit_innovation
        maximum_offset = radius * cfg.maximum_offset_radius_fraction
        offset_norm = float(np.linalg.norm(task_offset))
        if offset_norm > maximum_offset:
            task_offset *= maximum_offset / offset_norm
        offset_xy = (
            task_offset[0] * motion_unit + task_offset[1] * normal_unit
        )
        if not cfg.enabled:
            task_offset = np.zeros(2, dtype=np.float64)
            offset_xy = np.zeros(2, dtype=np.float64)
            applied_activation = 0.0
        else:
            applied_activation = activation
        perceived_target = target + offset_xy
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=float(self._filtered_gaze_error),
            activation=float(applied_activation),
            extra_delay_seconds=float(
                applied_activation * cfg.maximum_extra_delay_seconds
            ),
            target_offset_motion_normal_m=task_offset.copy(),
            target_offset_xy_m=offset_xy.copy(),
            perceived_target_position_m=perceived_target.copy(),
            pre_event_baseline_relative_error=float(self._event_baseline),
            gaze_increment_relative_error=0.0,
            instantaneous_event_activation=0.0,
            event_activation=0.0,
            patient_motor_disturbance_motion_normal_n=np.zeros(
                2, dtype=np.float64
            ),
            patient_motor_disturbance_xy_n=np.zeros(2, dtype=np.float64),
        )

    def _step_graded_visual_target(
        self,
        *,
        gaze_error: float,
        target: np.ndarray,
        velocity: np.ndarray,
        radius: float,
        dt: float,
        gaze_attention_state: str,
        gaze_event_onset: bool,
    ) -> GazeMotorState:
        cfg = self.config
        severity = gaze_attention_state
        if severity == "deviated":
            severity = "severe" if gaze_error >= 1.0 else "mild"
        non_normal = severity != "normal"
        onset = bool(
            non_normal
            and (
                gaze_event_onset
                or self._graded_previous_state == "normal"
            )
        )
        if onset:
            angle = float(self.rng.uniform(-np.pi, np.pi))
            magnitude = self._graded_magnitude(severity)
            self._graded_goal_motion_normal_fraction = magnitude * np.asarray(
                [np.cos(angle), np.sin(angle)],
                dtype=np.float64,
            )
            self._graded_event_active = True
        elif non_normal and self._graded_event_active:
            magnitude = self._graded_magnitude(severity)
            goal_norm = float(np.linalg.norm(
                self._graded_goal_motion_normal_fraction
            ))
            if goal_norm > 1e-12:
                self._graded_goal_motion_normal_fraction *= magnitude / goal_norm

        half_time = (
            cfg.graded_response_half_time_seconds
            if non_normal and self._graded_event_active
            else cfg.graded_recovery_half_time_seconds
        )
        blend = float(1.0 - np.exp(-np.log(2.0) * dt / half_time))
        if non_normal and self._graded_event_active:
            self._graded_offset_motion_normal_fraction += blend * (
                self._graded_goal_motion_normal_fraction
                - self._graded_offset_motion_normal_fraction
            )
        else:
            self._graded_event_active = False
            self._graded_goal_motion_normal_fraction.fill(0.0)
            self._graded_offset_motion_normal_fraction *= 1.0 - blend

        fraction_norm = float(np.linalg.norm(
            self._graded_offset_motion_normal_fraction
        ))
        maximum = cfg.graded_maximum_offset_radius_fraction
        if fraction_norm > maximum:
            self._graded_offset_motion_normal_fraction *= maximum / fraction_norm
            fraction_norm = maximum

        speed = float(np.linalg.norm(velocity))
        motion_unit = (
            velocity / speed
            if speed > 1e-12
            else np.asarray([1.0, 0.0], dtype=np.float64)
        )
        normal_unit = np.asarray([-motion_unit[1], motion_unit[0]], dtype=np.float64)
        task_offset = radius * self._graded_offset_motion_normal_fraction
        offset_xy = task_offset[0] * motion_unit + task_offset[1] * normal_unit
        if not cfg.enabled:
            task_offset = np.zeros(2, dtype=np.float64)
            offset_xy = np.zeros(2, dtype=np.float64)
        goal_norm = float(np.linalg.norm(
            self._graded_goal_motion_normal_fraction
        ))
        activation = (
            float(np.clip(fraction_norm / goal_norm, 0.0, 1.0))
            if goal_norm > 1e-12 and cfg.enabled
            else 0.0
        )
        zero = np.zeros(2, dtype=np.float64)
        self._graded_previous_state = severity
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
            instantaneous_event_activation=float(onset and cfg.enabled),
            event_activation=float(
                cfg.enabled and (self._graded_event_active or fraction_norm > 1e-12)
            ),
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )

    def _graded_magnitude(self, severity: str) -> float:
        if severity == "mild":
            return float(self.config.mild_offset_radius_fraction)
        if severity == "severe":
            return float(self.config.severe_offset_radius_fraction)
        raise ValueError("graded visual response requires mild or severe state")

    def _step_gaze_state_delay(
        self,
        *,
        gaze_error: float,
        target: np.ndarray,
        gaze_attention_state: str,
        gaze_event_onset: bool,
    ) -> GazeMotorState:
        """Apply fixed patient delay throughout an observable gaze-loss state."""

        cfg = self.config
        active = float(gaze_attention_state != "normal" and cfg.enabled)
        onset = float(gaze_event_onset and cfg.enabled)
        zero = np.zeros(2, dtype=np.float64)
        self._event_activation = active
        self._instantaneous_event_activation = onset
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=gaze_error,
            activation=active,
            extra_delay_seconds=cfg.event_reaction_delay_seconds * active,
            target_offset_motion_normal_m=zero.copy(),
            target_offset_xy_m=zero.copy(),
            perceived_target_position_m=target.copy(),
            pre_event_baseline_relative_error=gaze_error,
            gaze_increment_relative_error=0.0,
            instantaneous_event_activation=onset,
            event_activation=active,
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )

    def _step_binary_event_delay(
        self,
        *,
        gaze_error: float,
        target: np.ndarray,
        dt: float,
    ) -> GazeMotorState:
        """Apply one fixed delay state after a data-defined gaze event.

        Event magnitude is intentionally discarded. The synchronized records
        support an event-related lag but not a dose-response relationship.
        """

        cfg = self.config
        self._instantaneous_event_activation = 0.0
        self._seconds_until_event_sample -= dt
        if self._seconds_until_event_sample <= 0.0:
            history_samples = max(
                1,
                int(round(cfg.event_baseline_seconds / cfg.event_sample_seconds)),
            )
            if len(self._event_gaze_history) >= history_samples:
                self._event_baseline = float(np.median(self._event_gaze_history))
                self._event_increment = max(
                    gaze_error - self._event_baseline,
                    0.0,
                )
                is_event = (
                    self._event_seconds_remaining <= 0.0
                    and self._event_increment
                    >= cfg.event_onset_increment_relative_error
                )
                if is_event:
                    self._instantaneous_event_activation = 1.0
                    self._event_seconds_remaining = (
                        cfg.event_effect_duration_seconds
                    )
            else:
                self._event_baseline = gaze_error
                self._event_increment = 0.0
            self._event_gaze_history.append(gaze_error)
            while len(self._event_gaze_history) > history_samples:
                self._event_gaze_history.popleft()
            self._seconds_until_event_sample += cfg.event_sample_seconds

        event_active = self._event_seconds_remaining > 0.0
        applied_activation = float(event_active and cfg.enabled)
        self._event_activation = applied_activation
        self._event_seconds_remaining = max(
            self._event_seconds_remaining - dt,
            0.0,
        )
        zero = np.zeros(2, dtype=np.float64)
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=float(self._event_baseline),
            activation=applied_activation,
            extra_delay_seconds=(
                cfg.event_reaction_delay_seconds * applied_activation
            ),
            target_offset_motion_normal_m=zero.copy(),
            target_offset_xy_m=zero.copy(),
            perceived_target_position_m=target.copy(),
            pre_event_baseline_relative_error=float(self._event_baseline),
            gaze_increment_relative_error=float(self._event_increment),
            instantaneous_event_activation=float(
                self._instantaneous_event_activation if cfg.enabled else 0.0
            ),
            event_activation=applied_activation,
            patient_motor_disturbance_motion_normal_n=zero.copy(),
            patient_motor_disturbance_xy_n=zero.copy(),
        )

    def _step_event_motor_command(
        self,
        *,
        gaze_error: float,
        target: np.ndarray,
        velocity: np.ndarray,
        dt: float,
    ) -> GazeMotorState:
        cfg = self.config
        self._seconds_until_event_sample -= dt
        if self._seconds_until_event_sample <= 0.0:
            history_samples = max(
                1,
                int(round(cfg.event_baseline_seconds / cfg.event_sample_seconds)),
            )
            if len(self._event_gaze_history) >= history_samples:
                self._event_baseline = float(np.median(self._event_gaze_history))
                self._event_increment = max(
                    gaze_error - self._event_baseline,
                    0.0,
                )
                normalized = (
                    self._event_increment
                    - cfg.event_onset_increment_relative_error
                ) / (
                    cfg.event_saturation_increment_relative_error
                    - cfg.event_onset_increment_relative_error
                )
                clipped = float(np.clip(normalized, 0.0, 1.0))
                self._instantaneous_event_activation = (
                    clipped * clipped * (3.0 - 2.0 * clipped)
                )
            else:
                self._event_baseline = gaze_error
                self._event_increment = 0.0
                self._instantaneous_event_activation = 0.0
            decay = cfg.event_sample_seconds / cfg.event_decay_seconds
            self._event_activation = max(
                self._instantaneous_event_activation,
                max(self._event_activation - decay, 0.0),
            )
            self._event_gaze_history.append(gaze_error)
            while len(self._event_gaze_history) > history_samples:
                self._event_gaze_history.popleft()
            self._unit_innovation = self._draw_student_t(
                cfg.motor_motion_normal_correlation
            )
            self._seconds_until_event_sample += cfg.event_sample_seconds

        speed = float(np.linalg.norm(velocity))
        motion_unit = (
            velocity / speed
            if speed > 1e-9
            else np.array([1.0, 0.0], dtype=np.float64)
        )
        normal_unit = np.array([-motion_unit[1], motion_unit[0]], dtype=np.float64)
        applied_activation = self._event_activation if cfg.enabled else 0.0
        task_disturbance = (
            cfg.motor_disturbance_std_n
            * applied_activation
            * np.array(
                [cfg.motor_motion_scale, cfg.motor_normal_scale],
                dtype=np.float64,
            )
            * self._unit_innovation
        )
        disturbance_xy = (
            task_disturbance[0] * motion_unit
            + task_disturbance[1] * normal_unit
        )
        return GazeMotorState(
            input_gaze_relative_error=gaze_error,
            filtered_gaze_relative_error=float(self._event_baseline),
            activation=float(applied_activation),
            extra_delay_seconds=0.0,
            target_offset_motion_normal_m=np.zeros(2, dtype=np.float64),
            target_offset_xy_m=np.zeros(2, dtype=np.float64),
            perceived_target_position_m=target.copy(),
            pre_event_baseline_relative_error=float(self._event_baseline),
            gaze_increment_relative_error=float(self._event_increment),
            instantaneous_event_activation=float(
                self._instantaneous_event_activation if cfg.enabled else 0.0
            ),
            event_activation=float(applied_activation),
            patient_motor_disturbance_motion_normal_n=task_disturbance.copy(),
            patient_motor_disturbance_xy_n=disturbance_xy.copy(),
        )

    def _draw_correlated_student_t(self) -> np.ndarray:
        return self._draw_student_t(self.config.motion_normal_correlation)

    def _draw_student_t(self, correlation: float) -> np.ndarray:
        cfg = self.config
        correlation_root = np.array(
            [
                [1.0, 0.0],
                [correlation, np.sqrt(1.0 - correlation * correlation)],
            ],
            dtype=np.float64,
        )
        normal = correlation_root @ self.rng.normal(0.0, 1.0, size=2)
        chi_square = self.rng.chisquare(cfg.student_t_degrees_of_freedom)
        unit_variance_scale = np.sqrt(
            (cfg.student_t_degrees_of_freedom - 2.0) / chi_square
        )
        return normal * unit_variance_scale
