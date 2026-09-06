"""Paper-facing real-robot trace derivation and artifact writing for 0811.

This module only records and derives measurements.  It does not select an
action, change an impedance command, or communicate with the robot.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "1.2-validity-gated-gaze-paper-trace-0815"
TRACKING_TOLERANCE_M = 0.020


def _vector2(value: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite two-dimensional vector")
    return vector


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


@dataclass(frozen=True)
class RealRobotPaperSample:
    unix_time_s: float
    monotonic_time_s: float
    target_xy_m: np.ndarray
    endpoint_xy_m: np.ndarray
    endpoint_velocity_xy_mps: np.ndarray
    interaction_force_xy_n: np.ndarray
    robot_command_force_xy_n: np.ndarray

    def __post_init__(self) -> None:
        for name in ("unix_time_s", "monotonic_time_s"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        for name in (
            "target_xy_m",
            "endpoint_xy_m",
            "endpoint_velocity_xy_mps",
            "interaction_force_xy_n",
            "robot_command_force_xy_n",
        ):
            object.__setattr__(self, name, _vector2(getattr(self, name), name))


class RealRobotPaperTrace0811:
    """Derive time-aligned AAN measurements and signed cumulative integrals."""

    def __init__(self, task_center_xy_m: Sequence[float]) -> None:
        self.task_center_xy_m = _vector2(task_center_xy_m, "task_center_xy_m")
        self.reset()

    def reset(self) -> None:
        self.sample_index = 0
        self.previous_monotonic_s: float | None = None
        self.previous_target: np.ndarray | None = None
        self.previous_target_velocity = np.zeros(2, dtype=np.float64)
        self.previous_endpoint_velocity = np.zeros(2, dtype=np.float64)
        self.previous_endpoint_acceleration = np.zeros(2, dtype=np.float64)
        self.previous_error_norm: float | None = None
        self.previous_task_normal: np.ndarray | None = None
        self.previous_task_tangent: np.ndarray | None = None
        self.cumulative = {
            "interaction_normal_positive_impulse_n_s": 0.0,
            "interaction_normal_negative_impulse_n_s": 0.0,
            "interaction_tangent_positive_impulse_n_s": 0.0,
            "interaction_tangent_negative_impulse_n_s": 0.0,
            "interaction_motion_positive_impulse_n_s": 0.0,
            "interaction_motion_negative_impulse_n_s": 0.0,
            "robot_normal_positive_impulse_n_s": 0.0,
            "robot_normal_negative_impulse_n_s": 0.0,
            "robot_tangent_positive_impulse_n_s": 0.0,
            "robot_tangent_negative_impulse_n_s": 0.0,
            "robot_motion_positive_impulse_n_s": 0.0,
            "robot_motion_negative_impulse_n_s": 0.0,
            "interaction_vector_impulse_x_n_s": 0.0,
            "interaction_vector_impulse_y_n_s": 0.0,
            "robot_vector_impulse_x_n_s": 0.0,
            "robot_vector_impulse_y_n_s": 0.0,
            "interaction_positive_work_j": 0.0,
            "interaction_negative_work_j": 0.0,
            "robot_positive_work_j": 0.0,
            "robot_negative_work_j": 0.0,
            "normalized_auc20_s": 0.0,
        }

    @staticmethod
    def _signed_parts(value: float) -> tuple[float, float]:
        return max(value, 0.0), max(-value, 0.0)

    def derive(self, sample: RealRobotPaperSample) -> dict[str, Any]:
        now = float(sample.monotonic_time_s)
        if self.previous_monotonic_s is None:
            dt = 0.0
            timing_valid = False
        else:
            dt = now - self.previous_monotonic_s
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("paper trace monotonic timestamps must strictly increase")
            timing_valid = True

        if timing_valid:
            assert self.previous_target is not None
            target_velocity = (sample.target_xy_m - self.previous_target) / dt
            target_acceleration = (
                target_velocity - self.previous_target_velocity
            ) / dt
            endpoint_acceleration = (
                sample.endpoint_velocity_xy_mps - self.previous_endpoint_velocity
            ) / dt
            endpoint_jerk = (
                endpoint_acceleration - self.previous_endpoint_acceleration
            ) / dt
        else:
            target_velocity = np.zeros(2, dtype=np.float64)
            target_acceleration = np.zeros(2, dtype=np.float64)
            endpoint_acceleration = np.zeros(2, dtype=np.float64)
            endpoint_jerk = np.zeros(2, dtype=np.float64)

        error = sample.target_xy_m - sample.endpoint_xy_m
        error_norm = float(np.linalg.norm(error))
        if error_norm > 1e-9:
            task_normal = error / error_norm
            self.previous_task_normal = task_normal.copy()
        elif self.previous_task_normal is not None:
            task_normal = self.previous_task_normal.copy()
        else:
            task_normal = np.asarray([1.0, 0.0], dtype=np.float64)

        tangent = np.asarray([-task_normal[1], task_normal[0]], dtype=np.float64)
        target_speed = float(np.linalg.norm(target_velocity))
        if target_speed > 1e-8:
            if float(np.dot(tangent, target_velocity)) < 0.0:
                tangent *= -1.0
            self.previous_task_tangent = tangent.copy()
            motion = target_velocity / target_speed
            tangent_aligned = True
        elif self.previous_task_tangent is not None:
            tangent = self.previous_task_tangent.copy()
            motion = tangent.copy()
            tangent_aligned = False
        else:
            motion = tangent.copy()
            tangent_aligned = False

        trajectory_radial = sample.target_xy_m - self.task_center_xy_m
        trajectory_radius = float(np.linalg.norm(trajectory_radial))
        if trajectory_radius > 1e-9:
            trajectory_radial /= trajectory_radius
        else:
            trajectory_radial = task_normal.copy()
        trajectory_tangent = np.asarray(
            [-trajectory_radial[1], trajectory_radial[0]], dtype=np.float64
        )
        if float(np.dot(trajectory_tangent, motion)) < 0.0:
            trajectory_tangent *= -1.0

        error_rate = (
            (error_norm - self.previous_error_norm) / dt
            if timing_valid and self.previous_error_norm is not None
            else 0.0
        )

        def projections(force: np.ndarray) -> tuple[float, float, float]:
            return (
                float(np.dot(force, task_normal)),
                float(np.dot(force, tangent)),
                float(np.dot(force, motion)),
            )

        interaction_n, interaction_t, interaction_motion = projections(
            sample.interaction_force_xy_n
        )
        robot_n, robot_t, robot_motion = projections(sample.robot_command_force_xy_n)
        interaction_positive_motion = max(interaction_motion, 0.0)
        robot_positive_motion = max(robot_motion, 0.0)
        positive_motion_support = interaction_positive_motion + robot_positive_motion
        interaction_share = (
            interaction_positive_motion / positive_motion_support
            if positive_motion_support > 1e-12
            else math.nan
        )
        interaction_power = float(
            np.dot(sample.interaction_force_xy_n, sample.endpoint_velocity_xy_mps)
        )
        robot_power = float(
            np.dot(sample.robot_command_force_xy_n, sample.endpoint_velocity_xy_mps)
        )

        increments: dict[str, float] = {}
        for prefix, value in (
            ("interaction_normal", interaction_n),
            ("interaction_tangent", interaction_t),
            ("interaction_motion", interaction_motion),
            ("robot_normal", robot_n),
            ("robot_tangent", robot_t),
            ("robot_motion", robot_motion),
        ):
            positive, negative = self._signed_parts(value)
            for direction, amount in (("positive", positive), ("negative", negative)):
                key = f"{prefix}_{direction}_impulse_n_s"
                increment = amount * dt
                self.cumulative[key] += increment
                increments[f"{prefix}_{direction}_impulse_increment_n_s"] = increment

        self.cumulative["interaction_vector_impulse_x_n_s"] += (
            float(sample.interaction_force_xy_n[0]) * dt
        )
        self.cumulative["interaction_vector_impulse_y_n_s"] += (
            float(sample.interaction_force_xy_n[1]) * dt
        )
        self.cumulative["robot_vector_impulse_x_n_s"] += (
            float(sample.robot_command_force_xy_n[0]) * dt
        )
        self.cumulative["robot_vector_impulse_y_n_s"] += (
            float(sample.robot_command_force_xy_n[1]) * dt
        )

        for prefix, power in (("interaction", interaction_power), ("robot", robot_power)):
            positive, negative = self._signed_parts(power)
            positive_increment = positive * dt
            negative_increment = negative * dt
            self.cumulative[f"{prefix}_positive_work_j"] += positive_increment
            self.cumulative[f"{prefix}_negative_work_j"] += negative_increment
            increments[f"{prefix}_positive_work_increment_j"] = positive_increment
            increments[f"{prefix}_negative_work_increment_j"] = negative_increment

        excess_normalized = max(error_norm - TRACKING_TOLERANCE_M, 0.0) / (
            TRACKING_TOLERANCE_M
        )
        auc_increment = excess_normalized * dt
        self.cumulative["normalized_auc20_s"] += auc_increment
        cumulative_positive_motion_support = (
            self.cumulative["interaction_motion_positive_impulse_n_s"]
            + self.cumulative["robot_motion_positive_impulse_n_s"]
        )
        cumulative_interaction_share = (
            self.cumulative["interaction_motion_positive_impulse_n_s"]
            / cumulative_positive_motion_support
            if cumulative_positive_motion_support > 1e-12
            else math.nan
        )

        row = {
            "paper_schema_version": SCHEMA_VERSION,
            "paper_sample_index": self.sample_index,
            "python_unix_time_s": float(sample.unix_time_s),
            "python_monotonic_time_s": now,
            "paper_sample_dt_s": dt,
            "paper_timing_valid": timing_valid,
            "target_robot_x_m": float(sample.target_xy_m[0]),
            "target_robot_y_m": float(sample.target_xy_m[1]),
            "target_velocity_x_mps": float(target_velocity[0]),
            "target_velocity_y_mps": float(target_velocity[1]),
            "target_acceleration_x_mps2": float(target_acceleration[0]),
            "target_acceleration_y_mps2": float(target_acceleration[1]),
            "target_speed_mps": target_speed,
            "endpoint_robot_x_m": float(sample.endpoint_xy_m[0]),
            "endpoint_robot_y_m": float(sample.endpoint_xy_m[1]),
            "endpoint_velocity_x_mps": float(sample.endpoint_velocity_xy_mps[0]),
            "endpoint_velocity_y_mps": float(sample.endpoint_velocity_xy_mps[1]),
            "endpoint_acceleration_x_mps2": float(endpoint_acceleration[0]),
            "endpoint_acceleration_y_mps2": float(endpoint_acceleration[1]),
            "endpoint_speed_mps": float(np.linalg.norm(sample.endpoint_velocity_xy_mps)),
            "endpoint_acceleration_norm_mps2": float(np.linalg.norm(endpoint_acceleration)),
            "endpoint_jerk_x_mps3": float(endpoint_jerk[0]),
            "endpoint_jerk_y_mps3": float(endpoint_jerk[1]),
            "endpoint_jerk_norm_mps3": float(np.linalg.norm(endpoint_jerk)),
            "tracking_error_x_m": float(error[0]),
            "tracking_error_y_m": float(error[1]),
            "tracking_error_m": error_norm,
            "tracking_error_rate_mps": float(error_rate),
            "tracking_within_20mm": bool(error_norm <= TRACKING_TOLERANCE_M),
            "normalized_excess_error_above_20mm": float(excess_normalized),
            "normalized_auc20_increment_s": float(auc_increment),
            "task_normal_unit_x": float(task_normal[0]),
            "task_normal_unit_y": float(task_normal[1]),
            "task_tangent_unit_x": float(tangent[0]),
            "task_tangent_unit_y": float(tangent[1]),
            "target_motion_unit_x": float(motion[0]),
            "target_motion_unit_y": float(motion[1]),
            "task_tangent_aligned_from_current_motion": tangent_aligned,
            "trajectory_radial_unit_x": float(trajectory_radial[0]),
            "trajectory_radial_unit_y": float(trajectory_radial[1]),
            "trajectory_phase_rad": float(math.atan2(trajectory_radial[1], trajectory_radial[0])),
            "trajectory_tangent_unit_x": float(trajectory_tangent[0]),
            "trajectory_tangent_unit_y": float(trajectory_tangent[1]),
            "tracking_error_trajectory_radial_m": float(np.dot(error, trajectory_radial)),
            "tracking_error_trajectory_tangent_m": float(np.dot(error, trajectory_tangent)),
            "interaction_force_normal_n": interaction_n,
            "interaction_force_tangent_n": interaction_t,
            "interaction_force_motion_n": interaction_motion,
            "interaction_force_norm_n": float(np.linalg.norm(sample.interaction_force_xy_n)),
            "interaction_force_angle_rad": float(math.atan2(sample.interaction_force_xy_n[1], sample.interaction_force_xy_n[0])),
            "robot_command_force_normal_n": robot_n,
            "robot_command_force_tangent_n": robot_t,
            "robot_command_force_motion_n": robot_motion,
            "robot_command_force_norm_n": float(np.linalg.norm(sample.robot_command_force_xy_n)),
            "robot_command_force_angle_rad": float(math.atan2(sample.robot_command_force_xy_n[1], sample.robot_command_force_xy_n[0])),
            "interaction_share_of_positive_motion_support": interaction_share,
            "cumulative_interaction_share_of_positive_motion_support": cumulative_interaction_share,
            "interaction_raw_power_w": interaction_power,
            "interaction_positive_power_w": max(interaction_power, 0.0),
            "interaction_negative_power_w": max(-interaction_power, 0.0),
            "robot_command_raw_power_w": robot_power,
            "robot_command_positive_power_w": max(robot_power, 0.0),
            "robot_command_negative_power_w": max(-robot_power, 0.0),
            **increments,
            **{f"cumulative_{key}": value for key, value in self.cumulative.items()},
        }

        self.sample_index += 1
        self.previous_monotonic_s = now
        self.previous_target = sample.target_xy_m.copy()
        self.previous_target_velocity = target_velocity.copy()
        self.previous_endpoint_velocity = sample.endpoint_velocity_xy_mps.copy()
        self.previous_endpoint_acceleration = endpoint_acceleration.copy()
        self.previous_error_norm = error_norm
        return row


FIELD_DICTIONARY = {
    "record_key": {"unit": "identifier", "definition": "planned participant--visit--task--condition--trial key shared by all attempts and artifact types"},
    "participant_id": {"unit": "identifier", "definition": "anonymous participant or engineering-operator identifier"},
    "participant_initials": {"unit": "local identifier", "definition": "operator-entered initials retained for local run reconciliation; not a paper participant label"},
    "task_id": {"unit": "identifier", "definition": "frozen task identifier within the participant visit"},
    "trial_number": {"unit": "index", "definition": "trial number within the declared task and controller condition"},
    "attempt_number": {"unit": "index", "definition": "monotonic attempt number for one planned record key"},
    "supersedes_attempt_number": {"unit": "index", "definition": "previous highest attempt for the same planned record key, if one exists"},
    "repeat_reason": {"unit": "category/text", "definition": "reason a planned trial was repeated"},
    "run_purpose": {"unit": "category", "definition": "commissioning, formal, or explicit command-line execution purpose"},
    "analysis_selection_policy": {"unit": "category", "definition": "default rule selecting the latest complete non-excluded attempt"},
    "analysis_selection_override": {"unit": "category", "definition": "explicit exclusion from automatic analysis selection; empty means no override"},
    "paper_sample_dt_s": {"unit": "s", "definition": "elapsed Python monotonic time since previous recorded physical sample"},
    "tracking_error_m": {"unit": "m", "definition": "Euclidean target minus endpoint error in robot task plane"},
    "task_normal_unit_x/y": {"unit": "1", "definition": "unit direction from endpoint to current target"},
    "task_tangent_unit_x/y": {"unit": "1", "definition": "orthogonal task direction signed to agree with target motion when observable"},
    "interaction_force_normal/tangent/motion_n": {"unit": "N", "definition": "signed projection of measured interaction force; participant-contribution proxy only"},
    "robot_command_force_normal/tangent/motion_n": {"unit": "N", "definition": "signed projection of the robot command force"},
    "interaction_raw_power_w": {"unit": "W", "definition": "measured interaction force dot endpoint velocity; sign requires bench verification"},
    "robot_command_raw_power_w": {"unit": "W", "definition": "robot command force dot endpoint velocity"},
    "gaze_sample_valid": {"unit": "boolean", "definition": "at least one Tobii gaze point is SDK-valid and finite for this recorded sample"},
    "gaze_valid_eye_count": {"unit": "count", "definition": "number of SDK-valid finite eye gaze points used in fusion"},
    "gaze_target_relative_error": {"unit": "task radii", "definition": "target-relative gaze error when gaze_sample_valid is true; otherwise missing"},
    "gaze_policy_relative_error": {"unit": "task radii", "definition": "valid gaze error supplied to A, or exact normal reference zero when gaze is invalid"},
    "cumulative_*_impulse_n_s": {"unit": "N s", "definition": "time integral using the recorded monotonic sample interval"},
    "cumulative_*_work_j": {"unit": "J", "definition": "time integral of positive or negative mechanical power"},
    "joint_*_actual_position_rad": {"unit": "rad", "definition": "actual joint position from the same atomic RTDE packet"},
    "joint_*_actual_velocity_rad_s": {"unit": "rad/s", "definition": "actual joint speed from the same atomic RTDE packet"},
    "joint_*_actual_current_a": {"unit": "A", "definition": "measured joint motor current; it is not joint torque"},
    "joint_*_target_current_a": {"unit": "A", "definition": "controller target joint current"},
    "joint_*_target_moment_nm": {"unit": "N m", "definition": "controller target joint moment; it is not measured joint torque"},
    "joint_*_actual_current_as_torque_nm": {"unit": "N m", "definition": "controller-converted current-as-torque, recorded only when the controller exposes the version-dependent RTDE field"},
    "controller_tcp_wrench_*": {"unit": "N or N m", "definition": "UR controller-estimated TCP wrench; retained separately from the external six-axis sensor"},
}


MEASUREMENT_COVERAGE = [
    {"domain": "time", "measurement": "Python Unix/monotonic time, robot time, Unity receipt time, Tobii device/system/receipt time and ages", "status": "recorded_when_source_available"},
    {"domain": "task", "measurement": "target/endpoint position, velocity, acceleration, error vector/norm/rate, trajectory radial/tangent error", "status": "recorded_or_derived"},
    {"domain": "force", "measurement": "raw six-axis sensor sample, compensated/filtered force, command force and impedance component forces", "status": "recorded_when_inner_source_available"},
    {"domain": "aan", "measurement": "signed task projections, positive/negative/vector impulses, power and positive/negative work", "status": "recorded_or_derived"},
    {"domain": "policy", "measurement": "raw/normalized observation, order, recurrent history/mask, actor/recovery path, critic values and inference latency", "status": "recorded_for_A_B"},
    {"domain": "gaze", "measurement": "per-eye raw point/validity/pupil validity, fused point, target error, timestamps and age", "status": "recorded_when_Tobii_available"},
    {"domain": "events", "measurement": "Unity non-target messages, stage changes, outer decisions, protection and technical status", "status": "recorded_when_emitted"},
    {"domain": "human", "measurement": "EMG, voluntary muscle force and fatigue physiology", "status": "not_available_not_fabricated"},
    {"domain": "robot", "measurement": "joint target/actual position and speed, target/actual/control current, target moment, controller TCP wrench and controller/safety state", "status": "recorded_from_one_atomic_background_rtde_snapshot_when_robot_available"},
    {"domain": "robot", "measurement": "measured actual joint torque", "status": "version_gated_not_fabricated; actual_current_as_torque recorded only when supported"},
]


def _write_csv(path: Path, rows: list[Mapping[str, Any]], fieldnames: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_value(row.get(key)) for key in fieldnames})


class _IncrementalCsvWriter0811:
    """Flush each row and periodically fsync without stalling the control trace."""

    def __init__(self, path: Path, fallback_fields: Sequence[str]) -> None:
        self.path = path.resolve()
        self.fallback_fields = list(fallback_fields)
        self.fieldnames: list[str] | None = None
        self.handle = None
        self.writer: csv.DictWriter | None = None
        self.row_count = 0
        self.last_fsync_monotonic_s = 0.0
        self.fsync_interval_s = 0.25

    def append(self, row: Mapping[str, Any]) -> None:
        if self.handle is None:
            self.fieldnames = list(row)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = self.path.open("x", encoding="utf-8", newline="")
            self.writer = csv.DictWriter(
                self.handle,
                fieldnames=self.fieldnames,
                extrasaction="raise",
            )
            self.writer.writeheader()
            self._sync(force=True)
        assert self.fieldnames is not None and self.writer is not None
        unexpected = set(row).difference(self.fieldnames)
        if unexpected:
            raise ValueError(
                f"incremental trace {self.path.name} received undeclared fields: "
                + ", ".join(sorted(unexpected))
            )
        self.writer.writerow(
            {key: _json_value(row.get(key)) for key in self.fieldnames}
        )
        self.row_count += 1
        self._sync()

    def _sync(self, *, force: bool = False) -> None:
        assert self.handle is not None
        self.handle.flush()
        now = time.monotonic()
        if force or now - self.last_fsync_monotonic_s >= self.fsync_interval_s:
            os.fsync(self.handle.fileno())
            self.last_fsync_monotonic_s = now

    def close(self) -> None:
        if self.handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fallback_fields)
                writer.writeheader()
                handle.flush()
                os.fsync(handle.fileno())
            self.fieldnames = list(self.fallback_fields)
            return
        self._sync(force=True)
        self.handle.close()
        self.handle = None


class IncrementalPaperRecorder0811:
    """Crash-resilient raw physical, decision and event trace recorder."""

    def __init__(
        self,
        *,
        primary_path: str | Path,
        record_context: Mapping[str, Any],
        started_at: str,
    ) -> None:
        self.primary_path = Path(primary_path).resolve()
        base = self.primary_path.with_suffix("")
        self.physical_path = Path(f"{base}_physical_trace.csv")
        self.decision_path = Path(f"{base}_decision_trace.csv")
        self.event_path = Path(f"{base}_events.csv")
        self.status_path = Path(f"{base}_run_status.json")
        self.record_context = dict(record_context)
        self.started_at = started_at
        reserved_paths = (
            self.primary_path,
            self.physical_path,
            self.decision_path,
            self.event_path,
            self.status_path,
        )
        conflicts = [str(path) for path in reserved_paths if path.exists()]
        if conflicts:
            raise FileExistsError(
                "refusing to overwrite existing run artifacts: " + ", ".join(conflicts)
            )
        self.physical = _IncrementalCsvWriter0811(
            self.physical_path, ["paper_sample_index"]
        )
        self.decision = _IncrementalCsvWriter0811(
            self.decision_path,
            ["paper_sample_index", "outer_decision_index", "outer_condition"],
        )
        self.events = _IncrementalCsvWriter0811(
            self.event_path,
            [
                "event_unix_time_s",
                "event_monotonic_time_s",
                "event_type",
                "event_detail_json",
                *self.record_context,
            ],
        )
        self.closed = False
        self._write_status("incomplete", "collection_started")

    @property
    def trace_paths(self) -> dict[str, str]:
        return {
            "physical_trace": str(self.physical_path),
            "decision_trace": str(self.decision_path),
            "events": str(self.event_path),
        }

    def append_physical(self, row: Mapping[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("incremental paper recorder is closed")
        self.physical.append(row)
        if row.get("outer_decision_emitted"):
            self.decision.append(row)

    def append_event(self, row: Mapping[str, Any]) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("incremental paper recorder is closed")
        complete_row = dict(row)
        for key, value in self.record_context.items():
            complete_row.setdefault(key, value)
        self.events.append(complete_row)
        return complete_row

    def close(self) -> None:
        if self.closed:
            return
        self.physical.close()
        self.decision.close()
        self.events.close()
        self.closed = True
        self._write_status("incomplete", "collection_closed_pending_finalization")

    def mark_finalized(self, *, complete: bool, reason: str | None) -> None:
        self.close()
        self._write_status(
            "complete" if complete else "incomplete",
            reason or "unspecified_stop",
            finalized=True,
        )

    def mark_finalization_failed(self, reason: str) -> None:
        try:
            self.close()
        finally:
            self._write_status("incomplete", reason, finalized=False)

    def _write_status(
        self,
        status: str,
        reason: str,
        *,
        finalized: bool = False,
    ) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "reason": reason,
            "finalized": finalized,
            "started_at": self.started_at,
            "updated_at": __import__("datetime").datetime.now().isoformat(),
            "primary_path": str(self.primary_path),
            **self.trace_paths,
            "physical_rows_persisted": self.physical.row_count,
            "decision_rows_persisted": self.decision.row_count,
            "event_rows_persisted": self.events.row_count,
            "record_context": self.record_context,
        }
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(f"{self.status_path}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.status_path)


class IncrementalPhysicalRows0811(list):
    """List-compatible physical-row buffer that persists before returning."""

    def __init__(self, recorder: IncrementalPaperRecorder0811) -> None:
        super().__init__()
        self.recorder = recorder

    def append(self, row: Mapping[str, Any]) -> None:
        self.recorder.append_physical(row)
        super().append(row)


class IncrementalEventRows0811(list):
    """List-compatible event buffer that adds run keys and persists immediately."""

    def __init__(self, recorder: IncrementalPaperRecorder0811) -> None:
        super().__init__()
        self.recorder = recorder

    def append(self, row: Mapping[str, Any]) -> None:
        complete_row = self.recorder.append_event(row)
        super().append(complete_row)


def _summary_block(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    error = np.asarray([float(row["tracking_error_m"]) for row in rows], dtype=float)
    dt = np.asarray([float(row["paper_sample_dt_s"]) for row in rows], dtype=float)
    qualified = error <= TRACKING_TOLERANCE_M
    longest = 0.0
    current = 0.0
    for is_excess, interval in zip(~qualified, dt):
        current = current + interval if is_excess else 0.0
        longest = max(longest, current)
    duration = float(np.sum(dt))
    interaction_motion_impulse = float(
        sum(float(row["interaction_motion_positive_impulse_increment_n_s"]) for row in rows)
    )
    robot_motion_impulse = float(
        sum(float(row["robot_motion_positive_impulse_increment_n_s"]) for row in rows)
    )
    total_motion_support_impulse = interaction_motion_impulse + robot_motion_impulse
    return {
        "status": "complete_descriptive_summary",
        "sample_count": len(rows),
        "duration_s": duration,
        "tracking_error_median_m": float(np.median(error)),
        "tracking_error_p90_m": float(np.quantile(error, 0.90)),
        "tracking_error_max_m": float(np.max(error)),
        "qualified_fraction_20mm": float(np.mean(qualified)),
        "E50_m": float(np.median(error)),
        "E90_m": float(np.quantile(error, 0.90)),
        "Q20": float(np.mean(qualified)),
        "normalized_auc20_s": float(
            sum(float(row["normalized_auc20_increment_s"]) for row in rows)
        ),
        "longest_continuous_excess_20mm_s": longest,
        "robot_target_support_impulse_n_s": float(
            sum(float(row["robot_normal_positive_impulse_increment_n_s"]) for row in rows)
        ),
        "participant_interaction_motion_proxy_impulse_n_s": float(
            interaction_motion_impulse
        ),
        "robot_motion_support_impulse_n_s": robot_motion_impulse,
        "participant_share_of_positive_motion_support": (
            interaction_motion_impulse / total_motion_support_impulse
            if total_motion_support_impulse > 1e-12 else None
        ),
        "robot_positive_work_j": float(
            sum(float(row["robot_positive_work_increment_j"]) for row in rows)
        ),
        "interaction_positive_work_proxy_j": float(
            sum(float(row["interaction_positive_work_increment_j"]) for row in rows)
        ),
        "interpretation_boundary": "interaction quantities are interface proxies, not patient active-force ground truth",
    }


def _summary(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"sample_count": 0, "status": "empty", "trials": []}
    summary = _summary_block(rows)
    for key in (
        "record_key",
        "participant_id",
        "visit_number",
        "task_id",
        "outer_condition",
        "trial_number",
    ):
        if key in rows[0]:
            summary[key] = rows[0].get(key)
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row.get("paper_trial_index", 0)), []).append(row)
    summary["trial_count"] = len(grouped)
    summary["trials"] = []
    for index, trial_rows in sorted(grouped.items()):
        trial_summary = {"paper_trial_index": index, **_summary_block(trial_rows)}
        for key in (
            "record_key",
            "participant_id",
            "visit_number",
            "task_id",
            "outer_condition",
            "trial_number",
        ):
            if key in trial_rows[0]:
                trial_summary[key] = trial_rows[0].get(key)
        summary["trials"].append(trial_summary)
    summary["longest_continuous_excess_20mm_s"] = max(
        trial["longest_continuous_excess_20mm_s"] for trial in summary["trials"]
    )
    return summary


def write_paper_sidecars(
    *,
    primary_path: str | Path,
    rows: list[Mapping[str, Any]],
    decision_rows: list[Mapping[str, Any]],
    event_rows: list[Mapping[str, Any]],
    manifest_path: str | Path | None,
    existing_trace_paths: Mapping[str, str | Path] | None = None,
    extra_artifact_paths: Sequence[str | Path] | None = None,
) -> dict[str, str]:
    """Write immutable CSV/JSON sidecars and a SHA-256 inventory."""

    primary = Path(primary_path).resolve()
    base = primary.with_suffix("")
    if existing_trace_paths is None:
        physical_path = Path(f"{base}_physical_trace.csv")
        decision_path = Path(f"{base}_decision_trace.csv")
        event_path = Path(f"{base}_events.csv")
    else:
        physical_path = Path(existing_trace_paths["physical_trace"]).resolve()
        decision_path = Path(existing_trace_paths["decision_trace"]).resolve()
        event_path = Path(existing_trace_paths["events"]).resolve()
    summary_path = Path(f"{base}_trial_summary.json")
    schema_path = Path(f"{base}_schema.json")
    inventory_path = Path(f"{base}_inventory.json")

    physical_fields = list(dict.fromkeys(key for row in rows for key in row))
    decision_fields = list(
        dict.fromkeys(key for row in decision_rows for key in row)
    ) or ["paper_sample_index", "outer_decision_index", "outer_condition"]
    event_fields = list(dict.fromkeys(key for row in event_rows for key in row)) or [
        "event_unix_time_s",
        "event_monotonic_time_s",
        "event_type",
        "event_detail_json",
    ]
    if existing_trace_paths is None:
        _write_csv(physical_path, rows, physical_fields)
        _write_csv(decision_path, decision_rows, decision_fields)
        _write_csv(event_path, event_rows, event_fields)
    else:
        expected_counts = {
            physical_path: len(rows),
            decision_path: len(decision_rows),
            event_path: len(event_rows),
        }
        for path, expected_count in expected_counts.items():
            if not path.is_file():
                raise FileNotFoundError(f"incremental trace is missing: {path}")
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                actual_fields = reader.fieldnames or []
                actual_count = sum(1 for _ in reader)
            if actual_count != expected_count:
                raise ValueError(
                    f"incremental trace row mismatch for {path.name}: "
                    f"persisted={actual_count}, memory={expected_count}"
                )
            expected_fields = {
                physical_path: physical_fields,
                decision_path: decision_fields,
                event_path: event_fields,
            }[path]
            if actual_fields != expected_fields:
                raise ValueError(
                    f"incremental trace schema mismatch for {path.name}"
                )
    summary_path.write_text(
        json.dumps(_summary(rows), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    schema_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "field_dictionary": FIELD_DICTIONARY,
                "measurement_coverage": MEASUREMENT_COVERAGE,
                "physical_columns": physical_fields,
                "decision_columns": decision_fields,
                "event_columns": event_fields,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    files = [primary, physical_path, decision_path, event_path, summary_path, schema_path]
    if manifest_path is not None and Path(manifest_path).is_file():
        files.append(Path(manifest_path).resolve())
    for extra_path in extra_artifact_paths or ():
        resolved = Path(extra_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"extra paper artifact is missing: {resolved}")
        files.append(resolved)
    inventory = {
        "schema_version": SCHEMA_VERSION,
        "files": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                **(
                    {
                        "data_rows": max(
                            sum(1 for _ in path.open("r", encoding="utf-8")) - 1,
                            0,
                        )
                    }
                    if path.suffix == ".csv"
                    else {}
                ),
            }
            for path in files
        ],
        "inventory_self": {
            "path": str(inventory_path),
            "sha256": None,
            "reason": "self-hash omitted to avoid a circular artifact",
        },
    }
    inventory_path.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "physical_trace": str(physical_path),
        "decision_trace": str(decision_path),
        "events": str(event_path),
        "trial_summary": str(summary_path),
        "schema": str(schema_path),
        "inventory": str(inventory_path),
    }
