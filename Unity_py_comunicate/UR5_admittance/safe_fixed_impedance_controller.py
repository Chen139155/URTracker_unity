"""Fail-closed fixed-impedance controller for the gaze experiment."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from . import URBasic
from . import hex


class ControllerSafetyError(RuntimeError):
    """Raised when continued force output can no longer be guaranteed safe."""


def _vector3(values: Any, name: str, *, positive: bool = False) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite values")
    if positive and np.any(result <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    return result


class FixedImpedanceForceMode:
    """Fixed Cartesian impedance with explicit health and shutdown semantics."""

    def __init__(
        self,
        *,
        ur_host: str,
        freq_hz: int,
        initial_target_xy: Any,
        adm_K: Any,
        adm_D: Any,
        adm_M: Any,
        max_wrench: Any,
        max_planar_wrench: float,
        max_force_rate: float,
        selection_vector: list[int],
        wrench_limits: list[float],
        f_type: int,
        bias_calibration_duration: float,
        minimum_bias_samples: int,
        sensor_timeout_s: float,
        robot_state_stale_timeout_s: float,
        derivative_filter_time_constant_s: float,
        startup_pose_samples: int = 10,
        startup_pose_sample_interval_s: float = 0.02,
        ur_factory: Callable[..., Any] | None = None,
        robot_model_factory: Callable[[], Any] | None = None,
        sensor_reader: Callable[..., Any] | None = None,
    ) -> None:
        self.ur_host = str(ur_host)
        self.freq_hz = int(freq_hz)
        self.dt = 1.0 / self.freq_hz
        self.K = _vector3(adm_K, "K", positive=True)
        self.D = _vector3(adm_D, "D", positive=True)
        self.M = _vector3(adm_M, "M", positive=True)
        self.max_wrench = _vector3(max_wrench, "max_wrench")
        self.max_planar_wrench = float(max_planar_wrench)
        self.max_force_rate = float(max_force_rate)
        self.selection_vector = list(selection_vector)
        self.wrench_limits = list(wrench_limits)
        self.f_type = int(f_type)
        self.bias_calibration_duration = float(bias_calibration_duration)
        self.minimum_bias_samples = int(minimum_bias_samples)
        self.sensor_timeout_s = float(sensor_timeout_s)
        self.robot_state_stale_timeout_s = float(robot_state_stale_timeout_s)
        self.derivative_tau = float(derivative_filter_time_constant_s)
        self.startup_pose_samples = int(startup_pose_samples)
        self.startup_pose_sample_interval_s = float(startup_pose_sample_interval_s)

        if self.freq_hz <= 0:
            raise ValueError("freq_hz must be positive")
        if self.max_planar_wrench <= 0.0 or self.max_force_rate <= 0.0:
            raise ValueError("force limits must be positive")
        if self.startup_pose_samples < 1 or self.startup_pose_sample_interval_s < 0.0:
            raise ValueError("startup pose sampling parameters are invalid")
        if len(self.selection_vector) != 6 or any(x not in (0, 1) for x in self.selection_vector):
            raise ValueError("selection_vector must contain six binary values")
        if len(self.wrench_limits) != 6 or any(float(x) <= 0.0 for x in self.wrench_limits):
            raise ValueError("wrench_limits must contain six positive values")

        initial_xy = np.asarray(initial_target_xy, dtype=float)
        if initial_xy.shape != (2,) or not np.all(np.isfinite(initial_xy)):
            raise ValueError("initial_target_xy must contain two finite values")
        self.target_pos = np.array([initial_xy[0], initial_xy[1], 0.0], dtype=float)
        self.target_vel = np.zeros(3, dtype=float)
        self.target_acc = np.zeros(3, dtype=float)
        self.arm_pos = np.zeros(3, dtype=float)
        self.arm_pose = np.zeros(6, dtype=float)
        self.arm_vel = np.zeros(6, dtype=float)
        self.arm_acc = np.zeros(3, dtype=float)
        self.force_raw = np.zeros(3, dtype=float)
        self.last_wrench = np.zeros(3, dtype=float)
        self.bias = np.zeros(3, dtype=float)
        self.sensor_raw = np.zeros(3, dtype=float)
        self.current_robot_timestamp: float | None = None
        self.startup_pose_mean: np.ndarray | None = None
        self.startup_pose_span: np.ndarray | None = None
        self.startup_speed_peak = 0.0
        self.initial_state: dict[str, Any] | None = None

        self.position_error = np.zeros(3, dtype=float)
        self.velocity_error = np.zeros(3, dtype=float)
        self.acceleration_error = np.zeros(3, dtype=float)
        self.wrench_k = np.zeros(3, dtype=float)
        self.wrench_d = np.zeros(3, dtype=float)
        self.wrench_m = np.zeros(3, dtype=float)
        self.raw_wrench = np.zeros(3, dtype=float)
        self.axis_clipped = False
        self.planar_limited = False
        self.rate_limited = False
        self.command_count = 0
        self.command_attempt_count = 0
        self.command_success_count = 0
        self.max_command_norm = 0.0
        self.force_mode_was_entered = False
        self.prepared = False

        self.running = False
        self.failure_message: str | None = None
        self.thread: threading.Thread | None = None
        self.UR = None
        self.robot_model = None
        self.force_remote_active = False
        self.resources_closed = False
        self._shutdown_lock = threading.Lock()
        self._last_robot_timestamp: float | None = None
        self._last_robot_timestamp_change = time.monotonic()
        self._last_state_time: float | None = None
        self._last_target_time: float | None = None

        self._ur_factory = ur_factory or URBasic.UrScriptExt
        self._robot_model_factory = robot_model_factory or URBasic.RobotModel
        self._sensor_reader = sensor_reader or hex.udp_get

    def prepare(self) -> dict[str, Any]:
        """Connect and sample hardware without entering force mode."""
        if self.prepared:
            if self.initial_state is None:
                raise RuntimeError("controller preparation state is unavailable")
            return dict(self.initial_state)
        try:
            self.robot_model = self._robot_model_factory()
            self.UR = self._ur_factory(host=self.ur_host, robotModel=self.robot_model)
            self._wait_for_initial_robot_state(timeout_s=2.0)
            self._calibrate_sensor_bias()

            poses: list[np.ndarray] = []
            speeds: list[float] = []
            for _ in range(self.startup_pose_samples):
                pose, velocity = self._read_robot_state()
                poses.append(pose.copy())
                speeds.append(float(np.linalg.norm(velocity[:3])))
                if self.startup_pose_sample_interval_s > 0.0:
                    time.sleep(self.startup_pose_sample_interval_s)
            pose_array = np.asarray(poses, dtype=float)
            self.startup_pose_mean = np.mean(pose_array, axis=0)
            self.startup_pose_span = np.ptp(pose_array, axis=0)
            self.startup_speed_peak = max(speeds, default=0.0)

            self.initial_state = self._sample_state()
            self.prepared = True
            return dict(self.initial_state)
        except Exception:
            self._safe_shutdown(close_connection=True)
            raise

    def set_initial_target(self, target_xy: Any) -> None:
        if self.running:
            raise RuntimeError("initial target cannot be changed after activation")
        xy = np.asarray(target_xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("initial target must contain two finite values")
        self.target_pos[:2] = xy
        self.target_vel[:] = 0.0
        self.target_acc[:] = 0.0
        self._last_target_time = None

    def _validate_pre_activation(self, state: dict[str, Any]) -> None:
        required = ("pose_x", "pose_y", "linear_x", "linear_y", "force_norm")
        if not all(np.isfinite(float(state[key])) for key in required):
            raise ControllerSafetyError("pre-activation robot state is non-finite")
        if not np.all(np.isfinite(self.target_pos[:2])):
            raise ControllerSafetyError("pre-activation target is non-finite")

    def activate(self, target_q: queue.Queue, state_q: queue.Queue, command_q: queue.Queue) -> None:
        if self.running:
            raise RuntimeError("controller is already running")
        if not self.prepared:
            raise RuntimeError("controller must be prepared before activation")
        try:
            initial_state = self._sample_state()
            self._validate_pre_activation(initial_state)
            self.UR.init_force_remote(task_frame=[0.0] * 6, f_type=self.f_type)
            if not bool(getattr(self.robot_model, "forceRemoteActiveFlag", False)):
                raise ControllerSafetyError("UR force mode did not become active")
            self.force_remote_active = True
            self.force_mode_was_entered = True
            if not self._send_wrench(np.zeros(3, dtype=float)):
                raise ControllerSafetyError("initial zero-wrench command was rejected")
            self._put_latest(state_q, initial_state)
            self.running = True
            self.thread = threading.Thread(
                target=self._control_loop,
                args=(target_q, state_q, command_q),
                daemon=True,
                name="fixed-impedance-force-mode",
            )
            self.thread.start()
        except Exception:
            self._safe_shutdown(close_connection=True)
            raise

    def start(self, target_q: queue.Queue, state_q: queue.Queue, command_q: queue.Queue) -> None:
        self.prepare()
        self.activate(target_q, state_q, command_q)

    def _wait_for_initial_robot_state(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self._read_robot_state()
                return
            except Exception as exc:
                last_error = exc
                time.sleep(0.02)
        raise ControllerSafetyError(f"robot state did not become valid: {last_error}")

    def _read_sensor_packet(self) -> np.ndarray:
        try:
            values = self._sensor_reader(timeout_s=self.sensor_timeout_s)
        except Exception as exc:
            raise ControllerSafetyError(f"force sensor read failed: {exc}") from exc
        packet = np.asarray(values, dtype=float)
        if packet.shape != (6,) or not np.all(np.isfinite(packet)):
            raise ControllerSafetyError("force sensor returned invalid or non-finite data")
        return packet

    def _calibrate_sensor_bias(self) -> None:
        samples: list[np.ndarray] = []
        deadline = time.monotonic() + self.bias_calibration_duration
        while time.monotonic() < deadline:
            samples.append(self._read_sensor_packet()[:3])
            time.sleep(0.005)
        if len(samples) < self.minimum_bias_samples:
            raise ControllerSafetyError(
                f"force sensor calibration produced {len(samples)} samples; "
                f"at least {self.minimum_bias_samples} are required"
            )
        self.bias = -np.mean(np.asarray(samples), axis=0)
        if not np.all(np.isfinite(self.bias)):
            raise ControllerSafetyError("force sensor bias is non-finite")
        print(
            f"[INFO] Force sensor calibrated with {len(samples)} samples: "
            f"bias=({self.bias[0]:.3f}, {self.bias[1]:.3f}) N"
        )

    def _read_robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        try:
            pose = np.asarray(self.UR.get_actual_tcp_pose(wait=False), dtype=float)
            velocity = np.asarray(self.UR.get_actual_tcp_speed(wait=False), dtype=float)
            timestamp = self.robot_model.RobotTimestamp()
        except Exception as exc:
            raise ControllerSafetyError(f"robot state read failed: {exc}") from exc
        if pose.shape != (6,) or velocity.shape != (6,):
            raise ControllerSafetyError("robot pose or velocity has the wrong shape")
        if not np.all(np.isfinite(pose)) or not np.all(np.isfinite(velocity)):
            raise ControllerSafetyError("robot pose or velocity is non-finite")
        if timestamp is None or not np.isfinite(float(timestamp)):
            raise ControllerSafetyError("RTDE timestamp is unavailable")

        timestamp = float(timestamp)
        self.current_robot_timestamp = timestamp
        now = time.monotonic()
        if self._last_robot_timestamp is None or timestamp > self._last_robot_timestamp:
            self._last_robot_timestamp = timestamp
            self._last_robot_timestamp_change = now
        elif now - self._last_robot_timestamp_change > self.robot_state_stale_timeout_s:
            raise ControllerSafetyError(
                f"RTDE state has been stale for {now - self._last_robot_timestamp_change:.3f} s"
            )
        return pose, velocity

    def _sample_state(self) -> dict[str, Any]:
        pose, velocity = self._read_robot_state()
        sensor_raw = self._read_sensor_packet()[:3]
        self.sensor_raw = sensor_raw.copy()
        force = sensor_raw + self.bias
        force[2] = 0.0
        force[np.abs(force) < 0.5] = 0.0

        now = time.monotonic()
        if self._last_state_time is not None:
            sample_dt = max(now - self._last_state_time, 1e-4)
            raw_acc = (velocity[:3] - self.arm_vel[:3]) / sample_dt
            alpha = sample_dt / (self.derivative_tau + sample_dt)
            self.arm_acc += alpha * (raw_acc - self.arm_acc)
        self._last_state_time = now
        self.arm_pose = pose.copy()
        self.arm_pos = pose[:3].copy()
        self.arm_vel = velocity.copy()
        self.force_raw = force.copy()
        return {
            "time": time.time(),
            "Hex_x": float(force[0]), "Hex_y": float(force[1]), "Hex_z": 0.0,
            "force_norm": float(np.linalg.norm(force[:2])),
            "linear_x": float(velocity[0]), "linear_y": float(velocity[1]),
            "linear_z": float(velocity[2]),
            "pose_x": float(pose[0]), "pose_y": float(pose[1]), "pose_z": float(pose[2]),
            "pose_rx": float(pose[3]), "pose_ry": float(pose[4]), "pose_rz": float(pose[5]),
            "robot_state_valid": True,
            "force_sensor_valid": True,
            "controller_error": "",
            "command_fx": 0.0, "command_fy": 0.0, "command_force_norm": 0.0,
            "robot_timestamp": float(self.current_robot_timestamp),
            "sensor_raw_fx": float(sensor_raw[0]), "sensor_raw_fy": float(sensor_raw[1]),
            "sensor_raw_fz": float(sensor_raw[2]),
            "sensor_bias_fx": float(self.bias[0]), "sensor_bias_fy": float(self.bias[1]),
            "sensor_bias_fz": float(self.bias[2]),
            "linear_acc_x": float(self.arm_acc[0]), "linear_acc_y": float(self.arm_acc[1]),
            "linear_acc_z": float(self.arm_acc[2]),
            **self._control_fields(),
        }

    def _update_target(self, target_xy: Any) -> None:
        xy = np.asarray(target_xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ControllerSafetyError("target contains invalid coordinates")
        now = time.monotonic()
        new_target = self.target_pos.copy()
        new_target[:2] = xy
        if self._last_target_time is not None:
            target_dt = max(now - self._last_target_time, 1e-4)
            raw_vel = (new_target - self.target_pos) / target_dt
            raw_acc = (raw_vel - self.target_vel) / target_dt
            alpha = target_dt / (self.derivative_tau + target_dt)
            self.target_vel += alpha * (raw_vel - self.target_vel)
            self.target_acc += alpha * (raw_acc - self.target_acc)
        self.target_pos = new_target
        self._last_target_time = now

    def _compute_wrench(self) -> np.ndarray:
        self.position_error = self.target_pos - self.arm_pos
        self.velocity_error = self.target_vel - self.arm_vel[:3]
        self.acceleration_error = self.target_acc - self.arm_acc
        self.wrench_k = self.K * self.position_error
        self.wrench_d = np.zeros(3, dtype=float)
        self.wrench_m = np.zeros(3, dtype=float)
        wrench = self.wrench_k.copy()
        wrench[2] = 0.0
        if not np.all(np.isfinite(wrench)):
            raise ControllerSafetyError("computed wrench is non-finite")

        self.raw_wrench = wrench.copy()
        clipped = np.clip(wrench, -np.abs(self.max_wrench), np.abs(self.max_wrench))
        self.axis_clipped = not np.allclose(clipped, wrench)
        wrench = clipped
        planar_norm = float(np.linalg.norm(wrench[:2]))
        self.planar_limited = planar_norm > self.max_planar_wrench
        if planar_norm > self.max_planar_wrench:
            wrench[:2] *= self.max_planar_wrench / planar_norm

        max_step = self.max_force_rate * self.dt
        delta = wrench - self.last_wrench
        delta_norm = float(np.linalg.norm(delta[:2]))
        self.rate_limited = delta_norm > max_step
        if delta_norm > max_step:
            delta[:2] *= max_step / delta_norm
        wrench = self.last_wrench + delta
        self.last_wrench = wrench.copy()
        return wrench

    def _control_fields(self) -> dict[str, Any]:
        return {
            "control_position_error_x": float(self.position_error[0]),
            "control_position_error_y": float(self.position_error[1]),
            "control_velocity_error_x": float(self.velocity_error[0]),
            "control_velocity_error_y": float(self.velocity_error[1]),
            "control_acceleration_error_x": float(self.acceleration_error[0]),
            "control_acceleration_error_y": float(self.acceleration_error[1]),
            "wrench_k_x": float(self.wrench_k[0]), "wrench_k_y": float(self.wrench_k[1]),
            "wrench_d_x": float(self.wrench_d[0]), "wrench_d_y": float(self.wrench_d[1]),
            "wrench_m_x": float(self.wrench_m[0]), "wrench_m_y": float(self.wrench_m[1]),
            "raw_command_fx": float(self.raw_wrench[0]), "raw_command_fy": float(self.raw_wrench[1]),
            "command_axis_clipped": bool(self.axis_clipped),
            "command_planar_limited": bool(self.planar_limited),
            "command_rate_limited": bool(self.rate_limited),
        }

    def _send_wrench(self, wrench_xyz: np.ndarray) -> bool:
        self.command_attempt_count += 1
        if self.UR is None:
            return False
        full = [float(wrench_xyz[0]), float(wrench_xyz[1]), 0.0, 0.0, 0.0, 0.0]
        try:
            accepted = bool(self.UR.set_force_remote(
                task_frame=[0.0] * 6,
                selection_vector=self.selection_vector,
                wrench=full,
                limits=self.wrench_limits,
                f_type=self.f_type,
            ))
            if accepted:
                self.command_success_count += 1
                self.max_command_norm = max(
                    self.max_command_norm,
                    float(np.linalg.norm(np.asarray(wrench_xyz, dtype=float)[:2])),
                )
            return accepted
        except Exception:
            return False

    @staticmethod
    def _drain_latest(source: queue.Queue) -> Any | None:
        latest = None
        while True:
            try:
                latest = source.get_nowait()
            except queue.Empty:
                return latest

    @staticmethod
    def _put_latest(target: queue.Queue, value: Any) -> None:
        while True:
            try:
                target.put_nowait(value)
                return
            except queue.Full:
                try:
                    target.get_nowait()
                except queue.Empty:
                    return

    def _control_loop(self, target_q: queue.Queue, state_q: queue.Queue, command_q: queue.Queue) -> None:
        next_tick = time.perf_counter()
        try:
            while self.running:
                command = self._drain_latest(command_q)
                if command in ("quit", "stop"):
                    self.running = False
                    break
                target = self._drain_latest(target_q)
                if target is not None:
                    self._update_target(target)

                state = self._sample_state()
                wrench = self._compute_wrench()
                if not self._send_wrench(wrench):
                    raise ControllerSafetyError("force-mode command was rejected")
                state["command_fx"] = float(wrench[0])
                state["command_fy"] = float(wrench[1])
                state["command_force_norm"] = float(np.linalg.norm(wrench[:2]))
                state.update(self._control_fields())
                self.command_count += 1
                self.max_command_norm = max(self.max_command_norm, state["command_force_norm"])
                self._put_latest(state_q, state)

                next_tick += self.dt
                remaining = next_tick - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(remaining)
                else:
                    next_tick = time.perf_counter()
        except Exception as exc:
            self.failure_message = f"{type(exc).__name__}: {exc}"
            print(f"[CRITICAL] Controller stopped: {self.failure_message}")
        finally:
            self.running = False
            self._safe_shutdown(close_connection=False)

    def raise_if_failed(self) -> None:
        if self.failure_message:
            raise ControllerSafetyError(self.failure_message)
        if self.thread is not None and not self.thread.is_alive() and self.running:
            raise ControllerSafetyError("controller thread stopped unexpectedly")

    def _safe_shutdown(self, *, close_connection: bool) -> None:
        with self._shutdown_lock:
            if self.UR is not None and self.force_remote_active:
                self._send_wrench(np.zeros(3, dtype=float))
                try:
                    self.UR.stopl(a=1.0, wait=False)
                except Exception as exc:
                    print(f"[WARNING] stopl during shutdown failed: {exc}")
                try:
                    self.UR.end_force_mode(wait=False)
                except Exception as exc:
                    print(f"[WARNING] end_force_mode during shutdown failed: {exc}")
                try:
                    self.robot_model.forceRemoteActiveFlag = False
                except Exception:
                    pass
                self.force_remote_active = False
            if close_connection and self.UR is not None and not self.resources_closed:
                try:
                    self.UR.close()
                except Exception as exc:
                    print(f"[WARNING] robot connection close failed: {exc}")
                finally:
                    self.resources_closed = True

    def stop(self) -> None:
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self._safe_shutdown(close_connection=True)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "prepared": self.prepared,
            "force_mode_entered": self.force_mode_was_entered,
            "startup_pose_mean": self.startup_pose_mean.tolist() if self.startup_pose_mean is not None else None,
            "startup_pose_span": self.startup_pose_span.tolist() if self.startup_pose_span is not None else None,
            "startup_speed_peak_m_per_s": self.startup_speed_peak,
            "sensor_bias_N": self.bias.tolist(),
            "command_count": self.command_count,
            "command_attempt_count": self.command_attempt_count,
            "command_success_count": self.command_success_count,
            "max_command_planar_force_N": self.max_command_norm,
            "failure_message": self.failure_message,
            "initial_state": dict(self.initial_state) if self.initial_state is not None else None,
        }
