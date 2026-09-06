#!/usr/bin/env python3
# coding: utf-8
__author__ = ["Chen Chen", "Huang Yihang"]
__date__ = '2026/08/11'
__version__ = '0811'
"""
Admittance control using UR force_mode (External Control + RTDE)
- Requires URBasic (https://github.com/DavidUrz/URBasic) available and working
- Requires hex.udp_get() to return force sensor reading [fx, fy, fz, tx, ty, tz]

Modified for rehabilitation robot with on-demand assistance strategy

0811 version: preserve the existing inner-loop mechanics and expose the
executed command and current K/D/M values for a separate V10 outer loop.
"""

import sys
import os
import time
import math
import threading
import numpy as np
import logging
import queue
# ensure URBasic package is importable; adapt path if needed
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

import URBasic
import URBasic.robotModel
import URBasic.urScriptExt

# user-specific force sensor reader (your existing module)
import hex  # keep using your hex.udp_get() - must return array-like [fx,fy,fz,tx,ty,tz]

logger = logging.getLogger(__name__)


RTDE_PAPER_RECORDING_CONFIG_0811 = os.path.join(
    current_dir,
    "URBasic",
    "rtdeConfigurationPaperRecording0811.xml",
)

RTDE_RECORDING_FIELDS_0811 = (
    "timestamp",
    "target_q",
    "target_qd",
    "target_current",
    "target_moment",
    "actual_q",
    "actual_qd",
    "actual_current",
    "actual_current_as_torque",
    "joint_control_output",
    "actual_TCP_pose",
    "actual_TCP_speed",
    "actual_TCP_force",
    "actual_execution_time",
    "robot_mode",
    "safety_mode",
    "speed_scaling",
    "target_speed_fraction",
    "actual_robot_current",
    "runtime_state",
    "robot_status_bits",
    "safety_status_bits",
)

RTDE_REQUIRED_RECORDING_FIELDS_0811 = (
    "timestamp",
    "target_q",
    "target_qd",
    "target_current",
    "target_moment",
    "actual_q",
    "actual_qd",
    "actual_current",
    "joint_control_output",
    "actual_TCP_pose",
    "actual_TCP_speed",
    "actual_TCP_force",
)

RTDE_VECTOR_RECORDING_LAYOUT_0811 = {
    "target_q": ("target_position_rad", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "target_qd": ("target_velocity_rad_s", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "target_current": ("target_current_a", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "target_moment": ("target_moment_nm", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "actual_q": ("actual_position_rad", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "actual_qd": ("actual_velocity_rad_s", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "actual_current": ("actual_current_a", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "actual_current_as_torque": ("actual_current_as_torque_nm", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
    "joint_control_output": ("control_output_current_a", ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")),
}


def _finite_rtde_vector(snapshot, field_name, length=6):
    value = snapshot.get(field_name)
    if value is None:
        return None
    vector = np.asarray(value, dtype=float)
    if vector.shape != (length,) or not np.all(np.isfinite(vector)):
        return None
    return vector


def validate_rtde_recording_snapshot_0811(snapshot):
    """Validate the standard, controller-independent fields in the 0811 recipe."""
    missing = []
    for field_name in RTDE_REQUIRED_RECORDING_FIELDS_0811:
        if field_name == "timestamp":
            value = snapshot.get(field_name)
            if value is None or not np.isfinite(float(value)):
                missing.append(field_name)
        elif _finite_rtde_vector(snapshot, field_name) is None:
            missing.append(field_name)
    if missing:
        raise RuntimeError(
            "RTDE paper-recording snapshot is missing finite required fields: "
            + ", ".join(missing)
        )
    return True


def rtde_snapshot_to_record_fields_0811(snapshot, *, valid, error=""):
    """Flatten one atomic RTDE snapshot without inventing unavailable torque."""
    controller_version = snapshot.get("_rtde_controller_version")
    fields = {
        "rtde_sample_valid": bool(valid),
        "rtde_sample_error": str(error),
        "rtde_timestamp_s": snapshot.get("timestamp"),
        "rtde_package_counter": snapshot.get("_rtde_package_counter"),
        "rtde_protocol_version": snapshot.get("_rtde_protocol_version"),
        "rtde_configuration_filename": snapshot.get("_rtde_configuration_filename"),
        "rtde_controller_version": (
            ".".join(str(part) for part in controller_version)
            if controller_version is not None
            else None
        ),
        "actual_joint_torque_status": (
            "controller_converted_current_available"
            if _finite_rtde_vector(snapshot, "actual_current_as_torque") is not None
            else "not_available_not_fabricated"
        ),
    }
    if controller_version is not None:
        labels = ("major", "minor", "bugfix", "build")
        for label, value in zip(labels, controller_version):
            fields[f"rtde_controller_version_{label}"] = int(value)
    else:
        for label in ("major", "minor", "bugfix", "build"):
            fields[f"rtde_controller_version_{label}"] = None

    for source_name, (quantity, joint_names) in RTDE_VECTOR_RECORDING_LAYOUT_0811.items():
        vector = _finite_rtde_vector(snapshot, source_name)
        for index, joint_name in enumerate(joint_names):
            fields[f"joint_{joint_name}_{quantity}"] = (
                float(vector[index]) if vector is not None else None
            )

    tcp_force = _finite_rtde_vector(snapshot, "actual_TCP_force")
    for index, name in enumerate(("fx_n", "fy_n", "fz_n", "tx_nm", "ty_nm", "tz_nm")):
        fields[f"controller_tcp_wrench_{name}"] = (
            float(tcp_force[index]) if tcp_force is not None else None
        )

    for source_name, output_name in (
        ("actual_execution_time", "rtde_actual_execution_time_s"),
        ("robot_mode", "rtde_robot_mode"),
        ("safety_mode", "rtde_safety_mode"),
        ("speed_scaling", "rtde_speed_scaling"),
        ("target_speed_fraction", "rtde_target_speed_fraction"),
        ("actual_robot_current", "rtde_actual_robot_current_a"),
        ("runtime_state", "rtde_runtime_state"),
        ("robot_status_bits", "rtde_robot_status_bits"),
        ("safety_status_bits", "rtde_safety_status_bits"),
    ):
        value = snapshot.get(source_name)
        fields[output_name] = value.item() if isinstance(value, np.generic) else value
    return fields


class PassiveStationaryRecorder0811:
    """Read RTDE and the external force sensor without sending robot commands."""

    def __init__(
        self,
        ur_host='10.168.2.209',
        freq_hz=50,
        desired_pose=None,
        adm_M=np.array([100.0, 100.0, 100.0]),
        adm_D=np.array([225.0, 225.0, 225.0]),
        adm_K=np.array([600.0, 600.0, 600.0]),
        bias_calibration_duration=3.0,
        rtde_conf_filename=None,
    ):
        self.ur_host = ur_host
        self.freq_hz = int(freq_hz)
        self.dt = 1.0 / self.freq_hz
        self.desired_pose = np.asarray(desired_pose, dtype=float)
        self.M = np.asarray(adm_M, dtype=float)
        self.D = np.asarray(adm_D, dtype=float)
        self.K = np.asarray(adm_K, dtype=float)
        self.rtde_conf_filename = os.path.abspath(
            rtde_conf_filename or RTDE_PAPER_RECORDING_CONFIG_0811
        )
        self.running = False
        self.thread = None
        self.telemetry_drop_count = 0
        self.bias_calibration_duration = float(bias_calibration_duration)
        self.bias_x = 0.0
        self.bias_y = 0.0
        self.calibration_sample_count = 0

        self.robotModel = URBasic.robotModel.RobotModel()
        self.robotModel.ipAddress = self.ur_host
        self.RTDE = URBasic.rtde.RTDE(
            self.robotModel,
            conf_filename=self.rtde_conf_filename,
        )
        self._calibrate_sensor_bias()

    def _calibrate_sensor_bias(self):
        samples_x = []
        samples_y = []
        started = time.perf_counter()
        logger.info(
            "[PassiveStationaryRecorder0811] Starting unloaded force bias calibration (%.1f s)",
            self.bias_calibration_duration,
        )
        while time.perf_counter() - started < self.bias_calibration_duration:
            raw = np.asarray(hex.udp_get(), dtype=float)
            if raw.shape == (6,) and np.all(np.isfinite(raw)):
                samples_x.append(float(raw[0]))
                samples_y.append(float(raw[1]))
            time.sleep(0.005)
        if not samples_x:
            raise RuntimeError("Passive stationary force-bias calibration produced no valid samples")
        self.bias_x = -float(np.mean(samples_x))
        self.bias_y = -float(np.mean(samples_y))
        self.calibration_sample_count = len(samples_x)
        logger.info(
            "[PassiveStationaryRecorder0811] Bias complete: x=%.3f N y=%.3f N samples=%d",
            self.bias_x,
            self.bias_y,
            self.calibration_sample_count,
        )

    def _sample(self, loop_index, loop_started_s, previous_loop_started_s):
        snapshot = self.RTDE.getDataSnapshot(RTDE_RECORDING_FIELDS_0811)
        validate_rtde_recording_snapshot_0811(snapshot)
        captured_s = time.perf_counter()
        pose = _finite_rtde_vector(snapshot, "actual_TCP_pose")
        velocity = _finite_rtde_vector(snapshot, "actual_TCP_speed")

        raw_force = np.asarray(hex.udp_get(), dtype=float)
        if raw_force.shape != (6,) or not np.all(np.isfinite(raw_force)):
            raise RuntimeError("Force sensor did not return a finite six-axis sample")
        compensated = raw_force[:3].copy()
        compensated[0] += self.bias_x
        compensated[1] += self.bias_y
        compensated[2] = 0.0
        compensated[np.abs(compensated) < 0.5] = 0.0

        period_s = (
            0.0 if previous_loop_started_s is None
            else loop_started_s - previous_loop_started_s
        )
        data = {
            'time': time.time(),
            'robot_unix_time_s': time.time(),
            'robot_monotonic_time_s': captured_s,
            'robot_loop_elapsed_s': 0.0,
            'robot_loop_index': int(loop_index),
            'robot_loop_target_dt_s': self.dt,
            'robot_loop_period_s': period_s,
            'robot_loop_jitter_s': period_s - self.dt if previous_loop_started_s is not None else 0.0,
            'robot_loop_schedule_lateness_s': 0.0,
            'robot_loop_missed_deadline': bool(period_s > 2.0 * self.dt),
            'command_send_started_monotonic_s': None,
            'command_send_completed_monotonic_s': None,
            'command_send_duration_s': 0.0,
            'command_send_ok': None,
            'robot_telemetry_drop_count': int(self.telemetry_drop_count),
            'param_update_received_monotonic_s': None,
            'param_update_enqueued_monotonic_s': None,
            'param_update_queue_latency_s': None,
            'param_update_outer_decision_index': None,
            'param_update_source': None,
            'Hex_x': float(compensated[0]),
            'Hex_y': float(compensated[1]),
            'Hex_z': 0.0,
            'force_norm': float(np.linalg.norm(compensated[:2])),
            'force_sensor_raw_fx_n': float(raw_force[0]),
            'force_sensor_raw_fy_n': float(raw_force[1]),
            'force_sensor_raw_fz_n': float(raw_force[2]),
            'force_sensor_raw_tx_nm': float(raw_force[3]),
            'force_sensor_raw_ty_nm': float(raw_force[4]),
            'force_sensor_raw_tz_nm': float(raw_force[5]),
            'force_sensor_compensated_fx_n': float(compensated[0]),
            'force_sensor_compensated_fy_n': float(compensated[1]),
            'force_sensor_compensated_fz_n': 0.0,
            'force_sensor_filtered_fx_n': float(compensated[0]),
            'force_sensor_filtered_fy_n': float(compensated[1]),
            'force_sensor_filtered_fz_n': 0.0,
            'force_sensor_bias_x_n': self.bias_x,
            'force_sensor_bias_y_n': self.bias_y,
            'force_sensor_bias_sample_count': self.calibration_sample_count,
            'force_sensor_valid': True,
            'force_sensor_error': '',
            'linear_x': float(velocity[0]),
            'linear_y': float(velocity[1]),
            'linear_z': float(velocity[2]),
            'angular_x': float(velocity[3]),
            'angular_y': float(velocity[4]),
            'angular_z': float(velocity[5]),
            'pose_x': float(pose[0]),
            'pose_y': float(pose[1]),
            'pose_z': float(pose[2]),
            'pose_rx': float(pose[3]),
            'pose_ry': float(pose[4]),
            'pose_rz': float(pose[5]),
            'command_fx': 0.0,
            'command_fy': 0.0,
            'command_fz': 0.0,
            'command_force_norm': 0.0,
            'K_0': float(self.K[0]),
            'K_1': float(self.K[1]),
            'K_2': float(self.K[2]),
            'D_0': float(self.D[0]),
            'D_1': float(self.D[1]),
            'D_2': float(self.D[2]),
            'M_0': float(self.M[0]),
            'M_1': float(self.M[1]),
            'M_2': float(self.M[2]),
            'passive_stationary_no_robot_command': True,
        }
        for prefix in ('position_force', 'damping_force', 'inertia_force',
                       'pre_limit_force', 'after_axis_limit_force'):
            for axis in ('x', 'y', 'z'):
                data[f'{prefix}_{axis}_n'] = 0.0
        data.update(rtde_snapshot_to_record_fields_0811(snapshot, valid=True))
        data['rtde_snapshot_captured_monotonic_s'] = captured_s
        data['rtde_snapshot_age_at_robot_publish_s'] = time.perf_counter() - captured_s
        return data

    def _record_loop(self, data_r2g_q):
        self.running = True
        next_tick = time.perf_counter()
        previous_loop_started_s = None
        loop_index = 0
        while self.running:
            loop_started_s = time.perf_counter()
            try:
                data = self._sample(loop_index, loop_started_s, previous_loop_started_s)
                try:
                    data_r2g_q.put(data, block=True, timeout=0.01)
                except queue.Full:
                    self.telemetry_drop_count += 1
                    try:
                        data_r2g_q.get_nowait()
                        data_r2g_q.put_nowait(data)
                    except queue.Empty:
                        pass
                loop_index += 1
                previous_loop_started_s = loop_started_s
            except Exception as exc:
                logger.error("Passive stationary sample failed: %s", exc)
            next_tick += self.dt
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)

    def start(self, data_g2r_q, data_r2g_q, command_q):
        del data_g2r_q, command_q
        self.thread = threading.Thread(
            target=self._record_loop,
            args=(data_r2g_q,),
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.RTDE.close()


class KalmanFilter:
    """
    A simple Kalman Filter implementation for 1D or multi-dimensional systems.
    """
    def __init__(self, initial_state, initial_uncertainty, process_noise, measurement_noise):
        self.state = np.array(initial_state, dtype=float)  # Initial state estimate
        self.uncertainty = np.array(initial_uncertainty, dtype=float)  # Initial uncertainty (covariance)
        self.process_noise = np.array(process_noise, dtype=float)  # Process noise covariance
        self.measurement_noise = np.array(measurement_noise, dtype=float)  # Measurement noise covariance
        
    def predict(self, dt=1.0, control_input=None):
        """
        Prediction step of the Kalman filter
        For simplicity, assume constant velocity model in this example
        """
        # State transition matrix (constant velocity model)
        # [x, vx] => [x+vx*dt, vx]
        n_dim = len(self.state) // 2
        F = np.eye(len(self.state))
        for i in range(n_dim):
            F[i, i+n_dim] = dt
            
        # Predict new state
        self.state = F @ self.state
        if control_input is not None:
            B = np.zeros((len(self.state), len(control_input)))
            for i in range(n_dim):
                B[i, i] = 0.5 * dt**2
                B[i+n_dim, i] = dt
            self.state += B @ np.array(control_input)
            
        # Predict new uncertainty
        self.uncertainty = F @ self.uncertainty @ F.T + self.process_noise
        
    def update(self, measurement):
        """
        Update step of the Kalman filter
        """
        # Measurement matrix (only positions are measured)
        n_dim_state = len(self.state)  # Total state dimensions
        n_dim_measure = len(measurement)  # Measurement dimensions
        
        # Create measurement matrix H
        H = np.zeros((n_dim_measure, n_dim_state))
        # Map state dimensions to measurement dimensions (assume first n_dim_measure/2 state positions map to measurements)
        for i in range(min(n_dim_measure, n_dim_state // 2)):
            H[i, i] = 1
            
        # Innovation (residual)
        innovation = np.array(measurement) - H @ self.state
        innovation_cov = H @ self.uncertainty @ H.T + self.measurement_noise
        
        try:
            # Kalman gain
            kalman_gain = self.uncertainty @ H.T @ np.linalg.inv(innovation_cov)
        except np.linalg.LinAlgError:
            # If matrix is singular, use pseudo-inverse
            kalman_gain = self.uncertainty @ H.T @ np.linalg.pinv(innovation_cov)
        
        # Update state and uncertainty
        self.state = self.state + kalman_gain @ innovation
        self.uncertainty = (np.eye(len(self.state)) - kalman_gain @ H) @ self.uncertainty

class AdmittanceForceMode:
    START_POSE_RESET_ACCELERATION_MPS2 = 0.1
    START_POSE_RESET_SPEED_MPS = 0.05
    START_POSE_TRANSLATION_TOLERANCE_M = 0.001
    START_POSE_ROTATION_VECTOR_TOLERANCE_RAD = 0.01

    def __init__(self, 
                 ur_host='10.168.2.209',
                 freq_hz=50,
                 desired_pose=None,
                 # Safety parameters for rehabilitation robot
                 adm_M=np.array([250.0, 250.0, 250.0]),      # Larger mass for smooth motion
                 adm_D=np.array([80.0, 80.0, 80.0]),      # Appropriate damping
                 adm_K=np.array([40.0, 40.0, 40.0]),         # Lower stiffness
                 force_gain_pos=np.array([10.0, 10.0, 0.0]),  # Base position gain
                 force_gain_vel=np.array([2.0, 2.0, 0.0]),    # Base velocity gain
                 max_wrench=np.array([15.0, 15.0, 0.0]),     # Safe maximum force limit
                 selection_vector=[1, 1, 0, 0, 0, 0],
                 wrench_limits=[0.1, 0.1, 0.05, 0.1, 0.1, 0.1],
                 f_type=2,
                 bias_calibration_duration=3.0,
                 circle_center=None,
                 circle_radius=0.08,  # 8cm radius as required
                 circle_frequency=0.1,
                 rtde_conf_filename=None):   # Lower frequency for safe motion
        # UR connection parameters
        self.ur_host = ur_host
        self.freq_hz = freq_hz
        self.dt = 1.0 / freq_hz  # target loop time (s)
        self.rtde_conf_filename = os.path.abspath(
            rtde_conf_filename or RTDE_PAPER_RECORDING_CONFIG_0811
        )
        if not os.path.isfile(self.rtde_conf_filename):
            raise FileNotFoundError(
                f"RTDE recording configuration does not exist: {self.rtde_conf_filename}"
            )
        if desired_pose is None:
            desired_pose = np.array([0.625, -0.05, 0.400, 0.0, math.pi, 0.0])
        self.desired_pose = np.array(desired_pose, dtype=float)
        self.max_vel = 0.2  # Lower max velocity for safety
        self.max_acc = 0.2  # Lower max acceleration for safety

        # State variables initialization
        self.arm_pose = np.zeros(6, dtype=float)
        self.arm_pos = np.zeros(3, dtype=float)
        self.arm_vel = np.zeros(6, dtype=float)
        self.adm_x_e = np.zeros(3, dtype=float)
        self.adm_v = np.zeros(3, dtype=float)

        self.target_vel = np.zeros(3, dtype = float)  # 目标速度估计
        self.target_acc = np.zeros(3, dtype = float)  # 目标加速度估计
        self.arm_acc = np.zeros(3, dtype = float) # 末端加速度估计
        self.last_target_pos = np.zeros(3,dtype = float)
        self.last_target_vel = np.zeros(3,dtype = float)
        self.last_arm_vel = np.zeros(3, dtype = float)

        # Force sensor variables
        self.force_raw = np.zeros(3, dtype=float)
        self.force_filt = np.zeros(3, dtype=float)
        self.force_sensor_raw_6d = np.zeros(6, dtype=float)
        self.force_sensor_valid = False
        self.force_sensor_error = "not_yet_sampled"
        self.rtde_snapshot = {}
        self.rtde_snapshot_valid = False
        self.rtde_snapshot_error = "not_yet_sampled"
        self.rtde_snapshot_captured_monotonic_s = None
        self.last_wrench_diagnostics = {}
        self.telemetry_drop_count = 0
        self.last_param_update_received_monotonic_s = None
        self.last_param_update_enqueued_monotonic_s = None
        self.last_param_update_decision_index = None
        self.last_param_update_source = None
        self.force_alpha = 0.7
        self.force_threshold = 1.5

        # Flags and locks
        self.running = False
        self.lock = threading.Lock()
        self._force_mode_end_lock = threading.Lock()
        self._force_mode_ended = False
        self._shutdown_error = None
        self._resources_closed = False

        # Initialize Kalman filters BEFORE using them
        # This is the critical fix to resolve the AttributeError
        logger.info("[AdmittanceForceMode] Initializing Kalman filters...")
        initial_state_tcp = np.zeros(6)
        initial_uncertainty_tcp = np.eye(6) * 0.15
        process_noise_tcp = np.eye(6) * 0.01
        measurement_noise_tcp = np.eye(3) * 0.05
        
        self.tcp_kalman_filter = KalmanFilter(
            initial_state=initial_state_tcp,
            initial_uncertainty=initial_uncertainty_tcp,
            process_noise=process_noise_tcp,
            measurement_noise=measurement_noise_tcp
        )
        
        initial_state_force = np.zeros(3)
        initial_uncertainty_force = np.eye(3) * 0.15
        process_noise_force = np.eye(3) * 0.01
        measurement_noise_force = np.eye(3) * 0.05
        
        self.force_kalman_filter = KalmanFilter(
            initial_state=initial_state_force,
            initial_uncertainty=initial_uncertainty_force,
            process_noise=process_noise_force,
            measurement_noise=measurement_noise_force
        )

        # High-level admittance parameters
        self.M = np.array(adm_M, dtype=float)
        self.D = np.array(adm_D, dtype=float)
        self.K = np.array(adm_K, dtype=float)
        # self.Fk = np.array(force_gain_pos, dtype=float)
        # self.Fd = np.array(force_gain_vel, dtype=float)
        self.max_wrench = np.array(max_wrench, dtype=float)

        # Force mode parameters
        self.selection_vector = list(selection_vector)
        self.wrench_limits = list(wrench_limits)
        self.f_type = int(f_type)

        # UR connection objects
        self.robotModel = URBasic.robotModel.RobotModel()
        self.UR = URBasic.urScriptExt.UrScriptExt(
            host=self.ur_host,
            robotModel=self.robotModel,
            conf_filename=self.rtde_conf_filename,
        )

        # 检查机器人连接状态
        try:
            # 尝试获取机器人状态，验证连接
            self.UR.get_actual_tcp_pose()
            print("[INFO] Robot connection established successfully")
        except Exception as e:
            print(f"[CRITICAL] Failed to establish robot connection: {e}")
            # 可以选择抛出异常或继续运行
            # raise RuntimeError(f"Failed to connect to robot at {self.ur_host}") from e

        try:
            self.UR.reset_error()
            print("[INFO] Robot errors reset successfully")
        except Exception as e:
            print(f"[WARNING] Failed to reset robot errors: {e}")

        try:
            self.start_pose_reset = self._reset_to_task_start_pose()
        except Exception:
            logger.exception("Automatic task-start-pose reset failed")
            try:
                self.UR.close()
            except Exception:
                logger.exception("Failed to close UR connection after reset failure")
            raise

        # Check robot state before initializing force mode
        try:
            robot_state = self.get_state()
            print(f"[DEBUG] Robot state before force mode init: {robot_state}")
        except Exception as e:
            print(f"[DEBUG] Failed to get robot state: {e}")

        # Initialize robot-side force_mode program with enhanced error handling
        logger.info("[AdmittanceForceMode] Initializing force mode...")
        try:
            self.UR.init_force_remote(task_frame=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], f_type=self.f_type)
            self._force_mode_ended = False
            print("[INFO] Force mode initialized successfully")
        except Exception as e:
            print(f"[ERROR] Failed to initialize force mode: {e}")
            print("[DEBUG] Checking if robot is in correct state for force mode...")
            # Try to get more detailed error information
            try:
                program_running = self.UR.get_program_running()
                print(f"[DEBUG] Program running: {program_running}")
            except Exception as ex:
                print(f"[DEBUG] Failed to check program state: {ex}")

        # Initialize robot-side force_mode program
        # logger.info("[AdmittanceForceMode] Initializing force mode...")
        # self.UR.init_force_remote(task_frame=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], f_type=self.f_type)

        # Now we can safely call get_state() since filters are initialized
        self.get_state()

        # Bias calibration
        self.bias_calibration_duration = bias_calibration_duration
        self.bias_x = 0.0
        self.bias_y = 0.0
        self.is_bias_calibrated = False
        self.calibration_samples = []
        self._calibrate_sensor_bias()

        self.circle_center = self.desired_pose[:3].copy()
        logger.info(f"[CRITICAL] Circle center set to reset pose: {self.circle_center}")
        
        # Use provided center if available
        if circle_center is not None:
            self.circle_center = circle_center
            logger.info(f"[CRITICAL] Using provided circle center: {self.circle_center}")
        
        self.circle_radius = circle_radius
        self.circle_frequency = circle_frequency
        logger.info(f"[CRITICAL] Circle parameters: radius={circle_radius}m, frequency={circle_frequency}Hz")

        # Initialize robot to standstill
        logger.info("[AdmittanceForceMode] Setting initial zero wrench...")
        self.send_force_mode_command(wrench=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                     selection_vector=self.selection_vector,
                                     limits=self.wrench_limits,
                                     task_frame=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                     f_type=self.f_type)

        # Additional state variables
        self.trajectory_mode = "circle"
        self.start_time = None
        self.last_force_time = 0
        self.in_admittance_mode = False
        self.current_angle = 0.0  # For debugging, track current angle


    def _reset_to_task_start_pose(self):
        target = np.asarray(self.desired_pose, dtype=float)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise RuntimeError("task start pose must contain six finite values")

        before = np.asarray(self.UR.get_actual_tcp_pose(), dtype=float)
        if before.shape != (6,) or not np.all(np.isfinite(before)):
            raise RuntimeError("robot returned an invalid TCP pose before automatic reset")

        logger.info(
            "Automatically resetting robot to approved task start pose with movel: %s",
            target.tolist(),
        )
        self.UR.movel(
            pose=target.tolist(),
            a=self.START_POSE_RESET_ACCELERATION_MPS2,
            v=self.START_POSE_RESET_SPEED_MPS,
            wait=True,
        )
        after = np.asarray(self.UR.get_actual_tcp_pose(), dtype=float)
        if after.shape != (6,) or not np.all(np.isfinite(after)):
            raise RuntimeError("robot returned an invalid TCP pose after automatic reset")

        translation_error_m = float(np.linalg.norm(after[:3] - target[:3]))
        rotation_vector_error_rad = float(np.linalg.norm(after[3:] - target[3:]))
        if translation_error_m > self.START_POSE_TRANSLATION_TOLERANCE_M:
            raise RuntimeError(
                "automatic start-pose reset translation error "
                f"{translation_error_m * 1000.0:.3f} mm exceeds 1.000 mm"
            )
        if rotation_vector_error_rad > self.START_POSE_ROTATION_VECTOR_TOLERANCE_RAD:
            raise RuntimeError(
                "automatic start-pose reset rotation-vector error "
                f"{rotation_vector_error_rad:.6f} rad exceeds 0.010000 rad"
            )
        result = {
            "method": "URBasic.movel",
            "target_pose_m_rad": target.tolist(),
            "pose_before_m_rad": before.tolist(),
            "pose_after_m_rad": after.tolist(),
            "translation_error_m": translation_error_m,
            "rotation_vector_error_rad": rotation_vector_error_rad,
            "acceleration_mps2": self.START_POSE_RESET_ACCELERATION_MPS2,
            "speed_mps": self.START_POSE_RESET_SPEED_MPS,
            "verified": True,
        }
        logger.info(
            "Automatic task-start reset verified: translation=%.3f mm, rotation=%.6f rad",
            translation_error_m * 1000.0,
            rotation_vector_error_rad,
        )
        return result


    
    # small helper to call URBasic's set_force_remote safely
    def send_force_mode_command(self, wrench, selection_vector=None, limits=None, task_frame=None, f_type=None):
        if selection_vector is None:
            selection_vector = self.selection_vector
        if limits is None:
            limits = self.wrench_limits
        if task_frame is None:
            task_frame = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if f_type is None:
            f_type = self.f_type
        # URBasic method already does RTDE.setData(...) + sendData()
        try:
            self.UR.set_force_remote(task_frame=task_frame,
                                     selection_vector=selection_vector,
                                     wrench=wrench,
                                     limits=limits,
                                     f_type=f_type)
            return True
        except Exception as e:
            print("send_force_mode_command exception:", e)
            return False

    def _end_force_mode_once(self):
        """End the robot-side force program exactly once before disconnecting."""
        with self._force_mode_end_lock:
            if self._force_mode_ended:
                return True
            logger.info("Ending robot force mode before resource shutdown...")
            self.UR.end_force_mode(wait=True)
            robot_model = self.UR.robotConnector.RobotModel
            if bool(robot_model.forceRemoteActiveFlag):
                raise RuntimeError("URBasic still reports remote force mode active")
            if bool(robot_model.rtcProgramRunning):
                raise RuntimeError("URBasic still reports a robot program running")
            self._force_mode_ended = True
            logger.info("Robot force mode ended and verified")
            return True

    def _calibrate_sensor_bias(self):
        # Calibrate sensor
        print(f"[AdmittanceForceMode] Starting sensor calibration ({self.bias_calibration_duration}s)...")
        
        calibration_samples_x = []
        calibration_samples_y = []
        start_time = time.perf_counter()
        sample_count = 0
        
        # collect samples for calibration with higher frequency
        while (time.perf_counter() - start_time) < self.bias_calibration_duration:
            try:
                raw_data = hex.udp_get()
                if isinstance(raw_data, (list, tuple)) and len(raw_data) >= 3:
                    raw = np.asarray(raw_data, dtype=float)
                    calibration_samples_x.append(raw[0])
                    calibration_samples_y.append(raw[1])
                    sample_count += 1
                time.sleep(0.005)  # Increased sampling frequency
            except Exception as e:
                print(f"Calibration sample error: {e}")
                continue
        
        # calculate average biases
        if len(calibration_samples_x) > 0:
            self.bias_x = -np.mean(calibration_samples_x)
            self.bias_y = -np.mean(calibration_samples_y)
            self.is_bias_calibrated = True
            print(f"[AdmittanceForceMode] Calibration finished: bias_x={self.bias_x:.3f}, bias_y={self.bias_y:.3f}, samples={sample_count}")
        else:
            # if no samples, set default values
            self.bias_x = 0.1
            self.bias_y = 0.3
            self.is_bias_calibrated = False
            logger.warning("Calibration failed, using default values")
    

    def read_force_sensor(self):
        """
        Read force with improved sensitivity and appropriate filtering
        """
        try:
            raw_data = hex.udp_get()
            if not isinstance(raw_data, (list, tuple)) or len(raw_data) != 6:
                raise ValueError("Invalid data format from sensor")
            raw = np.asarray(raw_data, dtype=float)
            self.force_sensor_raw_6d = raw.copy()
            self.force_sensor_valid = True
            self.force_sensor_error = ""
        except (ValueError, TypeError) as e:
            print(f"Force sensor read error: {e}")
            raw = np.zeros(6, dtype=float)
            self.force_sensor_raw_6d = raw.copy()
            self.force_sensor_valid = False
            self.force_sensor_error = str(e)

        # Take only forces x,y,z
        f = raw[0:3]

        # Bias compensation
        f[0] += self.bias_x
        f[1] += self.bias_y
        f[2] = 0

        # Deadzone for noise filtering
        DEADZONE_THRESHOLD = 0.5  # 适当的死区阈值，过滤噪声

        for i in range(2):
            if abs(f[i]) < DEADZONE_THRESHOLD:
                f[i] = 0.0
            else:
                f[i] = np.sign(f[i]) * (abs(f[i]) - DEADZONE_THRESHOLD)

        # 使用卡尔曼滤波平滑力信号
        self.force_kalman_filter.predict(dt=self.dt)
        self.force_kalman_filter.update(f)
        
        self.force_filt = self.force_kalman_filter.state.copy()
        self.force_raw = f.copy()
        
        return self.force_filt

    def get_state(self):
        """
        Read UR pose & velocity via URBasic functions with timeout protection
        获取机器人位姿、速度和力传感器数据，并使用卡尔曼滤波平滑
        """
        import threading
        import time
        
        # 线程结果容器
        thread_result = {
            'pose': None,
            'vel': None,
            'force': None,
            'force_6d': None,
            'force_valid': False,
            'force_error': '',
            'rtde_snapshot': None,
            'rtde_snapshot_captured_monotonic_s': None,
            'error': None,
        }
        
        def get_robot_data_thread():
            """获取机器人数据的内部函数，用于设置超时"""
            try:
                # 获取机器人位姿和速度
                rtde_snapshot = self.UR.robotConnector.RTDE.getDataSnapshot(
                    RTDE_RECORDING_FIELDS_0811
                )
                validate_rtde_recording_snapshot_0811(rtde_snapshot)
                pose = _finite_rtde_vector(rtde_snapshot, "actual_TCP_pose")
                vel = _finite_rtde_vector(rtde_snapshot, "actual_TCP_speed")
                rtde_snapshot_captured_monotonic_s = time.perf_counter()
                
                # 获取力传感器数据
                # 注意：需要根据实际力传感器接口调整这行代码
                # 这里假设使用类似hex.udp_get()的方式获取力数据
                # 如果使用不同的力传感器，需要替换为正确的获取方法
                try:
                    force_data = np.asarray(hex.udp_get(), dtype=float)  # fx,fy,fz,tx,ty,tz
                    if force_data.shape != (6,) or not np.all(np.isfinite(force_data)):
                        raise ValueError("force sensor did not return a finite six-axis sample")
                    force_6d = force_data.copy()
                    force = force_data[0:3].copy()  # 控制仍只使用力分量
                    force_valid = True
                    force_error = ''
                except Exception as force_e:
                    print(f"[DEBUG] Force sensor read error: {force_e}")
                    force_6d = np.zeros(6)
                    force = np.zeros(3)  # 力传感器读取失败时使用零值
                    force_valid = False
                    force_error = str(force_e)
                
                thread_result['pose'] = pose
                thread_result['vel'] = vel
                thread_result['force'] = force
                thread_result['force_6d'] = force_6d
                thread_result['force_valid'] = force_valid
                thread_result['force_error'] = force_error
                thread_result['rtde_snapshot'] = rtde_snapshot
                thread_result['rtde_snapshot_captured_monotonic_s'] = (
                    rtde_snapshot_captured_monotonic_s
                )
                thread_result['error'] = None
            except Exception as e:
                thread_result['error'] = e
                thread_result['pose'] = None
                thread_result['vel'] = None
                thread_result['force'] = None
        
        # 设置1秒超时
        thread = threading.Thread(target=get_robot_data_thread)
        thread.daemon = True
        thread.start()
        thread.join(timeout=1.0)
        
        # 检查线程执行结果
        if thread.is_alive() or thread_result['error'] is not None:
            print(f"[ERROR] get_state() timeout or error: {thread_result['error']}")
            # 使用上次的值作为回退
            pose = self.arm_pose.copy()
            vel = self.arm_vel.copy()
            force = self.force_raw.copy() if hasattr(self, 'force_raw') else np.zeros(3)
            force_6d = self.force_sensor_raw_6d.copy()
            force_valid = False
            force_error = str(thread_result['error'] or 'robot_state_timeout')
            rtde_snapshot = dict(self.rtde_snapshot)
            rtde_snapshot_valid = False
            rtde_snapshot_error = str(thread_result['error'] or 'robot_state_timeout')
            rtde_snapshot_captured_monotonic_s = self.rtde_snapshot_captured_monotonic_s
        else:
            pose = thread_result['pose']
            vel = thread_result['vel']
            force = thread_result['force']
            force_6d = thread_result['force_6d']
            force_valid = bool(thread_result['force_valid'])
            force_error = str(thread_result['force_error'])
            rtde_snapshot = dict(thread_result['rtde_snapshot'])
            rtde_snapshot_valid = True
            rtde_snapshot_error = ''
            rtde_snapshot_captured_monotonic_s = thread_result[
                'rtde_snapshot_captured_monotonic_s'
            ]
        
        # 使用卡尔曼滤波器平滑位姿
        measurement = pose[:3]  # 只使用位置信息
        self.tcp_kalman_filter.predict(dt=self.dt)
        self.tcp_kalman_filter.update(measurement)
        
        # 获取滤波后的位姿和速度
        filtered_pose = self.tcp_kalman_filter.state[:3]
        filtered_vel = self.tcp_kalman_filter.state[3:]
        
        # 偏差补偿和死区处理
        if hasattr(self, 'bias_x') and hasattr(self, 'bias_y'):
            force[0] += self.bias_x
            force[1] += self.bias_y
        
        # 死区处理
        DEADZONE_THRESHOLD = 0.5  # 根据实际情况调整
        for i in range(2):  # 只处理x和y方向
            if abs(force[i]) < DEADZONE_THRESHOLD:
                force[i] = 0.0
        
        # 平滑力数据
        self.force_kalman_filter.predict(dt=self.dt)
        self.force_kalman_filter.update(force)
        force_filt = self.force_kalman_filter.state
        
        # 使用锁保护共享数据
        with self.lock:
            # 更新机器人状态
            self.arm_pose[:3] = filtered_pose
            self.arm_pose[3:] = pose[3:] 
            self.arm_pos = filtered_pose.copy()
            self.last_arm_vel[:3] = self.arm_vel[:3]
            self.arm_vel[:3] = filtered_vel
            self.arm_vel[3:] = vel[3:]
            
            # 更新力传感器数据
            self.force_raw = force.copy()
            self.force_filt = force_filt.copy()
            self.force_sensor_raw_6d = np.asarray(force_6d, dtype=float).copy()
            self.force_sensor_valid = force_valid
            self.force_sensor_error = force_error
            self.rtde_snapshot = rtde_snapshot
            self.rtde_snapshot_valid = rtde_snapshot_valid
            self.rtde_snapshot_error = rtde_snapshot_error
            self.rtde_snapshot_captured_monotonic_s = (
                rtde_snapshot_captured_monotonic_s
            )

    def get_circle_trajectory(self, t):
        """
        Calculate target position on circular trajectory with safe parameters
        Starts from the initial position and moves in a circle of 8cm radius in XY plane
        """
        # Calculate phase angle and normalize it to 0-2π range to prevent numerical issues
        raw_angle = 2 * math.pi * self.circle_frequency * t
        self.current_angle = raw_angle % (2 * math.pi)  # Normalize angle to 0-2π
        
        # Calculate point on circle (XY plane)
        x = self.circle_center[0] + self.circle_radius * math.cos(self.current_angle)
        y = self.circle_center[1] + self.circle_radius * math.sin(self.current_angle)
        z = self.circle_center[2]  # Keep z coordinate constant
        
        target_pos = np.array([x, y, z])
        
        # Calculate actual distance from center for debugging
        distance_from_center = np.linalg.norm(target_pos[:2] - self.circle_center[:2])
        
        # Add detailed debugging information every 0.5 seconds
        current_time = time.perf_counter() - self.start_time if self.start_time else 0
        if current_time % 0.5 < 0.02:  # Print every 0.5 seconds
            print(f"[DEBUG] Circle point: Angle={math.degrees(self.current_angle):.1f}°, Target=[{target_pos[0]:.6f}, {target_pos[1]:.6f}, {target_pos[2]:.6f}], Distance from center={distance_from_center:.6f}m")
        
        return target_pos

    def is_force_applied(self):
        """
        检测是否有外力作用
        """
        force_magnitude = np.linalg.norm(self.force_filt[:2])  # 只考虑XY平面的力
        is_applied = force_magnitude > self.force_threshold
        
        # 调试信息
        if is_applied:
            logger.debug(f"[DEBUG] Force detected! Magnitude: {force_magnitude:.2f}N, Threshold: {self.force_threshold}N")
        
        return is_applied

    def compute_target_position(self, elapsed_time):
        """
        Calculate target position for circular trajectory
        
        Args:
            elapsed_time: Time elapsed since trajectory start
            
        Returns:
            numpy array: Target position [x, y, z]
        """
        # Read force sensor data
        self.read_force_sensor()
        # Read robot state
        self.get_state()
        # Calculate target position using circular trajectory
        # target_pos = self.get_circle_trajectory(elapsed_time)
        target_pos = self.desired_pose[0:3].copy()
        
        self.arm_acc = (self.arm_vel[:3]-self.last_arm_vel[:3])/elapsed_time
        self.last_target_vel=self.target_vel.copy()
        self.target_vel = (self.desired_pose[:3]-self.last_target_pos[:3])/elapsed_time
        self.target_acc = (self.target_vel[:3]-self.last_target_vel[:3])/elapsed_time
        
        # Modified debug frequency to 2 seconds
        if int(elapsed_time) % 2 == 0 and elapsed_time - int(elapsed_time) < 0.1:  # Every 2 seconds
            current_pos = self.arm_pos.copy()
            pos_error = np.linalg.norm(target_pos - current_pos)
            distance_from_center = np.linalg.norm(current_pos[:2] - self.circle_center[:2])
            logger.debug(f"[DEBUG] Elapsed: {elapsed_time:.2f}s, Target: {target_pos}, Current: {current_pos}, Error: {pos_error:.3f}m")
            logger.debug(f"[DEBUG] Distance from center: {distance_from_center:.3f}m, Target radius: {self.circle_radius}m")
        
        return target_pos

    def pos_error_to_wrench(self, target_pos):
        """
        Impedance/admittance style controller:
            F = M * (a_d - a) + D * (v_d - v) + K * (x_d - x)

        Uses:
        - self.M, self.D, self.K  (each can be length-3 array or 3x3 matrix)
        - self.target_vel, self.target_acc (estimated)
        - self.arm_vel, self.arm_acc (measured/estimated)
        - self.max_wrench (axis-wise limits, length-3)
        Returns 6D wrench list [Fx, Fy, Fz, 0,0,0]
        """

        # -------- 1) Thread-safe snapshot of variables --------
        with self.lock:
            pos = np.asarray(self.arm_pos.copy(), dtype=float)          # 3
            arm_vel = np.asarray(self.arm_vel[0:3].copy(), dtype=float) # 3
            arm_acc = np.asarray(self.arm_acc.copy(), dtype=float)      # 3

            target_vel = np.asarray(getattr(self, "target_vel", np.zeros(3)), dtype=float)
            target_acc = np.asarray(getattr(self, "target_acc", np.zeros(3)), dtype=float)

            K_raw = np.asarray(self.K, dtype=float)
            D_raw = np.asarray(self.D, dtype=float)
            M_raw = np.asarray(self.M, dtype=float)

            f_ext = np.asarray(self.force_filt, dtype=float)

            max_wrench_raw = np.asarray(getattr(self, "max_wrench", np.array([40.0, 40.0, 40.0])), dtype=float)

        # -------- 2) Ensure matrices are 3x3 --------
        def to_matrix(x):
            x = np.asarray(x, dtype=float)
            if x.ndim == 1 and x.size == 3:
                return np.diag(x)
            if x.shape == (3,):
                return np.diag(x)
            if x.shape == (3, 3):
                return x
            # Fallback: try to coerce
            return np.diag(np.asarray(x).flatten()[:3])

        K_mat = to_matrix(K_raw)
        D_mat = to_matrix(D_raw)
        M_mat = to_matrix(M_raw)

        # -------- 3) Compute errors (3D) --------
        target_pos = np.asarray(target_pos, dtype=float)
        pos_err = target_pos - pos              # x_d - x
        vel_err = target_vel - arm_vel          # v_d - v
        acc_err = target_acc - arm_acc          # a_d - a

        # -------- 4) Impedance formula --------
        # F = M*(a_d - a) + D*(v_d - v) + K*(x_d - x)
        position_force = K_mat.dot(pos_err)
        damping_force = D_mat.dot(vel_err)
        inertia_force = M_mat.dot(acc_err)
        wrench_pre_limit = position_force + damping_force + inertia_force
        wrench_xyz = wrench_pre_limit.copy() #+ f_ext #TODO: if we need to add f_ext?

        # -------- 5) Axis-wise limits (use self.max_wrench if provided) --------
        # interpret max_wrench_raw as per-axis absolute limits for Fx,Fy,Fz
        max_limits = np.asarray(max_wrench_raw, dtype=float)
        # If only 2 entries given, assume Z limit = same as second or small
        if max_limits.size == 2:
            max_limits = np.array([max_limits[0], max_limits[1], 0.0])
        if max_limits.size == 1:
            max_limits = np.array([max_limits[0], max_limits[0], max_limits[0]])
        if max_limits.size < 3:
            tmp = np.zeros(3)
            tmp[:max_limits.size] = max_limits
            max_limits = tmp

        # Clip by axis limits
        for i in range(3):
            wrench_xyz[i] = float(np.clip(wrench_xyz[i], -abs(max_limits[i]), abs(max_limits[i])))
        wrench_after_axis_limit = wrench_xyz.copy()
        axis_limited = bool(
            not np.allclose(wrench_after_axis_limit, wrench_pre_limit, rtol=0.0, atol=1e-12)
        )
        
        # -------- NEW: Minimum force limit (2N) --------
        # Calculate the magnitude of the force vector
        force_magnitude = np.linalg.norm(wrench_xyz)
        # Minimum force threshold (2N)
        min_force_a = 1.5
        min_force_b = 0.1

        minimum_force_applied = bool(
            force_magnitude > min_force_b and force_magnitude < min_force_a
        )
        if minimum_force_applied:
            # Calculate the direction vector (normalized)
            force_direction = wrench_xyz / force_magnitude
            # Apply minimum force while preserving direction
            wrench_xyz = force_direction * min_force_a
        wrench_after_minimum = wrench_xyz.copy()

        # 限制z轴为0 
        wrench_xyz[2] = 0.0

        # -------- 6) Rate limiting: prevent large instant jumps in commanded force --------
        # store last command in self.last_wrench (3) if exists
        last_wrench = np.asarray(getattr(self, "last_wrench", np.zeros(3)), dtype=float)
        # choose max rate (N per second) — conservative default
        max_rate = getattr(self, "max_force_rate", 200.0)  # N/s (tunable)
        max_step = max_rate * max(self.dt, 1e-6)
        delta = wrench_xyz - last_wrench
        # clip delta per-axis
        delta_clipped = np.clip(delta, -max_step, max_step)
        rate_limited = bool(
            not np.allclose(delta_clipped, delta, rtol=0.0, atol=1e-12)
        )
        wrench_xyz = last_wrench + delta_clipped
        # save back
        self.last_wrench = wrench_xyz.copy()
        self.last_wrench_diagnostics = {
            'position_force_xyz_n': position_force.copy(),
            'damping_force_xyz_n': damping_force.copy(),
            'inertia_force_xyz_n': inertia_force.copy(),
            'pre_limit_force_xyz_n': wrench_pre_limit.copy(),
            'after_axis_limit_force_xyz_n': wrench_after_axis_limit.copy(),
            'after_minimum_force_xyz_n': wrench_after_minimum.copy(),
            'applied_force_xyz_n': wrench_xyz.copy(),
            'position_error_xyz_m': pos_err.copy(),
            'velocity_error_xyz_mps': vel_err.copy(),
            'acceleration_error_xyz_mps2': acc_err.copy(),
            'target_velocity_xyz_mps': target_vel.copy(),
            'target_acceleration_xyz_mps2': target_acc.copy(),
            'endpoint_acceleration_xyz_mps2': arm_acc.copy(),
            'max_force_xyz_n': max_limits.copy(),
            'axis_force_limited': axis_limited,
            'minimum_force_applied': minimum_force_applied,
            'force_rate_limited': rate_limited,
            'max_force_rate_nps': float(max_rate),
        }

        # -------- 8) Build full 6D wrench and debug print every ~2s --------
        wrench_full = [float(wrench_xyz[0]), float(wrench_xyz[1]), float(wrench_xyz[2]), 0.0, 0.0, 0.0]

        # if hasattr(self, "start_time") and self.start_time is not None:
        #     current_time = time.perf_counter() - self.start_time
            # if int(current_time) % 2 == 0 and current_time - int(current_time) < 0.1:
                # print(f"[IMPED] t={current_time:.1f}s pos_err={pos_err}, vel_err={vel_err}, acc_err={acc_err}")
                # print(f"[IMPED] wrench_xyz={wrench_xyz.tolist()} (limits={max_limits.tolist()})")

        return wrench_full
    
    def control_loop(self):
        """
        Main control loop for rehabilitation robot with on-demand assistance
        Critical fix: Improve timing and trajectory updates
        """
        self.running = True
        next_tick = time.perf_counter()
        self.start_time = time.perf_counter()
        print(f"[INFO] Control loop started at {self.freq_hz} Hz")
        print(f"[CRITICAL] CIRCLE PARAMETERS: center={self.circle_center}, radius={self.circle_radius}m, frequency={self.circle_frequency}Hz")
        
        # Initialize with zero wrench
        zero_wrench = [0, 0, 0, 0, 0, 0]
        default_task_frame = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 使用基础坐标系

        # 确保机器人在开始时静止
        print("[INFO] Initializing robot to standstill...")
        self.send_force_mode_command(
            wrench=zero_wrench,
            selection_vector=self.selection_vector,
            limits=self.wrench_limits,
            task_frame=default_task_frame,
            f_type=self.f_type
        )
        time.sleep(1.0)  # 等待机器人稳定
        next_tick = time.perf_counter()
        self.start_time = next_tick

        try:
            loop_count = 0
            while self.running:
                # 关键修改：使用绝对时间而不是相对时间计算elapsed_time
                current_time = time.perf_counter()
                elapsed_time = current_time - self.start_time
                
                # Read robot state
                self.get_state()
                
                # 强制使用圆形轨迹模式，确保专注于轨迹跟踪
                self.trajectory_mode = "circle"
                
                # Compute target position on circular trajectory
                target_pos = self.compute_target_position(elapsed_time)
                
                # Convert position error to wrench command
                cmd_wrench = self.pos_error_to_wrench(target_pos)

                # Send to robot
                command_send_started_monotonic_s = time.perf_counter()
                ok = self.send_force_mode_command(
                    wrench=cmd_wrench,
                    selection_vector=self.selection_vector,
                    limits=self.wrench_limits,
                    task_frame=default_task_frame,
                    f_type=self.f_type
                )
                command_send_completed_monotonic_s = time.perf_counter()
                if not ok:
                    print("[ERROR] Failed to send force_mode command - CRITICAL")

                # Modified status update frequency to every 2 seconds
                # loop_count += 1
                # if loop_count % 250 == 0:  # Every 2 seconds (assuming 125Hz loop)
                #     current_pos = self.arm_pos.copy()
                #     pos_error = np.linalg.norm(target_pos - current_pos)
                #     distance_from_center = np.linalg.norm(current_pos[:2] - self.circle_center[:2])
                #     print(f"[STATUS] Running: {elapsed_time:.1f}s, Error: {pos_error:.3f}m, Distance from center: {distance_from_center:.3f}m")
                #     print(f"[STATUS] Target radius: {self.circle_radius}m, Center: {self.circle_center}")

                # 关键修改：改进时间管理，确保循环频率
                next_tick += self.dt
                current_time = time.perf_counter()
                if current_time < next_tick:
                    time.sleep(next_tick - current_time)  # 使用非阻塞等待

        finally:
            # Safe shutdown
            print("[INFO] Initiating safe shutdown...")
            try:
                self._end_force_mode_once()
            except Exception as exc:
                self._shutdown_error = exc
                logger.exception("Failed to end force mode from control loop")
            print("[INFO] Control loop stopped")

    def control_loop_test(self,data_g2r_q, data_r2g_q, command_q):
        """
        Main control loop for rehabilitation robot with on-demand assistance
        Critical fix: Improve timing and trajectory updates
        """
        self.running = True
        next_tick = time.perf_counter()
        self.start_time = time.perf_counter()
        logger.info(f"Control loop started at {self.freq_hz} Hz")
        logger.info(f"CIRCLE PARAMETERS: center={self.circle_center}, radius={self.circle_radius}m, frequency={self.circle_frequency}Hz")
        
        # Initialize with zero wrench
        zero_wrench = [0, 0, 0, 0, 0, 0]
        default_task_frame = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 使用基础坐标系

        # 确保机器人在开始时静止
        print("[INFO] Initializing robot to standstill...")
        self.send_force_mode_command(
            wrench=zero_wrench,
            selection_vector=self.selection_vector,
            limits=self.wrench_limits,
            task_frame=default_task_frame,
            f_type=self.f_type
        )
        time.sleep(1.0)  # 等待机器人稳定

        next_tick = time.perf_counter()
        self.start_time = next_tick

        try:
            loop_count = 0
            previous_loop_started_monotonic_s = None
            while self.running:
                # 关键修改：使用绝对时间而不是相对时间计算elapsed_time
                current_time = time.perf_counter()
                elapsed_time = current_time - self.start_time
                loop_period_s = (
                    0.0
                    if previous_loop_started_monotonic_s is None
                    else current_time - previous_loop_started_monotonic_s
                )
                loop_jitter_s = (
                    0.0
                    if previous_loop_started_monotonic_s is None
                    else loop_period_s - self.dt
                )
                loop_schedule_lateness_s = max(current_time - next_tick, 0.0)
                loop_missed_deadline = bool(loop_schedule_lateness_s > self.dt)
                previous_loop_started_monotonic_s = current_time
                
                self.get_state()

                if not command_q.empty():
                    command = command_q.get()
                    logger.info('command_q: ', command)
                    # 处理字符串命令
                    if isinstance(command, str):
                        if command == 'quit':
                            self.running = False
                            break
                        elif command == 'mode1':
                            self.update_mode(1)
                        elif command == 'mode2':
                            self.update_mode(2)
                        elif command == 'mode3':
                            self.update_mode(3)
                        elif command == 'stop':
                            continue
                    # 处理字典命令（参数更新）
                    elif isinstance(command, dict) and 'type' in command:
                        if command['type']=='update_params':
                            self.last_param_update_received_monotonic_s = time.perf_counter()
                            self.last_param_update_enqueued_monotonic_s = command.get('recording_enqueued_monotonic_s')
                            self.last_param_update_decision_index = command.get('recording_outer_decision_index')
                            self.last_param_update_source = command.get('recording_source')
                            self.update_admittance_params(
                                M=command['M'],
                                D=command['D'],
                                K=command['K']
                                )
                            print(f"[INFO] Updated admittance params: M={command['M']}, D={command['D']}, K={command['K']}")
                if not data_g2r_q.empty():
                    data_g2r = data_g2r_q.get()
                    self.update_desired_pose(data_g2r)
                
                # get target position 
                target_pos = self.desired_pose[:3]
                # print(f"[STATUS] Target position: {target_pos}")
                
                # Convert position error to wrench command
                cmd_wrench = self.pos_error_to_wrench(target_pos)

                # Send to robot. The timestamps are recording-only and do not
                # alter the command or control-loop schedule.
                command_send_started_monotonic_s = time.perf_counter()
                ok = self.send_force_mode_command(
                    wrench=cmd_wrench,
                    selection_vector=self.selection_vector,
                    limits=self.wrench_limits,
                    task_frame=default_task_frame,
                    f_type=self.f_type
                )
                command_send_completed_monotonic_s = time.perf_counter()
                if not ok:
                    print("[ERROR] Failed to send force_mode command - CRITICAL")

                with self.lock:
                    active_k = self.K.copy()
                    active_d = self.D.copy()
                    active_m = self.M.copy()
                    force_sensor_raw_6d = self.force_sensor_raw_6d.copy()
                    force_compensated = self.force_raw.copy()
                    force_filtered = self.force_filt.copy()
                    force_sensor_valid = bool(self.force_sensor_valid)
                    force_sensor_error = str(self.force_sensor_error)
                    rtde_snapshot = dict(self.rtde_snapshot)
                    rtde_snapshot_valid = bool(self.rtde_snapshot_valid)
                    rtde_snapshot_error = str(self.rtde_snapshot_error)
                    rtde_snapshot_captured_monotonic_s = (
                        self.rtde_snapshot_captured_monotonic_s
                    )

                diagnostics = dict(getattr(self, 'last_wrench_diagnostics', {}))

                def diagnostic_vector(name):
                    return np.asarray(diagnostics.get(name, np.zeros(3)), dtype=float)

                position_force = diagnostic_vector('position_force_xyz_n')
                damping_force = diagnostic_vector('damping_force_xyz_n')
                inertia_force = diagnostic_vector('inertia_force_xyz_n')
                pre_limit_force = diagnostic_vector('pre_limit_force_xyz_n')
                after_axis_limit_force = diagnostic_vector('after_axis_limit_force_xyz_n')
                target_velocity = diagnostic_vector('target_velocity_xyz_mps')
                target_acceleration = diagnostic_vector('target_acceleration_xyz_mps2')
                endpoint_acceleration = diagnostic_vector('endpoint_acceleration_xyz_mps2')
                max_force = diagnostic_vector('max_force_xyz_n')

                data = {
                    'time': time.time(),
                    'robot_unix_time_s': time.time(),
                    'robot_monotonic_time_s': time.perf_counter(),
                    'robot_loop_elapsed_s': float(elapsed_time),
                    'robot_loop_index': int(loop_count),
                    'robot_loop_target_dt_s': float(self.dt),
                    'robot_loop_period_s': float(loop_period_s),
                    'robot_loop_jitter_s': float(loop_jitter_s),
                    'robot_loop_schedule_lateness_s': float(loop_schedule_lateness_s),
                    'robot_loop_missed_deadline': loop_missed_deadline,
                    'command_send_started_monotonic_s': float(command_send_started_monotonic_s),
                    'command_send_completed_monotonic_s': float(command_send_completed_monotonic_s),
                    'command_send_duration_s': float(command_send_completed_monotonic_s - command_send_started_monotonic_s),
                    'command_send_ok': bool(ok),
                    'robot_telemetry_drop_count': int(self.telemetry_drop_count),
                    'param_update_received_monotonic_s': self.last_param_update_received_monotonic_s,
                    'param_update_enqueued_monotonic_s': self.last_param_update_enqueued_monotonic_s,
                    'param_update_queue_latency_s': (
                        float(self.last_param_update_received_monotonic_s - self.last_param_update_enqueued_monotonic_s)
                        if self.last_param_update_received_monotonic_s is not None
                        and self.last_param_update_enqueued_monotonic_s is not None
                        else None
                    ),
                    'param_update_outer_decision_index': self.last_param_update_decision_index,
                    'param_update_source': self.last_param_update_source,
                    'Hex_x': self.force_raw[0],
                    'Hex_y': self.force_raw[1],
                    'Hex_z': self.force_raw[2],
                    'force_norm': np.linalg.norm(self.force_raw),
                    'force_sensor_raw_fx_n': float(force_sensor_raw_6d[0]),
                    'force_sensor_raw_fy_n': float(force_sensor_raw_6d[1]),
                    'force_sensor_raw_fz_n': float(force_sensor_raw_6d[2]),
                    'force_sensor_raw_tx_nm': float(force_sensor_raw_6d[3]),
                    'force_sensor_raw_ty_nm': float(force_sensor_raw_6d[4]),
                    'force_sensor_raw_tz_nm': float(force_sensor_raw_6d[5]),
                    'force_sensor_compensated_fx_n': float(force_compensated[0]),
                    'force_sensor_compensated_fy_n': float(force_compensated[1]),
                    'force_sensor_compensated_fz_n': float(force_compensated[2]),
                    'force_sensor_filtered_fx_n': float(force_filtered[0]),
                    'force_sensor_filtered_fy_n': float(force_filtered[1]),
                    'force_sensor_filtered_fz_n': float(force_filtered[2]),
                    'force_sensor_bias_x_n': float(getattr(self, 'bias_x', 0.0)),
                    'force_sensor_bias_y_n': float(getattr(self, 'bias_y', 0.0)),
                    'force_sensor_valid': force_sensor_valid,
                    'force_sensor_error': force_sensor_error,
                    'linear_x': self.arm_vel[0],
                    'linear_y': self.arm_vel[1],
                    'linear_z': self.arm_vel[2],
                    'angular_x': self.arm_vel[3],
                    'angular_y': self.arm_vel[4],
                    'angular_z': self.arm_vel[5],
                    'endpoint_acceleration_x_mps2': float(endpoint_acceleration[0]),
                    'endpoint_acceleration_y_mps2': float(endpoint_acceleration[1]),
                    'endpoint_acceleration_z_mps2': float(endpoint_acceleration[2]),
                    'pose_x': self.arm_pose[0],
                    'pose_y': self.arm_pose[1],
                    'pose_z': self.arm_pose[2],
                    'pose_rx': self.arm_pose[3],
                    'pose_ry': self.arm_pose[4],
                    'pose_rz': self.arm_pose[5],
                    'command_fx': float(cmd_wrench[0]),
                    'command_fy': float(cmd_wrench[1]),
                    'command_fz': float(cmd_wrench[2]),
                    'command_force_norm': float(
                        np.linalg.norm(np.asarray(cmd_wrench[:2], dtype=float))
                    ),
                    'position_force_x_n': float(position_force[0]),
                    'position_force_y_n': float(position_force[1]),
                    'position_force_z_n': float(position_force[2]),
                    'damping_force_x_n': float(damping_force[0]),
                    'damping_force_y_n': float(damping_force[1]),
                    'damping_force_z_n': float(damping_force[2]),
                    'inertia_force_x_n': float(inertia_force[0]),
                    'inertia_force_y_n': float(inertia_force[1]),
                    'inertia_force_z_n': float(inertia_force[2]),
                    'pre_limit_force_x_n': float(pre_limit_force[0]),
                    'pre_limit_force_y_n': float(pre_limit_force[1]),
                    'pre_limit_force_z_n': float(pre_limit_force[2]),
                    'after_axis_limit_force_x_n': float(after_axis_limit_force[0]),
                    'after_axis_limit_force_y_n': float(after_axis_limit_force[1]),
                    'after_axis_limit_force_z_n': float(after_axis_limit_force[2]),
                    'axis_force_limited': bool(diagnostics.get('axis_force_limited', False)),
                    'minimum_force_applied': bool(diagnostics.get('minimum_force_applied', False)),
                    'force_rate_limited': bool(diagnostics.get('force_rate_limited', False)),
                    'max_force_x_n': float(max_force[0]),
                    'max_force_y_n': float(max_force[1]),
                    'max_force_z_n': float(max_force[2]),
                    'max_force_rate_nps': float(diagnostics.get('max_force_rate_nps', 0.0)),
                    'robot_target_x_m': float(target_pos[0]),
                    'robot_target_y_m': float(target_pos[1]),
                    'robot_target_z_m': float(target_pos[2]),
                    'robot_target_velocity_x_mps': float(target_velocity[0]),
                    'robot_target_velocity_y_mps': float(target_velocity[1]),
                    'robot_target_velocity_z_mps': float(target_velocity[2]),
                    'robot_target_acceleration_x_mps2': float(target_acceleration[0]),
                    'robot_target_acceleration_y_mps2': float(target_acceleration[1]),
                    'robot_target_acceleration_z_mps2': float(target_acceleration[2]),
                    'K_0': float(active_k[0]),
                    'K_1': float(active_k[1]),
                    'K_2': float(active_k[2]),
                    'D_0': float(active_d[0]),
                    'D_1': float(active_d[1]),
                    'D_2': float(active_d[2]),
                    'M_0': float(active_m[0]),
                    'M_1': float(active_m[1]),
                    'M_2': float(active_m[2]),
                }
                data.update(
                    rtde_snapshot_to_record_fields_0811(
                        rtde_snapshot,
                        valid=rtde_snapshot_valid,
                        error=rtde_snapshot_error,
                    )
                )
                data['rtde_snapshot_captured_monotonic_s'] = (
                    rtde_snapshot_captured_monotonic_s
                )
                data['rtde_snapshot_age_at_robot_publish_s'] = (
                    time.perf_counter() - rtde_snapshot_captured_monotonic_s
                    if rtde_snapshot_captured_monotonic_s is not None
                    else None
                )
                loop_count += 1
                # print(f"[DEBUG] Sending data to queue - pose: {data['pose_x']}, {data['pose_y']}")
            
                try:
                    # Publish without blocking the 50 Hz robot loop.
                    data_r2g_q.put_nowait(data)
                    # print(f"[DEBUG] Data sent successfully - queue size: {data_r2g_q.qsize()}")
                except queue.Full:
                    self.telemetry_drop_count += 1
                    # Bounded legacy callers retain newest-state behavior.
                    try:
                        data_r2g_q.get_nowait()  # 移除旧数据
                        data_r2g_q.put_nowait(data)  # 添加新数据
                        # print(f"[DEBUG] Queue full - removed old data and added new data")
                    except:
                        print(f"[ERROR] Failed to send data even after removing old data")

                # Modified status update frequency to every 2 seconds
                # loop_count += 1
                # if loop_count % 250 == 0:  # Every 2 seconds (assuming 125Hz loop)
                #     current_pos = self.arm_pos.copy()
                #     pos_error = np.linalg.norm(target_pos - current_pos)
                #     distance_from_center = np.linalg.norm(current_pos[:2] - self.circle_center[:2])
                #     print(f"[STATUS] Running: {elapsed_time:.1f}s, Error: {pos_error:.3f}m, Distance from center: {distance_from_center:.3f}m")
                #     print(f"[STATUS] Target radius: {self.circle_radius}m, Center: {self.circle_center}")

                # 关键修改：改进时间管理，确保循环频率
                next_tick += self.dt
                current_time = time.perf_counter()
                if current_time < next_tick:
                    time.sleep(next_tick - current_time)  # 使用非阻塞等待

        finally:
            # Safe shutdown
            print("[INFO] Initiating safe shutdown...")
            try:
                self._end_force_mode_once()
            except Exception as exc:
                self._shutdown_error = exc
                logger.exception("Failed to end force mode from control loop")
            print("[INFO] Control loop stopped")

    def update_mode(self, modetype:int):
        '''直接控制切换模式，与cc_admittance_2022.py保持一致'''
        with self.lock:
            if modetype == 1:
                self.K = np.array([5, 5, 5])
                self.D = np.array([80, 80, 80])
                self.M = np.array([1, 1, 1])
            elif modetype == 2:
                self.K = np.array([250, 250, 250])
                self.D = np.array([80, 80, 80])
                self.M = np.array([40, 40, 40])
            elif modetype == 3:
                self.K = np.array([400, 400, 400])
                self.D = np.array([80, 80, 80])
                self.M = np.array([40, 40, 40])
            print(f"[DEBUG] Updated control mode to {modetype}: K={self.K}, D={self.D}, M={self.M}")

    def start(self,data_g2r_q, data_r2g_q, command_q):
        if self.running:
            logger.warning("Control Loop Already running")
            return
        # Start thread
        self.thread = threading.Thread(target=self.control_loop_test, args=(data_g2r_q, data_r2g_q, command_q), daemon=True)
        self.thread.start()
        logger.info(" Control started in separate thread")

    def stop(self):
        """End force mode first, then release communication resources."""
        logger.info("Stopping control...")
        if self._resources_closed:
            return True
        self.running = False

        if hasattr(self, 'thread') and self.thread is not None and self.thread.is_alive():
            self.thread.join()
        if hasattr(self, 'thread') and self.thread is not None and self.thread.is_alive():
            raise RuntimeError("control thread is still alive; refusing to disconnect")
        if self._shutdown_error is not None:
            raise RuntimeError("control-loop force-mode shutdown failed") from self._shutdown_error

        self._end_force_mode_once()

        print("[AdmittanceForceMode] Closing UR connection...")
        if hasattr(self.UR, 'close') and callable(self.UR.close):
            self.UR.close()
        elif hasattr(self.UR, 'disconnect') and callable(self.UR.disconnect):
            self.UR.disconnect()

        if hasattr(hex, 'close') and callable(hex.close):
            print("[AdmittanceForceMode] Closing sensor connection...")
            hex.close()
        elif hasattr(hex, 'disconnect') and callable(hex.disconnect):
            print("[AdmittanceForceMode] Disconnecting sensor...")
            hex.disconnect()
        self._resources_closed = True
        print("[AdmittanceForceMode] All resources released")
        return True

    # utility APIs to update params safely
    def update_desired_pose(self, pose2):
        with self.lock:
            self.last_target_pos = self.desired_pose[:3]
            self.desired_pose[0] = pose2[0]
            self.desired_pose[1] = pose2[1]

    def update_admittance_params(self, M=None, D=None, K=None):
        with self.lock:
            if M is not None:
                self.M = np.array(M, dtype=float)
            if D is not None:
                self.D = np.array(D, dtype=float)
            if K is not None:
                self.K = np.array(K, dtype=float)
                
    def set_trajectory_mode(self, mode):
        """
        设置轨迹模式: "circle" 或 "fixed"
        """
        with self.lock:
            if mode in ["circle", "fixed"]:
                self.trajectory_mode = mode
                print(f"[DEBUG] Set trajectory mode to: {mode}")
                
    def set_circle_params(self, center=None, radius=None, frequency=None):
        """
        设置圆形轨迹参数
        """
        with self.lock:
            if center is not None:
                self.circle_center = np.array(center, dtype=float)
                print(f"[DEBUG] Updated circle center: {self.circle_center}")
            if radius is not None:
                self.circle_radius = float(radius)
                print(f"[DEBUG] Updated circle radius: {self.circle_radius}m")
            if frequency is not None:
                self.circle_frequency = float(frequency)
                print(f"[DEBUG] Updated circle frequency: {self.circle_frequency}Hz")


if __name__ == '__main__':
    # 康复机器人安全参数配置
    adm = AdmittanceForceMode(
            ur_host='10.168.2.209',
            freq_hz=125,
            desired_pose=([0.625, -0.05, 0.400, 0.0, math.pi, 0.0]),  # 将使用机器人实际初始位姿
            # 关键修改：调整参数以确保精确跟踪圆形轨迹
            adm_M=np.array([40.0, 40.0, 40.0]),
            adm_D=np.array([100.0, 100.0, 100.0]),
            adm_K=np.array([250.0, 250.0, 250.0]),
            force_gain_pos=np.array([10.0, 10.0, 0.0]),  # 基础位置增益
            force_gain_vel=np.array([2.0, 2.0, 0.0]),    # 基础速度增益
            max_wrench=np.array([40.0, 40.0, 0.0]),     # 安全的最大力限制
            selection_vector=[1, 1, 0, 0, 0, 0],        # 只控制XY平面
            wrench_limits=[0.1, 0.1, 0.05, 0.1, 0.1, 0.1],
            f_type=2,
            bias_calibration_duration=3.0,
            circle_center=None,  # 将使用初始位置作为圆心
            circle_radius=0.08,  # 8cm半径，符合康复需求
            circle_frequency=0.10)  # 较低的频率，确保运动缓慢

    try:
        import queue
        data_g2r_q = queue.Queue(maxsize=10)
        data_r2g_q = queue.Queue(maxsize=10)
        command_q = queue.Queue(maxsize=10)
        
        # 向g2r队列中放入初始目标位置
        initial_target = [0.625, -0.05, 0.400, 0.0, math.pi, 0.0]
        data_g2r_q.put(initial_target, block=False)
        adm.start(data_g2r_q, data_r2g_q, command_q)
        print("\n[INFO] Rehabilitation robot control started. Running in circle trajectory mode.")
        print("Press Ctrl+C to stop...\n")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        adm.stop()
