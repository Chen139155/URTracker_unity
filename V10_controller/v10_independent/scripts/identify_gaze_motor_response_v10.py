"""Identify visual-motor input/output scales before mechanism calibration.

This is a diagnostic response scan, not a policy-training entry point.  Each
condition is paired with a disabled-coupling run using the same random seed.
The scan isolates delay, motion-direction target uncertainty, and
normal-direction target uncertainty so their closed-loop effects are not
confounded.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402


TRIALS = 3
EPISODE_SECONDS = 10.0
SAMPLE_STEP = 5  # Retain 10 Hz, matching the synchronized-record audit.
TRAJECTORY_RADIUS_M = 0.08

COMPONENT_LEVELS = {
    # Levels bracket the current uncalibrated values.  They are diagnostic
    # inputs, not physiological constants or acceptance thresholds.
    "delay": (0.0, 0.02, 0.04, 0.08),
    "motion_uncertainty": (0.0, 0.0125, 0.025, 0.05),
    "normal_uncertainty": (0.0, 0.01, 0.02, 0.04),
    "event_motor_command": (0.0, 0.25, 0.50, 1.00),
}


def unit_rows(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-9)


def component_config(
    base: V10EnvConfig,
    *,
    component: str,
    level: float,
) -> V10EnvConfig:
    if component == "event_motor_command":
        visual = replace(
            base.visual_motor,
            enabled=True,
            mode="event_motor_command_v1",
            motor_disturbance_std_n=level,
            maximum_extra_delay_seconds=0.0,
            motion_noise_std_radius_fraction=0.0,
            normal_noise_std_radius_fraction=0.0,
        )
        return replace(base, episode_seconds=EPISODE_SECONDS, visual_motor=visual)

    visual = replace(
        base.visual_motor,
        enabled=True,
        mode="legacy_perceived_target_v1",
        maximum_extra_delay_seconds=0.0,
        motion_noise_std_radius_fraction=0.0,
        normal_noise_std_radius_fraction=0.0,
    )
    if component == "delay":
        visual = replace(visual, maximum_extra_delay_seconds=level)
    elif component == "motion_uncertainty":
        visual = replace(visual, motion_noise_std_radius_fraction=level)
    elif component == "normal_uncertainty":
        visual = replace(visual, normal_noise_std_radius_fraction=level)
    else:
        raise ValueError(f"Unknown component: {component}")
    return replace(base, episode_seconds=EPISODE_SECONDS, visual_motor=visual)


def disabled_config(config: V10EnvConfig) -> V10EnvConfig:
    return replace(
        config,
        visual_motor=replace(config.visual_motor, enabled=False),
    )


def run_trial(config: V10EnvConfig, *, seed: int) -> dict[str, np.ndarray]:
    env = V10AssistEnv(config, seed=seed)
    options = {
        "ability": 0.80,
        "engagement_level": 0.80,
        "attention_level": 0.50,
        "trajectory_period_seconds": 10.0,
        "initial_phase_rad": float((seed * 0.61803398875) % (2.0 * np.pi)),
        "initial_joint_offset_rad": [0.001, -0.001],
    }
    env.reset(seed=seed, options=options)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    rows: dict[str, list[np.ndarray | float]] = {
        "gaze": [],
        "activation": [],
        "extra_delay": [],
        "offset_task": [],
        "endpoint": [],
        "target": [],
        "target_velocity": [],
        "interaction_force": [],
        "patient_active_force": [],
        "patient_passive_force": [],
        "robot_command_force": [],
        "active_torque_limited": [],
        "passive_torque_limited": [],
        "robot_force_limited": [],
        "event_motor_disturbance": [],
        "jacobian_condition": [],
        "joint_position": [],
    }
    for index in range(config.max_steps):
        _, _, terminated, truncated, info = env.step(action)
        if index % SAMPLE_STEP == 0:
            rows["gaze"].append(info["gaze_motor_input_relative_error"])
            rows["activation"].append(info["gaze_motor_activation"])
            rows["extra_delay"].append(info["gaze_motor_extra_delay_seconds"])
            rows["offset_task"].append(
                info["gaze_motor_target_offset_motion_normal_m"]
            )
            rows["endpoint"].append(info["endpoint_position_m"])
            rows["target"].append(info["target_position_m"])
            rows["target_velocity"].append(info["target_velocity_mps"])
            rows["interaction_force"].append(info["interaction_force_n"])
            rows["patient_active_force"].append(
                info["patient_active_endpoint_force_n"]
            )
            rows["patient_passive_force"].append(
                info["patient_passive_endpoint_force_n"]
            )
            rows["robot_command_force"].append(info["robot_command_force_n"])
            rows["active_torque_limited"].append(
                float(info["patient_active_torque_limited"])
            )
            rows["passive_torque_limited"].append(
                float(info["patient_passive_torque_limited"])
            )
            rows["robot_force_limited"].append(float(info["robot_force_limited"]))
            rows["event_motor_disturbance"].append(
                info["gaze_motor_patient_disturbance_xy_n"]
            )
            rows["jacobian_condition"].append(
                float(np.linalg.cond(env.arm.jacobian()))
            )
            rows["joint_position"].append(env.arm.q.copy())
        if terminated or truncated:
            break
    env.close()
    return {name: np.asarray(values) for name, values in rows.items()}


def task_frame(record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tangent = unit_rows(record["target_velocity"])
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    error = record["endpoint"] - record["target"]
    result = {
        "error_motion": np.sum(error * tangent, axis=1),
        "error_normal": np.sum(error * normal, axis=1),
        "error_norm": np.linalg.norm(error, axis=1),
    }
    for name in (
        "interaction_force",
        "patient_active_force",
        "patient_passive_force",
        "robot_command_force",
    ):
        values = record[name]
        result[f"{name}_motion"] = np.sum(values * tangent, axis=1)
        result[f"{name}_normal"] = np.sum(values * normal, axis=1)
        result[f"{name}_norm"] = np.linalg.norm(values, axis=1)
    return result


def paired_metrics(
    enabled: dict[str, np.ndarray],
    disabled: dict[str, np.ndarray],
) -> dict[str, float]:
    if not np.array_equal(enabled["gaze"], disabled["gaze"]):
        raise RuntimeError("Paired gaze streams diverged")
    on = task_frame(enabled)
    off = task_frame(disabled)
    low_threshold, high_threshold = np.quantile(enabled["gaze"], [0.25, 0.75])
    low = enabled["gaze"] <= low_threshold
    high = enabled["gaze"] >= high_threshold
    metrics: dict[str, float] = {
        "input_delay_rms_seconds": float(
            np.sqrt(np.mean(np.square(enabled["extra_delay"])))
        ),
        "input_motion_offset_rms_radius_fraction": float(
            np.sqrt(np.mean(np.square(enabled["offset_task"][:, 0])))
            / TRAJECTORY_RADIUS_M
        ),
        "input_normal_offset_rms_radius_fraction": float(
            np.sqrt(np.mean(np.square(enabled["offset_task"][:, 1])))
            / TRAJECTORY_RADIUS_M
        ),
        "input_event_motor_disturbance_rms_n": float(
            np.sqrt(
                np.mean(
                    np.sum(
                        np.square(enabled["event_motor_disturbance"]),
                        axis=1,
                    )
                )
            )
        ),
        "mean_event_activation": float(np.mean(enabled["activation"])),
        "nonzero_event_activation_fraction": float(
            np.mean(enabled["activation"] > 0.0)
        ),
        "active_torque_limited_fraction": float(
            np.mean(enabled["active_torque_limited"])
        ),
        "passive_torque_limited_fraction": float(
            np.mean(enabled["passive_torque_limited"])
        ),
        "robot_force_limited_fraction": float(
            np.mean(enabled["robot_force_limited"])
        ),
        "maximum_jacobian_condition": float(
            np.max(enabled["jacobian_condition"])
        ),
        "minimum_elbow_angle_rad": float(
            np.min(enabled["joint_position"][:, 1])
        ),
    }
    for name in ("error_motion", "error_normal", "error_norm"):
        delta = on[name] - off[name]
        metrics[f"paired_{name}_rms_radius_fraction"] = float(
            np.sqrt(np.mean(np.square(delta))) / TRAJECTORY_RADIUS_M
        )
        metrics[f"paired_{name}_high_mean_radius_fraction"] = float(
            np.mean(delta[high]) / TRAJECTORY_RADIUS_M
        )
    paired_radius = np.hypot(
        on["error_motion"] - off["error_motion"],
        on["error_normal"] - off["error_normal"],
    )
    metrics["high_low_paired_position_dispersion_ratio_change"] = float(
        np.mean(paired_radius[high])
        / max(float(np.mean(paired_radius[low])), 1e-9)
        - 1.0
    )
    for prefix in (
        "interaction_force",
        "patient_active_force",
        "patient_passive_force",
        "robot_command_force",
    ):
        vector_delta = enabled[prefix] - disabled[prefix]
        metrics[f"paired_{prefix}_vector_rms_n"] = float(
            np.sqrt(np.mean(np.sum(np.square(vector_delta), axis=1)))
        )
        norm_delta = on[f"{prefix}_norm"] - off[f"{prefix}_norm"]
        metrics[f"paired_{prefix}_norm_change_rms_n"] = float(
            np.sqrt(np.mean(np.square(norm_delta)))
        )
    metrics["high_motion_error_positive_fraction"] = float(
        np.mean((on["error_motion"] - off["error_motion"])[high] > 0.0)
    )
    metrics["high_normal_error_positive_fraction"] = float(
        np.mean((on["error_normal"] - off["error_normal"])[high] > 0.0)
    )
    return metrics


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    names = rows[0].keys()
    result = {}
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        result[name] = {
            "mean": float(np.mean(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return result


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    conditions = []
    for component, levels in COMPONENT_LEVELS.items():
        for level in levels:
            config = component_config(base, component=component, level=level)
            control = disabled_config(config)
            rows = []
            for trial in range(TRIALS):
                seed = 20260810 + trial
                print(
                    f"{component} level={level:g} "
                    f"trial={trial + 1}/{TRIALS}",
                    flush=True,
                )
                enabled = run_trial(config, seed=seed)
                disabled = run_trial(control, seed=seed)
                rows.append(paired_metrics(enabled, disabled))
            conditions.append(
                {
                    "component": component,
                    "level": level,
                    "trials": TRIALS,
                    "summary": summarize(rows),
                    "paired_trials": [
                        {"seed": 20260810 + index, **row}
                        for index, row in enumerate(rows)
                    ],
                }
            )

    report = {
        "scope": "gaze_motor_closed_loop_component_response_identification",
        "training_started": False,
        "episode_seconds": EPISODE_SECONDS,
        "trials_per_condition": TRIALS,
        "screening_role": (
            "Coarse paired response identification only; a shortlisted "
            "mechanism requires the separate 32-trial validation."
        ),
        "component_levels": COMPONENT_LEVELS,
        "level_interpretation": (
            "Diagnostic inputs bracketing the first uncalibrated mechanism; "
            "not physiological constants or acceptance thresholds."
        ),
        "force_observable_contract": {
            "interaction_force_n": (
                "patient joint torque mapped to endpoint force plus declared "
                "controlled interface force"
            ),
            "patient_active_endpoint_force_n": (
                "active patient joint torque mapped to endpoint force"
            ),
            "patient_passive_endpoint_force_n": (
                "passive patient joint torque mapped to endpoint force"
            ),
            "robot_command_force_n": "Cartesian impedance command applied to plant",
            "real_sensor_boundary": (
                "Real Hex_x/Hex_y is a coupled interface measurement; absolute "
                "force equality is not used as a calibration gate in this scan."
            ),
        },
        "conditions": conditions,
        "next_step": "inspect_component_response_before_combining_or_training",
    }
    output = ROOT / "reports" / "E0_GAZE_MOTOR_COMPONENT_RESPONSE_SCAN.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
