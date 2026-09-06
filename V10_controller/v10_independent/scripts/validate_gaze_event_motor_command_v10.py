"""Validate event-driven gaze-to-motor coupling before policy training."""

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


TRIALS = 32
SAMPLE_STEP = 5
HORIZON_STEPS = 5
BOOTSTRAP_REPETITIONS = 5_000
CANDIDATE_MOTOR_DISTURBANCE_STD_N = 0.50
TRAJECTORY_RADIUS_M = 0.08


def unit_rows(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-9)


def run_trial(config: V10EnvConfig, *, seed: int) -> dict[str, np.ndarray]:
    env = V10AssistEnv(config, seed=seed)
    env.reset(
        seed=seed,
        options={
            "ability": 0.80,
            "engagement_level": 0.80,
            "attention_level": 0.50,
            "trajectory_period_seconds": 10.0,
            "initial_phase_rad": float((seed * 0.61803398875) % (2.0 * np.pi)),
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    rows: dict[str, list[np.ndarray | float]] = {
        "gaze": [],
        "increment": [],
        "instant_activation": [],
        "event_activation": [],
        "disturbance": [],
        "endpoint": [],
        "target": [],
        "target_velocity": [],
        "force": [],
        "active_limited": [],
        "passive_limited": [],
        "robot_limited": [],
    }
    for index in range(config.max_steps):
        _, _, terminated, truncated, info = env.step(action)
        if index % SAMPLE_STEP == 0:
            rows["gaze"].append(info["gaze_motor_input_relative_error"])
            rows["increment"].append(
                info["gaze_motor_increment_relative_error"]
            )
            rows["instant_activation"].append(
                info["gaze_motor_instantaneous_event_activation"]
            )
            rows["event_activation"].append(
                info["gaze_motor_event_activation"]
            )
            rows["disturbance"].append(
                info["gaze_motor_patient_disturbance_xy_n"]
            )
            rows["endpoint"].append(info["endpoint_position_m"])
            rows["target"].append(info["target_position_m"])
            rows["target_velocity"].append(info["target_velocity_mps"])
            rows["force"].append(info["interaction_force_n"])
            rows["active_limited"].append(
                float(info["patient_active_torque_limited"])
            )
            rows["passive_limited"].append(
                float(info["patient_passive_torque_limited"])
            )
            rows["robot_limited"].append(float(info["robot_force_limited"]))
        if terminated or truncated:
            break
    env.close()
    return {name: np.asarray(values) for name, values in rows.items()}


def task_frame(record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tangent = unit_rows(record["target_velocity"])
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    error = record["endpoint"] - record["target"]
    return {
        "error_motion": np.sum(error * tangent, axis=1),
        "error_normal": np.sum(error * normal, axis=1),
        "force_norm": np.linalg.norm(record["force"], axis=1),
    }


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
    paired_motion = on["error_motion"] - off["error_motion"]
    paired_normal = on["error_normal"] - off["error_normal"]
    paired_radius = np.hypot(paired_motion, paired_normal)

    event_candidates = np.flatnonzero(enabled["instant_activation"] > 0.0)
    events = []
    last_event = -HORIZON_STEPS
    for index in event_candidates:
        if index - last_event < HORIZON_STEPS:
            continue
        if index + HORIZON_STEPS >= len(paired_motion):
            continue
        events.append(int(index))
        last_event = int(index)
    motion_response = []
    force_response = []
    for event in events:
        future = event + HORIZON_STEPS
        motion_response.append(
            (paired_motion[future] - paired_motion[event])
            / TRAJECTORY_RADIUS_M
        )
        force_response.append(
            abs(on["force_norm"][event + 1] - on["force_norm"][event])
            - abs(off["force_norm"][event + 1] - off["force_norm"][event])
        )

    quiet = (
        enabled["increment"]
        <= 0.10312053719971924 + np.finfo(np.float64).eps
    )
    return {
        "event_count": float(len(events)),
        "quiet_instant_activation_max": float(
            np.max(enabled["instant_activation"][quiet]) if np.any(quiet) else 0.0
        ),
        "mean_event_activation": float(np.mean(enabled["event_activation"])),
        "nonzero_event_activation_fraction": float(
            np.mean(enabled["event_activation"] > 0.0)
        ),
        "input_disturbance_rms_n": float(
            np.sqrt(np.mean(np.sum(np.square(enabled["disturbance"]), axis=1)))
        ),
        "high_low_paired_position_dispersion_ratio_change": float(
            np.mean(paired_radius[high])
            / max(float(np.mean(paired_radius[low])), 1e-9)
            - 1.0
        ),
        "high_normal_positive_fraction": float(
            np.mean(paired_normal[high] > 0.0)
        ),
        "event_motion_change_radius_fraction_0_5s": float(
            np.mean(motion_response) if motion_response else 0.0
        ),
        "event_force_change_n_0_1s": float(
            np.mean(force_response) if force_response else 0.0
        ),
        "interaction_force_vector_difference_rms_n": float(
            np.sqrt(
                np.mean(
                    np.sum(
                        np.square(enabled["force"] - disabled["force"]),
                        axis=1,
                    )
                )
            )
        ),
        "active_limit_fraction_change": float(
            np.mean(enabled["active_limited"])
            - np.mean(disabled["active_limited"])
        ),
        "passive_limit_fraction_change": float(
            np.mean(enabled["passive_limited"])
            - np.mean(disabled["passive_limited"])
        ),
        "robot_limit_fraction": float(np.mean(enabled["robot_limited"])),
    }


def bootstrap_summary(values: np.ndarray, *, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return {
        "mean": float(np.mean(values)),
        "trial_bootstrap_95_interval": [
            float(value) for value in np.quantile(draws, [0.025, 0.975])
        ],
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "trials": int(len(values)),
    }


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    candidate = replace(
        base,
        episode_seconds=25.0,
        visual_motor=replace(
            base.visual_motor,
            enabled=True,
            mode="event_motor_command_v1",
            motor_disturbance_std_n=CANDIDATE_MOTOR_DISTURBANCE_STD_N,
        ),
    )
    control = replace(
        candidate,
        visual_motor=replace(candidate.visual_motor, enabled=False),
    )
    rows = []
    for trial in range(TRIALS):
        seed = 20260901 + trial
        print(f"[{trial + 1:02d}/{TRIALS:02d}] paired seed {seed}", flush=True)
        rows.append(
            paired_metrics(
                run_trial(candidate, seed=seed),
                run_trial(control, seed=seed),
            )
        )
    names = rows[0].keys()
    summaries = {
        name: bootstrap_summary(
            np.asarray([row[name] for row in rows], dtype=np.float64),
            seed=20261901 + index,
        )
        for index, name in enumerate(names)
    }
    gates = {
        "quiet_gaze_has_no_new_event": bool(
            summaries["quiet_instant_activation_max"]["maximum"] == 0.0
        ),
        "high_gaze_adds_position_dispersion": bool(
            summaries["high_low_paired_position_dispersion_ratio_change"]
            ["trial_bootstrap_95_interval"][0]
            > 0.0
        ),
        "no_fixed_normal_direction": bool(
            summaries["high_normal_positive_fraction"]
            ["trial_bootstrap_95_interval"][0]
            <= 0.5
            <= summaries["high_normal_positive_fraction"]
            ["trial_bootstrap_95_interval"][1]
        ),
        "event_reproduces_tangential_lag": bool(
            summaries["event_motion_change_radius_fraction_0_5s"]
            ["trial_bootstrap_95_interval"][1]
            < 0.0
        ),
        "no_robot_force_limiting": bool(
            summaries["robot_limit_fraction"]["maximum"] == 0.0
        ),
    }
    report = {
        "scope": "event_driven_gaze_motor_command_validation",
        "training_started": False,
        "trials": TRIALS,
        "candidate_motor_disturbance_std_n": CANDIDATE_MOTOR_DISTURBANCE_STD_N,
        "event_scale_evidence": "reports/E0_GAZE_EVENT_SCALE_AUDIT.json",
        "configuration": vars(candidate.visual_motor),
        "empirical_targets": {
            "high_low_position_dispersion_ratio_change": 0.163,
            "event_tangential_lag_at_0_5s_radius_fraction": -0.0203,
            "force_boundary": (
                "reported for scale diagnostics only because simulated and "
                "real force observables are not identical"
            ),
        },
        "summaries": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "write_candidate_to_default_and_run_factorial_audit"
            if all(gates.values())
            else "stop_before_factorial_audit_or_policy_training"
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_EVENT_MOTOR_COMMAND_VALIDATION.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
