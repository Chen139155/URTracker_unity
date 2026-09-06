"""Screen fixed reaction delays for the binary gaze-event mechanism.

This is a paired diagnostic scan, not policy training. Each enabled run is
matched to a disabled-coupling run with the same patient state, gaze stream,
initial condition, and random seed.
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


DELAY_LEVELS_SECONDS = (0.0, 0.02, 0.04, 0.08, 0.12, 0.16)
TRIALS_PER_LEVEL = 4
EPISODE_SECONDS = 15.0
SAMPLE_STEP = 5
HORIZON_STEPS = 5
TRAJECTORY_RADIUS_M = 0.08
REAL_EVENT_LAG_RADIUS_FRACTION = -0.039212
BOOTSTRAP_REPETITIONS = 5_000


def unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-9)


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
        "instant_event": [],
        "event_state": [],
        "delay": [],
        "motor_disturbance": [],
        "endpoint": [],
        "target": [],
        "target_velocity": [],
        "interaction_force": [],
        "active_limited": [],
        "passive_limited": [],
        "robot_limited": [],
    }
    for index in range(config.max_steps):
        _, _, terminated, truncated, info = env.step(action)
        if index % SAMPLE_STEP == 0:
            rows["gaze"].append(info["gaze_motor_input_relative_error"])
            rows["instant_event"].append(
                info["gaze_motor_instantaneous_event_activation"]
            )
            rows["event_state"].append(info["gaze_motor_event_activation"])
            rows["delay"].append(info["gaze_motor_extra_delay_seconds"])
            rows["motor_disturbance"].append(
                info["gaze_motor_patient_disturbance_xy_n"]
            )
            rows["endpoint"].append(info["endpoint_position_m"])
            rows["target"].append(info["target_position_m"])
            rows["target_velocity"].append(info["target_velocity_mps"])
            rows["interaction_force"].append(info["interaction_force_n"])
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


def paired_metrics(
    enabled: dict[str, np.ndarray],
    disabled: dict[str, np.ndarray],
) -> dict[str, float]:
    if not np.array_equal(enabled["gaze"], disabled["gaze"]):
        raise RuntimeError("Paired gaze streams diverged")

    tangent = unit_rows(enabled["target_velocity"])
    enabled_error = enabled["endpoint"] - enabled["target"]
    disabled_error = disabled["endpoint"] - disabled["target"]
    paired_motion_error = np.sum(
        (enabled_error - disabled_error) * tangent,
        axis=1,
    )
    event_state = enabled["event_state"]
    candidates = np.flatnonzero(
        (event_state > 0.0)
        & np.concatenate(([True], event_state[:-1] == 0.0))
    )
    events = [
        int(index)
        for index in candidates
        if index + HORIZON_STEPS < len(paired_motion_error)
    ]
    responses = np.asarray(
        [
            (
                paired_motion_error[index + HORIZON_STEPS]
                - paired_motion_error[index]
            )
            / TRAJECTORY_RADIUS_M
            for index in events
        ],
        dtype=np.float64,
    )
    force_difference = enabled["interaction_force"] - disabled["interaction_force"]
    return {
        "event_count": float(len(events)),
        "event_tangential_change_0_5s_radius_fraction": float(
            np.mean(responses) if len(responses) else 0.0
        ),
        "event_tangential_response_sd": float(
            np.std(responses, ddof=1) if len(responses) > 1 else 0.0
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
        "interaction_force_vector_difference_rms_n": float(
            np.sqrt(np.mean(np.sum(np.square(force_difference), axis=1)))
        ),
        "motor_disturbance_max_n": float(
            np.max(np.linalg.norm(enabled["motor_disturbance"], axis=1))
        ),
        "maximum_applied_delay_seconds": float(np.max(enabled["delay"])),
    }


def bootstrap_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def summarize(rows: list[dict[str, float]], *, seed: int) -> dict[str, object]:
    result: dict[str, object] = {}
    for offset, name in enumerate(rows[0]):
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        result[name] = {
            "mean": float(np.mean(values)),
            "trial_bootstrap_95_interval": bootstrap_mean_interval(
                values,
                seed=seed + offset,
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return result


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    conditions = []
    for level_index, delay in enumerate(DELAY_LEVELS_SECONDS):
        candidate = replace(
            base,
            episode_seconds=EPISODE_SECONDS,
            visual_motor=replace(
                base.visual_motor,
                enabled=True,
                mode="binary_event_delay_v1",
                event_effect_duration_seconds=0.50,
                event_reaction_delay_seconds=delay,
                motor_disturbance_std_n=0.0,
            ),
        )
        control = replace(
            candidate,
            visual_motor=replace(candidate.visual_motor, enabled=False),
        )
        rows = []
        for trial in range(TRIALS_PER_LEVEL):
            seed = 20262001 + trial
            print(
                f"delay={delay:.2f}s trial={trial + 1}/{TRIALS_PER_LEVEL}",
                flush=True,
            )
            rows.append(
                paired_metrics(
                    run_trial(candidate, seed=seed),
                    run_trial(control, seed=seed),
                )
            )
        summary = summarize(rows, seed=20263001 + 100 * level_index)
        response = summary["event_tangential_change_0_5s_radius_fraction"]
        conditions.append(
            {
                "delay_seconds": delay,
                "absolute_target_error": abs(
                    float(response["mean"]) - REAL_EVENT_LAG_RADIUS_FRACTION
                ),
                "summary": summary,
                "paired_trials": rows,
            }
        )

    eligible = [
        condition
        for condition in conditions
        if condition["delay_seconds"] > 0.0
        and condition["summary"]["motor_disturbance_max_n"]["maximum"] == 0.0
        and condition["summary"]["robot_limit_fraction"]["maximum"] == 0.0
        and condition["summary"]
        ["event_tangential_change_0_5s_radius_fraction"]["mean"]
        < 0.0
    ]
    selected = min(eligible, key=lambda row: row["absolute_target_error"]) if eligible else None
    report = {
        "scope": "binary_gaze_event_fixed_delay_screen",
        "training_started": False,
        "mechanism": {
            "event_definition": (
                "current relative gaze error exceeds the preceding 0.5 s "
                "median by the real-data P75 increment"
            ),
            "event_state": "binary",
            "effect_duration_seconds": 0.50,
            "effect": "fixed additional patient reaction delay only",
            "force_injection": False,
        },
        "real_data_target": {
            "event_tangential_change_0_5s_radius_fraction": (
                REAL_EVENT_LAG_RADIUS_FRACTION
            ),
            "source": "reports/E0_GAZE_EVENT_MOTOR_RESPONSE_AUDIT.json",
        },
        "screening_levels_seconds": DELAY_LEVELS_SECONDS,
        "trials_per_level": TRIALS_PER_LEVEL,
        "conditions": conditions,
        "selected_candidate_delay_seconds": (
            selected["delay_seconds"] if selected is not None else None
        ),
        "selection_role": (
            "Exploratory response matching only; the candidate must pass a "
            "separate 32-trial paired validation before becoming the default."
        ),
        "next_step": (
            "run_32_trial_candidate_validation"
            if selected is not None
            else "stop_before_policy_training_and_revise_mechanism"
        ),
    }
    output = ROOT / "reports" / "E0_BINARY_GAZE_EVENT_DELAY_SCREEN.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
