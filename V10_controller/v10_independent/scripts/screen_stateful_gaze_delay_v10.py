"""Screen reaction delay for the stateful 25 Hz gaze-deviation mechanism.

The screen compares enabled and disabled visual-motor coupling with identical
gaze states and random seeds. Recovery acceleration is set to zero so this
stage identifies only the motor consequence of the reaction delay.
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
TRIALS_PER_LEVEL = 6
EPISODE_SECONDS = 15.0
HORIZON_SECONDS = 0.50
REAL_RESPONSE_MEAN = -0.04327129487115152
REAL_RESPONSE_INTERVAL = (-0.05703754023716523, -0.029477612277955537)
BOOTSTRAP_REPETITIONS = 5_000


def _unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-9)


def _run_trial(config: V10EnvConfig, *, seed: int) -> dict[str, np.ndarray]:
    env = V10AssistEnv(config, seed=seed)
    env.reset(
        seed=seed,
        options={
            "ability": 0.80,
            "engagement_level": 0.80,
            "attention_level": 0.20,
            "trajectory_period_seconds": 10.0,
            "initial_phase_rad": float((seed * 0.61803398875) % (2.0 * np.pi)),
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    rows: dict[str, list[np.ndarray | float]] = {
        "gaze": [],
        "gaze_state": [],
        "event_onset": [],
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
    for _ in range(config.max_steps):
        _, _, terminated, truncated, info = env.step(action)
        rows["gaze"].append(info["gaze_motor_input_relative_error"])
        rows["gaze_state"].append(
            float(info["gaze_attention_state"] == "deviated")
        )
        rows["event_onset"].append(
            float(info["gaze_deviation_event_onset"])
        )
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


def _paired_metrics(
    enabled: dict[str, np.ndarray],
    disabled: dict[str, np.ndarray],
    *,
    outer_dt_seconds: float,
    trajectory_radius_m: float,
) -> dict[str, float]:
    if not np.array_equal(enabled["gaze"], disabled["gaze"]):
        raise RuntimeError("paired gaze samples diverged during delay screen")
    if not np.array_equal(enabled["event_onset"], disabled["event_onset"]):
        raise RuntimeError("paired gaze event onsets diverged during delay screen")
    if not np.array_equal(enabled["gaze_state"], disabled["gaze_state"]):
        raise RuntimeError("paired gaze states diverged during delay screen")

    horizon_steps = int(round(HORIZON_SECONDS / outer_dt_seconds))
    tangent = _unit_rows(enabled["target_velocity"])
    enabled_error = enabled["endpoint"] - enabled["target"]
    disabled_error = disabled["endpoint"] - disabled["target"]
    paired_motion_error = np.sum(
        (enabled_error - disabled_error) * tangent,
        axis=1,
    )
    event_indices = [
        int(index)
        for index in np.flatnonzero(enabled["event_onset"] > 0.0)
        if index + horizon_steps < len(paired_motion_error)
    ]
    responses = np.asarray(
        [
            (
                paired_motion_error[index + horizon_steps]
                - paired_motion_error[index]
            )
            / trajectory_radius_m
            for index in event_indices
        ],
        dtype=np.float64,
    )
    force_difference = enabled["interaction_force"] - disabled["interaction_force"]
    return {
        "event_count": float(len(event_indices)),
        "event_tangential_change_0_5s_radius_fraction": float(
            np.mean(responses) if len(responses) else np.nan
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
        "deviated_state_fraction": float(np.mean(enabled["gaze_state"])),
    }


def _bootstrap_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _summarize(rows: list[dict[str, float]], *, seed: int) -> dict[str, object]:
    result: dict[str, object] = {}
    for offset, name in enumerate(rows[0]):
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        result[name] = {
            "mean": float(np.mean(values)),
            "trial_bootstrap_95_interval": _bootstrap_mean_interval(
                values,
                seed=seed + offset,
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return result


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    conditions: list[dict[str, object]] = []
    for level_index, delay in enumerate(DELAY_LEVELS_SECONDS):
        candidate = replace(
            base,
            episode_seconds=EPISODE_SECONDS,
            gaze=replace(base.gaze, recovery_withdrawal_gain=0.0),
            visual_motor=replace(
                base.visual_motor,
                enabled=True,
                mode="gaze_state_delay_v2",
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
            seed = 20269001 + trial
            print(
                f"delay={delay:.2f}s trial={trial + 1}/{TRIALS_PER_LEVEL}",
                flush=True,
            )
            rows.append(
                _paired_metrics(
                    _run_trial(candidate, seed=seed),
                    _run_trial(control, seed=seed),
                    outer_dt_seconds=candidate.outer_dt,
                    trajectory_radius_m=candidate.trajectory.radius_m,
                )
            )
        summary = _summarize(rows, seed=20270001 + 100 * level_index)
        response = summary["event_tangential_change_0_5s_radius_fraction"]
        conditions.append(
            {
                "delay_seconds": delay,
                "absolute_target_error": abs(
                    float(response["mean"]) - REAL_RESPONSE_MEAN
                ),
                "summary": summary,
                "paired_trials": rows,
            }
        )

    eligible = [
        condition
        for condition in conditions
        if condition["delay_seconds"] > 0.0
        and condition["summary"]["event_count"]["minimum"] > 0.0
        and condition["summary"]["motor_disturbance_max_n"]["maximum"] == 0.0
        and condition["summary"]["robot_limit_fraction"]["maximum"] == 0.0
        and condition["summary"]
        ["event_tangential_change_0_5s_radius_fraction"]
        ["trial_bootstrap_95_interval"][1]
        < 0.0
        and REAL_RESPONSE_INTERVAL[0]
        <= condition["summary"]
        ["event_tangential_change_0_5s_radius_fraction"]["mean"]
        <= REAL_RESPONSE_INTERVAL[1]
    ]
    selected = (
        min(eligible, key=lambda row: row["absolute_target_error"])
        if eligible
        else None
    )
    report = {
        "scope": "stateful_gaze_event_reaction_delay_screen",
        "training_started": False,
        "mechanism": {
            "gaze_clock_hz": base.gaze.update_hz,
            "gaze_state": "binary normal/deviated",
            "event_duration": "P90 empirical state-duration distribution",
            "effect": "fixed patient reaction delay throughout deviated state",
            "force_injection": False,
            "recovery_withdrawal_gain_during_identification": 0.0,
        },
        "real_data_target": {
            "event_tangential_change_0_5s_radius_fraction": REAL_RESPONSE_MEAN,
            "trial_bootstrap_95_interval": list(REAL_RESPONSE_INTERVAL),
            "source": "reports/E0_GAZE_STATE_25HZ_CALIBRATION.json",
        },
        "screening_levels_seconds": list(DELAY_LEVELS_SECONDS),
        "trials_per_level": TRIALS_PER_LEVEL,
        "conditions": conditions,
        "selected_candidate_delay_seconds": (
            None if selected is None else selected["delay_seconds"]
        ),
        "selection_rule": (
            "nonzero delay, every trial has an event, paired response interval "
            "is below zero, mean lies in the measured interval, no direct "
            "force injection or robot limiting, then minimum absolute error "
            "to the measured mean"
        ),
        "next_step": (
            "independent stateful-delay validation"
            if selected is not None
            else "stop before policy training and revise motor coupling"
        ),
    }
    output = ROOT / "reports" / "E0_STATEFUL_GAZE_DELAY_SCREEN.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)
    print(
        json.dumps(
            {
                "selected_candidate_delay_seconds": report[
                    "selected_candidate_delay_seconds"
                ],
                "next_step": report["next_step"],
            },
            indent=2,
        ),
        flush=True,
    )
    if selected is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
