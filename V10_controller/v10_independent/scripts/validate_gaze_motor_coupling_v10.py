"""Validate gaze-conditioned visual-motor coupling without policy training."""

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
SAMPLE_STEP = 5  # 50 Hz environment -> 10 Hz registered-data audit rate.
BOOTSTRAP_REPETITIONS = 5_000
HORIZON_STEPS = 5  # 0.5 s at the retained 10 Hz rate.


def unit_rows(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-9)


def run_trial(config: V10EnvConfig, *, seed: int) -> dict[str, np.ndarray]:
    environment = V10AssistEnv(config, seed=seed)
    options = {
        "ability": 0.80,
        "engagement_level": 0.80,
        "attention_level": 0.50,
        "trajectory_period_seconds": 10.0,
        "initial_phase_rad": float((seed * 0.61803398875) % (2.0 * np.pi)),
        "initial_joint_offset_rad": [0.001, -0.001],
    }
    environment.reset(seed=seed, options=options)
    action = np.zeros(environment.action_space.shape, dtype=np.float32)
    rows: dict[str, list[np.ndarray | float]] = {
        "gaze": [],
        "activation": [],
        "endpoint": [],
        "target": [],
        "target_velocity": [],
        "force": [],
        "offset_task": [],
    }
    for index in range(config.max_steps):
        _, _, terminated, truncated, info = environment.step(action)
        if index % SAMPLE_STEP == 0:
            rows["gaze"].append(info["gaze_motor_input_relative_error"])
            rows["activation"].append(info["gaze_motor_activation"])
            rows["endpoint"].append(info["endpoint_position_m"])
            rows["target"].append(info["target_position_m"])
            rows["target_velocity"].append(info["target_velocity_mps"])
            rows["force"].append(info["interaction_force_n"])
            rows["offset_task"].append(
                info["gaze_motor_target_offset_motion_normal_m"]
            )
        if terminated or truncated:
            break
    environment.close()
    return {name: np.asarray(values) for name, values in rows.items()}


def task_frame(record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tangent = unit_rows(record["target_velocity"])
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    correction = unit_rows(record["target"] - record["endpoint"])
    error = record["endpoint"] - record["target"]
    force = record["force"]
    return {
        "error_motion": np.sum(error * tangent, axis=1),
        "error_normal": np.sum(error * normal, axis=1),
        "error_norm": np.linalg.norm(error, axis=1),
        "force_motion": np.sum(force * tangent, axis=1),
        "force_correction": np.sum(force * correction, axis=1),
        "force_norm": np.linalg.norm(force, axis=1),
    }


def paired_trial_metrics(
    enabled: dict[str, np.ndarray],
    disabled: dict[str, np.ndarray],
) -> dict[str, float]:
    if not np.array_equal(enabled["gaze"], disabled["gaze"]):
        raise RuntimeError("paired gaze streams diverged")
    on = task_frame(enabled)
    off = task_frame(disabled)
    gaze = enabled["gaze"]
    low, high = np.quantile(gaze, [0.25, 0.75])
    low_mask = gaze <= low
    high_mask = gaze >= high

    paired_motion = on["error_motion"] - off["error_motion"]
    paired_normal = on["error_normal"] - off["error_normal"]
    paired_radius = np.hypot(paired_motion, paired_normal)
    low_radius_mean = float(np.mean(paired_radius[low_mask]))
    low_radius_median = float(np.median(paired_radius[low_mask]))
    rows = {
        "high_low_paired_radius_mean_ratio_change": float(
            np.mean(paired_radius[high_mask])
            / max(low_radius_mean, 1e-9)
            - 1.0
        ),
        "high_low_paired_radius_median_ratio_change": float(
            np.median(paired_radius[high_mask])
            / max(low_radius_median, 1e-9)
            - 1.0
        ),
        "high_motion_positive_fraction": float(
            np.mean(paired_motion[high_mask] > 0.0)
        ),
        "high_normal_positive_fraction": float(
            np.mean(paired_normal[high_mask] > 0.0)
        ),
        "high_mean_motion_offset_radius_fraction": float(
            np.mean(paired_motion[high_mask]) / 0.08
        ),
        "high_mean_normal_offset_radius_fraction": float(
            np.mean(paired_normal[high_mask]) / 0.08
        ),
        "mean_activation": float(np.mean(enabled["activation"])),
        "high_activation": float(np.mean(enabled["activation"][high_mask])),
        "low_activation": float(np.mean(enabled["activation"][low_mask])),
    }

    activation = enabled["activation"]
    threshold = float(np.quantile(activation, 0.75))
    onsets = np.flatnonzero(
        (activation[1:] >= threshold) & (activation[:-1] < threshold)
    ) + 1
    onsets = onsets[onsets + HORIZON_STEPS < len(activation)]
    if len(onsets) == 0:
        rows.update(
            {
                "event_count": 0,
                "event_motion_error_change_radius_fraction_0_5s": 0.0,
                "event_force_immediate_change_n_0_1s": 0.0,
                "event_force_peak_change_n_0_5s": 0.0,
            }
        )
        return rows

    motion_response = []
    immediate_force_response = []
    peak_response = []
    for onset in onsets:
        future = onset + HORIZON_STEPS
        motion_response.append(
            (
                (on["error_motion"][future] - on["error_motion"][onset])
                - (off["error_motion"][future] - off["error_motion"][onset])
            )
            / 0.08
        )
        immediate_force_response.append(
            abs(on["force_norm"][onset + 1] - on["force_norm"][onset])
            - abs(off["force_norm"][onset + 1] - off["force_norm"][onset])
        )
        enabled_peak = np.max(
            np.abs(
                on["force_norm"][onset + 1 : future + 1]
                - on["force_norm"][onset]
            )
        )
        disabled_peak = np.max(
            np.abs(
                off["force_norm"][onset + 1 : future + 1]
                - off["force_norm"][onset]
            )
        )
        peak_response.append(enabled_peak - disabled_peak)
    rows.update(
        {
            "event_count": int(len(onsets)),
            "event_motion_error_change_radius_fraction_0_5s": float(
                np.mean(motion_response)
            ),
            "event_force_immediate_change_n_0_1s": float(
                np.mean(immediate_force_response)
            ),
            "event_force_peak_change_n_0_5s": float(np.mean(peak_response)),
        }
    )
    return rows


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
        "positive_trial_fraction": float(np.mean(values > 0.0)),
        "trials": int(len(values)),
    }


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    enabled_config = replace(
        base,
        episode_seconds=25.0,
        visual_motor=replace(base.visual_motor, enabled=True),
    )
    disabled_config = replace(
        enabled_config,
        visual_motor=replace(enabled_config.visual_motor, enabled=False),
    )
    rows = []
    for trial in range(TRIALS):
        seed = 20260801 + trial
        print(f"[{trial + 1:02d}/{TRIALS:02d}] paired seed {seed}", flush=True)
        enabled = run_trial(enabled_config, seed=seed)
        disabled = run_trial(disabled_config, seed=seed)
        rows.append(paired_trial_metrics(enabled, disabled))

    metric_names = [name for name in rows[0] if name != "event_count"]
    summaries = {
        name: bootstrap_summary(
            np.asarray([row[name] for row in rows], dtype=np.float64),
            seed=20261801 + index,
        )
        for index, name in enumerate(metric_names)
    }
    event_count = int(sum(row["event_count"] for row in rows))
    gates = {
        "gaze_activation_separates_quartiles": bool(
            summaries["high_activation"]["mean"]
            > summaries["low_activation"]["mean"]
        ),
        "high_gaze_adds_position_dispersion": bool(
            summaries[
                "high_low_paired_radius_mean_ratio_change"
            ]["trial_bootstrap_95_interval"][0]
            > 0.0
        ),
        "no_fixed_normal_direction": bool(
            0.40
            <= summaries["high_normal_positive_fraction"]["mean"]
            <= 0.60
        ),
        "event_produces_tangential_lag": bool(
            summaries[
                "event_motion_error_change_radius_fraction_0_5s"
            ]["trial_bootstrap_95_interval"][1]
            < 0.0
        ),
        "event_produces_force_impulse": bool(
            summaries["event_force_immediate_change_n_0_1s"][
                "trial_bootstrap_95_interval"
            ][0]
            > 0.0
            and 0.078
            <= summaries["event_force_immediate_change_n_0_1s"]["mean"]
            <= 0.207
        ),
    }
    report = {
        "scope": "paired_gaze_motor_mechanism_validation",
        "training_started": False,
        "trials": TRIALS,
        "event_count": event_count,
        "configuration": {
            "gaze_motor": vars(enabled_config.visual_motor),
            "ability": 0.80,
            "engagement": 0.80,
            "fixed_policy_action": "zero residual action",
        },
        "empirical_targets": {
            "high_low_position_dispersion_mean_ratio_change": 0.163,
            "event_tangential_lag_at_0_5s_radius_fraction": -0.0203,
            "immediate_interaction_force_change_n_0_1s": {
                "mean": 0.139,
                "trial_bootstrap_95_interval": [0.078, 0.207]
            },
            "distribution": "zero-mean heavy-tailed; no fixed normal direction",
        },
        "summaries": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "run_factorial_audit_without_SAC_training"
            if all(gates.values())
            else "stop_and_revise_gaze_motor_mechanism"
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_MOTOR_COUPLING_VALIDATION.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
