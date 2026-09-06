"""Compare sustained normal gaze with sustained gaze deviation at fixed motor participation."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateGazeEventTargetUncertaintyEnv,
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


OUTPUT = ROOT / "reports" / "E0_CANDIDATE_SUSTAINED_GAZE_EFFECT_AUDIT.json"
ABILITIES = (0.20, 0.50, 0.80)
PHASES_RAD = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
REPLICATES = 3
EVENT_ONSET_SECONDS = 2.0
MOTOR_EXPRESSION_DELAY_SECONDS = 0.08
SUSTAINED_WINDOW_START_SECONDS = 2.58
EPISODE_SECONDS = 7.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distribution(values) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "variance": float(np.var(array)),
        "standard_deviation": float(np.std(array)),
        "q05": float(np.quantile(array, 0.05)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "q95": float(np.quantile(array, 0.95)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _profiles():
    profiles = build_behavior_archetypes(
        lapse_onset_seconds=EVENT_ONSET_SECONDS,
        recover_after_seconds=1.0,
        recurrent_gap_seconds=1.5,
        motor_expression_delay_seconds=MOTOR_EXPRESSION_DELAY_SECONDS,
    )
    return {
        profile.name: profile
        for profile in profiles
        if profile.name
        in {"stable_high_participation", "single_lapse_then_persistent_low"}
    }


def _config() -> V10EnvConfig:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    return replace(
        base,
        episode_seconds=EPISODE_SECONDS,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
            event_duration_seconds_quantiles=(10.0, 12.0, 14.0),
            minimum_event_duration_seconds=10.0,
        ),
    )


def _task_frame(info: dict) -> tuple[np.ndarray, np.ndarray]:
    velocity = np.asarray(info["target_velocity_mps"], dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    motion = (
        velocity / speed
        if speed > 1e-12
        else np.array([1.0, 0.0], dtype=np.float64)
    )
    normal = np.array([-motion[1], motion[0]], dtype=np.float64)
    return motion, normal


def _sample_metrics(info: dict) -> dict[str, float]:
    motion, normal = _task_frame(info)
    error = np.asarray(info["target_position_m"]) - np.asarray(
        info["endpoint_position_m"]
    )
    patient_force = np.asarray(info["patient_active_endpoint_force_n"])
    interaction_force = np.asarray(info["interaction_force_n"])
    return {
        "tracking_error_norm_m": float(np.linalg.norm(error)),
        "position_error_motion_m": float(np.dot(error, motion)),
        "position_error_normal_m": float(np.dot(error, normal)),
        "patient_force_norm_n": float(np.linalg.norm(patient_force)),
        "patient_force_motion_n": float(np.dot(patient_force, motion)),
        "patient_force_normal_n": float(np.dot(patient_force, normal)),
        "interaction_force_norm_n": float(np.linalg.norm(interaction_force)),
        "interaction_force_motion_n": float(np.dot(interaction_force, motion)),
        "interaction_force_normal_n": float(np.dot(interaction_force, normal)),
    }


def _run_pair(config, *, ability: float, phase: float, seed: int) -> dict:
    profiles = _profiles()
    stable = profiles["stable_high_participation"]
    persistent = profiles["single_lapse_then_persistent_low"]
    common = {
        "config": config,
        "ability": ability,
        "low_participation_recruitment_fraction": 0.0,
        "seed": seed,
    }
    normal = CandidateParticipationDynamicsEnv(
        profile=stable,
        motor_profile=stable,
        **common,
    )
    deviated = CandidateGazeEventTargetUncertaintyEnv(
        profile=persistent,
        motor_profile=stable,
        **common,
    )
    options = {
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": phase,
        "initial_joint_offset_rad": [0.01, -0.01],
    }
    normal.reset(seed=seed, options=options)
    deviated.reset(seed=seed, options=options)
    zero = np.zeros(1, dtype=np.float32)
    values = {"normal_gaze": {}, "persistent_deviation": {}}
    first_expression = None
    pre_expression_max_position_difference = 0.0
    offset_active_samples = 0
    sustained_samples = 0
    maximum_offset_norm = 0.0
    maximum_direct_disturbance = 0.0
    maximum_extra_delay = 0.0
    force_limited = False
    numerical_failure = False

    while deviated.time_seconds < EPISODE_SECONDS - 1e-12:
        _, _, term_normal, trunc_normal, info_normal = normal.step(zero)
        _, _, term_deviated, trunc_deviated, info_deviated = deviated.step(zero)
        numerical_failure |= bool(term_normal or term_deviated)
        if trunc_normal or trunc_deviated:
            break
        offset_norm = float(
            np.linalg.norm(info_deviated["gaze_motor_target_offset_xy_m"])
        )
        if first_expression is None and offset_norm > 1e-12:
            first_expression = float(info_deviated["time_seconds"])
        if first_expression is None:
            pre_expression_max_position_difference = max(
                pre_expression_max_position_difference,
                float(
                    np.linalg.norm(
                        np.asarray(info_deviated["endpoint_position_m"])
                        - np.asarray(info_normal["endpoint_position_m"])
                    )
                ),
            )
        if float(info_deviated["time_seconds"]) >= SUSTAINED_WINDOW_START_SECONDS:
            sustained_samples += 1
            offset_active_samples += int(offset_norm > 1e-12)
            for label, info in (
                ("normal_gaze", info_normal),
                ("persistent_deviation", info_deviated),
            ):
                for name, value in _sample_metrics(info).items():
                    values[label].setdefault(name, []).append(value)
        maximum_offset_norm = max(maximum_offset_norm, offset_norm)
        maximum_direct_disturbance = max(
            maximum_direct_disturbance,
            float(
                np.linalg.norm(
                    info_deviated["gaze_motor_patient_disturbance_xy_n"]
                )
            ),
        )
        maximum_extra_delay = max(
            maximum_extra_delay,
            float(info_deviated["gaze_motor_extra_delay_seconds"]),
        )
        force_limited |= bool(info_normal["robot_force_limited"])
        force_limited |= bool(info_deviated["robot_force_limited"])

    normal.close()
    deviated.close()
    distributions = {
        label: {name: _distribution(samples) for name, samples in metrics.items()}
        for label, metrics in values.items()
    }
    differences = {}
    for name in values["normal_gaze"]:
        normal_array = np.asarray(values["normal_gaze"][name])
        deviated_array = np.asarray(values["persistent_deviation"][name])
        differences[name] = {
            "mean_difference": float(np.mean(deviated_array) - np.mean(normal_array)),
            "variance_difference": float(np.var(deviated_array) - np.var(normal_array)),
            "paired_absolute_difference_mean": float(
                np.mean(np.abs(deviated_array - normal_array))
            ),
        }
    return {
        "ability": ability,
        "initial_phase_rad": phase,
        "seed": seed,
        "first_expression_time_seconds": first_expression,
        "pre_expression_max_position_difference_m": (
            pre_expression_max_position_difference
        ),
        "sustained_sample_count": sustained_samples,
        "sustained_offset_active_fraction": (
            offset_active_samples / sustained_samples
        ),
        "maximum_target_offset_norm_m": maximum_offset_norm,
        "maximum_direct_motor_disturbance_n": maximum_direct_disturbance,
        "maximum_extra_patient_delay_seconds": maximum_extra_delay,
        "robot_force_limited": force_limited,
        "numerical_failure": numerical_failure,
        "distributions": distributions,
        "persistent_minus_normal": differences,
    }


def main() -> None:
    protected = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected.items()}
    config = _config()
    rows = []
    index = 0
    for ability in ABILITIES:
        for phase in PHASES_RAD:
            for _ in range(REPLICATES):
                rows.append(
                    _run_pair(
                        config,
                        ability=ability,
                        phase=phase,
                        seed=4100 + index,
                    )
                )
                index += 1
    hashes_after = {name: _sha256(path) for name, path in protected.items()}

    metric_names = tuple(rows[0]["persistent_minus_normal"])
    pooled_differences = {
        name: {
            quantity: _distribution(
                [row["persistent_minus_normal"][name][quantity] for row in rows]
            )
            for quantity in (
                "mean_difference",
                "variance_difference",
                "paired_absolute_difference_mean",
            )
        }
        for name in metric_names
    }
    tracking_mean = pooled_differences["tracking_error_norm_m"]["mean_difference"]
    tracking_variance = pooled_differences["tracking_error_norm_m"][
        "variance_difference"
    ]
    position_component_variance = max(
        pooled_differences["position_error_motion_m"]["variance_difference"]["mean"],
        pooled_differences["position_error_normal_m"]["variance_difference"]["mean"],
    )
    patient_force_change = max(
        pooled_differences["patient_force_motion_n"][
            "paired_absolute_difference_mean"
        ]["mean"],
        pooled_differences["patient_force_normal_n"][
            "paired_absolute_difference_mean"
        ]["mean"],
    )
    interaction_force_change = max(
        pooled_differences["interaction_force_motion_n"][
            "paired_absolute_difference_mean"
        ]["mean"],
        pooled_differences["interaction_force_normal_n"][
            "paired_absolute_difference_mean"
        ]["mean"],
    )
    gates = {
        "expression_starts_after_registered_delay": all(
            row["first_expression_time_seconds"] is not None
            and 2.08 - 1e-12 <= row["first_expression_time_seconds"] <= 2.12
            for row in rows
        ),
        "physical_paths_identical_before_expression": all(
            row["pre_expression_max_position_difference_m"] <= 1e-12
            for row in rows
        ),
        "uncertainty_persists_during_sustained_no_look_window": all(
            row["sustained_offset_active_fraction"] >= 0.99 for row in rows
        ),
        "endpoint_error_mean_or_variance_increases": (
            tracking_mean["mean"] > 0.0
            or tracking_variance["mean"] > 0.0
            or position_component_variance > 0.0
        ),
        "patient_force_distribution_changes": patient_force_change > 1e-6,
        "interaction_force_distribution_changes": interaction_force_change > 1e-6,
        "twenty_millimetre_target_offset_cap_respected": all(
            row["maximum_target_offset_norm_m"] <= 0.020 + 1e-12
            for row in rows
        ),
        "no_direct_force_or_extra_delay": all(
            row["maximum_direct_motor_disturbance_n"] <= 1e-12
            and row["maximum_extra_patient_delay_seconds"] <= 1e-12
            for row in rows
        ),
        "no_robot_force_limit_or_numerical_failure": all(
            not row["robot_force_limited"] and not row["numerical_failure"]
            for row in rows
        ),
        "protected_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "sustained_normal_gaze_vs_persistent_deviation_at_fixed_motor_participation",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "contract": "docs/V10_CANDIDATE_GAZE_EVENT_TARGET_UNCERTAINTY_CONTRACT.md",
        "training_started": False,
        "comparison_contract": {
            "normal_gaze": "stable gaze; high motor participation",
            "persistent_deviation": (
                "gaze lapse from 2.0 s onward; high motor participation held fixed"
            ),
            "motor_expression_delay_seconds": MOTOR_EXPRESSION_DELAY_SECONDS,
            "sustained_window_seconds": [
                SUSTAINED_WINDOW_START_SECONDS,
                EPISODE_SECONDS,
            ],
            "robot_action": "zero residual action in both conditions",
        },
        "case_axes": {
            "abilities": list(ABILITIES),
            "initial_phases_rad": list(PHASES_RAD),
            "replicates_per_ability_phase": REPLICATES,
        },
        "case_count": len(rows),
        "pooled_casewise_distribution_differences": pooled_differences,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "sustained_gaze_mechanism_ready_for_separate_visibility_ablation"
            if all(gates.values())
            else "stop_before_visibility_ablation_and_learning"
        ),
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                "case_count": len(rows),
                "tracking_error": pooled_differences["tracking_error_norm_m"],
                "position_error_motion": pooled_differences[
                    "position_error_motion_m"
                ],
                "position_error_normal": pooled_differences[
                    "position_error_normal_m"
                ],
                "patient_force_norm": pooled_differences["patient_force_norm_n"],
                "interaction_force_norm": pooled_differences[
                    "interaction_force_norm_n"
                ],
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
