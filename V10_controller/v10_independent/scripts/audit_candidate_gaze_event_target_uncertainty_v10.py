"""Audit delayed gaze-event target uncertainty before any policy learning."""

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


OUTPUT = ROOT / "reports" / "E0_CANDIDATE_GAZE_EVENT_TARGET_UNCERTAINTY_AUDIT.json"
ABILITIES = (0.20, 0.50, 0.80)
LOW_RECRUITMENT_FRACTIONS = (0.25, 0.50, 0.75)
PHASES_RAD = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
EVENT_ONSET_SECONDS = 2.0
AUDIT_END_SECONDS = 2.60


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _profile():
    return next(
        profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=EVENT_ONSET_SECONDS,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
        if profile.name == "single_lapse_then_persistent_low"
    )


def _config() -> V10EnvConfig:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    return replace(
        base,
        episode_seconds=3.0,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
            event_duration_seconds_quantiles=(10.0, 12.0, 14.0),
            minimum_event_duration_seconds=10.0,
        ),
    )


def _run_pair(
    *,
    config: V10EnvConfig,
    ability: float,
    low_fraction: float,
    phase: float,
    seed: int,
) -> dict:
    common = {
        "config": config,
        "profile": _profile(),
        "ability": ability,
        "low_participation_recruitment_fraction": low_fraction,
        "seed": seed,
    }
    reference = CandidateParticipationDynamicsEnv(**common)
    candidate = CandidateGazeEventTargetUncertaintyEnv(**common)
    options = {
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": phase,
        "initial_joint_offset_rad": [0.01, -0.01],
    }
    reference.reset(seed=seed, options=options)
    candidate.reset(seed=seed, options=options)
    zero = np.zeros(1, dtype=np.float32)
    first_expression_time = None
    pre_expression_max_observation_difference = 0.0
    pre_expression_max_position_difference_m = 0.0
    post_reference_squared_errors = []
    post_candidate_squared_errors = []
    post_endpoint_separations_m = []
    offset_motion_normal_m = []
    offset_norms_m = []
    activations = []
    increments = []
    direct_disturbance_max_n = 0.0
    extra_delay_max_seconds = 0.0
    force_limited = False
    numerical_failure = False

    while candidate.time_seconds < AUDIT_END_SECONDS - 1e-12:
        obs_ref, _, term_ref, trunc_ref, info_ref = reference.step(zero)
        obs_can, _, term_can, trunc_can, info_can = candidate.step(zero)
        numerical_failure |= bool(term_ref or term_can)
        if trunc_ref or trunc_can:
            break
        offset = np.asarray(info_can["gaze_motor_target_offset_xy_m"])
        offset_norm = float(np.linalg.norm(offset))
        if first_expression_time is None and offset_norm > 1e-12:
            first_expression_time = float(info_can["time_seconds"])
        if first_expression_time is None:
            pre_expression_max_observation_difference = max(
                pre_expression_max_observation_difference,
                float(np.max(np.abs(obs_can - obs_ref))),
            )
            pre_expression_max_position_difference_m = max(
                pre_expression_max_position_difference_m,
                float(
                    np.linalg.norm(
                        np.asarray(info_can["endpoint_position_m"])
                        - np.asarray(info_ref["endpoint_position_m"])
                    )
                ),
            )
        if float(info_can["time_seconds"]) >= EVENT_ONSET_SECONDS + 0.08:
            reference_error = float(
                np.linalg.norm(
                    np.asarray(info_ref["target_position_m"])
                    - np.asarray(info_ref["endpoint_position_m"])
                )
            )
            candidate_error = float(
                np.linalg.norm(
                    np.asarray(info_can["target_position_m"])
                    - np.asarray(info_can["endpoint_position_m"])
                )
            )
            post_reference_squared_errors.append(reference_error**2)
            post_candidate_squared_errors.append(candidate_error**2)
            post_endpoint_separations_m.append(
                float(
                    np.linalg.norm(
                        np.asarray(info_can["endpoint_position_m"])
                        - np.asarray(info_ref["endpoint_position_m"])
                    )
                )
            )
            if offset_norm > 1e-12:
                offset_motion_normal_m.append(
                    np.asarray(
                        info_can["gaze_motor_target_offset_motion_normal_m"]
                    ).tolist()
                )
                offset_norms_m.append(offset_norm)
                activations.append(float(info_can["gaze_motor_activation"]))
                increments.append(
                    float(info_can["gaze_motor_increment_relative_error"])
                )
        direct_disturbance_max_n = max(
            direct_disturbance_max_n,
            float(
                np.linalg.norm(
                    info_can["gaze_motor_patient_disturbance_xy_n"]
                )
            ),
        )
        extra_delay_max_seconds = max(
            extra_delay_max_seconds,
            float(info_can["gaze_motor_extra_delay_seconds"]),
        )
        force_limited |= bool(info_ref["robot_force_limited"])
        force_limited |= bool(info_can["robot_force_limited"])

    reference.close()
    candidate.close()
    reference_rms = float(np.sqrt(np.mean(post_reference_squared_errors)))
    candidate_rms = float(np.sqrt(np.mean(post_candidate_squared_errors)))
    return {
        "ability": ability,
        "low_recruitment_fraction": low_fraction,
        "initial_phase_rad": phase,
        "seed": seed,
        "first_expression_time_seconds": first_expression_time,
        "pre_expression_max_observation_difference": (
            pre_expression_max_observation_difference
        ),
        "pre_expression_max_position_difference_m": (
            pre_expression_max_position_difference_m
        ),
        "post_reference_tracking_error_rms_m": reference_rms,
        "post_candidate_tracking_error_rms_m": candidate_rms,
        "candidate_minus_reference_tracking_error_rms_m": (
            candidate_rms - reference_rms
        ),
        "post_endpoint_separation_m": _summary(post_endpoint_separations_m),
        "nonzero_offset_motion_normal_m": offset_motion_normal_m,
        "nonzero_offset_norm_m": _summary(offset_norms_m),
        "activation": _summary(activations),
        "gaze_increment_relative_error": _summary(increments),
        "direct_disturbance_max_n": direct_disturbance_max_n,
        "extra_delay_max_seconds": extra_delay_max_seconds,
        "robot_force_limited": force_limited,
        "numerical_failure": numerical_failure,
    }


def main() -> None:
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
        "historical_candidate_test": (
            ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_CRITIC_SMOKE.json"
        ),
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    config = _config()
    rows = []
    case_index = 0
    for ability in ABILITIES:
        for low_fraction in LOW_RECRUITMENT_FRACTIONS:
            for phase in PHASES_RAD:
                rows.append(
                    _run_pair(
                        config=config,
                        ability=ability,
                        low_fraction=low_fraction,
                        phase=phase,
                        seed=3100 + case_index,
                    )
                )
                case_index += 1

    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    offsets = np.concatenate(
        [np.asarray(row["nonzero_offset_motion_normal_m"]) for row in rows],
        axis=0,
    )
    offset_norms = np.linalg.norm(offsets, axis=1)
    rms_changes = [
        row["candidate_minus_reference_tracking_error_rms_m"] for row in rows
    ]
    endpoint_separation_maxima = [
        row["post_endpoint_separation_m"]["maximum"] for row in rows
    ]
    first_times = [row["first_expression_time_seconds"] for row in rows]
    direction = {
        "sample_count": int(offsets.shape[0]),
        "mean_motion_m": float(np.mean(offsets[:, 0])),
        "mean_normal_m": float(np.mean(offsets[:, 1])),
        "std_motion_m": float(np.std(offsets[:, 0])),
        "std_normal_m": float(np.std(offsets[:, 1])),
        "motion_positive_fraction": float(np.mean(offsets[:, 0] > 0.0)),
        "normal_positive_fraction": float(np.mean(offsets[:, 1] > 0.0)),
    }
    pooled_reference_squared = []
    pooled_candidate_squared = []
    for row in rows:
        pooled_reference_squared.append(
            row["post_reference_tracking_error_rms_m"] ** 2
        )
        pooled_candidate_squared.append(
            row["post_candidate_tracking_error_rms_m"] ** 2
        )
    pooled_reference_rms = float(np.sqrt(np.mean(pooled_reference_squared)))
    pooled_candidate_rms = float(np.sqrt(np.mean(pooled_candidate_squared)))
    gates = {
        "all_cases_express_after_registered_delay": all(
            time is not None and time >= 2.08 - 1e-12 and time <= 2.14
            for time in first_times
        ),
        "paired_paths_identical_before_expression": all(
            row["pre_expression_max_observation_difference"] <= 1e-12
            and row["pre_expression_max_position_difference_m"] <= 1e-12
            for row in rows
        ),
        "offset_has_both_signs_in_both_task_axes": (
            0.10 < direction["motion_positive_fraction"] < 0.90
            and 0.10 < direction["normal_positive_fraction"] < 0.90
        ),
        "offset_has_no_large_fixed_task_axis_bias": (
            abs(direction["mean_motion_m"]) < 0.5 * direction["std_motion_m"]
            and abs(direction["mean_normal_m"]) < 0.5 * direction["std_normal_m"]
        ),
        "offset_respects_twenty_millimetre_cap": bool(
            np.max(offset_norms) <= 0.020 + 1e-12
        ),
        "endpoint_position_changes_in_every_case": all(
            value > 1e-6 for value in endpoint_separation_maxima
        ),
        "pooled_tracking_error_distribution_widens": (
            pooled_candidate_rms > pooled_reference_rms
        ),
        "no_direct_force_or_extra_delay": all(
            row["direct_disturbance_max_n"] <= 1e-12
            and row["extra_delay_max_seconds"] <= 1e-12
            for row in rows
        ),
        "no_force_limit_or_numerical_failure": all(
            not row["robot_force_limited"] and not row["numerical_failure"]
            for row in rows
        ),
        "protected_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "candidate_delayed_gaze_event_target_uncertainty",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "contract": "docs/V10_CANDIDATE_GAZE_EVENT_TARGET_UNCERTAINTY_CONTRACT.md",
        "training_started": False,
        "default_environment_changed": False,
        "case_axes": {
            "abilities": list(ABILITIES),
            "low_recruitment_fractions": list(LOW_RECRUITMENT_FRACTIONS),
            "initial_phases_rad": list(PHASES_RAD),
        },
        "case_count": len(rows),
        "mechanism": {
            "gaze_controls": "event timing, duration, and uncertainty scale",
            "gaze_does_not_control": "target-offset or patient-force direction",
            "mechanical_route": "perceived target through existing patient dynamics",
            "direct_force_injection": False,
        },
        "first_expression_time_seconds": _summary(first_times),
        "offset_direction_distribution": direction,
        "offset_norm_m": _summary(offset_norms.tolist()),
        "endpoint_separation_maximum_m": _summary(endpoint_separation_maxima),
        "tracking_error_rms_m": {
            "observation_only": pooled_reference_rms,
            "gaze_event_target_uncertainty": pooled_candidate_rms,
            "candidate_minus_observation_only": (
                pooled_candidate_rms - pooled_reference_rms
            ),
            "casewise_difference": _summary(rms_changes),
        },
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "candidate_mechanism_ready_for_separately_registered_three_group_ablation"
            if all(gates.values())
            else "stop_before_ablation_critic_actor_and_online_sac"
        ),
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
                "tracking_error_rms_m": report["tracking_error_rms_m"],
                "offset_direction_distribution": direction,
                "offset_norm_m": report["offset_norm_m"],
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
