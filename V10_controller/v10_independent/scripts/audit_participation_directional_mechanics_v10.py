"""Trace candidate patient torque into task-direction mechanical quantities."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_two_stage_participation_decision_v10 import (  # noqa: E402
    ABILITIES,
    EVENT_ONSET_SECONDS,
    INITIAL_PHASES_RAD,
    LOW_RECRUITMENT_FRACTIONS,
    PROFILE_NAMES,
    RECOVERABLE_TRACKING_M,
    RESPONSE_CHECKPOINT_SECONDS,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


SOURCE = ROOT / "reports" / "E1_TWO_STAGE_TASK_SUPPORT_SUPPLEMENT.json"
OUTPUT = ROOT / "reports" / "E1_PARTICIPATION_DIRECTIONAL_MECHANICS_AUDIT.json"
MOTOR_TRANSITION_SECONDS = 3.08
AUDIT_END_SECONDS = 3.20
TOLERANCE_M = 0.020
VECTOR_EPSILON = 1e-10
MAX_RELIABLE_JACOBIAN_CONDITION = 100.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= VECTOR_EPSILON:
        return None
    return vector / norm


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    left_unit = _unit(left)
    right_unit = _unit(right)
    if left_unit is None or right_unit is None:
        return None
    return float(np.dot(left_unit, right_unit))


def _projection(vector: np.ndarray, direction: np.ndarray) -> float | None:
    direction_unit = _unit(direction)
    if direction_unit is None:
        return None
    return float(np.dot(vector, direction_unit))


def _finite_min(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return min(finite) if finite else None


def _sample(env: CandidateParticipationDynamicsEnv, info: dict, pre: dict) -> dict:
    patient = env.last_patient_output
    goal_tau = np.asarray(
        patient.unassisted_task_joint_torque_n_m, dtype=np.float64
    )
    active_tau = np.asarray(patient.active_joint_torque_n_m, dtype=np.float64)
    jacobian = pre["jacobian"]
    goal_force = np.linalg.lstsq(jacobian.T, goal_tau, rcond=1e-5)[0]
    active_force = np.linalg.lstsq(jacobian.T, active_tau, rcond=1e-5)[0]
    goal_closure = jacobian.T @ goal_force - goal_tau
    active_closure = jacobian.T @ active_force - active_tau
    motion = pre["target_velocity"]
    position_correction = pre["target_position"] - pre["endpoint_position"]
    velocity_correction = pre["target_velocity"] - pre["endpoint_velocity"]
    active_joint_acceleration = np.linalg.solve(pre["mass_matrix"], active_tau)
    active_endpoint_acceleration = jacobian @ active_joint_acceleration
    error_m = float(np.linalg.norm(position_correction))
    selected_basis = "motion" if error_m <= TOLERANCE_M else "correction"
    selected_projection = (
        _projection(active_force, motion)
        if selected_basis == "motion"
        else _projection(active_force, position_correction)
    )
    goal_norm = float(np.linalg.norm(goal_tau))
    active_norm = float(np.linalg.norm(active_tau))
    return {
        "time_seconds": float(info["time_seconds"]),
        "tracking_error_m_pre_step": error_m,
        "tracking_error_m_post_step": float(info["raw_observation"]["e_current_m"]),
        "selected_support_basis_pre_step": selected_basis,
        "selected_support_projection_n_pre_step": selected_projection,
        "reported_patient_active_task_support_n": float(
            info["patient_active_task_support_n"]
        ),
        "engagement_level": float(info["engagement_level"]),
        "goal_joint_torque_n_m": goal_tau.tolist(),
        "active_joint_torque_n_m": active_tau.tolist(),
        "goal_joint_torque_norm_n_m": goal_norm,
        "active_joint_torque_norm_n_m": active_norm,
        "active_to_goal_torque_norm_ratio": (
            active_norm / goal_norm if goal_norm > VECTOR_EPSILON else None
        ),
        "active_torque_goal_cosine": _cosine(active_tau, goal_tau),
        "patient_active_torque_limited": bool(
            info["patient_active_torque_limited"]
        ),
        "jacobian": jacobian.tolist(),
        "jacobian_condition_number": float(np.linalg.cond(jacobian)),
        "goal_endpoint_force_n": goal_force.tolist(),
        "active_endpoint_force_n": active_force.tolist(),
        "active_force_goal_force_cosine": _cosine(active_force, goal_force),
        "goal_mapping_closure_norm_n_m": float(np.linalg.norm(goal_closure)),
        "active_mapping_closure_norm_n_m": float(np.linalg.norm(active_closure)),
        "active_force_motion_n": _projection(active_force, motion),
        "active_force_position_correction_n": _projection(
            active_force, position_correction
        ),
        "active_force_velocity_correction_n": _projection(
            active_force, velocity_correction
        ),
        "active_force_own_goal_n": _projection(active_force, goal_force),
        "active_acceleration_motion_mps2": _projection(
            active_endpoint_acceleration, motion
        ),
        "active_acceleration_position_correction_mps2": _projection(
            active_endpoint_acceleration, position_correction
        ),
        "active_acceleration_velocity_correction_mps2": _projection(
            active_endpoint_acceleration, velocity_correction
        ),
        "endpoint_velocity_mps_pre_step": pre["endpoint_velocity"].tolist(),
        "target_velocity_mps_pre_step": pre["target_velocity"].tolist(),
        "position_correction_m_pre_step": position_correction.tolist(),
        "velocity_correction_mps_pre_step": velocity_correction.tolist(),
    }


def _checkpoint_sample(samples: list[dict]) -> dict:
    return min(
        samples,
        key=lambda sample: abs(sample["time_seconds"] - RESPONSE_CHECKPOINT_SECONDS),
    )


def main() -> None:
    source_hash = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source_rows = {
        (
            row["case_seed"],
            row["low_recruitment_fraction"],
            row["ability"],
            row["initial_phase_rad"],
        ): row
        for row in source["rows"]
    }
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_patient": ROOT / "src" / "v10_env" / "patient.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        base,
        episode_seconds=6.0,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
            event_duration_seconds_quantiles=(10.0, 12.0, 14.0),
            minimum_event_duration_seconds=10.0,
        ),
    )
    profiles = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=EVENT_ONSET_SECONDS,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    zero_action = np.zeros(1, dtype=np.float32)
    rows = []
    all_samples = []
    pre_divergence_differences = []

    for rho_index, low_fraction in enumerate(LOW_RECRUITMENT_FRACTIONS):
        for ability_index, ability in enumerate(ABILITIES):
            for phase_index, phase in enumerate(INITIAL_PHASES_RAD):
                case_seed = 20269201 + 100 * rho_index + 10 * ability_index + phase_index
                branch_samples = {}
                pre_divergence = {}
                for profile_name in PROFILE_NAMES:
                    env = CandidateParticipationDynamicsEnv(
                        config,
                        profile=profiles[profile_name],
                        ability=ability,
                        low_participation_recruitment_fraction=low_fraction,
                        seed=case_seed,
                    )
                    env.reset(
                        seed=case_seed,
                        options={
                            "trajectory_period_seconds": 8.0,
                            "initial_phase_rad": phase,
                            "initial_joint_offset_rad": [0.01, -0.01],
                        },
                    )
                    samples = []
                    last_pre_divergence_vector = None
                    while env.time_seconds < AUDIT_END_SECONDS - 1e-12:
                        target_position, target_velocity, _ = env._trajectory(
                            env.time_seconds
                        )
                        pre = {
                            "jacobian": env.arm.jacobian().copy(),
                            "mass_matrix": env.arm.mass_matrix().copy(),
                            "endpoint_position": env.arm.endpoint_position().copy(),
                            "endpoint_velocity": env.arm.endpoint_velocity().copy(),
                            "target_position": target_position.copy(),
                            "target_velocity": target_velocity.copy(),
                        }
                        _, _, terminated, truncated, info = env.step(zero_action)
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("directional mechanics replay failed")
                        # The sample stamped exactly at the declared motor
                        # transition is the first potentially divergent motor
                        # sample, so only earlier samples belong to the paired
                        # pre-divergence gate.
                        if info["time_seconds"] < MOTOR_TRANSITION_SECONDS - 1e-12:
                            last_pre_divergence_vector = np.concatenate(
                                [
                                    np.asarray(info["endpoint_position_m"]),
                                    np.asarray(info["endpoint_velocity_mps"]),
                                    np.asarray(info["patient_active_joint_torque_n_m"]),
                                ]
                            )
                        if info["time_seconds"] >= MOTOR_TRANSITION_SECONDS - 1e-12:
                            samples.append(_sample(env, info, pre))
                    if last_pre_divergence_vector is None or not samples:
                        env.close()
                        raise RuntimeError("directional mechanics samples were not captured")
                    branch_samples[profile_name] = samples
                    pre_divergence[profile_name] = last_pre_divergence_vector
                    all_samples.extend(samples)
                    env.close()

                pre_difference = float(
                    np.max(
                        np.abs(
                            pre_divergence["single_lapse_then_recovery"]
                            - pre_divergence["single_lapse_then_persistent_low"]
                        )
                    )
                )
                pre_divergence_differences.append(pre_difference)
                recovery = _checkpoint_sample(
                    branch_samples["single_lapse_then_recovery"]
                )
                persistent = _checkpoint_sample(
                    branch_samples["single_lapse_then_persistent_low"]
                )
                stored = source_rows[(case_seed, low_fraction, ability, phase)]
                support_difference = (
                    recovery["reported_patient_active_task_support_n"]
                    - persistent["reported_patient_active_task_support_n"]
                )
                error_difference = (
                    recovery["tracking_error_m_post_step"]
                    - persistent["tracking_error_m_post_step"]
                )
                basis_switch = (
                    recovery["selected_support_basis_pre_step"]
                    != persistent["selected_support_basis_pre_step"]
                )
                useful_position = (
                    recovery["active_force_position_correction_n"] is not None
                    and recovery["active_force_position_correction_n"] > 0.0
                )
                useful_velocity = (
                    recovery["active_force_velocity_correction_n"] is not None
                    and recovery["active_force_velocity_correction_n"] > 0.0
                )
                goal_consistent = (
                    recovery["active_force_own_goal_n"] is not None
                    and recovery["active_force_own_goal_n"] > 0.0
                )
                metric_explanation = bool(
                    support_difference > 0.0
                    or basis_switch
                    or useful_position
                    or useful_velocity
                    or goal_consistent
                )
                rows.append(
                    {
                        "case_seed": case_seed,
                        "low_recruitment_fraction": low_fraction,
                        "ability": ability,
                        "initial_phase_rad": phase,
                        "pre_motor_divergence_max_abs_difference": pre_difference,
                        "pair_recoverable_at_second_checkpoint": bool(
                            stored["pair_recoverable_at_second_checkpoint"]
                        ),
                        "stored_recovery_minus_persistent_best_delta_k": stored[
                            "recovery_minus_persistent_best_delta_k"
                        ],
                        "recovery_minus_persistent_reported_task_support_n": (
                            support_difference
                        ),
                        "recovery_minus_persistent_tracking_error_m": error_difference,
                        "support_basis_switch": basis_switch,
                        "recovery_has_positive_position_correction": useful_position,
                        "recovery_has_positive_velocity_correction": useful_velocity,
                        "recovery_is_own_goal_consistent": goal_consistent,
                        "negative_support_difference_has_metric_explanation": (
                            metric_explanation
                        ),
                        "recovery": recovery,
                        "persistent": persistent,
                    }
                )

    nonzero_torque_samples = [
        sample
        for sample in all_samples
        if sample["goal_joint_torque_norm_n_m"] > VECTOR_EPSILON
        and sample["active_joint_torque_norm_n_m"] > VECTOR_EPSILON
    ]
    recoverable_rows = [
        row for row in rows if row["pair_recoverable_at_second_checkpoint"]
    ]
    negative_support_rows = [
        row
        for row in recoverable_rows
        if row["recovery_minus_persistent_reported_task_support_n"] <= 0.0
    ]
    max_closure = max(
        max(
            sample["goal_mapping_closure_norm_n_m"],
            sample["active_mapping_closure_norm_n_m"],
        )
        for sample in all_samples
    )
    max_condition = max(
        sample["jacobian_condition_number"] for sample in all_samples
    )
    min_torque_cosine = _finite_min(
        [sample["active_torque_goal_cosine"] for sample in nonzero_torque_samples]
    )
    min_force_cosine = _finite_min(
        [
            sample["active_force_goal_force_cosine"]
            for sample in nonzero_torque_samples
        ]
    )
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "paired_profiles_match_before_delayed_motor_divergence": max(
            pre_divergence_differences
        ) <= 1e-12,
        "jacobian_mapping_is_numerically_reliable": (
            max_closure <= 1e-8
            and max_condition <= MAX_RELIABLE_JACOBIAN_CONDITION
        ),
        "active_joint_torque_aligns_with_own_goal": (
            min_torque_cosine is not None and min_torque_cosine > 0.0
        ),
        "active_endpoint_force_aligns_with_goal_equivalent_force": (
            min_force_cosine is not None and min_force_cosine > 0.0
        ),
        "nonincreasing_checkpoint_support_has_mechanical_explanation": all(
            row["negative_support_difference_has_metric_explanation"]
            for row in negative_support_rows
        ),
        "source_report_unchanged": source_hash == _sha256(SOURCE),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    motor_mapping_gates = [
        gates["jacobian_mapping_is_numerically_reliable"],
        gates["active_joint_torque_aligns_with_own_goal"],
        gates["active_endpoint_force_aligns_with_goal_equivalent_force"],
    ]
    if not gates["paired_profiles_match_before_delayed_motor_divergence"]:
        decision = (
            "stop; gaze recovery changes candidate patient mechanics before "
            "the declared delayed motor expression"
        )
    elif not all(motor_mapping_gates):
        decision = "stop; patient motor law or coordinate mapping is inconsistent"
    elif negative_support_rows:
        decision = (
            "stop before learning; patient motor mapping is directionally coherent, "
            "but the current task-support definition requires redesign"
        )
    else:
        decision = (
            "patient motor mapping and task-support direction pass; next audit may "
            "revisit second-stage action value"
        )
    report = {
        "scope": "candidate_participation_goal_torque_to_task_direction_audit",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": (
            "docs/V10_PARTICIPATION_DIRECTIONAL_MECHANICS_AUDIT_CONTRACT.md"
        ),
        "source_report": SOURCE.name,
        "source_sha256": source_hash,
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "second_stage_action_branches_rerun": False,
        "pair_count": len(rows),
        "recoverable_pair_count": len(recoverable_rows),
        "recoverable_nonincreasing_support_pair_count": len(negative_support_rows),
        "pre_motor_divergence_pair_count": sum(
            difference > 1e-12 for difference in pre_divergence_differences
        ),
        "maximum_pre_motor_divergence": max(pre_divergence_differences),
        "recoverable_support_basis_switch_count": sum(
            row["support_basis_switch"] for row in negative_support_rows
        ),
        "recoverable_negative_support_but_lower_error_count": sum(
            row["recovery_minus_persistent_tracking_error_m"] < 0.0
            for row in negative_support_rows
        ),
        "maximum_mapping_closure_norm_n_m": max_closure,
        "maximum_jacobian_condition_number": max_condition,
        "minimum_active_torque_goal_cosine": min_torque_cosine,
        "minimum_active_force_goal_force_cosine": min_force_cosine,
        "active_torque_limit_sample_fraction": float(
            np.mean(
                [sample["patient_active_torque_limited"] for sample in all_samples]
            )
        ),
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": decision,
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "pair_count",
                    "recoverable_pair_count",
                    "recoverable_nonincreasing_support_pair_count",
                    "pre_motor_divergence_pair_count",
                    "maximum_pre_motor_divergence",
                    "recoverable_support_basis_switch_count",
                    "recoverable_negative_support_but_lower_error_count",
                    "maximum_mapping_closure_norm_n_m",
                    "maximum_jacobian_condition_number",
                    "minimum_active_torque_goal_cosine",
                    "minimum_active_force_goal_force_cosine",
                    "active_torque_limit_sample_fraction",
                    "gates",
                    "all_gates_passed",
                    "decision",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
