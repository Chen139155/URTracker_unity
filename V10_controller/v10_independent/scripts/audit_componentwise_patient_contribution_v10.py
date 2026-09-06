"""Audit legacy-support anomalies without inventing another scalar metric."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_two_stage_participation_decision_v10 import (  # noqa: E402
    EVENT_ONSET_SECONDS,
    PROFILE_NAMES,
    RESPONSE_CHECKPOINT_SECONDS,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


SOURCE = ROOT / "reports" / "E1_PARTICIPATION_DIRECTIONAL_MECHANICS_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_COMPONENTWISE_PATIENT_CONTRIBUTION_AUDIT.json"
FOLLOWUP_SECONDS = 0.50
VECTOR_EPSILON = 1e-10


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= VECTOR_EPSILON:
        return None
    return vector / norm


def _projection(vector: np.ndarray, direction: np.ndarray) -> float | None:
    unit = _unit(direction)
    return None if unit is None else float(np.dot(vector, unit))


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    left_unit = _unit(left)
    right_unit = _unit(right)
    if left_unit is None or right_unit is None:
        return None
    return float(np.dot(left_unit, right_unit))


def _mean(samples: list[dict], key: str) -> float | None:
    values = [sample[key] for sample in samples if sample[key] is not None]
    return float(np.mean(values)) if values else None


def _minimum(samples: list[dict], key: str) -> float | None:
    values = [sample[key] for sample in samples if sample[key] is not None]
    return float(np.min(values)) if values else None


def _sample(env: CandidateParticipationDynamicsEnv, info: dict) -> dict:
    force = np.asarray(info["patient_active_endpoint_force_n"], dtype=np.float64)
    target_position = np.asarray(info["target_position_m"], dtype=np.float64)
    endpoint_position = np.asarray(info["endpoint_position_m"], dtype=np.float64)
    target_velocity = np.asarray(info["target_velocity_mps"], dtype=np.float64)
    endpoint_velocity = np.asarray(info["endpoint_velocity_mps"], dtype=np.float64)
    position_correction = target_position - endpoint_position
    velocity_correction = target_velocity - endpoint_velocity
    patient = env.last_patient_output
    goal_torque = np.asarray(
        patient.unassisted_task_joint_torque_n_m, dtype=np.float64
    )
    active_torque = np.asarray(patient.active_joint_torque_n_m, dtype=np.float64)
    jacobian = env.arm.jacobian()
    goal_force = np.linalg.lstsq(jacobian.T, goal_torque, rcond=1e-5)[0]
    return {
        "time_seconds": float(info["time_seconds"]),
        "tracking_error_m": float(info["raw_observation"]["e_current_m"]),
        "active_force_motion_n": _projection(force, target_velocity),
        "active_force_position_correction_n": _projection(
            force, position_correction
        ),
        "active_force_velocity_correction_n": _projection(
            force, velocity_correction
        ),
        "active_force_own_goal_n": _projection(force, goal_force),
        "active_torque_goal_cosine": _cosine(active_torque, goal_torque),
        "active_torque_limited": bool(info["patient_active_torque_limited"]),
    }


def _summary(samples: list[dict]) -> dict:
    return {
        "sample_count": len(samples),
        "initial_tracking_error_m": samples[0]["tracking_error_m"],
        "mean_tracking_error_m": _mean(samples, "tracking_error_m"),
        "final_tracking_error_m": samples[-1]["tracking_error_m"],
        "mean_active_force_motion_n": _mean(samples, "active_force_motion_n"),
        "mean_active_force_position_correction_n": _mean(
            samples, "active_force_position_correction_n"
        ),
        "mean_active_force_velocity_correction_n": _mean(
            samples, "active_force_velocity_correction_n"
        ),
        "mean_active_force_own_goal_n": _mean(
            samples, "active_force_own_goal_n"
        ),
        "minimum_active_torque_goal_cosine": _minimum(
            samples, "active_torque_goal_cosine"
        ),
        "active_torque_limit_fraction": float(
            np.mean([sample["active_torque_limited"] for sample in samples])
        ),
    }


def main() -> None:
    source_hash = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    suspect_rows = [
        row
        for row in source["rows"]
        if row["pair_recoverable_at_second_checkpoint"]
        and row["recovery_minus_persistent_reported_task_support_n"] <= 0.0
    ]
    if len(suspect_rows) != 3:
        raise RuntimeError(
            f"expected three registered legacy-support anomalies, got {len(suspect_rows)}"
        )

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
    followup_end = RESPONSE_CHECKPOINT_SECONDS + FOLLOWUP_SECONDS
    rows = []

    for source_row in suspect_rows:
        branches = {}
        for profile_name in PROFILE_NAMES:
            env = CandidateParticipationDynamicsEnv(
                config,
                profile=profiles[profile_name],
                ability=float(source_row["ability"]),
                low_participation_recruitment_fraction=float(
                    source_row["low_recruitment_fraction"]
                ),
                seed=int(source_row["case_seed"]),
            )
            env.reset(
                seed=int(source_row["case_seed"]),
                options={
                    "trajectory_period_seconds": 8.0,
                    "initial_phase_rad": float(source_row["initial_phase_rad"]),
                    "initial_joint_offset_rad": [0.01, -0.01],
                },
            )
            samples = []
            while env.time_seconds < followup_end - 1e-12:
                _, _, terminated, truncated, info = env.step(zero_action)
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("componentwise follow-up replay failed")
                if info["time_seconds"] >= RESPONSE_CHECKPOINT_SECONDS - 1e-12:
                    samples.append(_sample(env, info))
            branches[profile_name] = _summary(samples)
            env.close()

        recovery = branches["single_lapse_then_recovery"]
        persistent = branches["single_lapse_then_persistent_low"]
        mean_error_difference = (
            recovery["mean_tracking_error_m"]
            - persistent["mean_tracking_error_m"]
        )
        final_error_difference = (
            recovery["final_tracking_error_m"]
            - persistent["final_tracking_error_m"]
        )
        component_differences = {
            key.removeprefix("mean_"): recovery[key] - persistent[key]
            for key in (
                "mean_active_force_motion_n",
                "mean_active_force_position_correction_n",
                "mean_active_force_velocity_correction_n",
                "mean_active_force_own_goal_n",
            )
        }
        goal_aligned = (
            recovery["minimum_active_torque_goal_cosine"] is not None
            and recovery["minimum_active_torque_goal_cosine"] > 0.0
        )
        legacy_scalar_incomplete_for_pair = bool(
            goal_aligned
            and mean_error_difference < 0.0
            and final_error_difference < 0.0
        )
        rows.append(
            {
                "case_seed": source_row["case_seed"],
                "low_recruitment_fraction": source_row[
                    "low_recruitment_fraction"
                ],
                "ability": source_row["ability"],
                "initial_phase_rad": source_row["initial_phase_rad"],
                "comparable_under_50mm": True,
                "legacy_checkpoint_support_difference_n": source_row[
                    "recovery_minus_persistent_reported_task_support_n"
                ],
                "recovery": recovery,
                "persistent": persistent,
                "recovery_minus_persistent_mean_tracking_error_m": (
                    mean_error_difference
                ),
                "recovery_minus_persistent_final_tracking_error_m": (
                    final_error_difference
                ),
                "recovery_minus_persistent_components": component_differences,
                "recovery_remains_goal_aligned": goal_aligned,
                "legacy_scalar_incomplete_for_pair": (
                    legacy_scalar_incomplete_for_pair
                ),
            }
        )

    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "all_recovery_followups_remain_goal_aligned": all(
            row["recovery_remains_goal_aligned"] for row in rows
        ),
        "all_three_pairs_report_components_without_new_scalar": len(rows) == 3,
        "source_report_unchanged": source_hash == _sha256(SOURCE),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    incomplete_count = sum(
        row["legacy_scalar_incomplete_for_pair"] for row in rows
    )
    report = {
        "scope": "componentwise_followup_of_legacy_patient_support_anomalies",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": (
            "docs/V10_COMPONENTWISE_PATIENT_CONTRIBUTION_AUDIT_CONTRACT.md"
        ),
        "source_report": SOURCE.name,
        "source_sha256": source_hash,
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "action_grid_rerun": False,
        "new_scalar_metric_defined": False,
        "followup_seconds": FOLLOWUP_SECONDS,
        "pair_count": len(rows),
        "legacy_scalar_incomplete_pair_count": incomplete_count,
        "mixed_or_nonimproving_pair_count": len(rows) - incomplete_count,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "stop before reward or learning; retain separate components and "
            "remove the legacy scalar from candidate causal claims"
            if incomplete_count > 0 and all(gates.values())
            else "stop and inspect patient goal alignment or mixed outcomes"
        ),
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
                "pair_count": report["pair_count"],
                "legacy_scalar_incomplete_pair_count": incomplete_count,
                "mixed_or_nonimproving_pair_count": (
                    report["mixed_or_nonimproving_pair_count"]
                ),
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

