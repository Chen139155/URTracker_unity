"""Audit existing deployable features at the response-conditioned checkpoint."""

from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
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
OUTPUT = ROOT / "reports" / "E1_SECOND_STAGE_OBSERVABILITY_AUDIT.json"
GAZE_FEATURES = {
    "e_c_norm",
    "response_gaze_mean_norm",
    "response_gaze_std_norm",
}
INVARIANT_FEATURES = {"rho", "is_active"}
FORBIDDEN_TOKENS = (
    "ability",
    "engagement",
    "attention_state",
    "profile",
    "ground_truth",
    "active_joint_torque",
    "active_endpoint_force",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _physical(info: dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(info["endpoint_position_m"], dtype=np.float64),
            np.asarray(info["endpoint_velocity_mps"], dtype=np.float64),
            np.asarray(info["interaction_force_n"], dtype=np.float64),
            np.asarray(info["patient_active_joint_torque_n_m"], dtype=np.float64),
        ]
    )


def _summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "maximum": float(np.max(array)),
    }


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source_hash = _sha256(SOURCE)
    comparable_keys = {
        (
            row["case_seed"],
            row["low_recruitment_fraction"],
            row["ability"],
            row["initial_phase_rad"],
        )
        for row in source["rows"]
        if row["pair_recoverable_at_second_checkpoint"]
    }
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_patient": ROOT / "src" / "v10_env" / "patient.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
        "observation_contract": (
            ROOT / "src" / "v10_bridge" / "observation_contract.py"
        ),
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(base, episode_seconds=6.0)
    profiles = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=EVENT_ONSET_SECONDS,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=profiles[PROFILE_NAMES[0]],
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=20269201,
    )
    order = list(prototype.observation_contract.order)
    prototype.close()
    gaze_indices = [order.index(name) for name in order if name in GAZE_FEATURES]
    invariant_indices = [
        order.index(name) for name in order if name in INVARIANT_FEATURES
    ]
    mechanical_indices = [
        index
        for index, name in enumerate(order)
        if name not in GAZE_FEATURES | INVARIANT_FEATURES
    ]
    hidden_fields = [
        name
        for name in order
        if any(token in name for token in FORBIDDEN_TOKENS)
    ]
    zero_action = np.zeros(1, dtype=np.float32)
    rows = []

    for rho_index, low_fraction in enumerate(LOW_RECRUITMENT_FRACTIONS):
        for ability_index, ability in enumerate(ABILITIES):
            for phase_index, phase in enumerate(INITIAL_PHASES_RAD):
                case_seed = 20269201 + 100 * rho_index + 10 * ability_index + phase_index
                checkpoints = {}
                for profile_name in PROFILE_NAMES:
                    env = CandidateParticipationDynamicsEnv(
                        config,
                        profile=profiles[profile_name],
                        ability=ability,
                        low_participation_recruitment_fraction=low_fraction,
                        seed=case_seed,
                    )
                    observation, info = env.reset(
                        seed=case_seed,
                        options={
                            "trajectory_period_seconds": 8.0,
                            "initial_phase_rad": phase,
                            "initial_joint_offset_rad": [0.01, -0.01],
                        },
                    )
                    onset_observation = None
                    onset_physical = None
                    while env.time_seconds < RESPONSE_CHECKPOINT_SECONDS - 1e-12:
                        observation, _, terminated, truncated, info = env.step(
                            zero_action
                        )
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("second-stage observability replay failed")
                        if info["gaze_deviation_event_onset"]:
                            onset_observation = observation.copy()
                            onset_physical = _physical(info)
                    if onset_observation is None or onset_physical is None:
                        env.close()
                        raise RuntimeError("declared event onset was not observed")
                    checkpoints[profile_name] = {
                        "onset_observation": onset_observation,
                        "onset_physical": onset_physical,
                        "observation": observation.copy(),
                        "raw_observation": copy.deepcopy(info["raw_observation"]),
                        "tracking_error_m": float(
                            info["raw_observation"]["e_current_m"]
                        ),
                        "gaze_state": str(info["gaze_attention_state"]),
                    }
                    env.close()

                recovery = checkpoints["single_lapse_then_recovery"]
                persistent = checkpoints["single_lapse_then_persistent_low"]
                difference = recovery["observation"] - persistent["observation"]
                key = (case_seed, low_fraction, ability, phase)
                rows.append(
                    {
                        "case_seed": case_seed,
                        "low_recruitment_fraction": low_fraction,
                        "ability": ability,
                        "initial_phase_rad": phase,
                        "comparable_under_50mm": key in comparable_keys,
                        "onset_observation_max_abs_difference": float(
                            np.max(
                                np.abs(
                                    recovery["onset_observation"]
                                    - persistent["onset_observation"]
                                )
                            )
                        ),
                        "onset_physical_max_abs_difference": float(
                            np.max(
                                np.abs(
                                    recovery["onset_physical"]
                                    - persistent["onset_physical"]
                                )
                            )
                        ),
                        "full_observation_l2_difference": float(
                            np.linalg.norm(difference)
                        ),
                        "gaze_observation_l2_difference": float(
                            np.linalg.norm(difference[gaze_indices])
                        ),
                        "mechanical_observation_l2_difference": float(
                            np.linalg.norm(difference[mechanical_indices])
                        ),
                        "invariant_observation_max_abs_difference": float(
                            np.max(np.abs(difference[invariant_indices]))
                        ),
                        "maximum_abs_feature_difference": float(
                            np.max(np.abs(difference))
                        ),
                        "recovery_gaze_state": recovery["gaze_state"],
                        "persistent_gaze_state": persistent["gaze_state"],
                        "recovery_tracking_error_m": recovery["tracking_error_m"],
                        "persistent_tracking_error_m": persistent[
                            "tracking_error_m"
                        ],
                        "normalized_feature_differences": {
                            name: float(difference[index])
                            for index, name in enumerate(order)
                            if abs(float(difference[index])) > 1e-12
                        },
                    }
                )

    comparable = [row for row in rows if row["comparable_under_50mm"]]
    observations_finite_and_bounded = all(
        np.isfinite(value) and value <= 2.0 * np.sqrt(len(order))
        for row in rows
        for value in [row["full_observation_l2_difference"]]
    )
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "paired_profiles_identical_at_event_onset": all(
            row["onset_observation_max_abs_difference"] <= 1e-12
            and row["onset_physical_max_abs_difference"] <= 1e-12
            for row in rows
        ),
        "every_comparable_pair_differs_in_full_observation": bool(comparable)
        and all(row["full_observation_l2_difference"] > 1e-8 for row in comparable),
        "every_comparable_pair_differs_in_gaze_observation": bool(comparable)
        and all(row["gaze_observation_l2_difference"] > 1e-8 for row in comparable),
        "every_comparable_pair_differs_in_mechanical_observation": bool(comparable)
        and all(
            row["mechanical_observation_l2_difference"] > 1e-8
            for row in comparable
        ),
        "controller_invariants_do_not_leak_branch": all(
            row["invariant_observation_max_abs_difference"] <= 1e-12
            for row in rows
        ),
        "observations_are_finite_and_normalized": observations_finite_and_bounded,
        "observation_contains_no_hidden_candidate_state": not hidden_fields,
        "source_report_unchanged": source_hash == _sha256(SOURCE),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "second_stage_existing_deployable_observation_audit",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_SECOND_STAGE_OBSERVABILITY_AUDIT_CONTRACT.md",
        "source_report": SOURCE.name,
        "source_sha256": source_hash,
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "action_branches_evaluated": False,
        "observation_profile": (
            "multimodal_patient_response_gaze_history_v1"
        ),
        "observation_order": order,
        "gaze_features": [order[index] for index in gaze_indices],
        "mechanical_features": [order[index] for index in mechanical_indices],
        "invariant_features": [order[index] for index in invariant_indices],
        "hidden_fields": hidden_fields,
        "pair_count": len(rows),
        "comparable_under_50mm_pair_count": len(comparable),
        "full_observation_l2_summary_comparable": _summary(
            [row["full_observation_l2_difference"] for row in comparable]
        ),
        "gaze_observation_l2_summary_comparable": _summary(
            [row["gaze_observation_l2_difference"] for row in comparable]
        ),
        "mechanical_observation_l2_summary_comparable": _summary(
            [row["mechanical_observation_l2_difference"] for row in comparable]
        ),
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "existing observation authorizes a separately registered "
            "second-stage action-value audit"
            if all(gates.values())
            else "stop before action evaluation and learning"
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
                "comparable_under_50mm_pair_count": len(comparable),
                "full_observation_l2_summary_comparable": report[
                    "full_observation_l2_summary_comparable"
                ],
                "gaze_observation_l2_summary_comparable": report[
                    "gaze_observation_l2_summary_comparable"
                ],
                "mechanical_observation_l2_summary_comparable": report[
                    "mechanical_observation_l2_summary_comparable"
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

