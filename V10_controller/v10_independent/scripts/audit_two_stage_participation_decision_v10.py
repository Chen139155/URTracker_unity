"""Audit response-conditioned second actions after a neutral observation stage."""

from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_participation_profile_action_interaction_v10 import (  # noqa: E402
    _scheduled_outcome,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


LOW_RECRUITMENT_FRACTIONS = (0.25, 0.50, 0.75)
ABILITIES = (0.20, 0.50, 0.80)
INITIAL_PHASES_RAD = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
PROFILE_NAMES = (
    "single_lapse_then_recovery",
    "single_lapse_then_persistent_low",
)
EVENT_ONSET_SECONDS = 2.0
RESPONSE_CHECKPOINT_SECONDS = 3.12
SECOND_ACTION_SECONDS = 0.50
SECOND_FOLLOWUP_SECONDS = 0.50
RECOVERABLE_TRACKING_M = 0.050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _physical_vector(info: dict[str, object]) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(info["endpoint_position_m"], dtype=np.float64),
            np.asarray(info["endpoint_velocity_mps"], dtype=np.float64),
            np.asarray(info["interaction_force_n"], dtype=np.float64),
            np.asarray(info["patient_active_joint_torque_n_m"], dtype=np.float64),
        ]
    )


def main() -> None:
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
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=profiles[PROFILE_NAMES[0]],
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=20269201,
    )
    residual_grid = np.asarray(
        prototype.action_contract.calibration_residual_grid,
        dtype=np.float64,
    )
    actions = [
        prototype.action_contract.residual_to_normalized([residual]).astype(
            np.float32
        )
        for residual in residual_grid
    ]
    observation_order = list(prototype.observation_contract.order)
    prototype.close()
    action_steps = int(round(SECOND_ACTION_SECONDS / config.outer_dt))
    followup_steps = int(round(SECOND_FOLLOWUP_SECONDS / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)

    pairs = []
    all_outcomes = []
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
                    onset_info = None
                    while env.time_seconds < RESPONSE_CHECKPOINT_SECONDS:
                        observation, _, terminated, truncated, info = env.step(
                            zero_action
                        )
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("two-stage observation period failed")
                        if bool(info["gaze_deviation_event_onset"]):
                            onset_observation = observation.copy()
                            onset_info = copy.deepcopy(info)
                    if onset_observation is None or onset_info is None:
                        env.close()
                        raise RuntimeError("declared gaze event onset was not observed")
                    outcomes = [
                        _scheduled_outcome(
                            env,
                            action,
                            action_steps=action_steps,
                            followup_steps=followup_steps,
                        )
                        for action in actions
                    ]
                    all_outcomes.extend(outcomes)
                    returns = np.asarray(
                        [outcome["discounted_return"] for outcome in outcomes],
                        dtype=np.float64,
                    )
                    best_index = int(np.argmax(returns))
                    checkpoint_error = float(info["raw_observation"]["e_current_m"])
                    checkpoints[profile_name] = {
                        "onset_observation": onset_observation,
                        "onset_physical": _physical_vector(onset_info),
                        "checkpoint_observation": observation.copy(),
                        "checkpoint_physical": _physical_vector(info),
                        "checkpoint_error_m": checkpoint_error,
                        "checkpoint_recoverable_50mm": (
                            checkpoint_error <= RECOVERABLE_TRACKING_M
                        ),
                        "checkpoint_gaze_state": info["gaze_attention_state"],
                        "checkpoint_engagement_level": info["engagement_level"],
                        "checkpoint_patient_active_force_n": float(
                            np.linalg.norm(info["patient_active_endpoint_force_n"])
                        ),
                        "best_delta_k": float(residual_grid[best_index]),
                        "best_action_at_boundary": bool(
                            best_index in {0, len(residual_grid) - 1}
                        ),
                        "best_outcome": outcomes[best_index],
                        "outcomes": [
                            {"delta_k": float(delta), **outcome}
                            for delta, outcome in zip(residual_grid, outcomes)
                        ],
                    }
                    env.close()

                recover = checkpoints["single_lapse_then_recovery"]
                persistent = checkpoints[
                    "single_lapse_then_persistent_low"
                ]
                pair_recoverable = bool(
                    recover["checkpoint_recoverable_50mm"]
                    and persistent["checkpoint_recoverable_50mm"]
                )
                pairs.append(
                    {
                        "case_seed": case_seed,
                        "low_recruitment_fraction": low_fraction,
                        "ability": ability,
                        "initial_phase_rad": phase,
                        "onset_observation_max_abs_difference": float(
                            np.max(
                                np.abs(
                                    recover["onset_observation"]
                                    - persistent["onset_observation"]
                                )
                            )
                        ),
                        "onset_physical_max_abs_difference": float(
                            np.max(
                                np.abs(
                                    recover["onset_physical"]
                                    - persistent["onset_physical"]
                                )
                            )
                        ),
                        "second_observation_l2_difference": float(
                            np.linalg.norm(
                                recover["checkpoint_observation"]
                                - persistent["checkpoint_observation"]
                            )
                        ),
                        "pair_recoverable_at_second_checkpoint": pair_recoverable,
                        "recovery": {
                            key: value
                            for key, value in recover.items()
                            if key not in {
                                "onset_observation",
                                "onset_physical",
                                "checkpoint_observation",
                                "checkpoint_physical",
                            }
                        },
                        "persistent": {
                            key: value
                            for key, value in persistent.items()
                            if key not in {
                                "onset_observation",
                                "onset_physical",
                                "checkpoint_observation",
                                "checkpoint_physical",
                            }
                        },
                        "recovery_minus_persistent_active_force_n": (
                            recover["checkpoint_patient_active_force_n"]
                            - persistent["checkpoint_patient_active_force_n"]
                        ),
                        "recovery_minus_persistent_best_delta_k": (
                            recover["best_delta_k"] - persistent["best_delta_k"]
                        ),
                    }
                )

    recoverable_pairs = [
        pair for pair in pairs if pair["pair_recoverable_at_second_checkpoint"]
    ]
    strict_reductions = [
        pair
        for pair in recoverable_pairs
        if pair["recovery_minus_persistent_best_delta_k"] < 0.0
    ]
    nonincreasing = [
        pair
        for pair in recoverable_pairs
        if pair["recovery_minus_persistent_best_delta_k"] <= 0.0
    ]
    boundary_fraction = (
        float(
            np.mean(
                [
                    pair[branch]["best_action_at_boundary"]
                    for pair in recoverable_pairs
                    for branch in ("recovery", "persistent")
                ]
            )
        )
        if recoverable_pairs
        else 1.0
    )
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "paired_profiles_are_identical_at_event_onset": all(
            pair["onset_observation_max_abs_difference"] <= 1e-12
            and pair["onset_physical_max_abs_difference"] <= 1e-12
            for pair in pairs
        ),
        "recovery_has_greater_active_force_at_second_checkpoint": all(
            pair["recovery_minus_persistent_active_force_n"] > 0.0
            for pair in pairs
        ),
        "recoverable_recovery_never_selects_more_assistance": bool(
            recoverable_pairs
        )
        and len(nonincreasing) == len(recoverable_pairs),
        "at_least_one_recoverable_pair_strictly_reduces_assistance": bool(
            strict_reductions
        ),
        "recoverable_second_stage_not_all_at_boundary": boundary_fraction < 1.0,
        "no_numerical_failure": not any(
            outcome["numerical_failure"] for outcome in all_outcomes
        ),
        "no_robot_force_limit": not any(
            outcome["robot_force_limited"] for outcome in all_outcomes
        ),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "two_stage_gaze_trigger_then_mechanical_response_decision",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_TWO_STAGE_PARTICIPATION_DECISION_CONTRACT.md",
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "first_stage_action": "zero residual observation action",
        "event_onset_seconds": EVENT_ONSET_SECONDS,
        "response_checkpoint_seconds": RESPONSE_CHECKPOINT_SECONDS,
        "response_observation_seconds": (
            RESPONSE_CHECKPOINT_SECONDS - EVENT_ONSET_SECONDS
        ),
        "second_action_seconds": SECOND_ACTION_SECONDS,
        "second_followup_seconds": SECOND_FOLLOWUP_SECONDS,
        "observation_order": observation_order,
        "residual_grid": residual_grid.tolist(),
        "pair_count": len(pairs),
        "recoverable_pair_count": len(recoverable_pairs),
        "strict_lower_assistance_pair_count": len(strict_reductions),
        "nonincreasing_assistance_pair_count": len(nonincreasing),
        "recoverable_second_stage_boundary_fraction": boundary_fraction,
        "mean_recovery_minus_persistent_best_delta_k": (
            float(
                np.mean(
                    [
                        pair["recovery_minus_persistent_best_delta_k"]
                        for pair in recoverable_pairs
                    ]
                )
            )
            if recoverable_pairs
            else None
        ),
        "mean_recovery_minus_persistent_active_force_n": float(
            np.mean(
                [
                    pair["recovery_minus_persistent_active_force_n"]
                    for pair in pairs
                ]
            )
        ),
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "two_stage_action_target_ready_for_learner_fit_design"
            if all(gates.values())
            else "stop_before_learning_and_diagnose_two_stage_gate"
        ),
        "pairs": pairs,
    }
    output = ROOT / "reports" / "E1_TWO_STAGE_PARTICIPATION_DECISION_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    print(
        json.dumps(
            {
                "pair_count": len(pairs),
                "recoverable_pair_count": len(recoverable_pairs),
                "strict_lower_assistance_pair_count": len(strict_reductions),
                "mean_recovery_minus_persistent_best_delta_k": report[
                    "mean_recovery_minus_persistent_best_delta_k"
                ],
                "mean_recovery_minus_persistent_active_force_n": report[
                    "mean_recovery_minus_persistent_active_force_n"
                ],
                "recoverable_second_stage_boundary_fraction": boundary_fraction,
                "gates": gates,
                "all_gates_passed": all(gates.values()),
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
