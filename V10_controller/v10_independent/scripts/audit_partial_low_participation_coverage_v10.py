"""Audit nonzero motor recruitment under a binary LOW participation state."""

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

from audit_participation_profile_action_interaction_v10 import (  # noqa: E402
    _scheduled_outcome,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_candidates.participation_tree import (  # noqa: E402
    patient_relative_task_demand,
)
from v10_env.config import V10EnvConfig  # noqa: E402


LOW_RECRUITMENT_FRACTIONS = (0.25, 0.50, 0.75)
ABILITIES = (0.20, 0.50, 0.80)
PROFILE_NAMES = (
    "single_lapse_then_recovery",
    "single_lapse_then_persistent_low",
)
INITIAL_PHASES_RAD = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
ACTION_SECONDS = 0.50
FOLLOWUP_SECONDS = 1.00
RECOVERABLE_TRACKING_M = 0.050
TASK_TOLERANCE_M = 0.020


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    archetypes = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=2.0,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=archetypes[PROFILE_NAMES[0]],
        ability=0.8,
        low_participation_recruitment_fraction=LOW_RECRUITMENT_FRACTIONS[0],
        seed=20269101,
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
    prototype.close()
    action_steps = int(round(ACTION_SECONDS / config.outer_dt))
    followup_steps = int(round(FOLLOWUP_SECONDS / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)

    rows = []
    for rho_index, low_fraction in enumerate(LOW_RECRUITMENT_FRACTIONS):
        for ability_index, ability in enumerate(ABILITIES):
            for profile_index, profile_name in enumerate(PROFILE_NAMES):
                for phase_index, phase in enumerate(INITIAL_PHASES_RAD):
                    case_seed = (
                        20269101
                        + 1000 * rho_index
                        + 100 * ability_index
                        + 10 * profile_index
                        + phase_index
                    )
                    env = CandidateParticipationDynamicsEnv(
                        config,
                        profile=archetypes[profile_name],
                        ability=ability,
                        low_participation_recruitment_fraction=low_fraction,
                        seed=case_seed,
                    )
                    _, info = env.reset(
                        seed=case_seed,
                        options={
                            "trajectory_period_seconds": 8.0,
                            "initial_phase_rad": phase,
                            "initial_joint_offset_rad": [0.01, -0.01],
                        },
                    )
                    while env.time_seconds < 2.12:
                        _, _, terminated, truncated, info = env.step(zero_action)
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("partial recruitment warmup failed")
                    relative_demand = patient_relative_task_demand(
                        info["patient_unassisted_task_joint_torque_n_m"],
                        maximum_active_joint_torque_n_m=(
                            config.patient.maximum_active_joint_torque_n_m
                        ),
                        ability=ability,
                    )
                    outcomes = [
                        _scheduled_outcome(
                            env,
                            action,
                            action_steps=action_steps,
                            followup_steps=followup_steps,
                        )
                        for action in actions
                    ]
                    returns = np.asarray(
                        [outcome["discounted_return"] for outcome in outcomes],
                        dtype=np.float64,
                    )
                    best_index = int(np.argmax(returns))
                    best = outcomes[best_index]
                    best_delta = float(residual_grid[best_index])
                    rows.append(
                        {
                            "case_seed": case_seed,
                            "low_recruitment_fraction": low_fraction,
                            "ability": ability,
                            "profile": profile_name,
                            "initial_phase_rad": phase,
                            "checkpoint_relative_task_demand": relative_demand,
                            "best_delta_k": best_delta,
                            "best_action_at_lower_boundary": bool(
                                best_index == 0
                            ),
                            "best_action_at_upper_boundary": bool(
                                best_index == len(residual_grid) - 1
                            ),
                            "best_maximum_tracking_error_m": best[
                                "maximum_tracking_error_m"
                            ],
                            "best_mean_robot_force_n": best[
                                "mean_robot_force_n"
                            ],
                            "best_mean_patient_active_force_n": best[
                                "mean_patient_active_force_n"
                            ],
                            "recoverable_50mm": bool(
                                best["maximum_tracking_error_m"]
                                <= RECOVERABLE_TRACKING_M
                            ),
                            "task_qualified_20mm": bool(
                                best["maximum_tracking_error_m"]
                                <= TASK_TOLERANCE_M
                            ),
                            "outcomes": [
                                {"delta_k": float(delta), **outcome}
                                for delta, outcome in zip(residual_grid, outcomes)
                            ],
                        }
                    )
                    env.close()

    summaries = {}
    for low_fraction in LOW_RECRUITMENT_FRACTIONS:
        selected = [
            row
            for row in rows
            if row["low_recruitment_fraction"] == low_fraction
        ]
        recoverable = [row for row in selected if row["recoverable_50mm"]]
        summaries[str(low_fraction)] = {
            "case_count": len(selected),
            "recoverable_count": len(recoverable),
            "recoverable_fraction": len(recoverable) / len(selected),
            "task_qualified_fraction": float(
                np.mean([row["task_qualified_20mm"] for row in selected])
            ),
            "mean_best_delta_k": float(
                np.mean([row["best_delta_k"] for row in selected])
            ),
            "recoverable_upper_boundary_fraction": (
                float(
                    np.mean(
                        [row["best_action_at_upper_boundary"] for row in recoverable]
                    )
                )
                if recoverable
                else None
            ),
            "recoverable_interior_count": sum(
                not row["best_action_at_lower_boundary"]
                and not row["best_action_at_upper_boundary"]
                for row in recoverable
            ),
        }
    recoverable_fractions = [
        summaries[str(value)]["recoverable_fraction"]
        for value in LOW_RECRUITMENT_FRACTIONS
    ]
    all_outcomes = [outcome for row in rows for outcome in row["outcomes"]]
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "nonzero_low_recruitment_produces_recoverable_cases": any(
            row["recoverable_50mm"] for row in rows
        ),
        "recoverability_is_non_decreasing_with_recruitment": all(
            later + 1e-12 >= earlier
            for earlier, later in zip(
                recoverable_fractions,
                recoverable_fractions[1:],
            )
        ),
        "at_least_one_recoverable_case_has_interior_action": any(
            row["recoverable_50mm"]
            and not row["best_action_at_lower_boundary"]
            and not row["best_action_at_upper_boundary"]
            for row in rows
        ),
        "no_numerical_failure": not any(
            outcome["numerical_failure"] for outcome in all_outcomes
        ),
        "no_robot_force_limit": not any(
            outcome["robot_force_limited"] for outcome in all_outcomes
        ),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "binary_state_partial_low_motor_recruitment_coverage",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_PARTIAL_LOW_PARTICIPATION_COVERAGE_CONTRACT.md",
        "coverage_semantics": (
            "equally spaced mechanism anchors; not fitted patient values or prevalence"
        ),
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "low_recruitment_fractions": list(LOW_RECRUITMENT_FRACTIONS),
        "abilities": list(ABILITIES),
        "profiles": list(PROFILE_NAMES),
        "initial_phases_rad": list(INITIAL_PHASES_RAD),
        "residual_grid": residual_grid.tolist(),
        "summaries_by_low_recruitment": summaries,
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "partial_recruitment_mechanics_ready_for_user_review_before_learner_fit"
            if all(gates.values())
            else "stop_before_learning_and_repair_partial_recruitment_mechanics"
        ),
        "rows": rows,
    }
    output = ROOT / "reports" / "E1_PARTIAL_LOW_PARTICIPATION_COVERAGE_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "gates": gates,
                "all_gates_passed": all(gates.values()),
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
