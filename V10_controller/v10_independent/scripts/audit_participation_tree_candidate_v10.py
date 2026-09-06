"""Run deterministic mechanism gates for the isolated participation tree."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.participation_tree import (  # noqa: E402
    LowParticipationOutcome,
    ParticipationState,
    ParticipationTreeCandidate,
    patient_relative_task_demand,
    recruit_goal_directed_torque,
)


MAX_TORQUE = np.array([3.5, 2.5], dtype=np.float64)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    paths = {
        "candidate_source": ROOT / "src" / "v10_candidates" / "participation_tree.py",
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
    }
    hashes_before = {name: file_sha256(path) for name, path in paths.items()}

    low_recover = ParticipationTreeCandidate(ParticipationState.LOW)
    recover_result = low_recover.resolve_low_participation(
        LowParticipationOutcome.RECOVER
    )
    low_persist = ParticipationTreeCandidate(ParticipationState.LOW)
    persist_result = low_persist.resolve_low_participation(
        LowParticipationOutcome.REMAIN_LOW
    )

    task_cases = []
    for ability in (0.2, 0.8):
        capacity = MAX_TORQUE * ability
        for demand_name, multiplier in (
            ("inside_capacity", 0.5),
            ("capacity_boundary", 1.0),
            ("above_capacity", 1.5),
        ):
            goal = multiplier * capacity
            for state in (ParticipationState.LOW, ParticipationState.HIGH):
                result = recruit_goal_directed_torque(
                    goal,
                    maximum_active_joint_torque_n_m=MAX_TORQUE,
                    ability=ability,
                    participation_state=state,
                )
                task_cases.append(
                    {
                        "ability": ability,
                        "demand_name": demand_name,
                        "participation_state": state.value,
                        "goal_joint_torque_n_m": result.goal_joint_torque_n_m.tolist(),
                        "active_joint_torque_n_m": result.active_joint_torque_n_m.tolist(),
                        "ability_scaled_limit_n_m": (
                            result.ability_scaled_limit_n_m.tolist()
                        ),
                        "relative_task_demand": result.relative_task_demand,
                        "capacity_limited": result.capacity_limited,
                    }
                )

    same_goal_low_ability = recruit_goal_directed_torque(
        [1.6, 1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.2,
        participation_state=ParticipationState.HIGH,
    )
    same_goal_high_ability = recruit_goal_directed_torque(
        [1.6, 1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.HIGH,
    )
    low_endpoint = recruit_goal_directed_torque(
        [1.6, 1.2],
        maximum_active_joint_torque_n_m=MAX_TORQUE,
        ability=0.8,
        participation_state=ParticipationState.LOW,
    )
    signature = inspect.signature(recruit_goal_directed_torque)
    hashes_after = {name: file_sha256(path) for name, path in paths.items()}

    gates = {
        "recover_branch_reaches_high": (
            recover_result.next_state is ParticipationState.HIGH
        ),
        "remain_low_branch_stays_low": (
            persist_result.next_state is ParticipationState.LOW
        ),
        "no_probability_or_rng_in_candidate": (
            not hasattr(low_persist, "transition_probability")
            and not hasattr(low_persist, "rng")
        ),
        "motor_mapping_has_no_robot_assistance_input": (
            "robot_force" not in signature.parameters
            and "robot_assistance" not in signature.parameters
        ),
        "low_endpoint_does_not_auto_replace_assistance": bool(
            np.allclose(low_endpoint.active_joint_torque_n_m, 0.0)
        ),
        "lower_ability_reaches_capacity_first": (
            same_goal_low_ability.capacity_limited
            and not same_goal_high_ability.capacity_limited
            and same_goal_low_ability.relative_task_demand
            > same_goal_high_ability.relative_task_demand
        ),
        "capacity_boundary_is_dimensionless_one": all(
            case["relative_task_demand"] == 1.0
            for case in task_cases
            if case["demand_name"] == "capacity_boundary"
        ),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }

    report = {
        "scope": "isolated_deterministic_participation_tree_candidate",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "observation_contract": "0.4-direct",
        "observation_profile": "multimodal_patient_response_gaze_history_v1",
        "action_contract": "0.4-range-calibrated",
        "action_profile": "k_coupled_d_fixed_m_dk_m080_p100",
        "registration": "docs/V10_PARTICIPATION_TREE_CONTRACT.md",
        "probability_experiment_started": False,
        "transition_probabilities_defined": False,
        "simulator_integration_started": False,
        "policy_training_started": False,
        "random_seeds": [],
        "source_hashes_before": hashes_before,
        "source_hashes_after": hashes_after,
        "branch_results": {
            "recover": {
                "previous_state": recover_result.previous_state.value,
                "outcome": recover_result.outcome.value,
                "next_state": recover_result.next_state.value,
            },
            "remain_low": {
                "previous_state": persist_result.previous_state.value,
                "outcome": persist_result.outcome.value,
                "next_state": persist_result.next_state.value,
            },
        },
        "same_goal_ability_comparison": {
            "goal_joint_torque_n_m": [1.6, 1.2],
            "low_ability": {
                "ability": 0.2,
                "active_joint_torque_n_m": (
                    same_goal_low_ability.active_joint_torque_n_m.tolist()
                ),
                "relative_task_demand": (
                    same_goal_low_ability.relative_task_demand
                ),
                "capacity_limited": same_goal_low_ability.capacity_limited,
            },
            "high_ability": {
                "ability": 0.8,
                "active_joint_torque_n_m": (
                    same_goal_high_ability.active_joint_torque_n_m.tolist()
                ),
                "relative_task_demand": (
                    same_goal_high_ability.relative_task_demand
                ),
                "capacity_limited": same_goal_high_ability.capacity_limited,
            },
        },
        "task_cases": task_cases,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "candidate_ready_for_user_review_not_environment_integration"
            if all(gates.values())
            else "stop_candidate_and_diagnose"
        ),
    }
    output = ROOT / "reports" / "E0_PARTICIPATION_TREE_CANDIDATE_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output, flush=True)
    print(json.dumps({"gates": gates, "all_gates_passed": all(gates.values())}, indent=2))


if __name__ == "__main__":
    main()

