"""Audit the isolated deterministic patient-behavior coverage library."""

from __future__ import annotations

from dataclasses import fields
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.participation_profiles import (  # noqa: E402
    ParticipationExpression,
    PatientCoverageCase,
    build_behavior_archetypes,
    enumerate_patient_coverage,
    goal_torque_for_relative_demand,
)
from v10_candidates.participation_tree import (  # noqa: E402
    ParticipationState,
    patient_relative_task_demand,
)


MAX_TORQUE = (3.5, 2.5)
ABILITIES = (0.20, 0.50, 0.80)
RELATIVE_TASK_DEMANDS = (0.50, 1.00, 1.50)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}

    archetypes = build_behavior_archetypes(
        lapse_onset_seconds=2.0,
        recover_after_seconds=1.0,
        recurrent_gap_seconds=1.5,
        motor_expression_delay_seconds=0.08,
    )
    cases = enumerate_patient_coverage(
        abilities=ABILITIES,
        relative_task_demands=RELATIVE_TASK_DEMANDS,
        behaviors=archetypes,
    )

    demand_checks = []
    for ability in ABILITIES:
        for declared_demand in RELATIVE_TASK_DEMANDS:
            goal = goal_torque_for_relative_demand(
                (1.0, -0.6),
                maximum_active_joint_torque_n_m=MAX_TORQUE,
                ability=ability,
                relative_task_demand=declared_demand,
            )
            realized = patient_relative_task_demand(
                goal,
                maximum_active_joint_torque_n_m=MAX_TORQUE,
                ability=ability,
            )
            demand_checks.append(
                {
                    "ability": ability,
                    "declared_relative_task_demand": declared_demand,
                    "goal_joint_torque_n_m": goal.tolist(),
                    "realized_relative_task_demand": realized,
                }
            )

    profile_checks = []
    for profile in archetypes:
        sample_times = (0.0, 2.0, 2.08, 3.0, 3.08, 4.5, 4.58, 5.5, 5.58)
        profile_checks.append(
            {
                "name": profile.name,
                "initial_state": profile.initial_state.value,
                "motor_expression_delay_seconds": (
                    profile.motor_expression_delay_seconds
                ),
                "lapse_times_seconds": list(profile.lapse_times_seconds),
                "samples": [
                    {
                        "time_seconds": time,
                        "gaze_state": profile.state_at(
                            time,
                            expression=ParticipationExpression.GAZE,
                        ).value,
                        "motor_state": profile.state_at(
                            time,
                            expression=ParticipationExpression.MOTOR,
                        ).value,
                    }
                    for time in sample_times
                ],
            }
        )

    recover = next(
        profile
        for profile in archetypes
        if profile.name == "single_lapse_then_recovery"
    )
    persistent = next(
        profile
        for profile in archetypes
        if profile.name == "single_lapse_then_persistent_low"
    )
    field_names = {field.name for field in fields(PatientCoverageCase)}
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "five_declared_behavior_archetypes_exist": len(archetypes) == 5,
        "coverage_is_complete_cartesian_product": len(cases) == 45,
        "coverage_case_ids_are_unique": len({case.case_id for case in cases}) == 45,
        "coverage_has_no_probability_or_weight_field": not (
            {"probability", "weight", "prevalence"} & field_names
        ),
        "gaze_precedes_motor_expression_at_lapse": (
            recover.state_at(
                2.0, expression=ParticipationExpression.GAZE
            )
            is ParticipationState.LOW
            and recover.state_at(
                2.0, expression=ParticipationExpression.MOTOR
            )
            is ParticipationState.HIGH
            and recover.state_at(
                2.08, expression=ParticipationExpression.MOTOR
            )
            is ParticipationState.LOW
        ),
        "recovery_and_persistent_low_are_both_represented": (
            recover.state_at(
                3.2, expression=ParticipationExpression.MOTOR
            )
            is ParticipationState.HIGH
            and persistent.state_at(
                3.2, expression=ParticipationExpression.MOTOR
            )
            is ParticipationState.LOW
        ),
        "declared_task_demand_is_reproduced": all(
            np.isclose(
                item["declared_relative_task_demand"],
                item["realized_relative_task_demand"],
            )
            for item in demand_checks
        ),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "isolated_deterministic_patient_behavior_coverage",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "observation_contract": "0.4-direct",
        "action_contract": "0.4-range-calibrated",
        "registration": "docs/V10_PARTICIPATION_TREE_CONTRACT.md",
        "population_prevalence_estimated": False,
        "training_sampling_weights_defined": False,
        "active_environment_integration_started": False,
        "policy_training_started": False,
        "coverage_axes": {
            "abilities": list(ABILITIES),
            "relative_task_demands": list(RELATIVE_TASK_DEMANDS),
            "behavior_archetypes": [profile.name for profile in archetypes],
        },
        "coverage_case_count": len(cases),
        "timing_semantics": {
            "lapse_onset_seconds": 2.0,
            "recover_after_seconds": 1.0,
            "recurrent_gap_seconds": 1.5,
            "motor_expression_delay_seconds": 0.08,
            "interpretation": (
                "deterministic mechanism-audit anchors, not clinical estimates"
            ),
        },
        "profile_checks": profile_checks,
        "relative_task_demand_checks": demand_checks,
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "coverage_library_ready_for_isolated_dynamics_integration"
            if all(gates.values())
            else "stop_and_repair_coverage_library"
        ),
    }
    output = ROOT / "reports" / "E0_PARTICIPATION_BEHAVIOR_COVERAGE_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    print(json.dumps({"gates": gates, "all_gates_passed": all(gates.values())}, indent=2))


if __name__ == "__main__":
    main()
