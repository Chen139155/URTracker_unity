"""Classify existing participation-profile action winners by feasibility."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "E1_PARTICIPATION_PROFILE_ACTION_INTERACTION_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_PARTICIPATION_SCENARIO_AWARE_BOUNDARY_AUDIT.json"
TASK_TOLERANCE_M = 0.020
RECOVERABLE_TRACKING_M = 0.050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source_hash_before = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    residual_grid = np.asarray(source["residual_grid"], dtype=np.float64)
    lower = float(residual_grid[0])
    upper = float(residual_grid[-1])
    rows = []
    for stored in source["rows"]:
        best_delta = float(stored["best_delta_k"])
        best_index = int(np.flatnonzero(np.isclose(residual_grid, best_delta))[0])
        best = stored["outcomes"][best_index]
        maximum_error = float(best["maximum_tracking_error_m"])
        recoverable = maximum_error <= RECOVERABLE_TRACKING_M
        task_qualified = maximum_error <= TASK_TOLERANCE_M
        patient_force = float(best["mean_patient_active_force_n"])
        robot_force = float(best["mean_robot_force_n"])
        at_lower = np.isclose(best_delta, lower)
        at_upper = np.isclose(best_delta, upper)
        if not recoverable:
            classification = "infeasible_stress_case"
        elif (
            at_lower
            and stored["profile"] == "stable_high_participation"
            and patient_force > robot_force
        ):
            classification = "feasible_minimal_support_boundary"
        elif not (at_lower or at_upper):
            classification = "feasible_interior"
        else:
            classification = "unexpected_feasible_boundary"

        neighbor_advantage = None
        neighbor_delta = None
        if at_lower:
            neighbor_delta = float(residual_grid[1])
            neighbor_advantage = float(
                best["discounted_return"]
                - stored["outcomes"][1]["discounted_return"]
            )
        elif at_upper:
            neighbor_delta = float(residual_grid[-2])
            neighbor_advantage = float(
                best["discounted_return"]
                - stored["outcomes"][-2]["discounted_return"]
            )
        rows.append(
            {
                "seed": stored["seed"],
                "ability": stored["ability"],
                "profile": stored["profile"],
                "checkpoint_relative_task_demand": stored[
                    "checkpoint_relative_task_demand"
                ],
                "best_delta_k": best_delta,
                "maximum_tracking_error_m": maximum_error,
                "task_qualified_20mm": task_qualified,
                "recoverable_50mm": recoverable,
                "mean_robot_force_n": robot_force,
                "mean_patient_active_force_n": patient_force,
                "classification": classification,
                "boundary_neighbor_delta_k": neighbor_delta,
                "boundary_return_advantage_over_neighbor": neighbor_advantage,
                "robot_force_limited": best["robot_force_limited"],
                "numerical_failure": best["numerical_failure"],
            }
        )

    counts = {
        name: sum(row["classification"] == name for row in rows)
        for name in (
            "infeasible_stress_case",
            "feasible_minimal_support_boundary",
            "feasible_interior",
            "unexpected_feasible_boundary",
        )
    }
    feasible = [row for row in rows if row["recoverable_50mm"]]
    feasible_boundaries = [
        row
        for row in feasible
        if np.isclose(row["best_delta_k"], lower)
        or np.isclose(row["best_delta_k"], upper)
    ]
    upper_winners = [row for row in rows if np.isclose(row["best_delta_k"], upper)]
    intermediate_stable = [
        row
        for row in rows
        if row["ability"] == 0.50
        and row["profile"] == "stable_high_participation"
    ]
    minimal_support = [
        row
        for row in rows
        if row["classification"] == "feasible_minimal_support_boundary"
    ]
    zero_participation_profiles = {
        "single_lapse_then_recovery",
        "single_lapse_then_persistent_low",
    }
    zero_endpoint_rows = [
        row for row in rows if row["profile"] in zero_participation_profiles
    ]
    all_best_branches = [
        outcome
        for stored in source["rows"]
        for outcome in stored["outcomes"]
    ]
    gates = {
        "no_unexpected_feasible_boundary": counts[
            "unexpected_feasible_boundary"
        ]
        == 0,
        "intermediate_stable_states_are_interior": all(
            row["classification"] == "feasible_interior"
            for row in intermediate_stable
        ),
        "minimal_support_lower_boundary_is_task_qualified": bool(
            minimal_support
        )
        and all(row["task_qualified_20mm"] for row in minimal_support),
        "all_upper_boundary_winners_are_infeasible": bool(upper_winners)
        and all(not row["recoverable_50mm"] for row in upper_winners),
        "no_numerical_failure_or_robot_force_limit": not any(
            outcome["numerical_failure"] or outcome["robot_force_limited"]
            for outcome in all_best_branches
        ),
        "historical_source_report_unchanged": source_hash_before == _sha256(SOURCE),
    }
    report = {
        "scope": "scenario_aware_action_boundary_reinterpretation",
        "project": "V10",
        "configuration_revision": source["configuration_revision"],
        "registration": "docs/V10_SCENARIO_AWARE_ACTION_BOUNDARY_CONTRACT.md",
        "source_report": SOURCE.name,
        "source_sha256": source_hash_before,
        "dynamics_rerun": False,
        "training_started": False,
        "thresholds": {
            "task_tolerance_m": TASK_TOLERANCE_M,
            "recoverable_tracking_m": RECOVERABLE_TRACKING_M,
            "lower_delta_k": lower,
            "upper_delta_k": upper,
        },
        "classification_counts": counts,
        "pooled_boundary_winner_fraction_from_source": source[
            "action_boundary"
        ]["winner_fraction"],
        "feasible_state_count": len(feasible),
        "infeasible_state_count": len(rows) - len(feasible),
        "feasible_boundary_count": len(feasible_boundaries),
        "feasible_boundary_fraction": (
            len(feasible_boundaries) / len(feasible) if feasible else None
        ),
        "zero_motor_endpoint": {
            "state_count": len(zero_endpoint_rows),
            "recoverable_count": sum(
                row["recoverable_50mm"] for row in zero_endpoint_rows
            ),
            "recoverable_fraction": float(
                np.mean([row["recoverable_50mm"] for row in zero_endpoint_rows])
            ),
            "interpretation": (
                "the binary zero-active-torque endpoint is an infeasible stress "
                "case for this action horizon, not an ordinary training state"
            ),
        },
        "boundary_neighbor_advantage": {
            "minimal_support_lower_boundary_mean": float(
                np.mean(
                    [
                        row["boundary_return_advantage_over_neighbor"]
                        for row in minimal_support
                    ]
                )
            ),
            "infeasible_upper_boundary_mean": float(
                np.mean(
                    [
                        row["boundary_return_advantage_over_neighbor"]
                        for row in upper_winners
                    ]
                )
            ),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "do_not_expand_action_range; retain legitimate lower-bound use; "
            "exclude zero-active-torque lapse profiles from ordinary training "
            "and design nonzero low-participation recruitment coverage before "
            "another learner-fit audit"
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
                "classification_counts": counts,
                "zero_endpoint_recoverable_fraction": report[
                    "zero_motor_endpoint"
                ]["recoverable_fraction"],
                "gates": gates,
                "all_gates_passed": all(gates.values()),
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
