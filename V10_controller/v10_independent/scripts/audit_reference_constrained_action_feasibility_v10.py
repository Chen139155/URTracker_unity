"""Audit whether measured action branches admit reference-feasible choices."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BRANCH_DATASET = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_DATASET.npz"
BRANCH_REPORT = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_COLLECTION.json"
REFERENCE_DATASET = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_DATASET.npz"
REFERENCE_REPORT = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_COLLECTION.json"
OUTPUT = ROOT / "reports" / "E1_REFERENCE_CONSTRAINED_ACTION_FEASIBILITY.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _best_index(values: np.ndarray, eligible: np.ndarray) -> int:
    masked = np.where(eligible, values, -np.inf)
    if not np.any(np.isfinite(masked)):
        return -1
    return int(np.argmax(masked))


def _group_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["ability"], row["response_branch"])].append(row)
    result = []
    for (ability, branch), items in sorted(grouped.items()):
        available = [item for item in items if item["selected_action_index"] >= 0]
        result.append(
            {
                "ability": ability,
                "response_branch": branch,
                "history_count": len(items),
                "all_histories_have_feasible_action": all(
                    item["feasible_action_count"] > 0 for item in items
                ),
                "selected_residuals": [item["selected_residual"] for item in items],
                "mean_selected_return": (
                    None
                    if not available
                    else float(np.mean([item["selected_return"] for item in available]))
                ),
                "mean_selected_tracking_cost_m_s": (
                    None
                    if not available
                    else float(
                        np.mean(
                            [item["selected_tracking_cost_m_s"] for item in available]
                        )
                    )
                ),
                "mean_reference_tracking_cost_m_s": float(
                    np.mean([item["reference_tracking_cost_m_s"] for item in items])
                ),
                "mean_selected_robot_impulse_n_s": (
                    None
                    if not available
                    else float(
                        np.mean(
                            [item["selected_robot_impulse_n_s"] for item in available]
                        )
                    )
                ),
                "mean_reference_robot_impulse_n_s": float(
                    np.mean([item["reference_robot_impulse_n_s"] for item in items])
                ),
            }
        )
    return result


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    branch_report = json.loads(BRANCH_REPORT.read_text(encoding="utf-8"))
    reference_report = json.loads(REFERENCE_REPORT.read_text(encoding="utf-8"))
    with np.load(BRANCH_DATASET, allow_pickle=False) as branch, np.load(
        REFERENCE_DATASET, allow_pickle=False
    ) as reference:
        scenario_ids = np.asarray(branch["scenario_ids"], dtype=np.int64)
        decisions = np.asarray(branch["checkpoint_decisions"], dtype=np.int64)
        residuals = np.asarray(branch["candidate_residuals"], dtype=np.float64)
        returns = np.asarray(branch["discounted_return"], dtype=np.float64)
        costs = np.asarray(
            branch["integrated_excess_above_20mm_m_s"], dtype=np.float64
        )
        impulses = np.asarray(branch["robot_force_impulse_n_s"], dtype=np.float64)
        reference_scenario_ids = np.asarray(reference["scenario_ids"], dtype=np.int64)
        reference_costs = np.asarray(
            reference["reference_tracking_cost_to_go_m_s"], dtype=np.float64
        )
        reference_impulses = np.asarray(
            reference["reference_robot_force_impulse_to_go_n_s"], dtype=np.float64
        )
        reference_controllers = np.asarray(reference["selected_controller"])

    history_metadata = branch_report["history_metadata"]
    reference_metadata = {
        int(row["scenario_id"]): row
        for row in reference_report["metadata"]["summary_rows"]
    }
    reference_row_by_scenario = {
        int(scenario_id): index
        for index, scenario_id in enumerate(reference_scenario_ids)
    }
    provenance_matches = []
    rows: list[dict[str, Any]] = []
    feasible_matrix = np.zeros_like(costs, dtype=bool)
    for history_index, (scenario_id, decision) in enumerate(
        zip(scenario_ids, decisions)
    ):
        scenario_id_int = int(scenario_id)
        decision_int = int(decision)
        branch_meta = history_metadata[history_index]
        ref_meta = reference_metadata[scenario_id_int]
        provenance_match = bool(
            int(branch_meta["scenario_id"]) == scenario_id_int
            and int(branch_meta["checkpoint_decision"]) == decision_int
            and int(branch_meta["episode_seed"]) == int(ref_meta["episode_seed"])
            and int(branch_meta["gaze_source_sequence_index"])
            == int(ref_meta["gaze_source_sequence_index"])
            and int(branch_meta["gaze_source_start_index"])
            == int(ref_meta["gaze_source_start_index"])
            and np.isclose(branch_meta["ability"], ref_meta["ability"])
            and str(branch_meta["response_branch"])
            == str(ref_meta["response_branch"])
        )
        provenance_matches.append(provenance_match)
        reference_row = reference_row_by_scenario[scenario_id_int]
        reference_cost = float(reference_costs[reference_row, decision_int])
        reference_impulse = float(reference_impulses[reference_row, decision_int])
        floating_tolerance = float(
            64.0 * np.finfo(np.float64).eps * max(1.0, abs(reference_cost))
        )
        feasible = costs[history_index] <= reference_cost + floating_tolerance
        feasible_matrix[history_index] = feasible
        selected_index = _best_index(returns[history_index], feasible)
        unconstrained_index = int(np.argmax(returns[history_index]))
        minimum_cost_index = int(np.argmin(costs[history_index]))
        feasible_random_return = (
            float(np.mean(returns[history_index, feasible]))
            if np.any(feasible)
            else None
        )
        rows.append(
            {
                "history_index": history_index,
                "scenario_id": scenario_id_int,
                "ability": float(branch_meta["ability"]),
                "response_branch": str(branch_meta["response_branch"]),
                "checkpoint_decision": decision_int,
                "checkpoint_time_seconds": float(
                    branch_meta["checkpoint_time_seconds"]
                ),
                "provenance_exact": provenance_match,
                "reference_controller": str(reference_controllers[reference_row]),
                "reference_tracking_cost_m_s": reference_cost,
                "reference_robot_impulse_n_s": reference_impulse,
                "floating_point_tolerance_m_s": floating_tolerance,
                "feasible_action_count": int(np.sum(feasible)),
                "feasible_residuals": residuals[history_index, feasible].tolist(),
                "selected_action_index": selected_index,
                "selected_residual": (
                    None
                    if selected_index < 0
                    else float(residuals[history_index, selected_index])
                ),
                "selected_return": (
                    None
                    if selected_index < 0
                    else float(returns[history_index, selected_index])
                ),
                "selected_tracking_cost_m_s": (
                    None
                    if selected_index < 0
                    else float(costs[history_index, selected_index])
                ),
                "selected_robot_impulse_n_s": (
                    None
                    if selected_index < 0
                    else float(impulses[history_index, selected_index])
                ),
                "feasible_uniform_random_mean_return": feasible_random_return,
                "unconstrained_best_residual": float(
                    residuals[history_index, unconstrained_index]
                ),
                "unconstrained_best_return": float(
                    returns[history_index, unconstrained_index]
                ),
                "unconstrained_best_is_reference_feasible": bool(
                    feasible[unconstrained_index]
                ),
                "minimum_cost_residual": float(
                    residuals[history_index, minimum_cost_index]
                ),
                "minimum_tracking_cost_m_s": float(
                    costs[history_index, minimum_cost_index]
                ),
            }
        )

    finite = bool(
        np.all(np.isfinite(residuals))
        and np.all(np.isfinite(returns))
        and np.all(np.isfinite(costs))
        and np.all(np.isfinite(impulses))
        and np.all(costs >= 0.0)
        and np.all(impulses >= 0.0)
    )
    common_grid = bool(np.allclose(residuals, residuals[0], rtol=0.0, atol=0.0))
    grid = residuals[0]
    best_shared_unconstrained_index = int(np.argmax(np.mean(returns, axis=0)))
    universally_feasible = np.all(feasible_matrix, axis=0)
    best_universal_index = _best_index(np.mean(returns, axis=0), universally_feasible)
    selected_indices = np.asarray(
        [row["selected_action_index"] for row in rows], dtype=np.int64
    )
    all_have_feasible = bool(np.all(selected_indices >= 0))
    selected_returns = np.asarray(
        [
            np.nan if row["selected_return"] is None else row["selected_return"]
            for row in rows
        ],
        dtype=np.float64,
    )
    selected_impulses = np.asarray(
        [
            np.nan
            if row["selected_robot_impulse_n_s"] is None
            else row["selected_robot_impulse_n_s"]
            for row in rows
        ],
        dtype=np.float64,
    )
    matched_reference_impulses = np.asarray(
        [row["reference_robot_impulse_n_s"] for row in rows]
    )
    selected_residuals = np.asarray(
        [
            np.nan if row["selected_residual"] is None else row["selected_residual"]
            for row in rows
        ],
        dtype=np.float64,
    )
    feasible_random_returns = np.asarray(
        [
            np.nan
            if row["feasible_uniform_random_mean_return"] is None
            else row["feasible_uniform_random_mean_return"]
            for row in rows
        ],
        dtype=np.float64,
    )
    selected_beats_feasible_random = bool(
        all_have_feasible
        and np.nanmean(selected_returns) > np.nanmean(feasible_random_returns)
    )
    assistance_reduction_present = bool(
        np.any(
            np.isfinite(selected_impulses)
            & (selected_impulses < matched_reference_impulses)
        )
    )
    available_residuals = selected_residuals[np.isfinite(selected_residuals)]
    action_variation_present = len(np.unique(available_residuals)) > 1
    not_all_upper_boundary = bool(
        len(available_residuals) > 0
        and np.any(available_residuals < np.max(grid))
    )
    integrity_gates = {
        "branch_collection_passed": bool(branch_report["all_gates_passed"]),
        "reference_collection_passed": bool(
            reference_report["all_integrity_gates_passed"]
        ),
        "exact_18_histories_and_7_actions": residuals.shape == (18, 7),
        "common_registered_action_grid": common_grid,
        "all_branch_values_finite_nonnegative_where_required": finite,
        "all_histories_have_reference_rows": all(
            int(scenario_id) in reference_row_by_scenario
            for scenario_id in scenario_ids
        ),
        "all_provenance_exact": all(provenance_matches),
        "all_decisions_in_reference_range": bool(
            np.all((decisions >= 0) & (decisions < reference_costs.shape[1]))
        ),
        "zero_network_updates": True,
        "zero_new_simulation_episodes": True,
    }
    evidence_checks = {
        "every_history_has_reference_feasible_action": all_have_feasible,
        "selected_actions_vary_across_histories": action_variation_present,
        "selected_actions_not_all_upper_boundary": not_all_upper_boundary,
        "selected_return_beats_feasible_uniform_random": (
            selected_beats_feasible_random
        ),
        "at_least_one_history_reduces_robot_impulse_vs_reference": (
            assistance_reduction_present
        ),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "existing-data reference-constrained seven-action feasibility audit",
        "comparison_semantics": (
            "same patient, episode seed, gaze source and decision time; the "
            "policy prefix and reference-controller prefix may have different "
            "mechanical states"
        ),
        "tracking_constraint": (
            "measured branch remaining excess-above-20mm cost <= matched "
            "reference-controller remaining cost plus floating-point tolerance"
        ),
        "network_updates": 0,
        "new_simulation_episodes": 0,
        "integrity_gates": integrity_gates,
        "evidence_checks": evidence_checks,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "small_closed_loop_pilot_supported": bool(
            all(integrity_gates.values()) and all(evidence_checks.values())
        ),
        "aggregate": {
            "history_count": int(len(rows)),
            "candidate_count_per_history": int(costs.shape[1]),
            "reference_feasible_history_count": int(
                np.sum(np.any(feasible_matrix, axis=1))
            ),
            "mean_feasible_action_count": float(
                np.mean(np.sum(feasible_matrix, axis=1))
            ),
            "feasible_branch_fraction": float(np.mean(feasible_matrix)),
            "selected_residual_counts": {
                str(float(value)): int(np.sum(selected_residuals == value))
                for value in np.unique(available_residuals)
            },
            "upper_boundary_selection_fraction": float(
                np.mean(selected_residuals == np.max(grid))
            ) if len(available_residuals) == len(selected_residuals) else None,
            "mean_selected_return": (
                None
                if not np.any(np.isfinite(selected_returns))
                else float(np.nanmean(selected_returns))
            ),
            "mean_feasible_uniform_random_return": (
                None
                if not np.any(np.isfinite(feasible_random_returns))
                else float(np.nanmean(feasible_random_returns))
            ),
            "selected_gain_over_feasible_uniform_random": (
                None
                if not all_have_feasible
                else float(np.nanmean(selected_returns - feasible_random_returns))
            ),
            "mean_selected_robot_impulse_n_s": (
                None
                if not np.any(np.isfinite(selected_impulses))
                else float(np.nanmean(selected_impulses))
            ),
            "mean_reference_robot_impulse_n_s": float(
                np.mean(matched_reference_impulses)
            ),
            "selected_minus_reference_robot_impulse_n_s": (
                None
                if not np.any(np.isfinite(selected_impulses))
                else float(np.nanmean(selected_impulses - matched_reference_impulses))
            ),
            "history_count_with_lower_robot_impulse_than_reference": int(
                np.sum(selected_impulses < matched_reference_impulses)
            ),
            "best_shared_unconstrained_residual": float(
                grid[best_shared_unconstrained_index]
            ),
            "best_shared_unconstrained_feasibility_fraction": float(
                np.mean(feasible_matrix[:, best_shared_unconstrained_index])
            ),
            "universally_reference_feasible_residuals": grid[
                universally_feasible
            ].tolist(),
            "best_universally_feasible_shared_residual": (
                None if best_universal_index < 0 else float(grid[best_universal_index])
            ),
            "personalized_gain_over_best_universally_feasible_shared": (
                None
                if best_universal_index < 0 or not all_have_feasible
                else float(
                    np.mean(selected_returns)
                    - np.mean(returns[:, best_universal_index])
                )
            ),
        },
        "strata": _group_summary(rows),
        "histories": rows,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                BRANCH_DATASET,
                BRANCH_REPORT,
                REFERENCE_DATASET,
                REFERENCE_REPORT,
                Path(__file__),
            )
        },
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(OUTPUT),
                "all_integrity_gates_passed": report["all_integrity_gates_passed"],
                "small_closed_loop_pilot_supported": report[
                    "small_closed_loop_pilot_supported"
                ],
                "aggregate": report["aggregate"],
                "evidence_checks": report["evidence_checks"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
