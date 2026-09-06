"""Audit seven-action branches against the fixed 20/50 mm task standard."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_DATASET.npz"
COLLECTION = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_COLLECTION.json"
OUTPUT = ROOT / "reports" / "E1_FIXED_STANDARD_ACTION_FEASIBILITY.json"
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pareto_indices(
    returns: np.ndarray,
    impulses: np.ndarray,
    eligible: np.ndarray,
) -> list[int]:
    indices = np.flatnonzero(eligible)
    result: list[int] = []
    for candidate in indices:
        dominated = False
        for other in indices:
            if other == candidate:
                continue
            no_worse = (
                returns[other] >= returns[candidate]
                and impulses[other] <= impulses[candidate]
            )
            strictly_better = (
                returns[other] > returns[candidate]
                or impulses[other] < impulses[candidate]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            result.append(int(candidate))
    return result


def _representative_index(
    returns: np.ndarray,
    impulses: np.ndarray,
    eligible: np.ndarray,
) -> int:
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        return -1
    minimum_impulse = np.min(impulses[indices])
    minimum_indices = indices[np.isclose(impulses[indices], minimum_impulse)]
    return int(minimum_indices[np.argmax(returns[minimum_indices])])


def _fallback_tracking_index(
    returns: np.ndarray,
    impulses: np.ndarray,
    time20: np.ndarray,
    time50: np.ndarray,
    excess20: np.ndarray,
    excess50: np.ndarray,
) -> int:
    order = np.lexsort(
        (
            -returns,
            impulses,
            excess20,
            time20,
            excess50,
            time50,
        )
    )
    return int(order[0])


def _strata(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["ability"], row["response_branch"])].append(row)
    result = []
    for (ability, branch), items in sorted(groups.items()):
        selected = [item for item in items if item["selected_action_index"] >= 0]
        result.append(
            {
                "ability": ability,
                "response_branch": branch,
                "history_count": len(items),
                "qualified_history_count": sum(
                    item["qualified_action_count"] > 0 for item in items
                ),
                "selected_residuals": [
                    item["selected_residual"] for item in items
                ],
                "fallback_residuals_when_unqualified": [
                    item["fallback_tracking_residual"]
                    for item in items
                    if item["selected_action_index"] < 0
                ],
                "mean_selected_robot_impulse_n_s": (
                    None
                    if not selected
                    else float(
                        np.mean(
                            [item["selected_robot_impulse_n_s"] for item in selected]
                        )
                    )
                ),
            }
        )
    return result


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))
    metadata = collection["history_metadata"]
    with np.load(DATASET, allow_pickle=False) as data:
        scenario_ids = np.asarray(data["scenario_ids"], dtype=np.int64)
        decisions = np.asarray(data["checkpoint_decisions"], dtype=np.int64)
        residuals = np.asarray(data["candidate_residuals"], dtype=np.float64)
        returns = np.asarray(data["discounted_return"], dtype=np.float64)
        mean_errors = np.asarray(data["mean_tracking_error_m"], dtype=np.float64)
        time20 = np.asarray(data["time_above_20mm_seconds"], dtype=np.float64)
        time50 = np.asarray(data["time_above_50mm_seconds"], dtype=np.float64)
        excess20 = np.asarray(
            data["integrated_excess_above_20mm_m_s"], dtype=np.float64
        )
        excess50 = np.asarray(
            data["integrated_excess_above_50mm_m_s"], dtype=np.float64
        )
        impulses = np.asarray(data["robot_force_impulse_n_s"], dtype=np.float64)

    floating_tolerance = 64.0 * np.finfo(np.float64).eps
    qualified = (
        (mean_errors <= TOLERANCE_M + floating_tolerance)
        & (time50 <= floating_tolerance)
    )
    recoverable_only = (~qualified) & (time50 <= floating_tolerance)
    severe = time50 > floating_tolerance
    rows: list[dict[str, Any]] = []
    for index in range(len(scenario_ids)):
        representative = _representative_index(
            returns[index], impulses[index], qualified[index]
        )
        pareto = _pareto_indices(
            returns[index], impulses[index], qualified[index]
        )
        fallback = _fallback_tracking_index(
            returns[index],
            impulses[index],
            time20[index],
            time50[index],
            excess20[index],
            excess50[index],
        )
        meta = metadata[index]
        rows.append(
            {
                "history_index": index,
                "scenario_id": int(scenario_ids[index]),
                "ability": float(meta["ability"]),
                "response_branch": str(meta["response_branch"]),
                "checkpoint_decision": int(decisions[index]),
                "checkpoint_time_seconds": float(meta["checkpoint_time_seconds"]),
                "qualified_action_count": int(np.sum(qualified[index])),
                "qualified_residuals": residuals[index, qualified[index]].tolist(),
                "recoverable_only_action_count": int(
                    np.sum(recoverable_only[index])
                ),
                "severe_action_count": int(np.sum(severe[index])),
                "qualified_pareto_residuals": [
                    float(residuals[index, item]) for item in pareto
                ],
                "selected_action_index": representative,
                "selected_residual": (
                    None
                    if representative < 0
                    else float(residuals[index, representative])
                ),
                "selected_mean_tracking_error_m": (
                    None
                    if representative < 0
                    else float(mean_errors[index, representative])
                ),
                "selected_return": (
                    None
                    if representative < 0
                    else float(returns[index, representative])
                ),
                "selected_robot_impulse_n_s": (
                    None
                    if representative < 0
                    else float(impulses[index, representative])
                ),
                "fallback_tracking_action_index": fallback,
                "fallback_tracking_residual": float(residuals[index, fallback]),
                "fallback_mean_tracking_error_m": float(mean_errors[index, fallback]),
                "fallback_time_above_20mm_seconds": float(time20[index, fallback]),
                "fallback_time_above_50mm_seconds": float(time50[index, fallback]),
            }
        )

    finite = bool(
        all(
            np.all(np.isfinite(values))
            for values in (
                residuals,
                returns,
                mean_errors,
                time20,
                time50,
                excess20,
                excess50,
                impulses,
            )
        )
        and all(
            np.all(values >= 0.0)
            for values in (
                mean_errors,
                time20,
                time50,
                excess20,
                excess50,
                impulses,
            )
        )
    )
    selected_rows = [row for row in rows if row["selected_action_index"] >= 0]
    selected_residuals = np.asarray(
        [row["selected_residual"] for row in selected_rows], dtype=np.float64
    )
    upper = float(np.max(residuals))
    integrity_gates = {
        "source_collection_passed": bool(collection["all_gates_passed"]),
        "exact_18_histories_and_7_actions": residuals.shape == (18, 7),
        "common_registered_action_grid": bool(
            np.allclose(residuals, residuals[0], rtol=0.0, atol=0.0)
        ),
        "all_values_finite_nonnegative_where_required": finite,
        "fixed_20mm_and_50mm_thresholds_only": True,
        "zero_network_updates": True,
        "zero_new_simulation_episodes": True,
    }
    evidence_checks = {
        "every_history_has_qualified_action": len(selected_rows) == len(rows),
        "qualified_selection_varies_across_histories": bool(
            len(np.unique(selected_residuals)) > 1
        ) if len(selected_residuals) else False,
        "qualified_selection_not_all_upper_boundary": bool(
            np.any(selected_residuals < upper)
        ) if len(selected_residuals) else False,
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "existing-data fixed-standard seven-action feasibility audit",
        "qualification_rule": {
            "mean_tracking_error_at_or_below_m": TOLERANCE_M,
            "time_above_recoverable_boundary_seconds": 0.0,
            "recoverable_boundary_m": RECOVERABLE_M,
            "floating_point_tolerance_only": floating_tolerance,
        },
        "selection_rule": (
            "among qualified actions, select minimum measured robot impulse; "
            "break exact impulse ties by higher return; retain the full "
            "return/impulse Pareto set"
        ),
        "unqualified_fallback_is_diagnostic_only": (
            "lexicographically minimize time above 50mm, excess above 50mm, "
            "time above 20mm, excess above 20mm, robot impulse, then maximize return"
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
            "history_count": len(rows),
            "qualified_history_count": len(selected_rows),
            "qualified_branch_fraction": float(np.mean(qualified)),
            "recoverable_only_branch_fraction": float(np.mean(recoverable_only)),
            "severe_branch_fraction": float(np.mean(severe)),
            "mean_qualified_action_count": float(
                np.mean(np.sum(qualified, axis=1))
            ),
            "selected_residual_counts": {
                str(float(value)): int(np.sum(selected_residuals == value))
                for value in np.unique(selected_residuals)
            },
            "upper_boundary_selection_fraction_among_qualified_histories": (
                None
                if not len(selected_residuals)
                else float(np.mean(selected_residuals == upper))
            ),
        },
        "strata": _strata(rows),
        "histories": rows,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (DATASET, COLLECTION, Path(__file__))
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
