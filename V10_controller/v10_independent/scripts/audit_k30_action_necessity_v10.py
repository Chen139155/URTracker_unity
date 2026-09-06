"""Audit whether saved K30 policy action changes were tracking-forced."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "E1_K30_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART.json"
CONTRACT = ROOT / "docs" / "V10_ACTION_NECESSITY_AUDIT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_ACTION_NECESSITY_AUDIT.json"
TOLERANCE_M = 0.020


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _round_trips(episode: dict[str, Any]) -> list[dict[str, Any]]:
    trace = episode["decision_trace"]
    rows: list[dict[str, Any]] = []
    for index in range(2, len(trace)):
        before, excursion, returned = trace[index - 2 : index + 1]
        actions = [float(row["executed_delta_k"]) for row in (before, excursion, returned)]
        if not (
            np.isclose(actions[0], actions[2])
            and not np.isclose(actions[0], actions[1])
            and not np.isclose(actions[1], actions[2])
        ):
            continue
        qualified = [
            float(row["block_median_tracking_error_m"]) <= TOLERANCE_M
            for row in (before, excursion, returned)
        ]
        rows.append(
            {
                "cell_key": episode["cell_key"],
                "return_decision_index": int(returned["decision_index"]),
                "all_three_blocks_qualified": bool(all(qualified)),
                "delta_k": actions,
                "applied_k_n_per_m": [
                    float(row["applied_k_n_per_m"])
                    for row in (before, excursion, returned)
                ],
                "block_median_tracking_error_mm": [
                    1000.0 * float(row["block_median_tracking_error_m"])
                    for row in (before, excursion, returned)
                ],
                "block_patient_mean_task_support_n": [
                    float(row["block_mean_patient_active_task_support_n"])
                    for row in (before, excursion, returned)
                ],
                "block_robot_mean_task_support_n": [
                    float(row["block_mean_robot_task_support_n"])
                    for row in (before, excursion, returned)
                ],
            }
        )
    return rows


def _controller_metrics(episodes: list[dict[str, Any]], learned: bool) -> dict[str, Any]:
    changes: list[dict[str, Any]] = []
    round_trips: list[dict[str, Any]] = []
    for episode in episodes:
        trace = episode["decision_trace"]
        round_trips.extend(_round_trips(episode))
        for index in range(1, len(trace)):
            previous = trace[index - 1]
            current = trace[index]
            previous_delta = float(previous["executed_delta_k"])
            current_delta = float(current["executed_delta_k"])
            if np.isclose(previous_delta, current_delta):
                continue
            previous_k = float(previous["applied_k_n_per_m"])
            current_k = float(current["applied_k_n_per_m"])
            row: dict[str, Any] = {
                "cell_key": episode["cell_key"],
                "decision_index": int(current["decision_index"]),
                "previous_delta_k": previous_delta,
                "current_delta_k": current_delta,
                "previous_k_n_per_m": previous_k,
                "current_k_n_per_m": current_k,
                "absolute_k_jump_n_per_m": abs(current_k - previous_k),
                "both_blocks_qualified": bool(
                    float(previous["block_median_tracking_error_m"]) <= TOLERANCE_M
                    and float(current["block_median_tracking_error_m"]) <= TOLERANCE_M
                ),
            }
            if learned:
                decision = current["policy_decision"]
                previous_index = int(previous["requested_action_index"])
                current_index = int(current["requested_action_index"])
                feasible = [bool(value) for value in decision["tracking_feasible_mask"]]
                probabilities = np.asarray(decision["masked_actor_probabilities"], dtype=np.float64)
                returns = np.asarray(decision["therapeutic_return_values"], dtype=np.float64)
                ordered_probabilities = np.sort(probabilities)
                row.update(
                    {
                        "previous_action_predicted_feasible": feasible[previous_index],
                        "all_actions_predicted_feasible": bool(all(feasible)),
                        "selection_branch": decision["selection_branch"],
                        "selected_minus_previous_actor_probability": float(
                            probabilities[current_index] - probabilities[previous_index]
                        ),
                        "actor_top_two_probability_gap": float(
                            ordered_probabilities[-1] - ordered_probabilities[-2]
                        ),
                        "selected_minus_previous_therapeutic_return": float(
                            returns[current_index] - returns[previous_index]
                        ),
                    }
                )
            changes.append(row)

    jumps = [float(row["absolute_k_jump_n_per_m"]) for row in changes]
    qualified_changes = [row for row in changes if row["both_blocks_qualified"]]
    full_range = [row for row in changes if np.isclose(row["absolute_k_jump_n_per_m"], 60.0)]
    result: dict[str, Any] = {
        "episode_count": len(episodes),
        "change_count": len(changes),
        "equal_weight_mean_changes_per_episode": float(
            np.mean([episode["action_change_count"] for episode in episodes])
        ),
        "both_blocks_qualified_change_count": len(qualified_changes),
        "both_blocks_qualified_change_fraction": (
            len(qualified_changes) / len(changes) if changes else 0.0
        ),
        "absolute_k_jump_n_per_m": _summary(jumps),
        "full_6_to_66_or_66_to_6_jump_count": len(full_range),
        "immediate_round_trip_count": len(round_trips),
        "qualified_immediate_round_trip_count": sum(
            row["all_three_blocks_qualified"] for row in round_trips
        ),
        "changes": changes,
        "immediate_round_trips": round_trips,
    }
    if learned:
        forced = [row for row in changes if not row["previous_action_predicted_feasible"]]
        discretionary = [row for row in changes if row["previous_action_predicted_feasible"]]
        qualified_discretionary = [
            row for row in discretionary if row["both_blocks_qualified"]
        ]
        result.update(
            {
                "tracking_forced_change_count": len(forced),
                "tracking_forced_change_fraction": len(forced) / len(changes) if changes else 0.0,
                "previous_action_still_feasible_change_count": len(discretionary),
                "previous_action_still_feasible_change_fraction": (
                    len(discretionary) / len(changes) if changes else 0.0
                ),
                "qualified_and_previous_action_still_feasible_change_count": len(
                    qualified_discretionary
                ),
                "all_actions_predicted_feasible_change_count": sum(
                    row["all_actions_predicted_feasible"] for row in changes
                ),
                "discretionary_selected_minus_previous_actor_probability": _summary(
                    [row["selected_minus_previous_actor_probability"] for row in discretionary]
                ),
                "discretionary_actor_top_two_probability_gap": _summary(
                    [row["actor_top_two_probability_gap"] for row in discretionary]
                ),
                "discretionary_selected_minus_previous_therapeutic_return": _summary(
                    [row["selected_minus_previous_therapeutic_return"] for row in discretionary]
                ),
            }
        )
    return result


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("refusing to overwrite action-necessity report")
    with SOURCE.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    controllers = {
        name: _controller_metrics(
            source["validation"][name]["episodes"], learned=name == "learned"
        )
        for name in ("learned", "fixed_k30", "rule_aan")
    }
    learned = controllers["learned"]
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "zero-simulation ordered-trace action-necessity audit",
        "contract": str(CONTRACT.resolve()),
        "source_report": str(SOURCE.resolve()),
        "source_hashes": {
            "contract_sha256": _sha256(CONTRACT),
            "source_report_sha256": _sha256(SOURCE),
            "runner_sha256": _sha256(Path(__file__)),
        },
        "definitions": {
            "tracking_forced_change": "previous action is infeasible in the saved current-decision tracking mask",
            "discretionary_change": "previous action remains feasible in that saved mask",
            "immediate_round_trip": "exact A-B-A action sequence across three 0.5-second blocks",
            "qualified": "saved block median tracking error <= 0.020 m",
        },
        "controllers": controllers,
        "descriptive_findings": {
            "most_learned_changes_not_tracking_forced": (
                learned["previous_action_still_feasible_change_count"]
                > learned["tracking_forced_change_count"]
            ),
            "qualified_immediate_round_trips_present": (
                learned["qualified_immediate_round_trip_count"] > 0
            ),
            "full_range_jumps_present": (
                learned["full_6_to_66_or_66_to_6_jump_count"] > 0
            ),
        },
        "integrity": {
            "source_original_preserved": True,
            "exact_three_controllers": len(controllers) == 3,
            "exact_nine_episodes_per_controller": all(
                value["episode_count"] == 9 for value in controllers.values()
            ),
            "zero_environment_steps": True,
            "zero_network_updates": True,
            "no_new_numeric_acceptance_threshold": True,
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    learned = report["controllers"]["learned"]
    rule = report["controllers"]["rule_aan"]
    print(
        json.dumps(
            {
                "learned_change_count": learned["change_count"],
                "tracking_forced_change_count": learned["tracking_forced_change_count"],
                "previous_action_still_feasible_change_count": learned[
                    "previous_action_still_feasible_change_count"
                ],
                "qualified_discretionary_change_count": learned[
                    "qualified_and_previous_action_still_feasible_change_count"
                ],
                "learned_jump_n_per_m": learned["absolute_k_jump_n_per_m"],
                "rule_jump_n_per_m": rule["absolute_k_jump_n_per_m"],
                "learned_round_trips": learned["immediate_round_trip_count"],
                "learned_qualified_round_trips": learned[
                    "qualified_immediate_round_trip_count"
                ],
                "learned_full_range_jumps": learned[
                    "full_6_to_66_or_66_to_6_jump_count"
                ],
                "actor_top_two_probability_gap": learned[
                    "discretionary_actor_top_two_probability_gap"
                ],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if all(report["integrity"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

