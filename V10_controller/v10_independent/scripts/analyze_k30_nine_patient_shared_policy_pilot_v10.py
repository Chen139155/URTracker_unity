"""Analyze the completed nine-patient pilot without running simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "E1_K30_NINE_PATIENT_SHARED_POLICY_PILOT.json"
OUTPUT = ROOT / "reports" / "E1_K30_NINE_PATIENT_SHARED_POLICY_DIAGNOSTIC.json"
TOLERANCE_M = 0.020
ACTIONS = np.asarray([-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0, 1.2])
GAMMA = 0.99**25


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flat(decisions: list[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray(
        [value for decision in decisions for value in decision[field]],
        dtype=np.float64,
    )


def _episode_metrics(episode: dict[str, Any]) -> dict[str, float]:
    decisions = episode["decision_trace"]
    errors = _flat(decisions, "tracking_error_trace_m")
    patient_impulse = float(
        sum(row["block_patient_active_task_support_impulse_n_s"] for row in decisions)
    )
    robot_impulse = float(
        sum(row["block_robot_task_support_impulse_n_s"] for row in decisions)
    )
    actions = np.asarray([row["executed_delta_k"] for row in decisions])
    return {
        "normalized_excess_error_area_seconds": float(
            np.sum(np.maximum(errors - TOLERANCE_M, 0.0) / TOLERANCE_M) * 0.02
        ),
        "patient_task_support_impulse_n_s": patient_impulse,
        "robot_task_support_impulse_n_s": robot_impulse,
        "patient_support_share_by_impulse": float(
            patient_impulse / max(patient_impulse + robot_impulse, 1e-12)
        ),
        "action_total_variation": float(np.sum(np.abs(np.diff(actions)))),
        "maximum_action_jump": float(np.max(np.abs(np.diff(actions)))),
    }


def _controller_summary(result: dict[str, Any]) -> dict[str, Any]:
    rows = [_episode_metrics(episode) for episode in result["episodes"]]
    return {
        "controller": result["name"],
        "episode_count": len(rows),
        "recovery_rate": float(
            np.mean([episode["recovered_within_session"] for episode in result["episodes"]])
        ),
        **{
            name: float(np.mean([row[name] for row in rows]))
            for name in rows[0]
        },
        "mean_action_change_count": float(
            np.mean([episode["action_change_count"] for episode in result["episodes"]])
        ),
    }


def _phase_decomposition(result: dict[str, Any]) -> list[dict[str, Any]]:
    totals = {phase: defaultdict(float) for phase in ("recovery", "maintenance")}
    for episode in result["episodes"]:
        recovery = episode["paper_aan_metrics"]["recovery_decision_index"]
        for index, decision in enumerate(episode["decision_trace"]):
            phase = "recovery" if recovery is None or index <= recovery else "maintenance"
            totals[phase]["decision_count"] += 1
            totals[phase]["robot_task_support_impulse_n_s"] += decision[
                "block_robot_task_support_impulse_n_s"
            ]
            totals[phase]["patient_task_support_impulse_n_s"] += decision[
                "block_patient_active_task_support_impulse_n_s"
            ]
            totals[phase]["normalized_excess_error_area_seconds"] += sum(
                max(float(error) - TOLERANCE_M, 0.0) / TOLERANCE_M * 0.02
                for error in decision["tracking_error_trace_m"]
            )
    return [
        {
            "controller": result["name"],
            "phase": phase,
            "decision_count": int(values["decision_count"]),
            **{
                name: float(value / len(result["episodes"]))
                for name, value in values.items()
                if name != "decision_count"
            },
        }
        for phase, values in totals.items()
    ]


def _cell_comparison(validation: dict[str, Any]) -> list[dict[str, Any]]:
    tables = {
        name: {episode["cell_key"]: episode for episode in result["episodes"]}
        for name, result in validation.items()
        if name in {"learned", "fixed_k30", "rule_aan"}
    }
    rows = []
    for cell, episode in sorted(tables["learned"].items()):
        learned = _episode_metrics(episode)
        fixed = _episode_metrics(tables["fixed_k30"][cell])
        ability_text, branch_text = cell.split("|")
        row = {
            "cell": cell,
            "ability": float(ability_text.split("=")[1]),
            "branch": branch_text.split("=")[1],
        }
        for name in (
            "normalized_excess_error_area_seconds",
            "patient_task_support_impulse_n_s",
            "robot_task_support_impulse_n_s",
            "patient_support_share_by_impulse",
        ):
            row[f"learned_{name}"] = learned[name]
            row[f"fixed_{name}"] = fixed[name]
            row[f"delta_{name}"] = learned[name] - fixed[name]
        rows.append(row)
    return rows


def _ability_driver(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for ability in (0.2, 0.5, 0.8):
        selected = [row for row in cells if row["ability"] == ability]
        rows.append(
            {
                "ability": ability,
                "cell_count": len(selected),
                "mean_delta_excess_area_seconds": float(
                    np.mean(
                        [
                            row["delta_normalized_excess_error_area_seconds"]
                            for row in selected
                        ]
                    )
                ),
                "mean_delta_patient_impulse_n_s": float(
                    np.mean(
                        [row["delta_patient_task_support_impulse_n_s"] for row in selected]
                    )
                ),
                "mean_delta_robot_impulse_n_s": float(
                    np.mean(
                        [row["delta_robot_task_support_impulse_n_s"] for row in selected]
                    )
                ),
            }
        )
    return rows


def _paired_action_signal(training: dict[str, Any]) -> list[dict[str, Any]]:
    metric_names = {
        "patient_support_n": "block_mean_patient_active_task_support_n",
        "robot_support_n": "block_mean_robot_task_support_n",
        "tracking_median_m": "block_median_tracking_error_m",
        "patient_support_share": "block_patient_active_support_share_by_impulse",
    }
    matrices: dict[str, list[list[float]]] = {name: [] for name in metric_names}
    for episode in training["episodes"]:
        decisions = [
            row
            for row in episode["decision_trace"]
            if row["selection_mode"] == "balanced_forced_exploration"
        ]
        for name, field in metric_names.items():
            matrices[name].append(
                [
                    float(
                        np.mean(
                            [
                                row[field]
                                for row in decisions
                                if np.isclose(row["executed_delta_k"], action)
                            ]
                        )
                    )
                    for action in ACTIONS
                ]
            )
    arrays = {name: np.asarray(values) for name, values in matrices.items()}
    partial_r2: dict[str, float] = {}
    episode_index = np.repeat(np.arange(len(training["episodes"])), len(ACTIONS))
    action_index = np.tile(np.arange(len(ACTIONS)), len(training["episodes"]))
    episode_design = np.eye(len(training["episodes"]))[episode_index]
    full_design = np.column_stack((episode_design, np.eye(len(ACTIONS))[action_index, 1:]))
    for name, values in arrays.items():
        y = values.reshape(-1)
        residual_base = y - episode_design @ np.linalg.lstsq(
            episode_design, y, rcond=None
        )[0]
        residual_full = y - full_design @ np.linalg.lstsq(full_design, y, rcond=None)[0]
        partial_r2[name] = float(
            1.0 - np.sum(residual_full**2) / np.sum(residual_base**2)
        )
    zero_index = int(np.flatnonzero(ACTIONS == 0.0)[0])
    rows = []
    t_95 = 2.0301
    for index, action in enumerate(ACTIONS):
        row: dict[str, Any] = {"delta_k": float(action)}
        for name, values in arrays.items():
            differences = values[:, index] - values[:, zero_index]
            standard_error = float(np.std(differences, ddof=1) / np.sqrt(len(differences)))
            row[f"mean_{name}"] = float(np.mean(values[:, index]))
            row[f"paired_delta_vs_k30_{name}"] = float(np.mean(differences))
            row[f"paired_delta_ci95_low_{name}"] = float(
                np.mean(differences) - t_95 * standard_error
            )
            row[f"paired_delta_ci95_high_{name}"] = float(
                np.mean(differences) + t_95 * standard_error
            )
            row[f"partial_r2_{name}"] = partial_r2[name]
        rows.append(row)
    return rows


def _policy_alignment(learned: dict[str, Any], training: dict[str, Any]) -> dict[str, Any]:
    selected_q = []
    realized_returns = []
    q_spans = []
    selected_is_best = 0
    selected_is_top_two = 0
    qualified_count = 0
    false_feasible = 0
    false_infeasible = 0
    fallback_count = 0
    for episode in learned["episodes"]:
        decisions = episode["decision_trace"]
        support = np.asarray(
            [row["block_mean_patient_active_task_support_n"] for row in decisions]
        )
        returns = np.zeros(len(decisions))
        future = 0.0
        for index in range(len(decisions) - 1, -1, -1):
            future = (1.0 - GAMMA) * support[index] + GAMMA * future
            returns[index] = future
        for index, row in enumerate(decisions):
            policy = row["policy_decision"]
            action = int(policy["selected_action_index"])
            tracking = np.asarray(policy["tracking_signed_median_margin_values"])
            patient = np.asarray(policy["patient_support_values_n"])
            feasible = tracking <= 0.0
            actual_feasible = row["block_median_tracking_error_m"] <= TOLERANCE_M
            predicted_feasible = bool(feasible[action])
            false_feasible += int(predicted_feasible and not actual_feasible)
            false_infeasible += int(not predicted_feasible and actual_feasible)
            fallback_count += int(
                policy["selection_branch"] == "tracking_recovery_fallback"
            )
            selected_q.append(float(patient[action]))
            realized_returns.append(float(returns[index]))
            q_spans.append(float(np.max(patient) - np.min(patient)))
            if np.any(feasible):
                qualified_count += 1
                order = np.argsort(patient[feasible])[::-1]
                feasible_indices = np.flatnonzero(feasible)[order]
                selected_is_best += int(action == feasible_indices[0])
                selected_is_top_two += int(action in feasible_indices[:2])
    selected_q_array = np.asarray(selected_q)
    return_array = np.asarray(realized_returns)
    final_alpha = float(training["final_alpha"])
    return {
        "decision_count": len(selected_q),
        "qualified_branch_decision_count": qualified_count,
        "fallback_decision_count": fallback_count,
        "tracking_false_feasible_count": false_feasible,
        "tracking_false_infeasible_count": false_infeasible,
        "selected_highest_patient_q_count": selected_is_best,
        "selected_top_two_patient_q_count": selected_is_top_two,
        "selected_highest_patient_q_fraction": float(
            selected_is_best / qualified_count
        ),
        "mean_patient_q_action_span": float(np.mean(q_spans)),
        "mean_selected_patient_q": float(np.mean(selected_q_array)),
        "mean_realized_discounted_patient_return": float(np.mean(return_array)),
        "selected_q_minus_realized_return_bias": float(
            np.mean(selected_q_array - return_array)
        ),
        "selected_q_realized_return_mae": float(
            np.mean(np.abs(selected_q_array - return_array))
        ),
        "selected_q_realized_return_correlation": float(
            np.corrcoef(selected_q_array, return_array)[0, 1]
        ),
        "final_alpha": final_alpha,
        "final_update_entropy": float(training["final_entropy"]),
        "maximum_eight_action_entropy_bonus_scale": float(
            final_alpha * np.log(len(ACTIONS))
        ),
        "final_target_entropy_fraction": float(
            training["entropy_schedule"][-1]["target_entropy_fraction"]
        ),
    }


def _response_axis(validation: dict[str, Any]) -> dict[str, Any]:
    rows = []
    effective_unique = {}
    for controller in ("learned", "fixed_k30", "rule_aan"):
        episodes = validation[controller]["episodes"]
        table = {episode["cell_key"]: episode for episode in episodes}
        signatures = set()
        responsive_trigger_count = 0
        for episode in episodes:
            decisions = episode["decision_trace"]
            signature_values = {
                "actions": [row["executed_delta_k"] for row in decisions],
                "tracking": _flat(decisions, "tracking_error_trace_m").tolist(),
                "patient": _flat(
                    decisions, "patient_active_task_support_trace_n"
                ).tolist(),
                "robot": _flat(decisions, "robot_task_support_trace_n").tolist(),
                "gaze": _flat(decisions, "gaze_relative_error_trace").tolist(),
            }
            signatures.add(
                hashlib.sha256(
                    json.dumps(signature_values, separators=(",", ":")).encode()
                ).hexdigest()
            )
            if episode["response_branch"] != "challenge_responsive":
                continue
            physical = [
                row
                for decision in decisions
                for row in decision.get("paper_physical_trace", [])
                if row["gaze_sample_updated"]
            ]
            keys = [
                (
                    row["gaze_source_sequence_index"],
                    row["gaze_source_start_index"],
                    row["gaze_source_sample_index"],
                )
                for row in physical
            ]
            jumps = sum(
                current[:2] != previous[:2] or current[2] != previous[2] + 1
                for previous, current in zip(keys, keys[1:])
            )
            responsive_trigger_count += int(jumps > 0)
        for ability in (0.2, 0.5, 0.8):
            challenge = table[
                f"ability={ability:.2f}|branch=challenge_responsive"
            ]
            persistent = table[f"ability={ability:.2f}|branch=persistent_low"]
            same = all(
                np.array_equal(
                    _flat(challenge["decision_trace"], field),
                    _flat(persistent["decision_trace"], field),
                )
                for field in (
                    "tracking_error_trace_m",
                    "patient_active_task_support_trace_n",
                    "robot_task_support_trace_n",
                    "gaze_relative_error_trace",
                )
            ) and np.array_equal(
                [row["executed_delta_k"] for row in challenge["decision_trace"]],
                [row["executed_delta_k"] for row in persistent["decision_trace"]],
            )
            rows.append(
                {
                    "controller": controller,
                    "ability": ability,
                    "challenge_and_persistent_exactly_identical": bool(same),
                }
            )
        effective_unique[controller] = {
            "declared_cells": len(episodes),
            "unique_closed_loop_trajectory_signatures": len(signatures),
            "responsive_cells_with_observable_source_jump": responsive_trigger_count,
        }
    return {"pair_checks": rows, "controller_summary": effective_unique}


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic: {OUTPUT}")
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    validation = source["validation"]
    controller_metrics = [
        _controller_summary(validation[name])
        for name in ("learned", "fixed_k30", "rule_aan")
    ]
    cells = _cell_comparison(validation)
    phases = [
        row
        for name in ("learned", "fixed_k30", "rule_aan")
        for row in _phase_decomposition(validation[name])
    ]
    action_signal = _paired_action_signal(source["training"])
    alignment = _policy_alignment(validation["learned"], source["training"])
    response_axis = _response_axis(validation)
    recomputed = {row["controller"]: row for row in controller_metrics}
    report_reconciliation = {
        name: {
            "excess_area_absolute_difference": abs(
                recomputed[name]["normalized_excess_error_area_seconds"]
                - validation[name][
                    "equal_weight_mean_normalized_excess_error_area_seconds"
                ]
            ),
            "patient_impulse_absolute_difference": abs(
                recomputed[name]["patient_task_support_impulse_n_s"]
                - validation[name][
                    "equal_weight_mean_patient_task_support_impulse_n_s"
                ]
            ),
            "robot_impulse_absolute_difference": abs(
                recomputed[name]["robot_task_support_impulse_n_s"]
                - validation[name][
                    "equal_weight_mean_robot_task_support_impulse_n_s"
                ]
            ),
        }
        for name in recomputed
    }
    result = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "zero-simulation post-run diagnostic of the completed nine-patient pilot",
        "source_report": str(SOURCE.resolve()),
        "source_report_sha256": _sha256(SOURCE),
        "source_runner": str(
            (ROOT / "scripts" / "train_k30_nine_patient_shared_policy_pilot_v10.py").resolve()
        ),
        "metric_definitions": {
            "normalized_excess_error_area_seconds": "sum(max(error-0.020,0)/0.020*0.02) per 25 s session, then equal-weight mean over nine declared cells",
            "patient_task_support_impulse_n_s": "time integral of non-negative simulated patient active force projected on the active task-support direction",
            "robot_task_support_impulse_n_s": "time integral of non-negative robot force projected on the same task-support direction",
            "patient_support_share_by_impulse": "patient task-support impulse divided by patient plus robot task-support impulse",
        },
        "report_reconciliation": report_reconciliation,
        "controller_metrics": controller_metrics,
        "phase_decomposition": phases,
        "cell_comparison": cells,
        "ability_driver": _ability_driver(cells),
        "randomized_action_signal": action_signal,
        "policy_alignment": alignment,
        "response_axis_audit": response_axis,
        "verified_findings": [
            "the learned policy improves tracking excess but uses more robot task support and slightly less patient task support than fixed K30",
            "the robot-assistance increase is broad across all nine declared cells; the patient-support loss is concentrated in the low-ability row",
            "the replay and learner do not use macro reward, robot-contribution reward, or action-smoothness reward when the patient-support objective is selected",
            "randomized delta_k has a strong effect on robot support but only a weak effect on raw patient active support in this pilot",
            "the frozen learned policy chatters across the full action range",
            "challenge-responsive and persistent-low validation trajectories are exact duplicates for the learned policy at every ability, so the learned validation realizes only six unique trajectories",
        ],
        "limitations": [
            "one validation episode per declared cell does not estimate between-session uncertainty",
            "training traces did not persist candidate_response_triggered metadata, so realized response-branch coverage during training cannot be audited",
            "paired forced-action estimates include sequential carryover and measure short-block assignment effects under the exploratory policy",
            "the simulator patient-support variable is hidden ground truth and is not itself a directly measurable real-robot human-effort signal",
        ],
    }
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    result = run()
    learned, fixed, _ = result["controller_metrics"]
    print(
        json.dumps(
            {
                "metrics_reconciled": all(
                    max(values.values()) < 1e-12
                    for values in result["report_reconciliation"].values()
                ),
                "learned_minus_fixed_excess": learned[
                    "normalized_excess_error_area_seconds"
                ]
                - fixed["normalized_excess_error_area_seconds"],
                "learned_minus_fixed_patient_impulse": learned[
                    "patient_task_support_impulse_n_s"
                ]
                - fixed["patient_task_support_impulse_n_s"],
                "learned_minus_fixed_robot_impulse": learned[
                    "robot_task_support_impulse_n_s"
                ]
                - fixed["robot_task_support_impulse_n_s"],
                "effective_unique_learned_validation_trajectories": result[
                    "response_axis_audit"
                ]["controller_summary"]["learned"][
                    "unique_closed_loop_trajectory_signatures"
                ],
                "output": str(OUTPUT),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
