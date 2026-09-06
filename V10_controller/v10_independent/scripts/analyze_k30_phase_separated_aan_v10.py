"""Derive the approved phase-separated AAN evaluation from saved traces."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "E1_K30_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART.json"
CONTRACT = ROOT / "docs" / "V10_PHASE_SEPARATED_AAN_EVALUATION_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_PHASE_SEPARATED_AAN_EVALUATION.json"
TOLERANCE_M = 0.020
DECISION_SECONDS = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runs(values: np.ndarray) -> list[int]:
    if not len(values):
        return []
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    stops = np.r_[starts[1:], len(values)]
    return (stops - starts).astype(int).tolist()


def _episode_phase_metrics(episode: dict[str, Any]) -> dict[str, Any]:
    trace = episode["decision_trace"]
    medians = np.asarray(
        [row["block_median_tracking_error_m"] for row in trace],
        dtype=np.float64,
    )
    qualified = medians <= TOLERANCE_M
    qualified_indices = np.flatnonzero(qualified)
    first_qualified = int(qualified_indices[0]) if len(qualified_indices) else None
    qualified_seconds = float(np.sum(qualified) * DECISION_SECONDS)
    patient_impulses = np.asarray(
        [row["block_patient_active_task_support_impulse_n_s"] for row in trace],
        dtype=np.float64,
    )
    robot_impulses = np.asarray(
        [row["block_robot_task_support_impulse_n_s"] for row in trace],
        dtype=np.float64,
    )
    patient_work = np.asarray(
        [row["block_patient_active_task_positive_work_j"] for row in trace],
        dtype=np.float64,
    )
    robot_work = np.asarray(
        [row["block_robot_task_positive_work_j"] for row in trace],
        dtype=np.float64,
    )
    patient_qualified_impulse = float(np.sum(patient_impulses[qualified]))
    robot_qualified_impulse = float(np.sum(robot_impulses[qualified]))
    patient_qualified_work = float(np.sum(patient_work[qualified]))
    robot_qualified_work = float(np.sum(robot_work[qualified]))
    support_total = patient_qualified_impulse + robot_qualified_impulse

    errors = np.asarray(
        [value for row in trace for value in row["tracking_error_trace_m"]],
        dtype=np.float64,
    )
    excess_area = float(
        np.sum(np.maximum(errors - TOLERANCE_M, 0.0) / TOLERANCE_M) * 0.02
    )
    post_unqualified = (
        ~qualified[first_qualified + 1 :]
        if first_qualified is not None
        else np.asarray([], dtype=bool)
    )
    requalification_count = 0
    if first_qualified is not None and first_qualified + 1 < len(qualified):
        later = qualified[first_qualified + 1 :]
        previous = qualified[first_qualified:-1]
        requalification_count = int(np.sum(later & ~previous))
    unqualified_runs = [
        length
        for value, length in zip(
            post_unqualified[
                np.flatnonzero(
                    np.r_[True, post_unqualified[1:] != post_unqualified[:-1]]
                )
            ]
            if len(post_unqualified)
            else [],
            _runs(post_unqualified),
            strict=True,
        )
        if bool(value)
    ]

    actions = np.asarray(
        [row["executed_delta_k"] for row in trace], dtype=np.float64
    )
    changes = np.diff(actions)
    change_mask = ~np.isclose(changes, 0.0)
    nonzero_changes = changes[change_mask]
    reversals = int(
        np.sum(nonzero_changes[1:] * nonzero_changes[:-1] < 0.0)
    )
    action_runs = _runs(actions)
    qualified_to_qualified_changes = int(
        np.sum(change_mask & qualified[:-1] & qualified[1:])
    )
    change_count = int(np.sum(change_mask))

    return {
        "cell_key": episode["cell_key"],
        "episode_index": int(episode["episode_index"]),
        "recovered": first_qualified is not None,
        "first_qualified_decision_index": first_qualified,
        "recovery_time_seconds": (
            float((first_qualified + 1) * DECISION_SECONDS)
            if first_qualified is not None
            else None
        ),
        "normalized_excess_error_area_seconds": excess_area,
        "qualified_block_count": int(np.sum(qualified)),
        "qualified_fraction": float(np.mean(qualified)),
        "qualified_seconds": qualified_seconds,
        "post_recovery_unqualified_block_count": int(np.sum(post_unqualified)),
        "longest_post_recovery_unqualified_seconds": float(
            max(unqualified_runs, default=0) * DECISION_SECONDS
        ),
        "requalification_count": requalification_count,
        "qualified_patient_task_support_impulse_n_s": patient_qualified_impulse,
        "qualified_robot_task_support_impulse_n_s": robot_qualified_impulse,
        "qualified_patient_mean_task_support_n": (
            patient_qualified_impulse / qualified_seconds
            if qualified_seconds > 0.0
            else None
        ),
        "qualified_robot_mean_task_support_n": (
            robot_qualified_impulse / qualified_seconds
            if qualified_seconds > 0.0
            else None
        ),
        "qualified_patient_positive_work_j": patient_qualified_work,
        "qualified_robot_positive_work_j": robot_qualified_work,
        "qualified_patient_mean_positive_power_w": (
            patient_qualified_work / qualified_seconds
            if qualified_seconds > 0.0
            else None
        ),
        "qualified_robot_mean_positive_power_w": (
            robot_qualified_work / qualified_seconds
            if qualified_seconds > 0.0
            else None
        ),
        "qualified_patient_support_share_by_impulse": (
            patient_qualified_impulse / support_total
            if support_total > 0.0
            else None
        ),
        "whole_session_patient_task_support_impulse_n_s_descriptive": float(
            np.sum(patient_impulses)
        ),
        "whole_session_robot_task_support_impulse_n_s_descriptive": float(
            np.sum(robot_impulses)
        ),
        "action_change_count": change_count,
        "action_total_variation": float(np.sum(np.abs(changes))),
        "median_action_dwell_seconds": float(
            np.median(action_runs) * DECISION_SECONDS
        ),
        "action_reversal_count": reversals,
        "qualified_to_qualified_action_change_count": (
            qualified_to_qualified_changes
        ),
        "qualified_to_qualified_action_change_fraction": (
            qualified_to_qualified_changes / change_count
            if change_count
            else 0.0
        ),
    }


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "recovery_time_seconds",
        "normalized_excess_error_area_seconds",
        "qualified_block_count",
        "qualified_fraction",
        "qualified_seconds",
        "post_recovery_unqualified_block_count",
        "longest_post_recovery_unqualified_seconds",
        "requalification_count",
        "qualified_patient_task_support_impulse_n_s",
        "qualified_robot_task_support_impulse_n_s",
        "qualified_patient_mean_task_support_n",
        "qualified_robot_mean_task_support_n",
        "qualified_patient_positive_work_j",
        "qualified_robot_positive_work_j",
        "qualified_patient_mean_positive_power_w",
        "qualified_robot_mean_positive_power_w",
        "qualified_patient_support_share_by_impulse",
        "whole_session_patient_task_support_impulse_n_s_descriptive",
        "whole_session_robot_task_support_impulse_n_s_descriptive",
        "action_change_count",
        "action_total_variation",
        "median_action_dwell_seconds",
        "action_reversal_count",
        "qualified_to_qualified_action_change_fraction",
    )
    return {
        "episode_count": len(rows),
        "recovery_rate": float(np.mean([row["recovered"] for row in rows])),
        **{f"equal_weight_mean_{field}": _mean(rows, field) for field in fields},
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("refusing to overwrite phase-separated report")
    with SOURCE.open("r", encoding="utf-8") as handle:
        source = json.load(handle)

    controllers: dict[str, Any] = {}
    for name in ("learned", "fixed_k30", "rule_aan"):
        rows = [
            _episode_phase_metrics(episode)
            for episode in source["validation"][name]["episodes"]
        ]
        controllers[name] = {"aggregate": _aggregate(rows), "episodes": rows}

    learned = controllers["learned"]["aggregate"]
    fixed = controllers["fixed_k30"]["aggregate"]
    rule = controllers["rule_aan"]["aggregate"]
    paired_cells = []
    tables = {
        name: {row["cell_key"]: row for row in payload["episodes"]}
        for name, payload in controllers.items()
    }
    for cell in sorted(tables["learned"]):
        learned_row = tables["learned"][cell]
        fixed_row = tables["fixed_k30"][cell]
        rule_row = tables["rule_aan"][cell]
        paired_cells.append(
            {
                "cell_key": cell,
                "learned": learned_row,
                "fixed_k30": fixed_row,
                "rule_aan": rule_row,
                "learned_minus_fixed": {
                    field: float(learned_row[field] - fixed_row[field])
                    for field in (
                        "normalized_excess_error_area_seconds",
                        "qualified_patient_mean_task_support_n",
                        "qualified_robot_mean_task_support_n",
                        "qualified_patient_mean_positive_power_w",
                        "qualified_robot_mean_positive_power_w",
                    )
                },
            }
        )

    directional_gates = {
        "all_nine_learned_sessions_recovered": learned["recovery_rate"] == 1.0,
        "equal_weight_excess_area_lower_than_fixed_k30": learned[
            "equal_weight_mean_normalized_excess_error_area_seconds"
        ]
        < fixed["equal_weight_mean_normalized_excess_error_area_seconds"],
        "qualified_patient_mean_support_not_lower_than_fixed_k30": learned[
            "equal_weight_mean_qualified_patient_mean_task_support_n"
        ]
        >= fixed["equal_weight_mean_qualified_patient_mean_task_support_n"],
        "qualified_robot_mean_support_lower_than_fixed_k30": learned[
            "equal_weight_mean_qualified_robot_mean_task_support_n"
        ]
        < fixed["equal_weight_mean_qualified_robot_mean_task_support_n"],
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "approved post-hoc phase-separated AAN evaluation; no simulation or learning",
        "contract": str(CONTRACT.resolve()),
        "source_report": str(SOURCE.resolve()),
        "source_hashes": {
            "contract_sha256": _sha256(CONTRACT),
            "source_report_sha256": _sha256(SOURCE),
            "runner_sha256": _sha256(Path(__file__)),
        },
        "phase_rule": {
            "decision_seconds": DECISION_SECONDS,
            "qualified_if_block_median_error_m_lte": TOLERANCE_M,
            "recovery_and_relapse": "tracking outcomes only",
            "qualified_blocks": "patient contribution and robot substitution per qualified second",
        },
        "controllers": controllers,
        "paired_cells": paired_cells,
        "directional_gates": directional_gates,
        "all_phase_separated_directions_passed": all(
            directional_gates.values()
        ),
        "learned_minus_fixed_equal_weight": {
            "normalized_excess_error_area_seconds": float(
                learned["equal_weight_mean_normalized_excess_error_area_seconds"]
                - fixed["equal_weight_mean_normalized_excess_error_area_seconds"]
            ),
            "qualified_patient_mean_task_support_n": float(
                learned["equal_weight_mean_qualified_patient_mean_task_support_n"]
                - fixed["equal_weight_mean_qualified_patient_mean_task_support_n"]
            ),
            "qualified_robot_mean_task_support_n": float(
                learned["equal_weight_mean_qualified_robot_mean_task_support_n"]
                - fixed["equal_weight_mean_qualified_robot_mean_task_support_n"]
            ),
            "qualified_patient_mean_positive_power_w": float(
                learned["equal_weight_mean_qualified_patient_mean_positive_power_w"]
                - fixed["equal_weight_mean_qualified_patient_mean_positive_power_w"]
            ),
        },
        "learned_minus_rule_equal_weight": {
            "normalized_excess_error_area_seconds": float(
                learned["equal_weight_mean_normalized_excess_error_area_seconds"]
                - rule["equal_weight_mean_normalized_excess_error_area_seconds"]
            ),
            "qualified_patient_mean_task_support_n": float(
                learned["equal_weight_mean_qualified_patient_mean_task_support_n"]
                - rule["equal_weight_mean_qualified_patient_mean_task_support_n"]
            ),
            "qualified_robot_mean_task_support_n": float(
                learned["equal_weight_mean_qualified_robot_mean_task_support_n"]
                - rule["equal_weight_mean_qualified_robot_mean_task_support_n"]
            ),
        },
        "integrity": {
            "source_original_registered_gates_preserved": True,
            "exact_three_controllers": len(controllers) == 3,
            "exact_nine_episodes_per_controller": all(
                payload["aggregate"]["episode_count"] == 9
                for payload in controllers.values()
            ),
            "zero_environment_steps": True,
            "zero_network_updates": True,
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    learned = report["controllers"]["learned"]["aggregate"]
    fixed = report["controllers"]["fixed_k30"]["aggregate"]
    print(
        json.dumps(
            {
                "all_phase_separated_directions_passed": report[
                    "all_phase_separated_directions_passed"
                ],
                "failed_directions": [
                    name
                    for name, value in report["directional_gates"].items()
                    if not value
                ],
                "learned_qualified_patient_mean_support_n": learned[
                    "equal_weight_mean_qualified_patient_mean_task_support_n"
                ],
                "fixed_qualified_patient_mean_support_n": fixed[
                    "equal_weight_mean_qualified_patient_mean_task_support_n"
                ],
                "learned_qualified_robot_mean_support_n": learned[
                    "equal_weight_mean_qualified_robot_mean_task_support_n"
                ],
                "fixed_qualified_robot_mean_support_n": fixed[
                    "equal_weight_mean_qualified_robot_mean_task_support_n"
                ],
                "learned_action_change_count": learned[
                    "equal_weight_mean_action_change_count"
                ],
                "learned_median_action_dwell_seconds": learned[
                    "equal_weight_mean_median_action_dwell_seconds"
                ],
                "learned_action_reversal_count": learned[
                    "equal_weight_mean_action_reversal_count"
                ],
                "learned_qualified_change_fraction": learned[
                    "equal_weight_mean_qualified_to_qualified_action_change_fraction"
                ],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if all(report["integrity"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
