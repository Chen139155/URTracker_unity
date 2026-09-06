"""Diagnose low-ability tracking under the registered +1.0 controller."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
DATASET = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_DATASET.npz"
COLLECTION = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_COLLECTION.json"
OUTPUT = ROOT / "reports" / "E1_LOW_ABILITY_MAX_ASSISTANCE_MECHANICAL_DIAGNOSIS.json"
SCENARIO_GROUPS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _norm(values: np.ndarray) -> np.ndarray:
    return np.linalg.norm(values, axis=-1)


def _project(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", values, basis)


def _safe_unit(values: np.ndarray) -> np.ndarray:
    norms = _norm(values)
    result = np.zeros_like(values)
    valid = norms > np.finfo(np.float64).eps
    result[valid] = values[valid] / norms[valid, None]
    return result


def _scenario_metrics(
    row: int,
    scenario_id: int,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    center: np.ndarray,
) -> dict[str, Any]:
    target = arrays["physical_target_position_m"][row]
    target_velocity = arrays["physical_target_velocity_mps"][row]
    endpoint = arrays["physical_endpoint_position_m"][row]
    error_xy = target - endpoint
    correction_unit = _safe_unit(error_xy)
    radial_unit = _safe_unit(target - center)
    tangent_unit = np.column_stack((-radial_unit[:, 1], radial_unit[:, 0]))
    reverse = _project(tangent_unit, target_velocity) < 0.0
    tangent_unit[reverse] *= -1.0
    robot = arrays["physical_robot_command_force_n"][row]
    patient_active = arrays["physical_patient_active_endpoint_force_n"][row]
    patient_passive = arrays["physical_patient_passive_endpoint_force_n"][row]
    position_force = arrays["physical_robot_position_force_n"][row]
    damping_force = arrays["physical_robot_damping_force_n"][row]
    inertia_force = arrays["physical_robot_inertia_force_n"][row]
    gaze_disturbance = arrays[
        "physical_gaze_motor_patient_disturbance_xy_n"
    ][row]
    requested = arrays["physical_requested_residual"][row, :, 0]
    applied_k = arrays["physical_applied_k"][row]
    tracking_error = arrays["physical_tracking_error_m"][row]
    return {
        "scenario_id": scenario_id,
        "ability": float(metadata["ability"]),
        "response_branch": str(metadata["response_branch"]),
        "mean_tracking_error_m": float(np.mean(tracking_error)),
        "rms_tracking_error_m": float(np.sqrt(np.mean(tracking_error**2))),
        "maximum_tracking_error_m": float(np.max(tracking_error)),
        "time_above_20mm_seconds": float(
            np.sum(tracking_error > 0.020) * 0.020
        ),
        "time_above_50mm_seconds": float(
            np.sum(tracking_error > 0.050) * 0.020
        ),
        "mean_error_radial_m": float(np.mean(_project(error_xy, radial_unit))),
        "mean_error_tangential_m": float(
            np.mean(_project(error_xy, tangent_unit))
        ),
        "mean_absolute_error_radial_m": float(
            np.mean(np.abs(_project(error_xy, radial_unit)))
        ),
        "mean_absolute_error_tangential_m": float(
            np.mean(np.abs(_project(error_xy, tangent_unit)))
        ),
        "mean_target_speed_mps": float(np.mean(_norm(target_velocity))),
        "mean_target_acceleration_mps2": float(
            np.mean(_norm(arrays["physical_target_acceleration_mps2"][row]))
        ),
        "mean_endpoint_speed_mps": float(
            np.mean(_norm(arrays["physical_endpoint_velocity_mps"][row]))
        ),
        "mean_robot_force_n": float(np.mean(_norm(robot))),
        "maximum_robot_force_n": float(np.max(_norm(robot))),
        "mean_robot_position_force_n": float(np.mean(_norm(position_force))),
        "mean_robot_damping_force_n": float(np.mean(_norm(damping_force))),
        "mean_robot_inertia_force_n": float(np.mean(_norm(inertia_force))),
        "mean_robot_correction_support_n": float(
            np.mean(_project(robot, correction_unit))
        ),
        "mean_robot_motion_support_n": float(
            np.mean(_project(robot, tangent_unit))
        ),
        "mean_patient_active_force_n": float(np.mean(_norm(patient_active))),
        "mean_patient_passive_force_n": float(np.mean(_norm(patient_passive))),
        "mean_patient_active_correction_support_n": float(
            np.mean(_project(patient_active, correction_unit))
        ),
        "mean_patient_active_motion_support_n": float(
            np.mean(_project(patient_active, tangent_unit))
        ),
        "mean_patient_active_task_support_n": float(
            np.mean(arrays["physical_patient_active_task_support_n"][row])
        ),
        "mean_gaze_motor_disturbance_n": float(
            np.mean(_norm(gaze_disturbance))
        ),
        "mean_gaze_relative_error": float(
            np.mean(arrays["physical_gaze_relative_error"][row])
        ),
        "patient_capacity_limited_fraction": float(
            np.mean(arrays["physical_patient_capacity_limited"][row])
        ),
        "patient_active_torque_limited_fraction": float(
            np.mean(arrays["physical_patient_active_torque_limited"][row])
        ),
        "robot_force_limited_fraction": float(
            np.mean(arrays["physical_robot_force_limited"][row])
        ),
        "policy_command_suppressed_fraction": float(
            np.mean(arrays["physical_policy_command_suppressed"][row])
        ),
        "requested_residual_minimum": float(np.min(requested)),
        "requested_residual_maximum": float(np.max(requested)),
        "mean_applied_k": np.mean(applied_k, axis=0).tolist(),
        "minimum_applied_k": np.min(applied_k, axis=0).tolist(),
        "maximum_applied_k": np.max(applied_k, axis=0).tolist(),
    }


def _contrast(low: dict[str, Any], other: dict[str, Any]) -> dict[str, float]:
    fields = (
        "mean_tracking_error_m",
        "mean_absolute_error_radial_m",
        "mean_absolute_error_tangential_m",
        "mean_endpoint_speed_mps",
        "mean_robot_force_n",
        "mean_robot_position_force_n",
        "mean_robot_damping_force_n",
        "mean_robot_inertia_force_n",
        "mean_robot_correction_support_n",
        "mean_patient_active_force_n",
        "mean_patient_passive_force_n",
        "mean_patient_active_correction_support_n",
        "mean_patient_active_motion_support_n",
        "mean_patient_active_task_support_n",
        "mean_gaze_motor_disturbance_n",
        "patient_capacity_limited_fraction",
        "patient_active_torque_limited_fraction",
    )
    return {
        f"low_minus_other_{field}": float(low[field] - other[field])
        for field in fields
    }


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    config = V10EnvConfig.from_yaml(CONFIG)
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))
    metadata_by_scenario = {
        int(item["scenario_id"]): item
        for item in collection["metadata"]["summary_rows"]
    }
    with np.load(DATASET, allow_pickle=False) as payload:
        arrays = {name: np.asarray(payload[name]) for name in payload.files}
    row_by_scenario = {
        int(scenario_id): index
        for index, scenario_id in enumerate(arrays["scenario_ids"])
    }
    center = np.asarray(
        [config.trajectory.center_x_m, config.trajectory.center_y_m],
        dtype=np.float64,
    )
    scenarios = {
        scenario_id: _scenario_metrics(
            row_by_scenario[scenario_id],
            scenario_id,
            metadata_by_scenario[scenario_id],
            arrays,
            center,
        )
        for scenario_id in range(9)
    }
    group_rows = []
    matched_task = []
    matched_gaze = []
    for low_id, middle_id, high_id in SCENARIO_GROUPS:
        source_rows = [row_by_scenario[item] for item in (low_id, middle_id, high_id)]
        task_equal = bool(
            np.array_equal(
                arrays["physical_target_position_m"][source_rows[0]],
                arrays["physical_target_position_m"][source_rows[1]],
            )
            and np.array_equal(
                arrays["physical_target_position_m"][source_rows[0]],
                arrays["physical_target_position_m"][source_rows[2]],
            )
            and np.array_equal(
                arrays["physical_target_velocity_mps"][source_rows[0]],
                arrays["physical_target_velocity_mps"][source_rows[1]],
            )
            and np.array_equal(
                arrays["physical_target_velocity_mps"][source_rows[0]],
                arrays["physical_target_velocity_mps"][source_rows[2]],
            )
        )
        gaze_equal = bool(
            np.array_equal(
                arrays["physical_gaze_error_xy_task"][source_rows[0]],
                arrays["physical_gaze_error_xy_task"][source_rows[1]],
            )
            and np.array_equal(
                arrays["physical_gaze_error_xy_task"][source_rows[0]],
                arrays["physical_gaze_error_xy_task"][source_rows[2]],
            )
        )
        matched_task.append(task_equal)
        matched_gaze.append(gaze_equal)
        group_rows.append(
            {
                "response_branch": scenarios[low_id]["response_branch"],
                "scenario_ids": [low_id, middle_id, high_id],
                "task_trace_bitwise_equal": task_equal,
                "gaze_trace_bitwise_equal": gaze_equal,
                "low_minus_middle": _contrast(
                    scenarios[low_id], scenarios[middle_id]
                ),
                "low_minus_high": _contrast(
                    scenarios[low_id], scenarios[high_id]
                ),
            }
        )

    low = [scenarios[item[0]] for item in SCENARIO_GROUPS]
    middle_high = [
        scenarios[scenario_id]
        for group in SCENARIO_GROUPS
        for scenario_id in group[1:]
    ]
    upper_action_exact = all(
        np.isclose(item["requested_residual_minimum"], 1.0)
        and np.isclose(item["requested_residual_maximum"], 1.0)
        for item in scenarios.values()
    )
    no_robot_limit = all(
        item["robot_force_limited_fraction"] == 0.0
        for item in scenarios.values()
    )
    no_suppression = all(
        item["policy_command_suppressed_fraction"] == 0.0
        for item in scenarios.values()
    )
    low_active_support_less = all(
        scenarios[low_id]["mean_patient_active_task_support_n"]
        < min(
            scenarios[middle_id]["mean_patient_active_task_support_n"],
            scenarios[high_id]["mean_patient_active_task_support_n"],
        )
        for low_id, middle_id, high_id in SCENARIO_GROUPS
    )
    low_robot_force_greater = all(
        scenarios[low_id]["mean_robot_force_n"]
        > max(
            scenarios[middle_id]["mean_robot_force_n"],
            scenarios[high_id]["mean_robot_force_n"],
        )
        for low_id, middle_id, high_id in SCENARIO_GROUPS
    )
    low_tracking_worse = all(
        scenarios[low_id]["mean_tracking_error_m"]
        > max(
            scenarios[middle_id]["mean_tracking_error_m"],
            scenarios[high_id]["mean_tracking_error_m"],
        )
        for low_id, middle_id, high_id in SCENARIO_GROUPS
    )
    integrity_gates = {
        "source_collection_passed": bool(
            collection["all_integrity_gates_passed"]
        ),
        "all_nine_scenarios_present": all(
            scenario_id in row_by_scenario for scenario_id in range(9)
        ),
        "matched_task_within_each_behavior_group": all(matched_task),
        "matched_gaze_within_each_behavior_group": all(matched_gaze),
        "upper_action_requested_exactly": upper_action_exact,
        "zero_robot_force_limits": no_robot_limit,
        "zero_policy_suppression": no_suppression,
        "all_metrics_finite": all(
            np.isfinite(item["mean_tracking_error_m"])
            for item in scenarios.values()
        ),
        "zero_new_simulation_episodes": True,
        "zero_network_updates": True,
    }
    diagnosis_checks = {
        "low_ability_has_less_active_task_support": low_active_support_less,
        "robot_already_exerts_more_force_for_low_ability": (
            low_robot_force_greater
        ),
        "low_ability_tracking_remains_worse": low_tracking_worse,
        "task_and_gaze_do_not_explain_cross_ability_difference": bool(
            all(matched_task) and all(matched_gaze)
        ),
        "robot_force_limit_does_not_explain_failure": no_robot_limit,
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "existing-trace low-ability maximum-assistance mechanical diagnosis",
        "new_simulation_episodes": 0,
        "network_updates": 0,
        "scenarios": [scenarios[index] for index in range(9)],
        "matched_behavior_groups": group_rows,
        "aggregate": {
            "low_ability_mean_tracking_error_m": float(
                np.mean([item["mean_tracking_error_m"] for item in low])
            ),
            "middle_high_mean_tracking_error_m": float(
                np.mean(
                    [item["mean_tracking_error_m"] for item in middle_high]
                )
            ),
            "low_ability_mean_robot_force_n": float(
                np.mean([item["mean_robot_force_n"] for item in low])
            ),
            "middle_high_mean_robot_force_n": float(
                np.mean([item["mean_robot_force_n"] for item in middle_high])
            ),
            "low_ability_mean_patient_active_task_support_n": float(
                np.mean(
                    [item["mean_patient_active_task_support_n"] for item in low]
                )
            ),
            "middle_high_mean_patient_active_task_support_n": float(
                np.mean(
                    [
                        item["mean_patient_active_task_support_n"]
                        for item in middle_high
                    ]
                )
            ),
        },
        "integrity_gates": integrity_gates,
        "diagnosis_checks": diagnosis_checks,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "diagnosis": (
            "maximum configured impedance is executed without force limiting, "
            "but it does not replace the active task support missing in the "
            "low-ability cases under the fixed trajectory"
            if all(diagnosis_checks.values())
            else "mechanical cause is not isolated by the existing trace"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (CONFIG, DATASET, COLLECTION, Path(__file__))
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
                "all_integrity_gates_passed": report[
                    "all_integrity_gates_passed"
                ],
                "diagnosis": report["diagnosis"],
                "aggregate": report["aggregate"],
                "diagnosis_checks": report["diagnosis_checks"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
