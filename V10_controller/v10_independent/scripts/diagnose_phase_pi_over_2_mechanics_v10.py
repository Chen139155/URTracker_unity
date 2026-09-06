"""Diagnose the phase-pi/2 ability contrast without changing the simulator."""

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

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402

from audit_same_event_early_late_action_curves_v10 import (  # noqa: E402
    SCENARIO_SEED,
    _action,
    _options,
)


ABILITIES = (0.50, 0.80)
INITIAL_PHASE_RAD = float(np.pi / 2.0)
PRE_EVENT_WINDOW_SECONDS = 1.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_frame(
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    radial = target_position - center
    radial /= np.linalg.norm(radial)
    tangent = np.asarray([-radial[1], radial[0]], dtype=np.float64)
    if float(np.dot(tangent, target_velocity)) < 0.0:
        tangent = -tangent
    return radial, tangent


def _record(info: dict[str, Any], center: np.ndarray) -> dict[str, Any]:
    target = np.asarray(info["target_position_m"], dtype=np.float64)
    endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
    target_velocity = np.asarray(info["target_velocity_mps"], dtype=np.float64)
    endpoint_velocity = np.asarray(info["endpoint_velocity_mps"], dtype=np.float64)
    active_force = np.asarray(
        info["patient_active_endpoint_force_n"], dtype=np.float64
    )
    robot_force = np.asarray(info["robot_command_force_n"], dtype=np.float64)
    radial, tangent = _task_frame(target, target_velocity, center)
    signed_error = target - endpoint
    relative_velocity = target_velocity - endpoint_velocity
    return {
        "time_seconds": float(info["time_seconds"]),
        "target_position_m": target.tolist(),
        "target_velocity_mps": target_velocity.tolist(),
        "endpoint_position_m": endpoint.tolist(),
        "endpoint_velocity_mps": endpoint_velocity.tolist(),
        "tracking_error_m": float(np.linalg.norm(signed_error)),
        "error_radial_m": float(np.dot(signed_error, radial)),
        "error_tangential_m": float(np.dot(signed_error, tangent)),
        "error_rate_radial_mps": float(np.dot(relative_velocity, radial)),
        "error_rate_tangential_mps": float(np.dot(relative_velocity, tangent)),
        "patient_active_force_n": active_force.tolist(),
        "patient_force_motion_n": float(np.dot(active_force, tangent)),
        "patient_force_radial_n": float(np.dot(active_force, radial)),
        "patient_force_correction_n": float(
            np.dot(active_force, signed_error / np.linalg.norm(signed_error))
        ),
        "robot_command_force_n": robot_force.tolist(),
        "robot_force_motion_n": float(np.dot(robot_force, tangent)),
        "robot_force_radial_n": float(np.dot(robot_force, radial)),
        "robot_force_correction_n": float(
            np.dot(robot_force, signed_error / np.linalg.norm(signed_error))
        ),
        "patient_goal_joint_torque_n_m": np.asarray(
            info["patient_goal_joint_torque_n_m"], dtype=np.float64
        ).tolist(),
        "patient_active_joint_torque_n_m": np.asarray(
            info["patient_active_joint_torque_n_m"], dtype=np.float64
        ).tolist(),
        "patient_recruitment_fraction": float(
            info["patient_recruitment_fraction"]
        ),
        "patient_relative_task_demand": float(
            info["patient_relative_task_demand"]
        ),
        "patient_capacity_limited": bool(info["patient_capacity_limited"]),
        "patient_active_torque_limited": bool(
            info["patient_active_torque_limited"]
        ),
        "patient_passive_torque_limited": bool(
            info["patient_passive_torque_limited"]
        ),
        "robot_force_limited": bool(info["robot_force_limited"]),
        "gaze_state": str(info["gaze_attention_state"]),
        "gaze_event_onset": bool(info["gaze_deviation_event_onset"]),
    }


def _mean(records: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(record[key]) for record in records]))


def _run_case(config: V10EnvConfig, ability: float) -> dict[str, Any]:
    env = V10AssistEnv(config, seed=SCENARIO_SEED)
    center = np.asarray(
        [config.trajectory.center_x_m, config.trajectory.center_y_m],
        dtype=np.float64,
    )
    _, info = env.reset(
        seed=SCENARIO_SEED,
        options=_options(
            ability=ability,
            initial_phase_rad=INITIAL_PHASE_RAD,
        ),
    )
    action = _action(env, 0.0)
    records: list[dict[str, Any]] = []
    try:
        while True:
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                raise RuntimeError("episode ended before gaze-event onset")
            records.append(_record(info, center))
            if info["gaze_deviation_event_onset"]:
                break
    finally:
        env.close()

    checkpoint = records[-1]
    window_start = checkpoint["time_seconds"] - PRE_EVENT_WINDOW_SECONDS
    window = [record for record in records if record["time_seconds"] >= window_start]
    sampled_window = window[::5]
    if sampled_window[-1] is not checkpoint:
        sampled_window.append(checkpoint)
    return {
        "ability": ability,
        "steps_to_event": len(records),
        "checkpoint": checkpoint,
        "pre_event_window": {
            "duration_seconds": PRE_EVENT_WINDOW_SECONDS,
            "mean_tracking_error_m": _mean(window, "tracking_error_m"),
            "mean_error_radial_m": _mean(window, "error_radial_m"),
            "mean_error_tangential_m": _mean(window, "error_tangential_m"),
            "mean_patient_force_motion_n": _mean(
                window, "patient_force_motion_n"
            ),
            "mean_patient_force_correction_n": _mean(
                window, "patient_force_correction_n"
            ),
            "mean_robot_force_motion_n": _mean(window, "robot_force_motion_n"),
            "mean_robot_force_correction_n": _mean(
                window, "robot_force_correction_n"
            ),
            "capacity_limited_fraction": _mean(window, "patient_capacity_limited"),
            "active_torque_limited_fraction": _mean(
                window, "patient_active_torque_limited"
            ),
            "passive_torque_limited_fraction": _mean(
                window, "patient_passive_torque_limited"
            ),
            "robot_force_limited_fraction": _mean(window, "robot_force_limited"),
        },
        "sampled_pre_event_trace_10hz": sampled_window,
    }


def main() -> None:
    config_path = ROOT / "configs" / "v10_default.yaml"
    output_path = ROOT / "reports" / "E0_PHASE_PI_OVER_2_MECHANICAL_DIAGNOSIS.json"
    config = V10EnvConfig.from_yaml(config_path)
    cases = [_run_case(config, ability) for ability in ABILITIES]
    middle, high = cases
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "no-learning phase-pi/2 middle/high-ability mechanical trace",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "scenario_seed": SCENARIO_SEED,
        "initial_phase_rad": INITIAL_PHASE_RAD,
        "commanded_residual": 0.0,
        "cases": {f"ability_{case['ability']:.2f}": case for case in cases},
        "checkpoint_high_minus_middle": {
            key: float(high["checkpoint"][key] - middle["checkpoint"][key])
            for key in (
                "tracking_error_m",
                "error_radial_m",
                "error_tangential_m",
                "patient_force_motion_n",
                "patient_force_correction_n",
                "robot_force_motion_n",
                "robot_force_correction_n",
                "patient_relative_task_demand",
            )
        },
        "gates": {
            "matched_event_time": bool(
                np.isclose(
                    middle["checkpoint"]["time_seconds"],
                    high["checkpoint"]["time_seconds"],
                    rtol=0.0,
                    atol=1e-12,
                )
            ),
            "matched_target_state": bool(
                np.allclose(
                    middle["checkpoint"]["target_position_m"],
                    high["checkpoint"]["target_position_m"],
                    rtol=0.0,
                    atol=1e-12,
                )
                and np.allclose(
                    middle["checkpoint"]["target_velocity_mps"],
                    high["checkpoint"]["target_velocity_mps"],
                    rtol=0.0,
                    atol=1e-12,
                )
            ),
            "finite_trace": all(
                np.isfinite(case["checkpoint"]["tracking_error_m"])
                for case in cases
            ),
            "no_robot_force_limit": not any(
                case["pre_event_window"]["robot_force_limited_fraction"] > 0.0
                for case in cases
            ),
        },
        "source_hashes": {
            str(config_path.resolve()): _sha256(config_path),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    report["all_trace_integrity_gates_passed"] = all(report["gates"].values())
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output_path),
                "all_trace_integrity_gates_passed": report[
                    "all_trace_integrity_gates_passed"
                ],
                "checkpoint_high_minus_middle": report[
                    "checkpoint_high_minus_middle"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
