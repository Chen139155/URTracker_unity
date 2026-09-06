"""Run the approved medium-ability four-phase response controllability preflight."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)


CONTRACT = ROOT / "docs" / "V10_PARTICIPATION_RESPONSE_CONTROLLABILITY_PREFLIGHT_DESIGN.md"
SOURCE_REPORT = ROOT / "reports" / "E1_K30_CONTINUOUS_PARTICIPATION_RESPONSE_HELDOUT.json"
PREFIX = ROOT / "reports" / "E0_K30_PARTICIPATION_RESPONSE_CONTROLLABILITY_PREFLIGHT"
REPORT = PREFIX.with_suffix(".json")
TIMELINE = PREFIX.with_suffix(".timelines.npz")
MANIFEST = PREFIX.with_suffix(".manifest.json")
ARTIFACTS = (REPORT, TIMELINE, MANIFEST)

ABILITY = 0.50
LOW_RECRUITMENT = 0.50
PERIOD_SECONDS = 8.0
WITHDRAWAL_SECONDS = 4.0
RECOVERABLE_TRACKING_ERROR_M = 0.050
VALIDATION_GAZE = set(range(36, 64))
EXPECTED_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def command_for_time(event_time: float | None, time_seconds: float) -> float:
    """Reuse the approved high-before/low-after/high audit schedule."""
    if event_time is None or time_seconds > event_time + WITHDRAWAL_SECONDS:
        return 1.0
    return -1.0


def _source_specs() -> list[dict[str, Any]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    rows = source["validation"]["continuous"]["episodes"]
    expected_cell = (
        f"ability={ABILITY:.2f}|branch="
        f"{PatientResponseBranch.CHALLENGE_RESPONSIVE.value}"
    )
    specs = [
        {
            "episode_index": int(row["episode_index"]),
            "phase_rad": float(row["initial_phase_rad"]),
            "episode_seed": int(row["episode_seed"]),
            "source_sequence_index": int(row["gaze_source_sequence_index"]),
            "source_start_index": int(row["gaze_source_start_index"]),
        }
        for row in rows
        if row["response_branch"]
        == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
        and row["cell_key"] == expected_cell
    ]
    phases = {round(row["phase_rad"], 12) for row in specs}
    if len(specs) != 4 or phases != {round(value, 12) for value in EXPECTED_PHASES}:
        raise RuntimeError("source report does not contain the frozen four-phase mapping")
    return sorted(specs, key=lambda row: row["phase_rad"])


def _initial_center_offset(env: ActionConditionedPatientEnv, phase_rad: float) -> np.ndarray:
    trajectory = env.cfg.trajectory
    radial = np.asarray([np.cos(phase_rad), np.sin(phase_rad)], dtype=np.float64)
    center = np.asarray(
        [trajectory.center_x_m, trajectory.center_y_m], dtype=np.float64
    )
    target = center + trajectory.radius_m * radial
    return env.arm.inverse_kinematics(center) - env.arm.inverse_kinematics(target)


def _state_code(value: str) -> int:
    return {"normal": 0, "mild": 1, "severe": 2}[value]


def _run_episode(
    config: Any,
    *,
    spec: dict[str, Any],
    branch: PatientResponseBranch,
) -> dict[str, Any]:
    seed = int(spec["episode_seed"])
    phase = float(spec["phase_rad"])
    env = ActionConditionedPatientEnv(
        config,
        response_branch=branch,
        ability=ABILITY,
        low_participation_recruitment_fraction=LOW_RECRUITMENT,
        seed=seed,
    )
    rows: dict[str, list[Any]] = {
        "time_seconds": [],
        "commanded_action_normalized": [],
        "applied_delta_k": [],
        "applied_k_n_per_m": [],
        "applied_d_n_s_per_m": [],
        "applied_m_kg": [],
        "observations": [],
        "target_position_xy_m": [],
        "target_velocity_xy_mps": [],
        "endpoint_position_xy_m": [],
        "endpoint_velocity_xy_mps": [],
        "tracking_error_m": [],
        "interaction_force_xy_n": [],
        "patient_active_force_xy_n": [],
        "robot_force_xy_n": [],
        "task_direction_xy": [],
        "patient_task_support_n": [],
        "robot_task_support_n": [],
        "patient_recruitment_fraction": [],
        "gaze_relative_error": [],
        "gaze_state_code": [],
        "response_eligible": [],
        "response_triggered": [],
        "baseline_delta_k": [],
        "baseline_robot_support_n": [],
        "condition_residual_below": [],
        "condition_robot_support_below": [],
        "condition_tracking_recoverable": [],
        "condition_all": [],
        "condition_elapsed_seconds": [],
        "robot_force_limited": [],
    }
    event_time: float | None = None
    event_baseline_delta_k: float | None = None
    event_baseline_robot_support_n: float | None = None
    terminated = False
    truncated = False
    final_info: dict[str, Any] = {}
    reset_info: dict[str, Any] = {}
    try:
        offset = _initial_center_offset(env, phase)
        observation, reset_info = env.reset(
            seed=seed,
            options={
                "trajectory_period_seconds": PERIOD_SECONDS,
                "initial_phase_rad": phase,
                "initial_joint_offset_rad": offset,
                "allowed_gaze_source_indices": VALIDATION_GAZE,
            },
        )
        actual_mapping = (
            int(reset_info["candidate_source_sequence_index"]),
            int(reset_info["candidate_source_start_index"]),
        )
        expected_mapping = (
            int(spec["source_sequence_index"]),
            int(spec["source_start_index"]),
        )
        if actual_mapping != expected_mapping:
            raise RuntimeError(
                f"frozen gaze mapping mismatch: {actual_mapping} != {expected_mapping}"
            )

        while not (terminated or truncated):
            command = command_for_time(event_time, env.time_seconds)
            observation, _, terminated, truncated, info = env.step(
                np.asarray([command], dtype=np.float32)
            )
            if bool(info["gaze_deviation_event_onset"]) and event_time is None:
                event_time = float(info["time_seconds"])
                event_baseline_delta_k = float(
                    info["candidate_event_baseline_delta_k"]
                )
                event_baseline_robot_support_n = float(
                    info["candidate_event_baseline_robot_support_n"]
                )

            target = np.asarray(info["target_position_m"], dtype=np.float64)
            endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
            tracking_error = float(np.linalg.norm(target - endpoint))
            applied_delta_k = float(np.asarray(info["policy_action"]).reshape(-1)[0])
            robot_support = float(info["robot_task_support_n"])
            baseline_delta = info["candidate_event_baseline_delta_k"]
            baseline_robot = info["candidate_event_baseline_robot_support_n"]
            residual_below = bool(
                baseline_delta is not None and applied_delta_k < float(baseline_delta)
            )
            robot_below = bool(
                baseline_robot is not None and robot_support < float(baseline_robot)
            )
            tracking_recoverable = tracking_error <= RECOVERABLE_TRACKING_ERROR_M

            rows["time_seconds"].append(float(info["time_seconds"]))
            rows["commanded_action_normalized"].append(command)
            rows["applied_delta_k"].append(applied_delta_k)
            rows["applied_k_n_per_m"].append(np.asarray(info["applied_k"]).copy())
            rows["applied_d_n_s_per_m"].append(np.asarray(info["applied_d"]).copy())
            rows["applied_m_kg"].append(np.asarray(info["applied_m"]).copy())
            rows["observations"].append(np.asarray(observation, dtype=np.float32).copy())
            rows["target_position_xy_m"].append(target.copy())
            rows["target_velocity_xy_mps"].append(
                np.asarray(info["target_velocity_mps"], dtype=np.float64).copy()
            )
            rows["endpoint_position_xy_m"].append(endpoint.copy())
            rows["endpoint_velocity_xy_mps"].append(
                np.asarray(info["endpoint_velocity_mps"], dtype=np.float64).copy()
            )
            rows["tracking_error_m"].append(tracking_error)
            rows["interaction_force_xy_n"].append(
                np.asarray(info["interaction_force_n"], dtype=np.float64).copy()
            )
            rows["patient_active_force_xy_n"].append(
                np.asarray(info["patient_active_endpoint_force_n"], dtype=np.float64).copy()
            )
            rows["robot_force_xy_n"].append(
                np.asarray(info["robot_command_force_n"], dtype=np.float64).copy()
            )
            rows["task_direction_xy"].append(
                np.asarray(info["task_direction_unit_xy"], dtype=np.float64).copy()
            )
            rows["patient_task_support_n"].append(
                float(info["patient_active_task_support_n"])
            )
            rows["robot_task_support_n"].append(robot_support)
            rows["patient_recruitment_fraction"].append(
                float(info["patient_recruitment_fraction"])
            )
            rows["gaze_relative_error"].append(
                float(info["gaze_motor_input_relative_error"])
            )
            rows["gaze_state_code"].append(
                _state_code(str(info["gaze_attention_state"]))
            )
            rows["response_eligible"].append(bool(info["candidate_response_eligible"]))
            rows["response_triggered"].append(bool(info["candidate_response_triggered"]))
            rows["baseline_delta_k"].append(
                np.nan if baseline_delta is None else float(baseline_delta)
            )
            rows["baseline_robot_support_n"].append(
                np.nan if baseline_robot is None else float(baseline_robot)
            )
            rows["condition_residual_below"].append(residual_below)
            rows["condition_robot_support_below"].append(robot_below)
            rows["condition_tracking_recoverable"].append(tracking_recoverable)
            rows["condition_all"].append(
                residual_below and robot_below and tracking_recoverable
            )
            rows["condition_elapsed_seconds"].append(
                float(info["candidate_condition_elapsed_seconds"])
            )
            rows["robot_force_limited"].append(bool(info["robot_force_limited"]))
            final_info = info
    finally:
        env.close()

    arrays = {name: np.asarray(values) for name, values in rows.items()}
    numeric_finite = all(
        bool(np.all(np.isfinite(values)))
        for name, values in arrays.items()
        if name not in {"baseline_delta_k", "baseline_robot_support_n"}
        and values.dtype.kind not in {"b", "U", "S", "O"}
    )
    return {
        "branch": branch.value,
        "phase_rad": phase,
        "episode_seed": seed,
        "source_sequence_index": int(reset_info["candidate_source_sequence_index"]),
        "source_start_index": int(reset_info["candidate_source_start_index"]),
        "event_time_seconds": event_time,
        "response_time_seconds": final_info.get("candidate_response_time_seconds"),
        "response_eligible": bool(final_info.get("candidate_response_eligible", False)),
        "response_triggered": bool(final_info.get("candidate_response_triggered", False)),
        "response_failure_reason": final_info.get("candidate_response_failure_reason"),
        "baseline_duration_seconds": final_info.get("candidate_event_baseline_duration_seconds"),
        "baseline_delta_k": event_baseline_delta_k,
        "baseline_robot_support_n": event_baseline_robot_support_n,
        "recovery_source_sequence_index": final_info.get("candidate_recovery_source_sequence_index"),
        "recovery_source_index": final_info.get("candidate_recovery_source_index"),
        "continuity_step_change": final_info.get("candidate_continuity_step_change"),
        "continuity_velocity_change": final_info.get("candidate_continuity_velocity_change"),
        "continuity_step_limit": final_info.get("candidate_continuity_step_limit"),
        "continuity_velocity_limit": final_info.get("candidate_continuity_velocity_limit"),
        "complete": len(arrays["time_seconds"]) == config.max_steps,
        "all_finite": numeric_finite,
        "robot_force_limit_count": int(np.sum(arrays["robot_force_limited"])),
        "arrays": arrays,
    }


def _first_nonzero(values: np.ndarray, *, start: int) -> int | None:
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=tuple(range(1, values.ndim)))
    indices = np.flatnonzero(np.abs(values[start:]) > 0.0)
    return None if len(indices) == 0 else int(start + indices[0])


def _pair_summary(
    pair_id: str,
    responsive: dict[str, Any],
    persistent: dict[str, Any],
) -> dict[str, Any]:
    left = responsive["arrays"]
    right = persistent["arrays"]
    if left["time_seconds"].shape != right["time_seconds"].shape:
        raise RuntimeError("paired episode lengths differ")
    response_time = responsive["response_time_seconds"]
    response_index = 0
    if response_time is not None:
        response_index = int(
            np.searchsorted(left["time_seconds"], float(response_time), side="right")
        )
    prefix_obs = (
        float(
            np.max(
                np.abs(
                    left["observations"][:response_index]
                    - right["observations"][:response_index]
                )
            )
        )
        if response_index
        else float("nan")
    )
    prefix_action = (
        float(
            np.max(
                np.abs(
                    left["commanded_action_normalized"][:response_index]
                    - right["commanded_action_normalized"][:response_index]
                )
            )
        )
        if response_index
        else float("nan")
    )
    gaze_diff = left["gaze_relative_error"] - right["gaze_relative_error"]
    recruitment_diff = (
        left["patient_recruitment_fraction"] - right["patient_recruitment_fraction"]
    )
    mechanical_components = (
        left["endpoint_position_xy_m"] - right["endpoint_position_xy_m"],
        left["endpoint_velocity_xy_mps"] - right["endpoint_velocity_xy_mps"],
        left["interaction_force_xy_n"] - right["interaction_force_xy_n"],
        left["patient_active_force_xy_n"] - right["patient_active_force_xy_n"],
        left["robot_force_xy_n"] - right["robot_force_xy_n"],
        left["tracking_error_m"] - right["tracking_error_m"],
    )
    first_gaze = _first_nonzero(gaze_diff, start=response_index)
    first_recruitment = _first_nonzero(recruitment_diff, start=response_index)
    mechanical_indices = [
        index
        for component in mechanical_components
        if (index := _first_nonzero(component, start=response_index)) is not None
    ]
    first_mechanical = min(mechanical_indices) if mechanical_indices else None
    continuity_pass = bool(
        responsive["continuity_step_change"] is not None
        and responsive["continuity_velocity_change"] is not None
        and float(responsive["continuity_step_change"])
        <= float(responsive["continuity_step_limit"]) + 1e-12
        and float(responsive["continuity_velocity_change"])
        <= float(responsive["continuity_velocity_limit"]) + 1e-12
    )
    event_time = responsive["event_time_seconds"]
    trigger_inside_window = bool(
        event_time is not None
        and response_time is not None
        and float(response_time) <= float(event_time) + WITHDRAWAL_SECONDS + 1e-12
    )
    return {
        "pair_id": pair_id,
        "phase_rad": responsive["phase_rad"],
        "episode_seed": responsive["episode_seed"],
        "source_sequence_index": responsive["source_sequence_index"],
        "source_start_index": responsive["source_start_index"],
        "paired_provenance_equal": all(
            responsive[key] == persistent[key]
            for key in (
                "phase_rad",
                "episode_seed",
                "source_sequence_index",
                "source_start_index",
                "event_time_seconds",
            )
        ),
        "event_time_seconds": event_time,
        "response_time_seconds": response_time,
        "event_to_response_seconds": (
            None
            if event_time is None or response_time is None
            else float(response_time) - float(event_time)
        ),
        "responsive_eligible": responsive["response_eligible"],
        "responsive_triggered": responsive["response_triggered"],
        "persistent_triggered": persistent["response_triggered"],
        "trigger_inside_four_second_window": trigger_inside_window,
        "continuity_passed": continuity_pass,
        "prefix_max_observation_difference": prefix_obs,
        "prefix_max_action_difference": prefix_action,
        "first_gaze_difference_time_seconds": (
            None if first_gaze is None else float(left["time_seconds"][first_gaze])
        ),
        "first_recruitment_difference_time_seconds": (
            None
            if first_recruitment is None
            else float(left["time_seconds"][first_recruitment])
        ),
        "first_mechanical_difference_time_seconds": (
            None
            if first_mechanical is None
            else float(left["time_seconds"][first_mechanical])
        ),
        "baseline_delta_k": responsive["baseline_delta_k"],
        "baseline_robot_support_n": responsive["baseline_robot_support_n"],
        "responsive_failure_reason": responsive["response_failure_reason"],
        "persistent_failure_reason": persistent["response_failure_reason"],
        "episodes_complete_and_finite": bool(
            responsive["complete"]
            and persistent["complete"]
            and responsive["all_finite"]
            and persistent["all_finite"]
        ),
        "robot_force_limit_count": int(
            responsive["robot_force_limit_count"]
            + persistent["robot_force_limit_count"]
        ),
    }


def run() -> dict[str, Any]:
    existing = [str(path) for path in ARTIFACTS if path.exists()]
    if existing:
        raise FileExistsError(f"preflight artifacts already exist: {existing}")
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    specs = _source_specs()
    pair_summaries: list[dict[str, Any]] = []
    timeline_payload: dict[str, np.ndarray] = {}
    episode_summaries: list[dict[str, Any]] = []
    for spec in specs:
        pair: dict[str, dict[str, Any]] = {}
        for branch in (
            PatientResponseBranch.CHALLENGE_RESPONSIVE,
            PatientResponseBranch.PERSISTENT_LOW,
        ):
            episode = _run_episode(config, spec=spec, branch=branch)
            pair[branch.value] = episode
            prefix = f"phase_{spec['phase_rad']:.12f}__{branch.value}"
            for name, values in episode["arrays"].items():
                timeline_payload[f"{prefix}__{name}"] = values
            episode_summaries.append(
                {key: value for key, value in episode.items() if key != "arrays"}
            )
        pair_summaries.append(
            _pair_summary(
                f"phase_{spec['phase_rad']:.12f}",
                pair[PatientResponseBranch.CHALLENGE_RESPONSIVE.value],
                pair[PatientResponseBranch.PERSISTENT_LOW.value],
            )
        )

    np.savez_compressed(TIMELINE, **timeline_payload)
    gates = {
        "exact_eight_sessions": len(episode_summaries) == 8,
        "frozen_four_phase_mapping_reused": len(pair_summaries) == 4,
        "paired_provenance_equal": all(
            row["paired_provenance_equal"] for row in pair_summaries
        ),
        "exact_common_pre_response_history": all(
            row["prefix_max_observation_difference"] == 0.0
            and row["prefix_max_action_difference"] == 0.0
            for row in pair_summaries
        ),
        "all_responsive_eligible": all(
            row["responsive_eligible"] for row in pair_summaries
        ),
        "all_responsive_triggered_inside_window": all(
            row["responsive_triggered"]
            and row["trigger_inside_four_second_window"]
            for row in pair_summaries
        ),
        "no_persistent_false_trigger": all(
            not row["persistent_triggered"] for row in pair_summaries
        ),
        "all_recovery_splices_continuous": all(
            row["continuity_passed"] for row in pair_summaries
        ),
        "gaze_difference_after_response": all(
            row["first_gaze_difference_time_seconds"] is not None
            for row in pair_summaries
        ),
        "recruitment_difference_after_response": all(
            row["first_recruitment_difference_time_seconds"] is not None
            for row in pair_summaries
        ),
        "mechanical_difference_after_response": all(
            row["first_mechanical_difference_time_seconds"] is not None
            for row in pair_summaries
        ),
        "all_sessions_complete_and_finite": all(
            row["episodes_complete_and_finite"] for row in pair_summaries
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in pair_summaries
        ),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "passed" if all(gates.values()) else "failed",
        "scope": "zero-update medium-ability four-phase paired response controllability preflight",
        "contract": str(CONTRACT.resolve()),
        "source_report": str(SOURCE_REPORT.resolve()),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "network_updates": 0,
        "ability": ABILITY,
        "low_recruitment_fraction": LOW_RECRUITMENT,
        "period_seconds": PERIOD_SECONDS,
        "withdrawal_seconds": WITHDRAWAL_SECONDS,
        "source_specs": specs,
        "episode_summaries": episode_summaries,
        "pair_summaries": pair_summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "timeline": str(TIMELINE.resolve()),
        "runtime_seconds": float(time.perf_counter() - started),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONTRACT,
                SOURCE_REPORT,
                ROOT / "assets" / "gaze_error_sequences_25hz.npz",
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                Path(__file__),
            )
        },
    }
    _write_json(REPORT, report)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "artifacts": [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in (REPORT, TIMELINE)
        ],
    }
    _write_json(MANIFEST, manifest)
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "timeline": str(TIMELINE),
                "all_gates_passed": report["all_gates_passed"],
                "pairs": [
                    {
                        "phase_rad": row["phase_rad"],
                        "triggered": row["responsive_triggered"],
                        "event_to_response_seconds": row["event_to_response_seconds"],
                        "baseline_robot_support_n": row["baseline_robot_support_n"],
                    }
                    for row in pair_summaries
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return report


def repair_report_baselines() -> dict[str, Any]:
    """Repair first-event baseline reporting from the immutable saved timeline."""
    if not REPORT.exists() or not TIMELINE.exists() or not MANIFEST.exists():
        raise FileNotFoundError("completed report, timeline, and manifest are required")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    with np.load(TIMELINE, allow_pickle=False) as timeline:
        phase_baselines: dict[float, tuple[float, float]] = {}
        for row in report["pair_summaries"]:
            phase = float(row["phase_rad"])
            prefix = f"phase_{phase:.12f}__challenge_responsive"
            times = timeline[f"{prefix}__time_seconds"]
            event_index = int(
                np.searchsorted(times, float(row["event_time_seconds"]), side="left")
            )
            baseline_delta = float(timeline[f"{prefix}__baseline_delta_k"][event_index])
            baseline_robot = float(
                timeline[f"{prefix}__baseline_robot_support_n"][event_index]
            )
            row["baseline_delta_k"] = baseline_delta
            row["baseline_robot_support_n"] = baseline_robot
            phase_baselines[phase] = (baseline_delta, baseline_robot)
        for row in report["episode_summaries"]:
            baseline_delta, baseline_robot = phase_baselines[float(row["phase_rad"])]
            row["baseline_delta_k"] = baseline_delta
            row["baseline_robot_support_n"] = baseline_robot
    report["baseline_report_profile"] = "first_scheduled_gaze_event"
    _write_json(REPORT, report)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for row in manifest["artifacts"]:
        path = Path(row["path"])
        if path.resolve() == REPORT.resolve():
            row["bytes"] = REPORT.stat().st_size
            row["sha256"] = _sha256(REPORT)
    manifest["report_repair"] = {
        "kind": "first-event baseline selected from existing immutable timeline",
        "simulation_rerun": False,
        "scientific_inputs_changed": False,
    }
    _write_json(MANIFEST, manifest)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair-report-baselines", action="store_true")
    args = parser.parse_args()
    report = repair_report_baselines() if args.repair_report_baselines else run()
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
