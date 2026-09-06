"""Audit when an action reveals the current candidate patient's response type."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_ACTION_RESPONSE_OBSERVABILITY_AUDIT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_ACTION_RESPONSE_OBSERVABILITY_AUDIT.json"
TIMELINE = ROOT / "reports" / "E1_ACTION_RESPONSE_OBSERVABILITY_TIMELINES.npz"
ABILITY = 0.80
LOW_RECRUITMENT = 0.50
PERIOD_SECONDS = 8.0
WITHDRAWAL_SECONDS = 4.0
PAIR_SPECS = (
    {"pair_id": "phase_0", "phase_rad": 0.0, "seed": 20261006},
    {"pair_id": "phase_pi_2", "phase_rad": float(np.pi / 2.0), "seed": 20261007},
    {"pair_id": "phase_pi", "phase_rad": float(np.pi), "seed": 20261008},
)
POST_RESPONSE_WINDOWS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _command(event_time: float | None, time_seconds: float) -> np.ndarray:
    if event_time is None or time_seconds > event_time + WITHDRAWAL_SECONDS:
        return np.ones(1, dtype=np.float32)
    return -np.ones(1, dtype=np.float32)


def _run_episode(
    config: V10EnvConfig,
    *,
    branch: PatientResponseBranch,
    seed: int,
    phase_rad: float,
) -> dict[str, Any]:
    env = ActionConditionedPatientEnv(
        config,
        response_branch=branch,
        ability=ABILITY,
        low_participation_recruitment_fraction=LOW_RECRUITMENT,
        seed=seed,
    )
    _, reset_info = env.reset(
        seed=seed,
        options={
            "trajectory_period_seconds": PERIOD_SECONDS,
            "initial_phase_rad": phase_rad,
            "initial_joint_offset_rad": [0.01, -0.01],
        },
    )
    observation_fields = tuple(env.observation_contract.order)
    rows: dict[str, list[Any]] = {
        "time_seconds": [],
        "commanded_action": [],
        "applied_delta_k": [],
        "observations": [],
        "target_position_m": [],
        "target_velocity_mps": [],
        "endpoint_position_m": [],
        "endpoint_velocity_mps": [],
        "interaction_force_n": [],
        "patient_active_force_n": [],
        "patient_task_support_n": [],
        "robot_force_n": [],
        "robot_task_support_n": [],
        "gaze_relative_error": [],
        "gaze_state_code": [],
        "tracking_error_m": [],
        "reward": [],
        "response_triggered": [],
        "robot_force_limited": [],
    }
    event_time: float | None = None
    terminated = False
    truncated = False
    final_info = reset_info
    try:
        while not (terminated or truncated):
            action = _command(event_time, env.time_seconds)
            observation, reward, terminated, truncated, info = env.step(action)
            if info["gaze_deviation_event_onset"] and event_time is None:
                event_time = float(info["time_seconds"])
            target = np.asarray(info["target_position_m"], dtype=np.float64)
            endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
            gaze_state = str(info["gaze_attention_state"])
            rows["time_seconds"].append(float(info["time_seconds"]))
            rows["commanded_action"].append(action.copy())
            rows["applied_delta_k"].append(
                np.asarray(info["policy_action"], dtype=np.float64).copy()
            )
            rows["observations"].append(np.asarray(observation, dtype=np.float32).copy())
            rows["target_position_m"].append(target.copy())
            rows["target_velocity_mps"].append(
                np.asarray(info["target_velocity_mps"], dtype=np.float64).copy()
            )
            rows["endpoint_position_m"].append(endpoint.copy())
            rows["endpoint_velocity_mps"].append(
                np.asarray(info["endpoint_velocity_mps"], dtype=np.float64).copy()
            )
            rows["interaction_force_n"].append(
                np.asarray(info["interaction_force_n"], dtype=np.float64).copy()
            )
            rows["patient_active_force_n"].append(
                np.asarray(info["patient_active_endpoint_force_n"], dtype=np.float64).copy()
            )
            rows["patient_task_support_n"].append(
                float(info["patient_active_task_support_n"])
            )
            rows["robot_force_n"].append(
                np.asarray(info["robot_command_force_n"], dtype=np.float64).copy()
            )
            rows["robot_task_support_n"].append(float(info["robot_task_support_n"]))
            rows["gaze_relative_error"].append(float(info["gaze_motor_input_relative_error"]))
            rows["gaze_state_code"].append(
                {"normal": 0, "mild": 1, "severe": 2}[gaze_state]
            )
            rows["tracking_error_m"].append(float(np.linalg.norm(target - endpoint)))
            rows["reward"].append(float(reward))
            rows["response_triggered"].append(bool(info["candidate_response_triggered"]))
            rows["robot_force_limited"].append(bool(info["robot_force_limited"]))
            final_info = info
    finally:
        env.close()
    arrays = {key: np.asarray(value) for key, value in rows.items()}
    numeric = [value for key, value in arrays.items() if key not in {"response_triggered", "robot_force_limited"}]
    return {
        "branch": branch.value,
        "seed": seed,
        "phase_rad": phase_rad,
        "observation_fields": observation_fields,
        "source_sequence_index": int(reset_info["candidate_source_sequence_index"]),
        "source_start_index": int(reset_info["candidate_source_start_index"]),
        "event_time_seconds": event_time,
        "response_time_seconds": final_info["candidate_response_time_seconds"],
        "response_triggered_final": bool(final_info["candidate_response_triggered"]),
        "response_failure_reason": final_info["candidate_response_failure_reason"],
        "complete": len(arrays["time_seconds"]) == config.max_steps,
        "all_finite": all(bool(np.isfinite(value).all()) for value in numeric),
        "robot_force_limit_count": int(np.sum(arrays["robot_force_limited"])),
        "arrays": arrays,
    }


def _first_difference_index(left: np.ndarray, right: np.ndarray, start: int = 0) -> int | None:
    if left.shape != right.shape:
        raise ValueError("paired arrays must have equal shape")
    different = left != right
    if different.ndim > 1:
        different = np.any(different, axis=tuple(range(1, different.ndim)))
    indices = np.flatnonzero(different[start:])
    return None if len(indices) == 0 else int(start + indices[0])


def _vector_norm_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if difference.ndim == 1:
        return np.abs(difference)
    return np.linalg.norm(difference, axis=-1)


def _window_summary(
    responsive: dict[str, Any],
    persistent: dict[str, Any],
    response_time: float,
) -> list[dict[str, Any]]:
    left = responsive["arrays"]
    right = persistent["arrays"]
    times = left["time_seconds"]
    result = []
    signals = {
        "observation_l2": _vector_norm_difference(left["observations"], right["observations"]),
        "gaze_relative_error_abs": _vector_norm_difference(left["gaze_relative_error"], right["gaze_relative_error"]),
        "endpoint_position_difference_mm": 1000.0 * _vector_norm_difference(left["endpoint_position_m"], right["endpoint_position_m"]),
        "interaction_force_difference_n": _vector_norm_difference(left["interaction_force_n"], right["interaction_force_n"]),
        "patient_active_force_difference_n": _vector_norm_difference(left["patient_active_force_n"], right["patient_active_force_n"]),
        "robot_force_difference_n": _vector_norm_difference(left["robot_force_n"], right["robot_force_n"]),
        "tracking_error_difference_mm": 1000.0 * _vector_norm_difference(left["tracking_error_m"], right["tracking_error_m"]),
    }
    for start, stop in POST_RESPONSE_WINDOWS:
        mask = (times > response_time + start - 1e-12) & (times <= response_time + stop + 1e-12)
        row: dict[str, Any] = {"start_seconds": start, "stop_seconds": stop, "sample_count": int(np.sum(mask))}
        for name, values in signals.items():
            selected = values[mask]
            row[f"mean_{name}"] = float(np.mean(selected)) if len(selected) else None
            row[f"max_{name}"] = float(np.max(selected)) if len(selected) else None
        result.append(row)
    return result


def _summarize_pair(
    pair_id: str,
    responsive: dict[str, Any],
    persistent: dict[str, Any],
) -> dict[str, Any]:
    left = responsive["arrays"]
    right = persistent["arrays"]
    if left["observations"].shape != right["observations"].shape:
        raise RuntimeError("paired episode lengths differ")
    response_time = responsive["response_time_seconds"]
    response_index = None
    if response_time is not None:
        response_index = int(np.searchsorted(left["time_seconds"], response_time, side="left"))
    prefix_stop = 0 if response_index is None else response_index + 1
    prefix_obs_difference = float(
        np.max(np.abs(left["observations"][:prefix_stop] - right["observations"][:prefix_stop]))
    ) if prefix_stop else float("nan")
    prefix_action_difference = float(
        np.max(np.abs(left["commanded_action"][:prefix_stop] - right["commanded_action"][:prefix_stop]))
    ) if prefix_stop else float("nan")
    first_observation_index = _first_difference_index(
        left["observations"], right["observations"], start=prefix_stop
    )
    mechanical_indices = tuple(range(5, 12))
    first_mechanical_index = _first_difference_index(
        left["observations"][:, mechanical_indices],
        right["observations"][:, mechanical_indices],
        start=prefix_stop,
    )
    fields = responsive["observation_fields"]
    field_rows = []
    for field_index, field in enumerate(fields):
        index = _first_difference_index(
            left["observations"][:, field_index],
            right["observations"][:, field_index],
            start=prefix_stop,
        )
        field_rows.append(
            {
                "field_index": field_index,
                "field": field,
                "first_difference_time_seconds": None if index is None else float(left["time_seconds"][index]),
                "delay_after_response_seconds": None if index is None or response_time is None else float(left["time_seconds"][index] - response_time),
                "maximum_absolute_difference": float(np.max(np.abs(left["observations"][:, field_index] - right["observations"][:, field_index]))),
            }
        )
    return {
        "pair_id": pair_id,
        "seed": responsive["seed"],
        "phase_rad": responsive["phase_rad"],
        "source_sequence_index": responsive["source_sequence_index"],
        "source_start_index": responsive["source_start_index"],
        "source_provenance_equal": (
            responsive["source_sequence_index"] == persistent["source_sequence_index"]
            and responsive["source_start_index"] == persistent["source_start_index"]
        ),
        "event_time_seconds": responsive["event_time_seconds"],
        "paired_event_time_equal": responsive["event_time_seconds"] == persistent["event_time_seconds"],
        "responsive_response_time_seconds": response_time,
        "event_to_response_delay_seconds": None if response_time is None else float(response_time - responsive["event_time_seconds"]),
        "responsive_triggered": responsive["response_triggered_final"],
        "persistent_triggered": persistent["response_triggered_final"],
        "prefix_maximum_observation_difference": prefix_obs_difference,
        "prefix_maximum_command_difference": prefix_action_difference,
        "first_observation_difference_time_seconds": None if first_observation_index is None else float(left["time_seconds"][first_observation_index]),
        "first_observation_difference_delay_seconds": None if first_observation_index is None or response_time is None else float(left["time_seconds"][first_observation_index] - response_time),
        "first_mechanical_difference_time_seconds": None if first_mechanical_index is None else float(left["time_seconds"][first_mechanical_index]),
        "first_mechanical_difference_delay_seconds": None if first_mechanical_index is None or response_time is None else float(left["time_seconds"][first_mechanical_index] - response_time),
        "observation_field_differences": field_rows,
        "post_response_windows": [] if response_time is None else _window_summary(responsive, persistent, response_time),
        "episodes_complete_and_finite": responsive["complete"] and persistent["complete"] and responsive["all_finite"] and persistent["all_finite"],
        "robot_force_limit_count": responsive["robot_force_limit_count"] + persistent["robot_force_limit_count"],
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or TIMELINE.exists():
        raise FileExistsError("action-response observability artifacts already exist")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    episodes: dict[str, dict[str, dict[str, Any]]] = {}
    timeline_payload: dict[str, Any] = {}
    pair_summaries = []
    for spec in PAIR_SPECS:
        branches = {}
        for branch in (
            PatientResponseBranch.CHALLENGE_RESPONSIVE,
            PatientResponseBranch.PERSISTENT_LOW,
        ):
            episode = _run_episode(
                config,
                branch=branch,
                seed=int(spec["seed"]),
                phase_rad=float(spec["phase_rad"]),
            )
            branches[branch.value] = episode
            prefix = f"{spec['pair_id']}__{branch.value}"
            for name, values in episode["arrays"].items():
                timeline_payload[f"{prefix}__{name}"] = values
        episodes[str(spec["pair_id"])] = branches
        pair_summaries.append(
            _summarize_pair(
                str(spec["pair_id"]),
                branches[PatientResponseBranch.CHALLENGE_RESPONSIVE.value],
                branches[PatientResponseBranch.PERSISTENT_LOW.value],
            )
        )
    observation_fields = episodes[str(PAIR_SPECS[0]["pair_id"])][PatientResponseBranch.CHALLENGE_RESPONSIVE.value]["observation_fields"]
    timeline_payload["observation_fields"] = np.asarray(observation_fields)
    timeline_payload["pair_ids"] = np.asarray([spec["pair_id"] for spec in PAIR_SPECS])
    np.savez_compressed(TIMELINE, **timeline_payload)
    gates = {
        "configuration_identity": CONFIGURATION_REVISION == "V10-R20260806-02" and OBSERVATION_CONTRACT_VERSION == "1.0-immediate-task-frame-observable",
        "three_exact_pairs_present": len(pair_summaries) == 3,
        "paired_source_and_event_provenance": all(row["source_provenance_equal"] and row["paired_event_time_equal"] for row in pair_summaries),
        "exact_common_observable_prefix": all(row["prefix_maximum_observation_difference"] == 0.0 and row["prefix_maximum_command_difference"] == 0.0 for row in pair_summaries),
        "only_responsive_branch_triggers": all(row["responsive_triggered"] and not row["persistent_triggered"] for row in pair_summaries),
        "gaze_becomes_observable_after_response": all(any(item["field"] == "e_c_norm" and item["first_difference_time_seconds"] is not None for item in row["observation_field_differences"]) for row in pair_summaries),
        "mechanics_becomes_observable_after_response": all(row["first_mechanical_difference_time_seconds"] is not None for row in pair_summaries),
        "all_episodes_complete_and_finite": all(row["episodes_complete_and_finite"] for row in pair_summaries),
        "zero_robot_force_limits": all(row["robot_force_limit_count"] == 0 for row in pair_summaries),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "no-learning paired action-response observability audit",
        "contract": str(CONTRACT.resolve()),
        "timeline_artifact": str(TIMELINE.resolve()),
        "network_updates": 0,
        "scenario": {"ability": ABILITY, "low_recruitment_fraction": LOW_RECRUITMENT, "period_seconds": PERIOD_SECONDS, "withdrawal_seconds": WITHDRAWAL_SECONDS, "pairs": list(PAIR_SPECS)},
        "observation_fields": list(observation_fields),
        "pair_summaries": pair_summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "assets" / "gaze_error_sequences_25hz.npz",
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(REPORT),
        "timeline": str(TIMELINE),
        "all_gates_passed": report["all_gates_passed"],
        "pairs": [
            {
                "pair_id": row["pair_id"],
                "event_to_response_delay_seconds": row["event_to_response_delay_seconds"],
                "first_observation_difference_delay_seconds": row["first_observation_difference_delay_seconds"],
                "first_mechanical_difference_delay_seconds": row["first_mechanical_difference_delay_seconds"],
            }
            for row in pair_summaries
        ],
    }, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v10_default.yaml")
    args = parser.parse_args()
    report = run(args.config.resolve())
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
