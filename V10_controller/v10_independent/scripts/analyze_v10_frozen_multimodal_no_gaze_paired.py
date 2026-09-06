"""Read-only paired analysis of frozen V10 conditions A and B.

This script consumes existing final-test traces. It never loads a learner,
steps an environment, updates a network, or changes a checkpoint.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "V10_FROZEN_MULTIMODAL_NO_GAZE_PAIRED_ANALYSIS_CONTRACT.md"
OUTPUT = ROOT / "reports" / "E4_V10_FROZEN_MULTIMODAL_NO_GAZE_PAIRED_ANALYSIS"

TOLERANCE_M = 0.020
DT_SECONDS = 0.020
DECISION_SECONDS = 0.5
RECOVERY_HOLD_SECONDS = 2.0
EXPECTED_EPISODES = 18
EXPECTED_DECISIONS = 900
EXPECTED_PHYSICAL_SAMPLES = 22_500
EXPECTED_COMMON_GAZE_ONSETS = 14

CONDITIONS = {
    "a": {
        "label": "A_full_multimodal",
        "checkpoint": ROOT
        / "models"
        / "real_robot_abcd_comparison_set"
        / "A_full_multimodal_policy"
        / "final_policy.checkpoint.pt",
        "checkpoint_sha256": "8288367199c1070d787ca90dd5bccecf66f1c3dfbc5c4a3766ef6aae591f5376",
        "directory": ROOT
        / "reports"
        / "E2_V10_FINAL_BALANCED_72_LEVEL_REHABILITATION"
        / "evaluation_shards"
        / "test_policy",
        "expected_hashes": {
            "decision.npz": "a508d86587299671a963645a543fe758de4d0a8ae8c9bb1b5afa3d2021be7dd7",
            "physical.npz": "8dcfebeac6531843c3300c2cdf14429a7b5ea8de2b010b1c1879ce85517c9209",
            "events.csv": "55fc4c4d4f6e6803d70cfc3aae492d839803d0f13a4a674b2c96edb974b25585",
            "episodes.csv": "db3e9b0a96112990dd63c64ad620203f81dd16c51c9272e207579910ed8bee46",
        },
    },
    "b": {
        "label": "B_independently_trained_no_gaze",
        "checkpoint": ROOT
        / "models"
        / "real_robot_abcd_comparison_set"
        / "B_no_gaze_policy"
        / "final_policy.checkpoint.pt",
        "checkpoint_sha256": "70ce7444f435aa8dcffb1ab60e2dd3e92c1c6f5bf20ebbd39432aed7597a1ca2",
        "directory": ROOT
        / "reports"
        / "E2_V10_FINAL_BALANCED_72_LEVEL_NO_GAZE"
        / "evaluation_shards"
        / "test_policy",
        "expected_hashes": {
            "decision.npz": "5f32f0d68289e218b3f6e9f04ef60d223364a0aa152820091308c65850047676",
            "physical.npz": "b65a33375a9f218456a555a8b95dde492046d5b298607204ecf1e77b9cf01d8d",
            "events.csv": "0886455b779d641748f341d88df0ce446f22298a6c1d21378698fad615e64a39",
            "episodes.csv": "877b03f9194dfc7f94b1a78f4d85922aabbab28361cd0c26d1442eeb8f9ebdfa",
        },
    },
}

PAIR_FIELDS = (
    "episode_index",
    "cell_key",
    "episode_seed",
    "gaze_source_sequence_index",
    "gaze_source_start_index",
    "initial_phase_rad",
    "initial_tracking_error_m",
    "decision_count",
    "physical_step_count",
)

PHASE_METRICS = (
    "duration_s",
    "patient_support_mean_n",
    "patient_support_impulse_n_s",
    "robot_support_mean_n",
    "robot_support_impulse_n_s",
    "patient_support_share_by_impulse",
    "patient_positive_work_j",
    "robot_positive_work_j",
    "qualified_fraction",
    "tracking_error_median_m",
    "tracking_error_p90_m",
    "tracking_error_max_m",
    "normalized_excess_error_area_s",
    "longest_continuous_excess_s",
    "endpoint_speed_mean_mps",
    "endpoint_speed_p95_mps",
    "endpoint_speed_max_mps",
    "endpoint_acceleration_p95_mps2",
    "interaction_force_magnitude_mean_n",
    "robot_force_magnitude_mean_n",
    "executed_delta_k_mean",
    "executed_delta_k_min",
    "executed_delta_k_max",
    "requested_delta_k_mean",
    "action_total_variation",
    "action_direction_reversal_count",
    "action_boundary_fraction",
    "applied_k_mean_n_per_m",
    "applied_d_mean_n_s_per_m",
    "applied_m_mean_kg",
    "mode_recovery_fraction",
    "mode_confirm_fraction",
    "mode_therapy_fraction",
    "robot_force_limit_count",
    "safety_event_count",
)

SESSION_PRIMARY_METRICS = (
    "recovery_time_s",
    "full_patient_support_mean_n",
    "full_patient_support_impulse_n_s",
    "full_robot_support_mean_n",
    "full_robot_support_impulse_n_s",
    "full_patient_support_share_by_impulse",
    "full_patient_positive_work_j",
    "full_robot_positive_work_j",
    "full_qualified_fraction",
    "full_tracking_error_median_m",
    "full_tracking_error_p90_m",
    "full_normalized_excess_error_area_s",
    "full_longest_continuous_excess_s",
    "full_endpoint_speed_p95_mps",
    "full_endpoint_speed_max_mps",
    "full_endpoint_acceleration_p95_mps2",
    "full_executed_delta_k_mean",
    "full_action_total_variation",
    "post_patient_support_mean_n",
    "post_patient_support_impulse_n_s",
    "post_robot_support_mean_n",
    "post_robot_support_impulse_n_s",
    "post_patient_support_share_by_impulse",
    "post_qualified_fraction",
    "post_tracking_error_p90_m",
    "post_normalized_excess_error_area_s",
)

EVENT_WINDOWS = {
    "primary_0_1p5": (0.0, 1.5),
    "immediate_0_0p5": (0.0, 0.5),
    "early_0p5_1p0": (0.5, 1.0),
    "delayed_1p0_2p0": (1.0, 2.0),
}

EVENT_METRICS = (
    "executed_delta_k_mean",
    "applied_k_mean_n_per_m",
    "robot_support_mean_n",
    "patient_support_mean_n",
    "patient_support_share",
    "patient_positive_power_mean_w",
    "robot_positive_power_mean_w",
    "tracking_error_mean_m",
    "tracking_error_p90_m",
    "normalized_excess_error_rate",
    "qualified_fraction",
    "endpoint_speed_mean_mps",
    "endpoint_speed_p95_mps",
    "endpoint_acceleration_p95_mps2",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as payload:
        return {name: payload[name] for name in payload.files if name != "schema"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                fieldnames.append(name)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def as_float(value: str) -> float:
    return float(value)


def as_int(value: str) -> int:
    return int(value)


def finite_or_none(value: float | np.floating[Any] | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.dtype.kind in "fc" and right_array.dtype.kind in "fc":
        return bool(np.array_equal(left_array, right_array, equal_nan=True))
    return bool(np.array_equal(left_array, right_array))


def mean_or_none(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def longest_true_duration(mask: np.ndarray, dt_seconds: float) -> float:
    longest = 0
    current = 0
    for value in np.asarray(mask, dtype=bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest * dt_seconds)


def recovery_start_index(error_m: np.ndarray) -> int | None:
    hold_samples = int(round(RECOVERY_HOLD_SECONDS / DT_SECONDS))
    qualified = np.asarray(error_m <= TOLERANCE_M, dtype=np.int8)
    if len(qualified) < hold_samples:
        return None
    counts = np.convolve(qualified, np.ones(hold_samples, dtype=np.int16), mode="valid")
    indices = np.flatnonzero(counts == hold_samples)
    return int(indices[0]) if len(indices) else None


def direction_reversals(actions: np.ndarray) -> int:
    differences = np.diff(np.asarray(actions, dtype=float))
    nonzero_signs = np.sign(differences[np.abs(differences) > 1e-12])
    if len(nonzero_signs) < 2:
        return 0
    return int(np.sum(nonzero_signs[1:] != nonzero_signs[:-1]))


def decision_times(physical: Mapping[str, np.ndarray], episode_index: int) -> dict[int, float]:
    mask = np.asarray(physical["episode_index"] == episode_index)
    result: dict[int, float] = {}
    for decision in np.unique(physical["decision_index"][mask]).astype(int):
        selected = mask & (physical["decision_index"] == decision)
        result[int(decision)] = float(np.min(physical["time_seconds"][selected]))
    return result


def phase_metrics(
    physical: Mapping[str, np.ndarray],
    decisions: Mapping[str, np.ndarray],
    physical_mask: np.ndarray,
    decision_mask: np.ndarray,
    endpoint_acceleration: np.ndarray,
) -> dict[str, float | int | None]:
    sample_count = int(np.sum(physical_mask))
    if sample_count == 0:
        return {name: None for name in PHASE_METRICS}

    error = np.asarray(physical["tracking_error_m"][physical_mask], dtype=float)
    patient = np.clip(
        np.asarray(physical["patient_active_task_support_n"][physical_mask], dtype=float),
        0.0,
        None,
    )
    robot = np.clip(
        np.asarray(physical["robot_task_support_n"][physical_mask], dtype=float),
        0.0,
        None,
    )
    patient_power = np.clip(
        np.asarray(physical["patient_active_task_power_w"][physical_mask], dtype=float),
        0.0,
        None,
    )
    robot_power = np.clip(
        np.asarray(physical["robot_task_power_w"][physical_mask], dtype=float),
        0.0,
        None,
    )
    endpoint_velocity = np.asarray(physical["endpoint_velocity_xy_mps"][physical_mask], dtype=float)
    speed = np.linalg.norm(endpoint_velocity, axis=1)
    acceleration = np.asarray(endpoint_acceleration[physical_mask], dtype=float)
    acceleration_norm = np.linalg.norm(acceleration, axis=1)
    interaction_force = np.linalg.norm(
        np.asarray(physical["interaction_force_xy_n"][physical_mask], dtype=float), axis=1
    )
    robot_force = np.linalg.norm(
        np.asarray(physical["robot_applied_force_xy_n"][physical_mask], dtype=float), axis=1
    )
    patient_impulse = float(np.sum(patient) * DT_SECONDS)
    robot_impulse = float(np.sum(robot) * DT_SECONDS)
    support_total = patient_impulse + robot_impulse
    qualified = error <= TOLERANCE_M

    actions = np.asarray(decisions["executed_delta_k"][decision_mask], dtype=float).reshape(-1)
    requested = np.asarray(decisions["requested_delta_k"][decision_mask], dtype=float).reshape(-1)
    modes = np.asarray(decisions["mode"][decision_mask]).astype(str)
    applied_k = np.asarray(physical["applied_k_n_per_m"][physical_mask], dtype=float)
    applied_d = np.asarray(physical["applied_d_n_s_per_m"][physical_mask], dtype=float)
    applied_m = np.asarray(physical["applied_m_kg"][physical_mask], dtype=float)
    safety_reasons = np.asarray(physical["safety_trigger_reason"][physical_mask]).astype(str)
    safety_count = int(
        np.sum(~np.isin(np.char.lower(safety_reasons), ["", "none", "nan", "null"]))
    )

    return {
        "duration_s": float(sample_count * DT_SECONDS),
        "patient_support_mean_n": float(np.mean(patient)),
        "patient_support_impulse_n_s": patient_impulse,
        "robot_support_mean_n": float(np.mean(robot)),
        "robot_support_impulse_n_s": robot_impulse,
        "patient_support_share_by_impulse": (
            float(patient_impulse / support_total) if support_total > 1e-12 else None
        ),
        "patient_positive_work_j": float(np.sum(patient_power) * DT_SECONDS),
        "robot_positive_work_j": float(np.sum(robot_power) * DT_SECONDS),
        "qualified_fraction": float(np.mean(qualified)),
        "tracking_error_median_m": float(np.median(error)),
        "tracking_error_p90_m": float(np.quantile(error, 0.90)),
        "tracking_error_max_m": float(np.max(error)),
        "normalized_excess_error_area_s": float(
            np.sum(np.clip(error - TOLERANCE_M, 0.0, None) / TOLERANCE_M) * DT_SECONDS
        ),
        "longest_continuous_excess_s": longest_true_duration(~qualified, DT_SECONDS),
        "endpoint_speed_mean_mps": float(np.mean(speed)),
        "endpoint_speed_p95_mps": float(np.quantile(speed, 0.95)),
        "endpoint_speed_max_mps": float(np.max(speed)),
        "endpoint_acceleration_p95_mps2": float(np.quantile(acceleration_norm, 0.95)),
        "interaction_force_magnitude_mean_n": float(np.mean(interaction_force)),
        "robot_force_magnitude_mean_n": float(np.mean(robot_force)),
        "executed_delta_k_mean": float(np.mean(actions)),
        "executed_delta_k_min": float(np.min(actions)),
        "executed_delta_k_max": float(np.max(actions)),
        "requested_delta_k_mean": float(np.mean(requested)),
        "action_total_variation": float(np.sum(np.abs(np.diff(actions)))),
        "action_direction_reversal_count": direction_reversals(actions),
        "action_boundary_fraction": float(
            np.mean(np.isclose(actions, -0.8, atol=1e-6) | np.isclose(actions, 1.2, atol=1e-6))
        ),
        "applied_k_mean_n_per_m": float(np.mean(applied_k)),
        "applied_d_mean_n_s_per_m": float(np.mean(applied_d)),
        "applied_m_mean_kg": float(np.mean(applied_m)),
        "mode_recovery_fraction": float(np.mean(modes == "recovery")),
        "mode_confirm_fraction": float(np.mean(modes == "confirm")),
        "mode_therapy_fraction": float(np.mean(modes == "therapy")),
        "robot_force_limit_count": int(np.sum(physical["robot_force_limited"][physical_mask])),
        "safety_event_count": safety_count,
    }


def session_metrics(
    physical: Mapping[str, np.ndarray],
    decisions: Mapping[str, np.ndarray],
    episode_index: int,
) -> dict[str, Any]:
    physical_episode = np.asarray(physical["episode_index"] == episode_index)
    decision_episode = np.asarray(decisions["episode_index"] == episode_index)
    physical_indices = np.flatnonzero(physical_episode)
    decision_indices = np.flatnonzero(decision_episode)
    physical_indices = physical_indices[np.argsort(physical["time_seconds"][physical_indices])]
    decision_indices = decision_indices[np.argsort(decisions["decision_index"][decision_indices])]

    local_error = np.asarray(physical["tracking_error_m"][physical_indices], dtype=float)
    recovery_local = recovery_start_index(local_error)
    recovery_time = (
        float(physical["time_seconds"][physical_indices[recovery_local]])
        if recovery_local is not None
        else None
    )

    velocity = np.asarray(physical["endpoint_velocity_xy_mps"], dtype=float)
    acceleration = np.zeros_like(velocity)
    if len(physical_indices) > 1:
        acceleration[physical_indices[1:]] = np.diff(velocity[physical_indices], axis=0) / DT_SECONDS
        acceleration[physical_indices[0]] = acceleration[physical_indices[1]]

    decision_time_map = decision_times(physical, episode_index)
    decision_times_array = np.asarray(
        [decision_time_map[int(value)] for value in decisions["decision_index"]], dtype=float
    )

    full_physical_mask = physical_episode
    full_decision_mask = decision_episode
    if recovery_time is None:
        pre_physical_mask = physical_episode
        post_physical_mask = np.zeros_like(physical_episode, dtype=bool)
        pre_decision_mask = decision_episode
        post_decision_mask = np.zeros_like(decision_episode, dtype=bool)
    else:
        pre_physical_mask = physical_episode & (physical["time_seconds"] < recovery_time)
        post_physical_mask = physical_episode & (physical["time_seconds"] >= recovery_time)
        pre_decision_mask = decision_episode & (decision_times_array < recovery_time)
        post_decision_mask = decision_episode & (decision_times_array >= recovery_time)

    result: dict[str, Any] = {
        "recovered_with_continuous_2s": recovery_time is not None,
        "recovery_time_s": recovery_time,
    }
    for prefix, pmask, dmask in (
        ("full", full_physical_mask, full_decision_mask),
        ("pre", pre_physical_mask, pre_decision_mask),
        ("post", post_physical_mask, post_decision_mask),
    ):
        metrics = phase_metrics(physical, decisions, pmask, dmask, acceleration)
        result.update({f"{prefix}_{name}": value for name, value in metrics.items()})
    return result


def event_window_metrics(
    physical: Mapping[str, np.ndarray],
    decisions: Mapping[str, np.ndarray],
    episode_index: int,
    start_s: float,
    end_s: float,
    acceleration: np.ndarray,
) -> dict[str, float | int | None]:
    pmask = (
        (physical["episode_index"] == episode_index)
        & (physical["time_seconds"] >= start_s - 1e-9)
        & (physical["time_seconds"] < end_s - 1e-9)
    )
    time_map = decision_times(physical, episode_index)
    decision_time = np.asarray([time_map[int(value)] for value in decisions["decision_index"]])
    dmask = (
        (decisions["episode_index"] == episode_index)
        & (decision_time >= start_s - 1e-9)
        & (decision_time < end_s - 1e-9)
    )
    if not np.any(pmask) or not np.any(dmask):
        raise ValueError(
            f"empty event window episode={episode_index} start={start_s} end={end_s}"
        )

    patient = np.clip(np.asarray(physical["patient_active_task_support_n"][pmask], dtype=float), 0.0, None)
    robot = np.clip(np.asarray(physical["robot_task_support_n"][pmask], dtype=float), 0.0, None)
    patient_power = np.clip(np.asarray(physical["patient_active_task_power_w"][pmask], dtype=float), 0.0, None)
    robot_power = np.clip(np.asarray(physical["robot_task_power_w"][pmask], dtype=float), 0.0, None)
    error = np.asarray(physical["tracking_error_m"][pmask], dtype=float)
    speed = np.linalg.norm(np.asarray(physical["endpoint_velocity_xy_mps"][pmask], dtype=float), axis=1)
    accel = np.linalg.norm(np.asarray(acceleration[pmask], dtype=float), axis=1)
    support_sum = float(np.sum(patient) + np.sum(robot))
    actions = np.asarray(decisions["executed_delta_k"][dmask], dtype=float).reshape(-1)
    applied_k = np.asarray(physical["applied_k_n_per_m"][pmask], dtype=float)

    return {
        "executed_delta_k_mean": float(np.mean(actions)),
        "applied_k_mean_n_per_m": float(np.mean(applied_k)),
        "robot_support_mean_n": float(np.mean(robot)),
        "patient_support_mean_n": float(np.mean(patient)),
        "patient_support_share": float(np.sum(patient) / support_sum) if support_sum > 1e-12 else None,
        "patient_positive_power_mean_w": float(np.mean(patient_power)),
        "robot_positive_power_mean_w": float(np.mean(robot_power)),
        "tracking_error_mean_m": float(np.mean(error)),
        "tracking_error_p90_m": float(np.quantile(error, 0.90)),
        "normalized_excess_error_rate": float(
            np.mean(np.clip(error - TOLERANCE_M, 0.0, None) / TOLERANCE_M)
        ),
        "qualified_fraction": float(np.mean(error <= TOLERANCE_M)),
        "endpoint_speed_mean_mps": float(np.mean(speed)),
        "endpoint_speed_p95_mps": float(np.quantile(speed, 0.95)),
        "endpoint_acceleration_p95_mps2": float(np.quantile(accel, 0.95)),
        "robot_force_limit_count": int(np.sum(physical["robot_force_limited"][pmask])),
    }


def event_counts(
    rows: list[dict[str, str]], episode_index: int, start_s: float, end_s: float
) -> dict[str, int]:
    selected = [
        row
        for row in rows
        if as_int(row["episode_index"]) == episode_index
        and start_s - 1e-9 <= as_float(row["time_seconds"]) < end_s - 1e-9
    ]
    return {
        "patient_response_trigger_count": sum(
            row["event_type"] == "patient_response_triggered" for row in selected
        ),
        "mode_transition_count": sum(row["event_type"] == "mode_transition" for row in selected),
    }


def first_action_divergence_latency(
    a_decision: Mapping[str, np.ndarray],
    b_decision: Mapping[str, np.ndarray],
    physical: Mapping[str, np.ndarray],
    episode_index: int,
    onset_s: float,
) -> float | None:
    time_map = decision_times(physical, episode_index)
    a_mask = a_decision["episode_index"] == episode_index
    b_mask = b_decision["episode_index"] == episode_index
    a_table = {
        int(index): float(action)
        for index, action in zip(
            a_decision["decision_index"][a_mask],
            np.asarray(a_decision["executed_delta_k"][a_mask]).reshape(-1),
        )
    }
    b_table = {
        int(index): float(action)
        for index, action in zip(
            b_decision["decision_index"][b_mask],
            np.asarray(b_decision["executed_delta_k"][b_mask]).reshape(-1),
        )
    }
    for decision_index in sorted(a_table):
        decision_time = time_map[decision_index]
        if decision_time + 1e-9 < onset_s or decision_time >= onset_s + 2.0 - 1e-9:
            continue
        if abs(a_table[decision_index] - b_table[decision_index]) > 1e-6:
            return float(decision_time - onset_s)
    return None


def aggregate_differences(
    rows: list[dict[str, Any]], metrics: Iterable[str], prefix: str
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in metrics:
        name = f"{prefix}{metric}"
        values = [row.get(name) for row in rows]
        clean = np.asarray(
            [float(value) for value in values if value is not None and math.isfinite(float(value))],
            dtype=float,
        )
        if not len(clean):
            result[metric] = None
            continue
        result[metric] = {
            "equal_weight_mean_a_minus_b": float(np.mean(clean)),
            "median_a_minus_b": float(np.median(clean)),
            "minimum_a_minus_b": float(np.min(clean)),
            "maximum_a_minus_b": float(np.max(clean)),
            "positive_count": int(np.sum(clean > 0.0)),
            "negative_count": int(np.sum(clean < 0.0)),
            "zero_count": int(np.sum(clean == 0.0)),
            "unit_count": int(len(clean)),
        }
    return result


def group_session_cells(session_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in session_rows:
        grouped[str(row["cell_key"])].append(row)
    if len(grouped) != 9 or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("expected exactly two paired phases for each of nine patient cells")
    output: list[dict[str, Any]] = []
    for cell_key, rows in sorted(grouped.items()):
        item: dict[str, Any] = {"cell_key": cell_key, "paired_phase_count": len(rows)}
        for metric in SESSION_PRIMARY_METRICS:
            item[f"delta_a_minus_b_{metric}"] = mean_or_none(
                row.get(f"delta_a_minus_b_{metric}") for row in rows
            )
        output.append(item)
    return output


def group_event_cells(event_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_episode: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        by_episode[(str(row["cell_key"]), int(row["episode_index"]))].append(row)

    episode_rows: list[dict[str, Any]] = []
    primary_names = [
        f"primary_0_1p5_diff_in_change_a_minus_b_{metric}" for metric in EVENT_METRICS
    ]
    for (cell_key, episode_index), rows in sorted(by_episode.items()):
        item: dict[str, Any] = {
            "cell_key": cell_key,
            "episode_index": episode_index,
            "event_count": len(rows),
        }
        for name in primary_names:
            item[name] = mean_or_none(row.get(name) for row in rows)
        episode_rows.append(item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in episode_rows:
        grouped[str(row["cell_key"])].append(row)
    if len(grouped) != 6 or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("expected two event-bearing phases for each of six patient cells")

    output: list[dict[str, Any]] = []
    for cell_key, rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "cell_key": cell_key,
            "phase_count": len(rows),
            "raw_event_count": int(sum(int(row["event_count"]) for row in rows)),
        }
        for metric in EVENT_METRICS:
            name = f"primary_0_1p5_diff_in_change_a_minus_b_{metric}"
            item[f"diff_in_change_a_minus_b_{metric}"] = mean_or_none(
                row.get(name) for row in rows
            )
        output.append(item)
    return output


def verify_and_load() -> tuple[dict[str, Any], dict[str, bool], dict[str, str]]:
    loaded: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    hash_gate = True
    for key, condition in CONDITIONS.items():
        checkpoint = Path(condition["checkpoint"])
        checkpoint_hash = sha256_file(checkpoint)
        hashes[str(checkpoint.resolve())] = checkpoint_hash
        hash_gate &= checkpoint_hash == condition["checkpoint_sha256"]
        directory = Path(condition["directory"])
        for name, expected in condition["expected_hashes"].items():
            path = directory / name
            actual = sha256_file(path)
            hashes[str(path.resolve())] = actual
            hash_gate &= actual == expected
        loaded[key] = {
            "physical": load_npz(directory / "physical.npz"),
            "decision": load_npz(directory / "decision.npz"),
            "events": read_csv(directory / "events.csv"),
            "episodes": read_csv(directory / "episodes.csv"),
        }

    count_gate = all(
        len(loaded[key]["episodes"]) == EXPECTED_EPISODES
        and len(loaded[key]["decision"]["episode_index"]) == EXPECTED_DECISIONS
        and len(loaded[key]["physical"]["episode_index"]) == EXPECTED_PHYSICAL_SAMPLES
        for key in CONDITIONS
    )
    per_episode_count_gate = all(
        np.all(
            np.bincount(loaded[key]["decision"]["episode_index"].astype(int), minlength=18)
            == 50
        )
        and np.all(
            np.bincount(loaded[key]["physical"]["episode_index"].astype(int), minlength=18)
            == 1250
        )
        for key in CONDITIONS
    )

    provenance_gate = all(
        all(a[field] == b[field] for field in PAIR_FIELDS)
        for a, b in zip(loaded["a"]["episodes"], loaded["b"]["episodes"])
    )
    physical_pair_fields = (
        "episode_index",
        "cell_key",
        "decision_index",
        "sample_index_in_decision",
        "time_seconds",
        "target_position_xy_m",
        "target_velocity_xy_mps",
        "gaze_source_sequence_index",
    )
    physical_pair_gate = all(
        arrays_equal(
            loaded["a"]["physical"][field],
            loaded["b"]["physical"][field],
        )
        for field in physical_pair_fields
    )
    decision_pair_gate = all(
        arrays_equal(
            loaded["a"]["decision"][field],
            loaded["b"]["decision"][field],
        )
        for field in ("episode_index", "cell_key", "decision_index")
    )

    required_numeric = (
        "time_seconds",
        "target_position_xy_m",
        "target_velocity_xy_mps",
        "endpoint_position_xy_m",
        "endpoint_velocity_xy_mps",
        "tracking_error_m",
        "interaction_force_xy_n",
        "patient_active_force_xy_n",
        "robot_applied_force_xy_n",
        "patient_active_task_support_n",
        "robot_task_support_n",
        "patient_active_task_power_w",
        "robot_task_power_w",
        "executed_delta_k",
        "applied_k_n_per_m",
        "applied_d_n_s_per_m",
        "applied_m_kg",
    )
    finite_gate = all(
        all(
            field in loaded[key]["physical"]
            and np.isfinite(np.asarray(loaded[key]["physical"][field], dtype=float)).all()
            for field in required_numeric
        )
        and all(
            field in loaded[key]["decision"]
            and np.isfinite(np.asarray(loaded[key]["decision"][field], dtype=float)).all()
            for field in ("requested_delta_k", "executed_delta_k")
        )
        for key in CONDITIONS
    )
    safety_gate = all(
        not np.any(loaded[key]["physical"]["robot_force_limited"].astype(bool))
        for key in CONDITIONS
    )

    def gaze_onsets(rows: list[dict[str, str]]) -> dict[tuple[int, str, str], dict[str, str]]:
        return {
            (as_int(row["episode_index"]), row["time_seconds"], row["event_detail"]): row
            for row in rows
            if row["event_type"] == "gaze_onset"
        }

    a_onsets = gaze_onsets(loaded["a"]["events"])
    b_onsets = gaze_onsets(loaded["b"]["events"])
    common = sorted(set(a_onsets) & set(b_onsets))
    event_gate = (
        len(common) == EXPECTED_COMMON_GAZE_ONSETS
        and len(a_onsets) == 15
        and len(b_onsets) == 14
        and len(set(a_onsets) - set(b_onsets)) == 1
        and not (set(b_onsets) - set(a_onsets))
    )
    loaded["common_gaze_onsets"] = common

    gates = {
        "all_registered_hashes_match": bool(hash_gate),
        "exact_global_counts": bool(count_gate),
        "exact_per_episode_counts": bool(per_episode_count_gate),
        "episode_provenance_exactly_paired": bool(provenance_gate),
        "target_and_physical_time_axes_exactly_paired": bool(physical_pair_gate),
        "decision_indices_exactly_paired": bool(decision_pair_gate),
        "required_analysis_fields_finite": bool(finite_gate),
        "zero_robot_force_limits": bool(safety_gate),
        "exact_fourteen_common_gaze_onsets": bool(event_gate),
    }
    if not all(gates.values()):
        raise RuntimeError(f"paired-analysis integrity failure: {gates}")
    return loaded, gates, hashes


def make_session_pairs(loaded: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode_index, (a_episode, b_episode) in enumerate(
        zip(loaded["a"]["episodes"], loaded["b"]["episodes"])
    ):
        a_metrics = session_metrics(
            loaded["a"]["physical"], loaded["a"]["decision"], episode_index
        )
        b_metrics = session_metrics(
            loaded["b"]["physical"], loaded["b"]["decision"], episode_index
        )
        row: dict[str, Any] = {
            "episode_index": episode_index,
            "cell_key": a_episode["cell_key"],
            "initial_phase_rad": as_float(a_episode["initial_phase_rad"]),
            "episode_seed": a_episode["episode_seed"],
            "gaze_source_sequence_index": as_int(a_episode["gaze_source_sequence_index"]),
            "gaze_source_start_index": as_int(a_episode["gaze_source_start_index"]),
        }
        all_metrics = sorted(set(a_metrics) | set(b_metrics))
        for metric in all_metrics:
            a_value = a_metrics.get(metric)
            b_value = b_metrics.get(metric)
            row[f"a_{metric}"] = a_value
            row[f"b_{metric}"] = b_value
            if isinstance(a_value, bool) or isinstance(b_value, bool):
                row[f"delta_a_minus_b_{metric}"] = None
            elif a_value is None or b_value is None:
                row[f"delta_a_minus_b_{metric}"] = None
            else:
                row[f"delta_a_minus_b_{metric}"] = float(a_value) - float(b_value)
        rows.append(row)
    return rows


def acceleration_for_physical(physical: Mapping[str, np.ndarray]) -> np.ndarray:
    velocity = np.asarray(physical["endpoint_velocity_xy_mps"], dtype=float)
    acceleration = np.zeros_like(velocity)
    for episode_index in range(EXPECTED_EPISODES):
        indices = np.flatnonzero(physical["episode_index"] == episode_index)
        indices = indices[np.argsort(physical["time_seconds"][indices])]
        acceleration[indices[1:]] = np.diff(velocity[indices], axis=0) / DT_SECONDS
        acceleration[indices[0]] = acceleration[indices[1]]
    return acceleration


def make_event_pairs(loaded: Mapping[str, Any]) -> list[dict[str, Any]]:
    acceleration = {
        key: acceleration_for_physical(loaded[key]["physical"]) for key in ("a", "b")
    }
    rows: list[dict[str, Any]] = []
    a_episode_table = {
        as_int(row["episode_index"]): row for row in loaded["a"]["episodes"]
    }
    for event_index, (episode_index, time_text, detail) in enumerate(
        loaded["common_gaze_onsets"]
    ):
        onset = as_float(time_text)
        episode = a_episode_table[episode_index]
        row: dict[str, Any] = {
            "event_index": event_index,
            "episode_index": episode_index,
            "cell_key": episode["cell_key"],
            "initial_phase_rad": as_float(episode["initial_phase_rad"]),
            "onset_time_s": onset,
            "event_detail": detail,
            "first_action_divergence_latency_s": first_action_divergence_latency(
                loaded["a"]["decision"],
                loaded["b"]["decision"],
                loaded["a"]["physical"],
                episode_index,
                onset,
            ),
        }
        for condition in ("a", "b"):
            baseline = event_window_metrics(
                loaded[condition]["physical"],
                loaded[condition]["decision"],
                episode_index,
                onset - 1.0,
                onset,
                acceleration[condition],
            )
            row.update({f"{condition}_baseline_{metric}": baseline[metric] for metric in baseline})
            for window_name, (relative_start, relative_end) in EVENT_WINDOWS.items():
                post = event_window_metrics(
                    loaded[condition]["physical"],
                    loaded[condition]["decision"],
                    episode_index,
                    onset + relative_start,
                    onset + relative_end,
                    acceleration[condition],
                )
                counts = event_counts(
                    loaded[condition]["events"],
                    episode_index,
                    onset + relative_start,
                    onset + relative_end,
                )
                for metric, value in post.items():
                    row[f"{condition}_{window_name}_{metric}"] = value
                    if metric in EVENT_METRICS:
                        base_value = baseline[metric]
                        row[f"{condition}_{window_name}_change_{metric}"] = (
                            None
                            if value is None or base_value is None
                            else float(value) - float(base_value)
                        )
                for metric, value in counts.items():
                    row[f"{condition}_{window_name}_{metric}"] = value

        for window_name in EVENT_WINDOWS:
            for metric in EVENT_METRICS:
                a_change = row[f"a_{window_name}_change_{metric}"]
                b_change = row[f"b_{window_name}_change_{metric}"]
                row[f"{window_name}_diff_in_change_a_minus_b_{metric}"] = (
                    None
                    if a_change is None or b_change is None
                    else float(a_change) - float(b_change)
                )
        rows.append(row)
    return rows


def findings_text(report: Mapping[str, Any]) -> str:
    session = report["complete_session_equal_patient_weight"]
    event = report["event_primary_equal_patient_weight"]

    def value(block: Mapping[str, Any], metric: str) -> float:
        item = block[metric]
        if item is None:
            raise ValueError(f"missing headline metric: {metric}")
        return float(item["equal_weight_mean_a_minus_b"])

    patient = value(session, "post_patient_support_mean_n")
    robot = value(session, "post_robot_support_mean_n")
    qualified = value(session, "full_qualified_fraction")
    p90 = value(session, "full_tracking_error_p90_m") * 1000.0
    action = value(event, "executed_delta_k_mean")
    event_robot = value(event, "robot_support_mean_n")
    event_patient = value(event, "patient_support_mean_n")
    event_error = value(event, "tracking_error_mean_m") * 1000.0

    return f"""# V10 冻结 A/B 配对分析结果

本分析只读取既有的 18 对冻结最终测试轨迹，环境步和网络更新均为 0。所有哈希、会话数量、逐会话 provenance、目标与时间轴、有序动作、有限值及力限位完整性检查均通过。

在首次连续 2 s 进入 20 mm 后，A 相对 B 的患者有效任务方向平均贡献差为 {patient:+.6f} N，机器人任务方向平均支持差为 {robot:+.6f} N。完整会话的 20 mm 内时间比例差为 {qualified:+.6f}，P90 误差差为 {p90:+.3f} mm。这四个量必须联合解释：机器人用力变化本身既不是成功也不是失败。

在 14 个共同眼动起始事件后的主要 0--1.5 s 窗口，A 相对 B 的基线校正后动作差为 {action:+.6f} delta-K，机器人任务方向支持变化差为 {event_robot:+.6f} N，患者有效任务方向贡献变化差为 {event_patient:+.6f} N，平均跟踪误差变化差为 {event_error:+.3f} mm。事件结果说明冻结策略实际怎样利用或没有利用提前眼动信息；仅有动作差异不能单独证明按需辅助获益。

九个患者组合和六个事件组合的全部方向均保存在机器可读报告中。该结果不选择或淘汰 A/B，不触发重训或调参，也不替代后续实机的 G/S 差上差实验。
"""


def build_inventory(output: Path) -> dict[str, Any]:
    entries = []
    for path in sorted(output.iterdir()):
        if not path.is_file() or path.name == "inventory.json":
            continue
        entry: dict[str, Any] = {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                entry["data_rows"] = max(sum(1 for _ in handle) - 1, 0)
        entries.append(entry)
    return {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "files": entries,
        "inventory_self": {
            "path": str((output / "inventory.json").resolve()),
            "sha256": None,
            "reason": "self-hash is intentionally omitted to avoid a circular artifact",
        },
    }


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite paired analysis: {OUTPUT}")
    loaded, gates, input_hashes = verify_and_load()
    session_rows = make_session_pairs(loaded)
    event_rows = make_event_pairs(loaded)
    cell_rows = group_session_cells(session_rows)
    event_cell_rows = group_event_cells(event_rows)

    session_aggregate = aggregate_differences(
        cell_rows, SESSION_PRIMARY_METRICS, "delta_a_minus_b_"
    )
    event_aggregate = aggregate_differences(
        event_cell_rows, EVENT_METRICS, "diff_in_change_a_minus_b_"
    )

    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "completed_read_only_frozen_paired_analysis",
        "scope": "frozen multimodal condition A versus independently trained no-gaze condition B",
        "artifact_role": "mechanism comparison; not a training target, model-selection gate, or deployment criterion",
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": sha256_file(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__)),
        "simulation_steps": 0,
        "learner_updates": 0,
        "models_loaded": False,
        "integrity_gates": gates,
        "all_integrity_gates_passed": bool(all(gates.values())),
        "registered_input_hashes": input_hashes,
        "data_counts": {
            "paired_complete_sessions": len(session_rows),
            "paired_patient_cells": len(cell_rows),
            "paired_decisions_per_condition": EXPECTED_DECISIONS,
            "paired_physical_samples_per_condition": EXPECTED_PHYSICAL_SAMPLES,
            "common_gaze_onsets": len(event_rows),
            "event_bearing_patient_cells": len(event_cell_rows),
        },
        "metric_definitions": {
            "recovery": "first sample starting a continuous 2.0 s interval at or below 20 mm",
            "patient_task_support": "non-negative simulated active-patient task-direction support; audit-only ground truth",
            "robot_task_support": "non-negative robot task-direction support on the same physical samples",
            "normalized_excess_error_area": "integral of max(error-0.020,0)/0.020 over physical time",
            "event_change": "post-event window metric minus the same policy's one-second pre-event baseline",
            "event_difference_in_change": "A event change minus B event change",
        },
        "complete_session_cell_differences": cell_rows,
        "complete_session_equal_patient_weight": session_aggregate,
        "event_cell_differences": event_cell_rows,
        "event_primary_equal_patient_weight": event_aggregate,
        "interpretation_order": [
            "useful patient task contribution",
            "robot substitution",
            "task performance",
            "kinematics and safety",
        ],
        "retention_rule": "retain and report every direction; never retrain, tune, select, or delete A or B from this result",
        "evidence_boundary": "simulation mechanism evidence only; it does not replace the preregistered real-robot participant-level G/S difference-in-differences comparison",
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT / "session_pairs.csv", session_rows)
    write_csv(OUTPUT / "event_pairs.csv", event_rows)
    json_dump(OUTPUT / "report.json", report)
    (OUTPUT / "findings.md").write_text(findings_text(report), encoding="utf-8")
    manifest = {
        "project": "V10",
        "status": report["status"],
        "created_at": report["created_at"],
        "contract": report["contract"],
        "contract_sha256": report["contract_sha256"],
        "runner": report["runner"],
        "runner_sha256": report["runner_sha256"],
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "action_contract": "0.5-upper-range-calibrated",
        "condition_a_checkpoint_sha256": CONDITIONS["a"]["checkpoint_sha256"],
        "condition_b_checkpoint_sha256": CONDITIONS["b"]["checkpoint_sha256"],
        "input_hashes": input_hashes,
        "integrity_gates": gates,
        "simulation_steps": 0,
        "learner_updates": 0,
        "models_loaded": False,
    }
    json_dump(OUTPUT / "manifest.json", manifest)
    json_dump(OUTPUT / "inventory.json", build_inventory(OUTPUT))
    return report


if __name__ == "__main__":
    result = run()
    headline = {
        "status": result["status"],
        "all_integrity_gates_passed": result["all_integrity_gates_passed"],
        "data_counts": result["data_counts"],
        "simulation_steps": result["simulation_steps"],
        "learner_updates": result["learner_updates"],
        "output": str(OUTPUT.resolve()),
    }
    print(json.dumps(headline, ensure_ascii=False, indent=2))
