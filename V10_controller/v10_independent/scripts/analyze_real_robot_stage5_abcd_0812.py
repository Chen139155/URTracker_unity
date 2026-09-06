"""Analyze the retained Stage-5 A/B/C/D active real-robot commissioning runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data_records"
REPORT_ROOT = ROOT / "reports"
FIGURE_ROOT = ROOT / "figures" / "stage5_real_robot_abcd_0812"

RUNS = {
    "A": "experiment_data_20260812_195649_979579",
    "B": "experiment_data_20260812_200002_149679",
    "C": "experiment_data_20260812_194136_986306",
    "D": "experiment_data_20260812_192231_554162",
}

PHYSICAL_COLUMNS = (
    "python_monotonic_time_s",
    "paper_sample_dt_s",
    "paper_timing_valid",
    "stage_id",
    "outer_condition",
    "tracking_error_m",
    "tracking_within_20mm",
    "normalized_auc20_increment_s",
    "robot_normal_positive_impulse_increment_n_s",
    "robot_normal_negative_impulse_increment_n_s",
    "robot_motion_positive_impulse_increment_n_s",
    "robot_motion_negative_impulse_increment_n_s",
    "interaction_motion_positive_impulse_increment_n_s",
    "interaction_motion_negative_impulse_increment_n_s",
    "robot_positive_work_increment_j",
    "robot_negative_work_increment_j",
    "interaction_positive_work_increment_j",
    "interaction_negative_work_increment_j",
    "robot_command_force_normal_n",
    "interaction_force_motion_n",
    "endpoint_speed_mps",
    "endpoint_acceleration_norm_mps2",
    "endpoint_jerk_norm_mps3",
    "K_0",
    "D_0",
    "M_0",
    "outer_decision_emitted",
    "outer_command_enqueued",
    "outer_requested_delta_k",
    "outer_selection_branch",
    "interaction_force_protection_active",
    "inner_rtde_sample_valid",
    "inner_command_send_ok",
    "inner_robot_loop_missed_deadline",
    "inner_robot_telemetry_drop_count",
    "inner_param_update_outer_decision_index",
    "robot_state_age_at_record_s",
    "outer_inference_latency_s",
)

COLORS = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#666666"}
LABELS = {
    "A": "A: multimodal policy",
    "B": "B: no-gaze policy",
    "C": "C: 20-mm rule",
    "D": "D: fixed K=450",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    values = values[valid]
    weights = weights[valid]
    if not len(values):
        return float("nan")
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(q, cumulative, values))


def longest_excess_seconds(error: np.ndarray, dt: np.ndarray) -> float:
    longest = 0.0
    current = 0.0
    for value, interval in zip(error, dt, strict=True):
        current = current + interval if value > 0.020 else 0.0
        longest = max(longest, current)
    return float(longest)


def time_to_confirmed_qualification(frame: pd.DataFrame) -> dict[str, float | None]:
    run = 0.0
    start = None
    t = frame["task_time_s"].to_numpy(float)
    dt = frame["paper_sample_dt_s"].to_numpy(float)
    qualified = frame["tracking_error_m"].to_numpy(float) <= 0.020
    for current_t, interval, is_qualified in zip(t, dt, qualified, strict=True):
        if is_qualified:
            if start is None:
                start = current_t
            run += interval
            if run >= 2.0:
                return {
                    "qualified_run_onset_s": float(start),
                    "qualified_run_confirmed_s": float(current_t + interval),
                }
        else:
            start = None
            run = 0.0
    return {"qualified_run_onset_s": None, "qualified_run_confirmed_s": None}


def weighted_mean(frame: pd.DataFrame, column: str) -> float:
    values = frame[column].to_numpy(float)
    weights = frame["paper_sample_dt_s"].to_numpy(float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    return float(np.average(values[valid], weights=weights[valid]))


def summarize_window(frame: pd.DataFrame) -> dict[str, Any]:
    dt = frame["paper_sample_dt_s"].to_numpy(float)
    error = frame["tracking_error_m"].to_numpy(float)
    duration = float(np.sum(dt))
    interaction_positive = float(frame["interaction_motion_positive_impulse_increment_n_s"].sum())
    robot_motion_positive = float(frame["robot_motion_positive_impulse_increment_n_s"].sum())
    motion_total = interaction_positive + robot_motion_positive
    return {
        "samples": int(len(frame)),
        "duration_s": duration,
        "tracking": {
            "E50_mm": 1000.0 * weighted_quantile(error, dt, 0.50),
            "E90_mm": 1000.0 * weighted_quantile(error, dt, 0.90),
            "maximum_mm": 1000.0 * float(np.max(error)),
            "Q20_fraction": float(np.sum(dt[error <= 0.020]) / duration),
            "normalized_AUC20_s": float(frame["normalized_auc20_increment_s"].sum()),
            "longest_continuous_excess_s": longest_excess_seconds(error, dt),
        },
        "robot": {
            "target_support_positive_impulse_Ns": float(
                frame["robot_normal_positive_impulse_increment_n_s"].sum()
            ),
            "target_opposing_impulse_Ns": float(
                frame["robot_normal_negative_impulse_increment_n_s"].sum()
            ),
            "motion_support_positive_impulse_Ns": robot_motion_positive,
            "motion_opposing_impulse_Ns": float(
                frame["robot_motion_negative_impulse_increment_n_s"].sum()
            ),
            "positive_work_J": float(frame["robot_positive_work_increment_j"].sum()),
            "negative_work_J": float(frame["robot_negative_work_increment_j"].sum()),
        },
        "interaction_proxy": {
            "motion_positive_impulse_Ns": interaction_positive,
            "motion_negative_impulse_Ns": float(
                frame["interaction_motion_negative_impulse_increment_n_s"].sum()
            ),
            "positive_work_J": float(frame["interaction_positive_work_increment_j"].sum()),
            "negative_work_J": float(frame["interaction_negative_work_increment_j"].sum()),
            "share_of_positive_motion_support": (
                interaction_positive / motion_total if motion_total > 1e-12 else None
            ),
        },
        "time_normalized_per_minute": {
            "robot_target_support_positive_impulse_Ns_per_min": 60.0
            * float(frame["robot_normal_positive_impulse_increment_n_s"].sum())
            / duration,
            "robot_target_opposing_impulse_Ns_per_min": 60.0
            * float(frame["robot_normal_negative_impulse_increment_n_s"].sum())
            / duration,
            "interaction_motion_positive_impulse_Ns_per_min": 60.0
            * interaction_positive
            / duration,
            "interaction_motion_negative_impulse_Ns_per_min": 60.0
            * float(frame["interaction_motion_negative_impulse_increment_n_s"].sum())
            / duration,
            "robot_positive_work_J_per_min": 60.0
            * float(frame["robot_positive_work_increment_j"].sum())
            / duration,
            "robot_negative_work_J_per_min": 60.0
            * float(frame["robot_negative_work_increment_j"].sum())
            / duration,
            "interaction_positive_work_J_per_min": 60.0
            * float(frame["interaction_positive_work_increment_j"].sum())
            / duration,
            "interaction_negative_work_J_per_min": 60.0
            * float(frame["interaction_negative_work_increment_j"].sum())
            / duration,
        },
        "kinematics": {
            "endpoint_speed_median_mps": weighted_quantile(
                frame["endpoint_speed_mps"].to_numpy(float), dt, 0.50
            ),
            "endpoint_speed_p95_mps": weighted_quantile(
                frame["endpoint_speed_mps"].to_numpy(float), dt, 0.95
            ),
            "endpoint_acceleration_p95_mps2": weighted_quantile(
                frame["endpoint_acceleration_norm_mps2"].to_numpy(float), dt, 0.95
            ),
            "endpoint_jerk_p95_mps3": weighted_quantile(
                frame["endpoint_jerk_norm_mps3"].to_numpy(float), dt, 0.95
            ),
        },
        "impedance": {
            "K_time_weighted_mean_Npm": weighted_mean(frame, "K_0"),
            "K_minimum_Npm": float(frame["K_0"].min()),
            "K_maximum_Npm": float(frame["K_0"].max()),
            "D_time_weighted_mean_Ns_per_m": weighted_mean(frame, "D_0"),
            "M_time_weighted_mean_kg": weighted_mean(frame, "M_0"),
            "K300_fraction": float(np.sum(dt[np.isclose(frame["K_0"], 300.0)]) / duration),
            "K450_fraction": float(np.sum(dt[np.isclose(frame["K_0"], 450.0)]) / duration),
            "K800_fraction": float(np.sum(dt[np.isclose(frame["K_0"], 800.0)]) / duration),
        },
    }


def read_run(condition: str, base: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    physical = DATA_ROOT / f"{base}_physical_trace.csv"
    decision = DATA_ROOT / f"{base}_decision_trace.csv"
    events = DATA_ROOT / f"{base}_events.csv"
    manifest = DATA_ROOT / f"{base}_manifest.json"
    status = DATA_ROOT / f"{base}_run_status.json"
    inventory = DATA_ROOT / f"{base}_inventory.json"
    for path in (physical, decision, events, manifest, status, inventory):
        if not path.exists():
            raise FileNotFoundError(path)

    status_data = json.loads(status.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    if status_data["status"] != "complete":
        raise ValueError(f"{condition}: retained run is not complete")
    if manifest_data["outer_condition"] != condition:
        raise ValueError(f"{condition}: manifest condition mismatch")
    if manifest_data["outer_runtime_mode"] != "active":
        raise ValueError(f"{condition}: retained run is not active")
    if manifest_data["experiment_protocol"] != "none":
        raise ValueError(f"{condition}: Stage-5 run unexpectedly contains formal M/G/S")

    frame = pd.read_csv(physical, usecols=list(PHYSICAL_COLUMNS))
    if set(frame["outer_condition"].dropna().unique()) != {condition}:
        raise ValueError(f"{condition}: physical trace condition mismatch")
    if not frame["python_monotonic_time_s"].is_monotonic_increasing:
        raise ValueError(f"{condition}: non-monotonic physical time")
    if not np.all(np.isfinite(frame["paper_sample_dt_s"])):
        raise ValueError(f"{condition}: non-finite sample intervals")
    nonpositive = frame.index[frame["paper_sample_dt_s"] <= 0.0].tolist()
    if nonpositive != [0] or float(frame.loc[0, "paper_sample_dt_s"]) != 0.0:
        raise ValueError(f"{condition}: unexpected non-positive sample intervals")
    if bool(frame.loc[0, "paper_timing_valid"]):
        raise ValueError(f"{condition}: zero-duration initialization row was marked valid")
    if not frame.loc[frame.index > 0, "paper_timing_valid"].all():
        raise ValueError(f"{condition}: invalid timed row after initialization")

    task = frame.loc[frame["stage_id"] == 1].copy()
    if task.empty:
        raise ValueError(f"{condition}: missing TaskStage=1")
    task["task_time_s"] = (
        task["python_monotonic_time_s"] - task["python_monotonic_time_s"].iloc[0]
    )
    if float(task["paper_sample_dt_s"].sum()) < 59.0:
        raise ValueError(f"{condition}: common active task window is shorter than 59 s")

    decisions = pd.read_csv(decision)
    task_decisions = decisions.loc[decisions["stage_id"] == 1].copy()
    branches = {
        str(key): int(value)
        for key, value in task_decisions["outer_selection_branch"].value_counts().items()
    }
    residual = pd.to_numeric(task_decisions["outer_requested_delta_k"], errors="coerce")
    finite_residual = residual[np.isfinite(residual)]
    decision_summary = {
        "count": int(len(task_decisions)),
        "selection_branch_counts": branches,
        "requested_delta_k_available": bool(len(finite_residual)),
        "requested_delta_k_minimum": float(finite_residual.min()) if len(finite_residual) else None,
        "requested_delta_k_median": float(finite_residual.median()) if len(finite_residual) else None,
        "requested_delta_k_maximum": float(finite_residual.max()) if len(finite_residual) else None,
        "requested_delta_k_total_variation": float(np.abs(np.diff(finite_residual)).sum()) if len(finite_residual) else None,
        "requested_lower_bound_fraction": float(np.mean(np.isclose(finite_residual, -0.8))) if len(finite_residual) else None,
        "requested_upper_bound_fraction": float(np.mean(np.isclose(finite_residual, 1.2))) if len(finite_residual) else None,
    }

    enqueued_indices = set(
        decisions.loc[decisions["outer_command_enqueued"].astype(bool), "outer_decision_index"].astype(int)
    )
    received_indices = set(
        frame["inner_param_update_outer_decision_index"].dropna().astype(int)
    )

    integrity = {
        "run_status": status_data["status"],
        "stop_reason": status_data["reason"],
        "runtime_exception": manifest_data["runtime_exception"],
        "robot_shutdown_error": manifest_data["robot_shutdown_error"],
        "physical_rows": int(len(frame)),
        "decision_rows": int(len(decisions)),
        "task_stage_1_rows": int(len(task)),
        "task_stage_1_duration_s": float(task["paper_sample_dt_s"].sum()),
        "task_stage_values": [int(value) for value in sorted(frame["stage_id"].unique())],
        "zero_duration_initialization_rows": 1,
        "all_positive_duration_rows_timing_valid": bool(
            frame.loc[frame["paper_sample_dt_s"] > 0.0, "paper_timing_valid"].all()
        ),
        "all_rtde_valid": bool(frame["inner_rtde_sample_valid"].all()),
        "all_command_sends_valid": bool(frame["inner_command_send_ok"].all()),
        "protection_activated": bool(frame["interaction_force_protection_active"].any()),
        "inner_missed_deadline": bool(frame["inner_robot_loop_missed_deadline"].any()),
        "maximum_telemetry_drop_count": int(frame["inner_robot_telemetry_drop_count"].max()),
        "robot_state_age_median_ms": 1000.0 * float(frame["robot_state_age_at_record_s"].median()),
        "robot_state_age_p95_ms": 1000.0 * float(frame["robot_state_age_at_record_s"].quantile(0.95)),
        "outer_emitted_count": int(frame["outer_decision_emitted"].sum()),
        "outer_enqueued_count": int(frame["outer_command_enqueued"].sum()),
        "enqueued_decision_index_count": len(enqueued_indices),
        "inner_received_decision_index_count": len(received_indices),
        "missing_inner_received_decision_indices": sorted(enqueued_indices - received_indices),
        "unexpected_inner_received_decision_indices": sorted(received_indices - enqueued_indices),
        "all_enqueued_decisions_received": enqueued_indices == received_indices,
        "physical_trace_sha256": sha256(physical),
        "decision_trace_sha256": sha256(decision),
        "events_sha256": sha256(events),
        "manifest_sha256": sha256(manifest),
    }
    return task, {"integrity": integrity, "decisions": decision_summary}


def rolling_time_series(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    series = frame.set_index(pd.to_timedelta(frame["task_time_s"], unit="s"))[column]
    smooth = series.rolling("1s", min_periods=1, center=True).median()
    return frame["task_time_s"].to_numpy(float), smooth.to_numpy(float)


ERROR_BINS = (
    ("0-10 mm", 0.000, 0.010),
    ("10-20 mm", 0.010, 0.020),
    ("20-40 mm", 0.020, 0.040),
    (">40 mm", 0.040, float("inf")),
)


def summarize_contribution_state(frame: pd.DataFrame) -> dict[str, Any] | None:
    """Summarize participant/robot contribution within one maintenance state."""
    duration = float(frame["paper_sample_dt_s"].sum())
    if duration <= 0.0:
        return None
    participant_positive_impulse = float(
        frame["interaction_motion_positive_impulse_increment_n_s"].sum()
    )
    participant_negative_impulse = float(
        frame["interaction_motion_negative_impulse_increment_n_s"].sum()
    )
    robot_motion_positive_impulse = float(
        frame["robot_motion_positive_impulse_increment_n_s"].sum()
    )
    positive_motion_total = participant_positive_impulse + robot_motion_positive_impulse
    participant_positive_work = float(frame["interaction_positive_work_increment_j"].sum())
    participant_negative_work = float(frame["interaction_negative_work_increment_j"].sum())
    robot_positive_work = float(frame["robot_positive_work_increment_j"].sum())
    robot_negative_work = float(frame["robot_negative_work_increment_j"].sum())
    robot_target_positive_impulse = float(
        frame["robot_normal_positive_impulse_increment_n_s"].sum()
    )
    robot_target_negative_impulse = float(
        frame["robot_normal_negative_impulse_increment_n_s"].sum()
    )
    participant_absolute_work = participant_positive_work + participant_negative_work
    participant_absolute_impulse = participant_positive_impulse + participant_negative_impulse
    return {
        "samples": int(len(frame)),
        "duration_s": duration,
        "participant_useful_force_mean_N": participant_positive_impulse / duration,
        "participant_opposing_force_mean_N": participant_negative_impulse / duration,
        "participant_signed_force_mean_N": (
            participant_positive_impulse - participant_negative_impulse
        ) / duration,
        "participant_positive_impulse_Ns": participant_positive_impulse,
        "participant_negative_impulse_Ns": participant_negative_impulse,
        "participant_positive_power_mean_W": participant_positive_work / duration,
        "participant_negative_power_mean_W": participant_negative_work / duration,
        "participant_positive_work_J": participant_positive_work,
        "participant_negative_work_J": participant_negative_work,
        "participant_useful_force_fraction": (
            participant_positive_impulse / participant_absolute_impulse
            if participant_absolute_impulse > 1e-12
            else None
        ),
        "participant_positive_work_fraction": (
            participant_positive_work / participant_absolute_work
            if participant_absolute_work > 1e-12
            else None
        ),
        "robot_target_support_force_mean_N": robot_target_positive_impulse / duration,
        "robot_target_opposing_force_mean_N": robot_target_negative_impulse / duration,
        "robot_target_support_impulse_Ns": robot_target_positive_impulse,
        "robot_target_opposing_impulse_Ns": robot_target_negative_impulse,
        "robot_motion_support_force_mean_N": robot_motion_positive_impulse / duration,
        "robot_motion_support_impulse_Ns": robot_motion_positive_impulse,
        "robot_motion_opposing_impulse_Ns": float(
            frame["robot_motion_negative_impulse_increment_n_s"].sum()
        ),
        "robot_positive_power_mean_W": robot_positive_work / duration,
        "robot_negative_power_mean_W": robot_negative_work / duration,
        "robot_positive_work_J": robot_positive_work,
        "robot_negative_work_J": robot_negative_work,
        "participant_share_positive_motion": (
            participant_positive_impulse / positive_motion_total
            if positive_motion_total > 1e-12
            else None
        ),
        "tracking_E50_mm": 1000.0 * weighted_quantile(
            frame["tracking_error_m"].to_numpy(float),
            frame["paper_sample_dt_s"].to_numpy(float),
            0.50,
        ),
        "K_mean_Npm": weighted_mean(frame, "K_0"),
    }


def analyze_maintenance_contribution(frame: pd.DataFrame) -> dict[str, Any]:
    sustained = frame.loc[frame["task_time_s"] >= 15.0].copy()
    qualified = sustained.loc[sustained["tracking_error_m"] <= 0.020].copy()
    bins: dict[str, Any] = {}
    for label, low, high in ERROR_BINS:
        if label == "0-10 mm":
            selected = sustained.loc[sustained["tracking_error_m"] < high].copy()
        elif label == "10-20 mm":
            selected = sustained.loc[
                (sustained["tracking_error_m"] >= low)
                & (sustained["tracking_error_m"] <= high)
            ].copy()
        elif label == "20-40 mm":
            selected = sustained.loc[
                (sustained["tracking_error_m"] > low)
                & (sustained["tracking_error_m"] <= high)
            ].copy()
        elif np.isinf(high):
            selected = sustained.loc[sustained["tracking_error_m"] > low].copy()
        else:
            raise AssertionError(f"Unhandled error stratum: {label}")
        bins[label] = summarize_contribution_state(selected)
    return {
        "definition": "TaskStage=1 and task_time>=15 s; tracking error is a state stratum, not a ranking outcome",
        "qualified_maintenance_le_20mm": summarize_contribution_state(qualified),
        "error_strata": bins,
    }


def make_maintenance_figure(report: dict[str, Any], output_base: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.25,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
    metrics = (
        ("participant_useful_force_mean_N", "Participant useful force (N)"),
        ("participant_positive_power_mean_W", "Participant positive power (W)"),
        ("robot_target_support_force_mean_N", "Robot target support (N)"),
        ("participant_share_positive_motion", "Participant share of positive motion (%)"),
    )
    x = np.arange(len(ERROR_BINS), dtype=float)
    for axis, (metric, ylabel) in zip(axes.flat, metrics, strict=True):
        for condition in ("A", "B", "C", "D"):
            values = []
            sizes = []
            for label, _, _ in ERROR_BINS:
                state = report["conditions"][condition]["maintenance_contribution"]["error_strata"][label]
                if state is None:
                    values.append(np.nan)
                    sizes.append(0.0)
                else:
                    value = state[metric]
                    if metric == "participant_share_positive_motion" and value is not None:
                        value *= 100.0
                    values.append(value)
                    sizes.append(12.0 + 1.5 * state["duration_s"])
            axis.plot(x, values, color=COLORS[condition], label=LABELS[condition], marker="o")
            axis.scatter(x, values, color=COLORS[condition], s=sizes, zorder=3)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D0D0D0", linewidth=0.45)
        axis.set_xticks(x, [item[0] for item in ERROR_BINS])
    axes[0, 0].legend(ncol=2, loc="upper right", fontsize=7)
    for label, axis in zip(("a", "b", "c", "d"), axes.flat, strict=True):
        axis.text(-0.12, 1.02, label, transform=axis.transAxes, fontweight="bold")
    fig.tight_layout(pad=0.7, w_pad=1.0, h_pad=0.9)
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure(frames: dict[str, pd.DataFrame], output_base: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.25,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    panels = (
        ("tracking_error_m", 1000.0, "Tracking error (mm)"),
        ("K_0", 1.0, "Executed stiffness K (N/m)"),
        ("robot_command_force_normal_n", 1.0, "Robot target support (N)"),
        ("interaction_force_motion_n", 1.0, "Interaction along motion (N)"),
    )
    for axis, (column, scale, ylabel) in zip(axes.flat, panels, strict=True):
        for condition in ("A", "B", "C", "D"):
            x, y = rolling_time_series(frames[condition], column)
            axis.plot(x, scale * y, color=COLORS[condition], label=LABELS[condition])
        axis.axvspan(0.0, 15.0, color="#D9D9D9", alpha=0.35, linewidth=0)
        if column == "tracking_error_m":
            axis.axhline(20.0, color="#222222", linestyle="--", linewidth=0.9)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D0D0D0", linewidth=0.45)
        axis.set_xlim(0.0, 60.0)
    axes[1, 0].set_xlabel("Task time (s)")
    axes[1, 1].set_xlabel("Task time (s)")
    axes[0, 0].legend(ncol=2, loc="upper right", fontsize=7)
    for label, axis in zip(("a", "b", "c", "d"), axes.flat, strict=True):
        axis.text(-0.12, 1.02, label, transform=axis.transAxes, fontweight="bold")
    fig.tight_layout(pad=0.7, w_pad=1.0, h_pad=0.8)
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def flatten_rows(report: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition, item in report["conditions"].items():
        for window_name, window in item["windows"].items():
            rows.append(
                {
                    "condition": condition,
                    "window": window_name,
                    "duration_s": window["duration_s"],
                    "E50_mm": window["tracking"]["E50_mm"],
                    "E90_mm": window["tracking"]["E90_mm"],
                    "Q20_fraction": window["tracking"]["Q20_fraction"],
                    "normalized_AUC20_s": window["tracking"]["normalized_AUC20_s"],
                    "robot_target_support_Ns_per_min": window["time_normalized_per_minute"]["robot_target_support_positive_impulse_Ns_per_min"],
                    "robot_target_opposing_Ns_per_min": window["time_normalized_per_minute"]["robot_target_opposing_impulse_Ns_per_min"],
                    "interaction_motion_positive_Ns_per_min": window["time_normalized_per_minute"]["interaction_motion_positive_impulse_Ns_per_min"],
                    "interaction_motion_negative_Ns_per_min": window["time_normalized_per_minute"]["interaction_motion_negative_impulse_Ns_per_min"],
                    "robot_positive_work_J_per_min": window["time_normalized_per_minute"]["robot_positive_work_J_per_min"],
                    "robot_negative_work_J_per_min": window["time_normalized_per_minute"]["robot_negative_work_J_per_min"],
                    "interaction_positive_work_J_per_min": window["time_normalized_per_minute"]["interaction_positive_work_J_per_min"],
                    "interaction_negative_work_J_per_min": window["time_normalized_per_minute"]["interaction_negative_work_J_per_min"],
                    "participant_share_positive_motion": window["interaction_proxy"]["share_of_positive_motion_support"],
                    "K_mean_Npm": window["impedance"]["K_time_weighted_mean_Npm"],
                    "speed_median_mps": window["kinematics"]["endpoint_speed_median_mps"],
                    "speed_p95_mps": window["kinematics"]["endpoint_speed_p95_mps"],
                }
            )
    return pd.DataFrame(rows)


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Stage-5 A/B/C/D 实机主动运行分析",
        "",
        "## 分析范围",
        "",
        "本报告只分析四个保留的 `complete + active` 工程试次。每组以事件记录中的 `TaskStage=1` 为共同有效任务窗口（约 60 s），分为 0--15 s 初始建立和 15--60 s 持续交互。阶段切换后的停止操作不进入比较；A 的 `194410_023544` 异常中断试次不进入分析。四次均未启用正式 M/G/S 协议，因此本报告不能检验机械事件响应、视觉事件响应或 A/B 眼动差上差。",
        "",
        "这四次来自同一名工程操作者、每个条件仅一次且执行顺序未平衡，统计单位不足以进行参与者层面的显著性检验。数值只用于 Stage-5 控制链与物理响应判断。当前坐姿的坐标与力方向约定已经确认：左为 +X、右为 -X、前为 +Y、后为 -Y。交互量仍只称界面交互贡献代理量，同时报告正向和反向积分；不得解释为患者自主肌力真值。",
        "",
        "## 完整性",
        "",
        "| 条件 | 有效时长 (s) | 物理行 | 任务决策 | 参数入队/接收 | RTDE/命令 | 保护 | 遥测丢弃/漏周期 |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for condition in ("A", "B", "C", "D"):
        item = report["conditions"][condition]
        integrity = item["integrity"]
        lines.append(
            f"| {condition} | {integrity['task_stage_1_duration_s']:.2f} | "
            f"{integrity['physical_rows']} | {item['decisions']['count']} | "
            f"{integrity['enqueued_decision_index_count']}/"
            f"{integrity['inner_received_decision_index_count']} | "
            f"{'有效' if integrity['all_rtde_valid'] and integrity['all_command_sends_valid'] else '异常'} | "
            f"{'未触发' if not integrity['protection_activated'] else '触发'} | "
            f"{integrity['maximum_telemetry_drop_count']}/"
            f"{int(integrity['inner_missed_deadline'])} |"
        )

    lines.extend([
        "",
        "## 共同 60 秒结果",
        "",
        "所有冲量和做功按各组真实有效时长归一化为每分钟。机器人目标支持是朝向当前目标的命令力正向积分；交互贡献是沿目标运动方向的传感器交互力正向积分。",
        "",
        "| 条件 | 机器人目标支持 (N·s/min) | 交互正向贡献 (N·s/min) | 交互反向冲量 (N·s/min) | 机器人正功 (J/min) | 交互正功 (J/min) | E50 (mm) | E90 (mm) | Q20 (%) | 平均 K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        window = report["conditions"][condition]["windows"]["full_task_0_60s"]
        normalized = window["time_normalized_per_minute"]
        lines.append(
            f"| {condition} | {normalized['robot_target_support_positive_impulse_Ns_per_min']:.2f} | "
            f"{normalized['interaction_motion_positive_impulse_Ns_per_min']:.2f} | "
            f"{normalized['interaction_motion_negative_impulse_Ns_per_min']:.2f} | "
            f"{normalized['robot_positive_work_J_per_min']:.3f} | "
            f"{normalized['interaction_positive_work_J_per_min']:.3f} | "
            f"{window['tracking']['E50_mm']:.2f} | {window['tracking']['E90_mm']:.2f} | "
        f"{100.0 * window['tracking']['Q20_fraction']:.1f} | "
            f"{window['impedance']['K_time_weighted_mean_Npm']:.1f} |"
        )

    lines.extend([
        "",
        "## 持续交互（15--60 秒）",
        "",
        "| 条件 | 机器人目标支持 (N·s/min) | 交互正向贡献 (N·s/min) | E50 (mm) | E90 (mm) | Q20 (%) | 平均 K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        window = report["conditions"][condition]["windows"]["sustained_interaction_15_60s"]
        normalized = window["time_normalized_per_minute"]
        lines.append(
            f"| {condition} | {normalized['robot_target_support_positive_impulse_Ns_per_min']:.2f} | "
            f"{normalized['interaction_motion_positive_impulse_Ns_per_min']:.2f} | "
            f"{window['tracking']['E50_mm']:.2f} | {window['tracking']['E90_mm']:.2f} | "
            f"{100.0 * window['tracking']['Q20_fraction']:.1f} | "
            f"{window['impedance']['K_time_weighted_mean_Npm']:.1f} |"
        )

    lines.extend([
        "",
        "## 初始建立",
        "",
        "| 条件 | 初始误差 (mm) | 连续合格开始 (s) | 连续 2 s 合格确认 (s) | 前 15 s E50 (mm) | 前 15 s Q20 (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        item = report["conditions"][condition]
        window = item["windows"]["initial_establishment_0_15s"]
        onset = item["initial_establishment"]["qualified_run_onset_s"]
        confirmed = item["initial_establishment"]["qualified_run_confirmed_s"]
        lines.append(
            f"| {condition} | {item['initial_establishment']['initial_error_mm']:.2f} | "
            f"{onset:.2f} | {confirmed:.2f} | {window['tracking']['E50_mm']:.2f} | "
            f"{100.0 * window['tracking']['Q20_fraction']:.1f} |"
        )

    lines.extend([
        "",
        "## 动作与阻抗",
        "",
        "| 条件 | 决策数 | Delta K 最小/中位/最大 | 动作总变差 | 上边界占比 (%) | K450/K800 时间占比 (%) |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        item = report["conditions"][condition]
        decision = item["decisions"]
        impedance = item["windows"]["full_task_0_60s"]["impedance"]
        if decision["requested_delta_k_available"]:
            residual_text = (
                f"{decision['requested_delta_k_minimum']:.3f}/"
                f"{decision['requested_delta_k_median']:.3f}/"
                f"{decision['requested_delta_k_maximum']:.3f}"
            )
            variation_text = f"{decision['requested_delta_k_total_variation']:.3f}"
            upper_text = f"{100.0 * decision['requested_upper_bound_fraction']:.1f}"
        else:
            residual_text = "不适用"
            variation_text = "不适用"
            upper_text = "不适用"
        lines.append(
            f"| {condition} | {decision['count']} | "
            f"{residual_text} | {variation_text} | {upper_text} | "
            f"{100.0 * impedance['K450_fraction']:.1f}/"
            f"{100.0 * impedance['K800_fraction']:.1f} |"
        )

    lines.extend([
        "",
        "## 结论",
        "",
        report["interpretation"]["plain_language_summary"],
        "",
        "A 与 B 的执行刚度都长期接近上限，二者共同 60 秒内的机器人目标支持几乎相同，因此这批普通圆周运行不能证明眼动带来了额外辅助分配价值；该问题必须由正式 G/S 事件和预设差上差回答。C 的 20 mm 开关确实产生两档 K，但当前单次运行同时出现更高误差和更低交互贡献代理量。D 在最低且固定的 K450 下反而得到本批次最好的跟踪和较高交互贡献，这说明四个单次工程运行不能按控制器标签直接形成疗效排序，操作者状态、初始误差、执行顺序和条件暴露仍是混杂因素。",
        "",
        "因此，Stage 5 可判定为四种控制器的实机闭环、参数映射、记录和保护路径均能运行；不能据此判定 A 优于 B/C/D，也不能用它替代预设的完整协议预试和八人平衡实验。",
        "",
        "图中曲线为 1 s 居中滚动中位数，仅用于显示时间结构；阴影为前 15 s 初始建立，误差图虚线为 20 mm。原始积分和表格均使用未平滑逐采样数据。",
    ])
    return "\n".join(lines) + "\n"


def maintenance_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Stage-5 A/B/C/D 实机主动运行：维持阶段贡献分析",
        "",
        "## 分析问题",
        "",
        "这四次运行故意覆盖了不同跟踪误差，因此跟踪误差在本报告中是状态分层变量，不是控制器排名指标。主问题是：进入持续交互阶段后，在相同误差状态、尤其是误差不超过 20 mm 的维持状态内，参与者仍提供了多少沿任务运动方向的有效交互力和正机械功率，同时机器人提供了多少目标方向支持。",
        "",
        "分析仅使用四个保留的 `complete + active` 试次以及共同的 `TaskStage=1`。0–15 s 作为建立过程，15–60 s 作为维持/持续交互过程。A 的 `194410_023544` 异常中断试次排除。四次均无正式 M/G/S 事件，因此本报告不能检验眼动事件效应或 A/B 的眼动差上差。",
        "",
        "参与者量是手柄界面交互贡献代理量，不等于 EMG 或自主肌力真值。坐标及传感器方向采用已由操作者确认的实机约定：左为 +X、右为 -X、前为 +Y、后为 -Y。",
        "",
        "## 数据完整性",
        "",
        "| 条件 | 任务时长 (s) | 物理行 | 任务决策 | 参数入队/内环接收 | RTDE/命令 | 保护 | 遥测丢弃/漏周期 |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for condition in ("A", "B", "C", "D"):
        item = report["conditions"][condition]
        integrity = item["integrity"]
        io_ok = integrity["all_rtde_valid"] and integrity["all_command_sends_valid"]
        lines.append(
            f"| {condition} | {integrity['task_stage_1_duration_s']:.2f} | "
            f"{integrity['physical_rows']} | {item['decisions']['count']} | "
            f"{integrity['enqueued_decision_index_count']}/{integrity['inner_received_decision_index_count']} | "
            f"{'有效' if io_ok else '异常'} | "
            f"{'未触发' if not integrity['protection_activated'] else '触发'} | "
            f"{integrity['maximum_telemetry_drop_count']}/{int(integrity['inner_missed_deadline'])} |"
        )

    lines.extend([
        "",
        "## 主要结果：合格维持状态（15–60 s 且误差 ≤20 mm）",
        "",
        "有效顺向力和反向力分别由交互力沿瞬时任务运动方向的正、负投影积分得到；正、负功率/功分别保留交互力与末端速度同向和反向的部分。机器人目标支持是机器人命令力沿目标方向的正投影。人的正向运动支持占比使用人与机器人沿运动方向的正冲量计算。",
        "",
        "### 参与者贡献",
        "",
        "| 条件 | 覆盖时长 (s) | 有效顺向力 (N) | 反向力 (N) | 净方向力 (N) | 正功率 (W) | 负功率 (W) | 正功 (J) | 负功 (J) | 正功占绝对功 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        state = report["conditions"][condition]["maintenance_contribution"]["qualified_maintenance_le_20mm"]
        lines.append(
            f"| {condition} | {state['duration_s']:.2f} | "
            f"{state['participant_useful_force_mean_N']:.3f} | "
            f"{state['participant_opposing_force_mean_N']:.3f} | "
            f"{state['participant_signed_force_mean_N']:.3f} | "
            f"{state['participant_positive_power_mean_W']:.4f} | "
            f"{state['participant_negative_power_mean_W']:.4f} | "
            f"{state['participant_positive_work_J']:.3f} | "
            f"{state['participant_negative_work_J']:.3f} | "
            f"{100.0 * state['participant_positive_work_fraction']:.1f} |"
        )

    lines.extend([
        "",
        "### 机器人支持与运动分配",
        "",
        "| 条件 | 目标支持力 (N) | 目标反向力 (N) | 运动正功率 (W) | 运动负功率 (W) | 运动正功 (J) | 运动负功 (J) | 人正向支持占比 (%) | 平均 K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        state = report["conditions"][condition]["maintenance_contribution"]["qualified_maintenance_le_20mm"]
        lines.append(
            f"| {condition} | {state['robot_target_support_force_mean_N']:.3f} | "
            f"{state['robot_target_opposing_force_mean_N']:.3f} | "
            f"{state['robot_positive_power_mean_W']:.4f} | "
            f"{state['robot_negative_power_mean_W']:.4f} | "
            f"{state['robot_positive_work_J']:.3f} | "
            f"{state['robot_negative_work_J']:.3f} | "
            f"{100.0 * state['participant_share_positive_motion']:.1f} | "
            f"{state['K_mean_Npm']:.1f} |"
        )

    lines.extend([
        "",
        "### 同一维持窗口内的累计冲量",
        "",
        "| 条件 | 人顺向冲量 (N·s) | 人反向冲量 (N·s) | 机器人目标支持冲量 (N·s) | 机器人目标反向冲量 (N·s) | 机器人运动顺向冲量 (N·s) | 机器人运动反向冲量 (N·s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        state = report["conditions"][condition]["maintenance_contribution"]["qualified_maintenance_le_20mm"]
        lines.append(
            f"| {condition} | {state['participant_positive_impulse_Ns']:.3f} | "
            f"{state['participant_negative_impulse_Ns']:.3f} | "
            f"{state['robot_target_support_impulse_Ns']:.3f} | "
            f"{state['robot_target_opposing_impulse_Ns']:.3f} | "
            f"{state['robot_motion_support_impulse_Ns']:.3f} | "
            f"{state['robot_motion_opposing_impulse_Ns']:.3f} |"
        )

    lines.extend([
        "",
        "## 同误差状态分层结果（15–60 s）",
        "",
        "下表不把误差看作好坏结果，而用它保证各控制器是在相近任务状态下被描述。时长很短的格子只能作为个案观察，不能和长时段同等解释。",
        "",
        "| 误差层 | 条件 | 时长 (s) | 人有效顺向力 (N) | 人正功率 (W) | 人反向力 (N) | 机器人目标支持 (N) | 人正向支持占比 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, _, _ in ERROR_BINS:
        for condition in ("A", "B", "C", "D"):
            state = report["conditions"][condition]["maintenance_contribution"]["error_strata"][label]
            if state is None:
                lines.append(f"| {label} | {condition} | 0.00 | — | — | — | — | — |")
            else:
                share = state["participant_share_positive_motion"]
                lines.append(
                    f"| {label} | {condition} | {state['duration_s']:.2f} | "
                    f"{state['participant_useful_force_mean_N']:.3f} | "
                    f"{state['participant_positive_power_mean_W']:.4f} | "
                    f"{state['participant_opposing_force_mean_N']:.3f} | "
                    f"{state['robot_target_support_force_mean_N']:.3f} | "
                    f"{100.0 * share:.1f} |"
                )

    lines.extend([
        "",
        "## 描述性差值：A 相对其他条件（仅限合格维持状态）",
        "",
        "| 对比 | 人有效顺向力差 (N) | 人正功率差 (W) | 机器人目标支持差 (N) | 人正向支持占比差 (百分点) |",
        "|---|---:|---:|---:|---:|",
    ])
    for comparator in ("B", "C", "D"):
        contrast = report["maintenance_descriptive_contrasts"][f"A_minus_{comparator}"]
        lines.append(
            f"| A−{comparator} | {contrast['participant_useful_force_mean_N']:+.3f} | "
            f"{contrast['participant_positive_power_mean_W']:+.4f} | "
            f"{contrast['robot_target_support_force_mean_N']:+.3f} | "
            f"{contrast['participant_share_positive_motion_percentage_points']:+.1f} |"
        )

    lines.extend([
        "",
        "## 控制动作与运动学上下文（次要）",
        "",
        "| 条件 | 任务决策 | ΔK 最小/中位/最大 | ΔK 总变差 | 上边界占比 (%) | K 最小/均值/最大 (N/m) |",
        "|---|---:|---|---:|---:|---|",
    ])
    for condition in ("A", "B", "C", "D"):
        item = report["conditions"][condition]
        decision = item["decisions"]
        impedance = item["windows"]["sustained_interaction_15_60s"]["impedance"]
        if decision["requested_delta_k_available"]:
            residual = (
                f"{decision['requested_delta_k_minimum']:.3f}/"
                f"{decision['requested_delta_k_median']:.3f}/"
                f"{decision['requested_delta_k_maximum']:.3f}"
            )
            variation = f"{decision['requested_delta_k_total_variation']:.3f}"
            upper = f"{100.0 * decision['requested_upper_bound_fraction']:.1f}"
        else:
            residual = variation = upper = "不适用"
        lines.append(
            f"| {condition} | {decision['count']} | {residual} | {variation} | {upper} | "
            f"{impedance['K_minimum_Npm']:.1f}/{impedance['K_time_weighted_mean_Npm']:.1f}/"
            f"{impedance['K_maximum_Npm']:.1f} |"
        )

    lines.extend([
        "",
        "| 条件 | 维持阶段速度中位 (m/s) | 速度 P95 (m/s) | 加速度 P95 (m/s²) | 加加速度 P95 (m/s³) |",
        "|---|---:|---:|---:|---:|",
    ])
    for condition in ("A", "B", "C", "D"):
        kinematics = report["conditions"][condition]["windows"]["sustained_interaction_15_60s"]["kinematics"]
        lines.append(
            f"| {condition} | {kinematics['endpoint_speed_median_mps']:.4f} | "
            f"{kinematics['endpoint_speed_p95_mps']:.4f} | "
            f"{kinematics['endpoint_acceleration_p95_mps2']:.3f} | "
            f"{kinematics['endpoint_jerk_p95_mps3']:.3f} |"
        )

    lines.extend([
        "",
        "## 结论",
        "",
        report["interpretation"]["plain_language_summary"],
        "",
        "这批数据能确认四条实机闭环、参数映射和记录链完整工作，也能作为后续正式实验的分析预演。它不能形成疗效排序：同一操作者、每个条件一次、顺序未平衡，并且四次误差状态是刻意改变的。A 与 B 之间也没有正式眼动事件，故不能据此判断眼动增益。最终论文结论仍需来自八人、条件顺序平衡、按参与者配对的正式实验。",
        "",
        "主图按误差状态显示人的有效顺向力、正功率、机器人目标支持和人的正向支持占比；圆点面积表示该误差层的实际覆盖时长。图中没有置信区间，因为这四条高频采样轨迹不是四名独立参与者。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-stem", default="STAGE5_REAL_ROBOT_ABCD_ACTIVE_ANALYSIS_0812")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "analysis_id": "stage5-real-robot-abcd-active-0812",
        "scope": "single-operator Stage-5 engineering analysis; not participant-level inference",
        "common_window": "TaskStage=1, approximately 60 s",
        "phase_windows": {
            "initial_establishment": "0 <= task time < 15 s",
            "sustained_interaction": "15 <= task time within TaskStage=1",
        },
        "formal_mgs_events_present": False,
        "force_interpretation": "operator-confirmed seated coordinate/force direction; interface interaction proxy, not voluntary muscle-force ground truth",
        "excluded_artifacts": {
            "experiment_data_20260812_194410_023544": "incomplete condition-A runtime exception",
            "post_TaskStage_1_rows": "operator ending / non-common stage",
        },
        "conditions": {},
    }
    frames: dict[str, pd.DataFrame] = {}
    for condition, base in RUNS.items():
        frame, metadata = read_run(condition, base)
        frames[condition] = frame
        initial = frame.loc[frame["task_time_s"] < 15.0].copy()
        sustained = frame.loc[frame["task_time_s"] >= 15.0].copy()
        qualification = time_to_confirmed_qualification(frame)
        report["conditions"][condition] = {
            "artifact_base": str(DATA_ROOT / base),
            **metadata,
            "initial_establishment": {
                "initial_error_mm": 1000.0 * float(frame["tracking_error_m"].iloc[0]),
                **qualification,
            },
            "windows": {
                "full_task_0_60s": summarize_window(frame),
                "initial_establishment_0_15s": summarize_window(initial),
                "sustained_interaction_15_60s": summarize_window(sustained),
            },
            "maintenance_contribution": analyze_maintenance_contribution(frame),
        }

    full = {
        condition: report["conditions"][condition]["windows"]["full_task_0_60s"]
        for condition in RUNS
    }
    report["descriptive_contrasts"] = {
        "A_minus_B": {
            "robot_target_support_Ns_per_min": full["A"]["time_normalized_per_minute"]["robot_target_support_positive_impulse_Ns_per_min"]
            - full["B"]["time_normalized_per_minute"]["robot_target_support_positive_impulse_Ns_per_min"],
            "interaction_motion_positive_Ns_per_min": full["A"]["time_normalized_per_minute"]["interaction_motion_positive_impulse_Ns_per_min"]
            - full["B"]["time_normalized_per_minute"]["interaction_motion_positive_impulse_Ns_per_min"],
            "E50_mm": full["A"]["tracking"]["E50_mm"] - full["B"]["tracking"]["E50_mm"],
            "Q20_percentage_points": 100.0 * (full["A"]["tracking"]["Q20_fraction"] - full["B"]["tracking"]["Q20_fraction"]),
        },
        "relative_to_D_full_task": {},
    }
    for condition in ("A", "B", "C"):
        report["descriptive_contrasts"]["relative_to_D_full_task"][condition] = {
            "robot_target_support_Ns_per_min": full[condition]["time_normalized_per_minute"]["robot_target_support_positive_impulse_Ns_per_min"]
            - full["D"]["time_normalized_per_minute"]["robot_target_support_positive_impulse_Ns_per_min"],
            "interaction_motion_positive_Ns_per_min": full[condition]["time_normalized_per_minute"]["interaction_motion_positive_impulse_Ns_per_min"]
            - full["D"]["time_normalized_per_minute"]["interaction_motion_positive_impulse_Ns_per_min"],
            "E50_mm": full[condition]["tracking"]["E50_mm"] - full["D"]["tracking"]["E50_mm"],
            "Q20_percentage_points": 100.0 * (full[condition]["tracking"]["Q20_fraction"] - full["D"]["tracking"]["Q20_fraction"]),
        }
    report["interpretation"] = {
        "plain_language_summary": (
            "用人话说：四套控制器都已经真正把外环决定送进内环并驱动了机器人，"
            "记录链也完整；但这四次只是同一个人的单次工程运行，不是公平的疗效比赛。"
            "A 和 B 大部分时间都把 K 推到接近 800，实际机器人目标支持也几乎一样；"
            "C 会按 20 mm 在 K450/K800 间切换；D 始终是 K450。当前这一次里 D 跟踪最好，"
            "A/B 居中，C 最差，所以不能说更高 K 或学习策略天然更好。"
        ),
        "supported_claim": "all four controller-to-inner-loop physical and recording paths operated in Stage 5",
        "unsupported_claims": [
            "A is superior to B, C, or D",
            "gaze provides incremental assistance-allocation benefit",
            "participant or patient rehabilitation benefit",
            "population-level controller ranking",
        ],
    }

    primary = {
        condition: report["conditions"][condition]["maintenance_contribution"][
            "qualified_maintenance_le_20mm"
        ]
        for condition in RUNS
    }
    report["maintenance_descriptive_contrasts"] = {}
    for comparator in ("B", "C", "D"):
        report["maintenance_descriptive_contrasts"][f"A_minus_{comparator}"] = {
            "participant_useful_force_mean_N": (
                primary["A"]["participant_useful_force_mean_N"]
                - primary[comparator]["participant_useful_force_mean_N"]
            ),
            "participant_positive_power_mean_W": (
                primary["A"]["participant_positive_power_mean_W"]
                - primary[comparator]["participant_positive_power_mean_W"]
            ),
            "robot_target_support_force_mean_N": (
                primary["A"]["robot_target_support_force_mean_N"]
                - primary[comparator]["robot_target_support_force_mean_N"]
            ),
            "participant_share_positive_motion_percentage_points": 100.0 * (
                primary["A"]["participant_share_positive_motion"]
                - primary[comparator]["participant_share_positive_motion"]
            ),
        }
    report["interpretation"] = {
        "plain_language_summary": (
            "按你指定的正确口径看，A/B/C/D 的跟踪误差不能拿来排名，因为四次试次本来就故意覆盖了不同误差。"
            "在 15 秒后的合格维持状态（误差不超过 20 mm）中，A 和 B 的参与者有效顺向力最高，"
            "C 最低，D 居中。A/B 同时使用了更高的机器人目标支持，但参与者的有效正功率没有下降，"
            "说明较高纠偏支持没有把参与者的有效运动完全替代掉。另一方面，A/B 的参与者反向功率和机器人负功率也更高，"
            "说明增加的交互中有一部分用于克服阻尼或纠偏，不能把全部增量都解释成更好的主动康复贡献。"
            "A 与 B 的有效顺向力和正功率接近，且本次没有正式眼动事件，"
            "因此不能用这四次运行证明眼动模型优于无眼动模型。更关键的是，误差分层后人的贡献会随状态明显变化，"
            "说明正式八人实验必须采用同样的分层或参与者内配对分析，不能把整段平均力直接当作控制器效果。"
        ),
        "primary_outcome": "participant useful task-direction contribution during maintenance",
        "tracking_role": "state coverage and stratification only; not controller ranking",
        "supported_claim": "all four controller paths operated and participant/robot contribution metrics were captured",
        "unsupported_claims": [
            "population-level controller ranking",
            "A gaze benefit over B",
            "patient voluntary muscle-force ground truth",
            "clinical rehabilitation benefit",
        ],
    }

    output_base = REPORT_ROOT / args.output_stem
    json_path = output_base.with_suffix(".json")
    csv_path = output_base.with_suffix(".csv")
    md_path = output_base.with_suffix(".md")
    figure_base = FIGURE_ROOT / "stage5_abcd_common_task_timeseries"
    maintenance_figure_base = FIGURE_ROOT / "stage5_abcd_maintenance_error_stratified"
    make_figure(frames, figure_base)
    make_maintenance_figure(report, maintenance_figure_base)
    report["outputs"] = {
        "summary_csv": str(csv_path),
        "report_markdown": str(md_path),
        "figure_pdf": str(figure_base.with_suffix('.pdf')),
        "figure_png": str(figure_base.with_suffix('.png')),
        "primary_maintenance_figure_pdf": str(maintenance_figure_base.with_suffix('.pdf')),
        "primary_maintenance_figure_png": str(maintenance_figure_base.with_suffix('.png')),
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flatten_rows(report).to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(maintenance_markdown_report(report), encoding="utf-8")
    print(json.dumps(report["interpretation"], ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    print(figure_base.with_suffix(".png"))
    print(maintenance_figure_base.with_suffix(".png"))


if __name__ == "__main__":
    main()
