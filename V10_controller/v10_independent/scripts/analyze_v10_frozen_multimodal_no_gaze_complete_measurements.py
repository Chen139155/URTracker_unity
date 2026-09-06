"""Complete measurement reporting for the frozen V10 A/B comparison.

This is a read-only correction to the E4 presentation layer. It consumes the
immutable E4 paired tables, verifies their hashes, and reports the approved AAN
measurements as absolute A/B values and paired differences. It does not load a
model, step a simulator, or update a learner.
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
SOURCE = ROOT / "reports" / "E4_V10_FROZEN_MULTIMODAL_NO_GAZE_PAIRED_ANALYSIS"
OUTPUT = (
    ROOT
    / "reports"
    / "E4B_V10_FROZEN_MULTIMODAL_NO_GAZE_COMPLETE_MEASUREMENT_ANALYSIS"
)

EXPECTED_SESSION_ROWS = 18
EXPECTED_EVENT_ROWS = 14
EXPECTED_PATIENT_CELLS = 9
EXPECTED_EVENT_CELLS = 6

PHASES = {
    "full": "complete_session",
    "pre": "before_first_sustained_qualification",
    "post": "after_first_sustained_qualification",
}

# The order follows the approved interpretation path: patient contribution,
# robot substitution, task performance, kinematics, then controller execution.
SESSION_METRICS = {
    "patient_support_mean_n": ("patient task-direction support", "N"),
    "patient_support_impulse_n_s": ("patient task-direction support impulse", "N s"),
    "patient_positive_work_j": ("patient positive mechanical work", "J"),
    "patient_positive_power_mean_w": ("patient mean positive mechanical power", "W"),
    "robot_support_mean_n": ("robot task-direction support", "N"),
    "robot_support_impulse_n_s": ("robot task-direction support impulse", "N s"),
    "robot_positive_work_j": ("robot positive mechanical work", "J"),
    "robot_positive_power_mean_w": ("robot mean positive mechanical power", "W"),
    "patient_support_share_by_impulse": ("patient share of total positive task support", "fraction"),
    "qualified_fraction": ("time within 20 mm", "fraction"),
    "tracking_error_median_mm": ("tracking error median", "mm"),
    "tracking_error_p90_mm": ("tracking error 90th percentile", "mm"),
    "tracking_error_max_mm": ("tracking error maximum", "mm"),
    "normalized_excess_error_area_s": ("normalized excess-error area above 20 mm", "s"),
    "longest_continuous_excess_s": ("longest continuous time above 20 mm", "s"),
    "endpoint_speed_mean_mps": ("endpoint mean speed", "m/s"),
    "endpoint_speed_p95_mps": ("endpoint speed 95th percentile", "m/s"),
    "endpoint_speed_max_mps": ("endpoint maximum speed", "m/s"),
    "endpoint_acceleration_p95_mps2": ("endpoint acceleration 95th percentile", "m/s^2"),
    "robot_force_magnitude_mean_n": ("robot force magnitude", "N"),
    "interaction_force_magnitude_mean_n": ("interaction force magnitude", "N"),
    "applied_k_mean_n_per_m": ("applied stiffness", "N/m"),
    "applied_d_mean_n_s_per_m": ("applied damping", "N s/m"),
    "applied_m_mean_kg": ("applied inertia", "kg"),
    "executed_delta_k_mean": ("executed residual action", "delta-K"),
    "action_total_variation": ("action total variation", "delta-K"),
    "action_direction_reversal_count": ("action direction reversals", "count"),
    "action_boundary_fraction": ("action-boundary occupancy", "fraction"),
    "robot_force_limit_count": ("robot force-limit samples", "count"),
    "safety_event_count": ("safety-event samples", "count"),
}

EVENT_WINDOWS = {
    "primary_0_1p5": "0-1.5 s",
    "immediate_0_0p5": "0-0.5 s",
    "early_0p5_1p0": "0.5-1.0 s",
    "delayed_1p0_2p0": "1.0-2.0 s",
}

EVENT_METRICS = {
    "executed_delta_k_mean": ("executed residual action", "delta-K"),
    "applied_k_mean_n_per_m": ("applied stiffness", "N/m"),
    "patient_support_mean_n": ("patient task-direction support", "N"),
    "patient_positive_power_mean_w": ("patient positive mechanical power", "W"),
    "robot_support_mean_n": ("robot task-direction support", "N"),
    "robot_positive_power_mean_w": ("robot positive mechanical power", "W"),
    "patient_support_share": ("patient share of total positive task support", "fraction"),
    "tracking_error_mean_mm": ("tracking error mean", "mm"),
    "tracking_error_p90_mm": ("tracking error 90th percentile", "mm"),
    "normalized_excess_error_rate": ("normalized excess-error rate", "fraction"),
    "qualified_fraction": ("time within 20 mm", "fraction"),
    "endpoint_speed_mean_mps": ("endpoint mean speed", "m/s"),
    "endpoint_speed_p95_mps": ("endpoint speed 95th percentile", "m/s"),
    "endpoint_acceleration_p95_mps2": ("endpoint acceleration 95th percentile", "m/s^2"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fieldnames.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def number(row: Mapping[str, str], field: str) -> float:
    value = row.get(field, "")
    if value in ("", None):
        return math.nan
    return float(value)


def clean_mean(values: Iterable[float]) -> float | None:
    values_array = np.asarray(list(values), dtype=float)
    values_array = values_array[np.isfinite(values_array)]
    return float(np.mean(values_array)) if values_array.size else None


def clean_median(values: Iterable[float]) -> float | None:
    values_array = np.asarray(list(values), dtype=float)
    values_array = values_array[np.isfinite(values_array)]
    return float(np.median(values_array)) if values_array.size else None


def convert_session_value(row: Mapping[str, str], condition: str, phase: str, metric: str) -> float:
    if metric == "patient_positive_power_mean_w":
        work = number(row, f"{condition}_{phase}_patient_positive_work_j")
        duration = number(row, f"{condition}_{phase}_duration_s")
        return work / duration if duration > 0 else math.nan
    if metric == "robot_positive_power_mean_w":
        work = number(row, f"{condition}_{phase}_robot_positive_work_j")
        duration = number(row, f"{condition}_{phase}_duration_s")
        return work / duration if duration > 0 else math.nan
    if metric == "tracking_error_median_mm":
        return 1000.0 * number(row, f"{condition}_{phase}_tracking_error_median_m")
    if metric == "tracking_error_p90_mm":
        return 1000.0 * number(row, f"{condition}_{phase}_tracking_error_p90_m")
    if metric == "tracking_error_max_mm":
        return 1000.0 * number(row, f"{condition}_{phase}_tracking_error_max_m")
    return number(row, f"{condition}_{phase}_{metric}")


def summarize_differences(a_values: list[float], b_values: list[float]) -> dict[str, Any]:
    a = np.asarray(a_values, dtype=float)
    b = np.asarray(b_values, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    if not a.size:
        return {
            "a_absolute_mean": None,
            "a_absolute_median": None,
            "b_absolute_mean": None,
            "b_absolute_median": None,
            "a_minus_b_mean": None,
            "a_minus_b_median": None,
            "a_minus_b_minimum": None,
            "a_minus_b_maximum": None,
            "positive_count": 0,
            "negative_count": 0,
            "zero_count": 0,
            "unit_count": 0,
        }
    difference = a - b
    return {
        "a_absolute_mean": float(np.mean(a)),
        "a_absolute_median": float(np.median(a)),
        "b_absolute_mean": float(np.mean(b)),
        "b_absolute_median": float(np.median(b)),
        "a_minus_b_mean": float(np.mean(difference)),
        "a_minus_b_median": float(np.median(difference)),
        "a_minus_b_minimum": float(np.min(difference)),
        "a_minus_b_maximum": float(np.max(difference)),
        "positive_count": int(np.sum(difference > 1e-12)),
        "negative_count": int(np.sum(difference < -1e-12)),
        "zero_count": int(np.sum(np.abs(difference) <= 1e-12)),
        "unit_count": int(difference.size),
    }


def build_session_tables(
    session_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in session_rows:
        grouped[row["cell_key"]].append(row)
    if len(grouped) != EXPECTED_PATIENT_CELLS or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("session rows are not nine equal patient cells with two phases each")

    cell_table: list[dict[str, Any]] = []
    condition_table: list[dict[str, Any]] = []
    machine_summary: dict[str, Any] = {}
    for phase, phase_label in PHASES.items():
        machine_summary[phase] = {}
        for metric, (label, unit) in SESSION_METRICS.items():
            cell_a: list[float] = []
            cell_b: list[float] = []
            for cell_key in sorted(grouped):
                rows = grouped[cell_key]
                a_values = [convert_session_value(row, "a", phase, metric) for row in rows]
                b_values = [convert_session_value(row, "b", phase, metric) for row in rows]
                a_mean = clean_mean(a_values)
                b_mean = clean_mean(b_values)
                if a_mean is None or b_mean is None:
                    continue
                cell_a.append(a_mean)
                cell_b.append(b_mean)
                cell_table.append(
                    {
                        "cell_key": cell_key,
                        "phase": phase,
                        "phase_definition": phase_label,
                        "metric": metric,
                        "metric_label": label,
                        "unit": unit,
                        "phase_count": len(rows),
                        "a_absolute_mean": a_mean,
                        "b_absolute_mean": b_mean,
                        "a_minus_b": a_mean - b_mean,
                    }
                )
            summary = summarize_differences(cell_a, cell_b)
            summary_row = {
                "phase": phase,
                "phase_definition": phase_label,
                "metric": metric,
                "metric_label": label,
                "unit": unit,
                "session_count": len(session_rows),
                "patient_cell_count": len(cell_a),
                **summary,
            }
            condition_table.append(summary_row)
            machine_summary[phase][metric] = summary_row
    return condition_table, cell_table, machine_summary


def convert_event_value(row: Mapping[str, str], prefix: str, metric: str) -> float:
    raw_metric = metric
    multiplier = 1.0
    if metric == "tracking_error_mean_mm":
        raw_metric = "tracking_error_mean_m"
        multiplier = 1000.0
    elif metric == "tracking_error_p90_mm":
        raw_metric = "tracking_error_p90_m"
        multiplier = 1000.0
    return multiplier * number(row, f"{prefix}_{raw_metric}")


def nested_event_mean(
    rows: list[dict[str, str]], prefix: str, metric: str
) -> float | None:
    by_episode: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = convert_event_value(row, prefix, metric)
        if math.isfinite(value):
            by_episode[row["episode_index"]].append(value)
    episode_means = [clean_mean(values) for values in by_episode.values()]
    return clean_mean(value for value in episode_means if value is not None)


def build_event_table(
    event_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in event_rows:
        grouped[row["cell_key"]].append(row)
    if len(grouped) != EXPECTED_EVENT_CELLS:
        raise ValueError("event rows are not distributed across six patient cells")

    output_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {}
    for window, window_label in EVENT_WINDOWS.items():
        report[window] = {}
        for metric, (label, unit) in EVENT_METRICS.items():
            cell_records: list[dict[str, Any]] = []
            for cell_key in sorted(grouped):
                rows = grouped[cell_key]
                a_baseline = nested_event_mean(rows, "a_baseline", metric)
                b_baseline = nested_event_mean(rows, "b_baseline", metric)
                a_event = nested_event_mean(rows, f"a_{window}", metric)
                b_event = nested_event_mean(rows, f"b_{window}", metric)
                a_change = nested_event_mean(rows, f"a_{window}_change", metric)
                b_change = nested_event_mean(rows, f"b_{window}_change", metric)
                if None in (a_baseline, b_baseline, a_event, b_event, a_change, b_change):
                    continue
                record = {
                    "scope": "patient_cell",
                    "cell_key": cell_key,
                    "window": window,
                    "window_definition": window_label,
                    "metric": metric,
                    "metric_label": label,
                    "unit": unit,
                    "raw_event_count": len(rows),
                    "episode_count": len({row["episode_index"] for row in rows}),
                    "a_baseline_absolute": a_baseline,
                    "a_event_absolute": a_event,
                    "a_change_from_baseline": a_change,
                    "b_baseline_absolute": b_baseline,
                    "b_event_absolute": b_event,
                    "b_change_from_baseline": b_change,
                    "difference_in_change_a_minus_b": a_change - b_change,
                }
                output_rows.append(record)
                cell_records.append(record)

            def mean_field(name: str) -> float | None:
                return clean_mean(float(row[name]) for row in cell_records)

            overall = {
                "scope": "equal_patient_cell_overall",
                "cell_key": "ALL_EVENT_CELLS_EQUAL_WEIGHT",
                "window": window,
                "window_definition": window_label,
                "metric": metric,
                "metric_label": label,
                "unit": unit,
                "raw_event_count": len(event_rows),
                "episode_count": len({row["episode_index"] for row in event_rows}),
                "event_cell_count": len(cell_records),
                "a_baseline_absolute": mean_field("a_baseline_absolute"),
                "a_event_absolute": mean_field("a_event_absolute"),
                "a_change_from_baseline": mean_field("a_change_from_baseline"),
                "b_baseline_absolute": mean_field("b_baseline_absolute"),
                "b_event_absolute": mean_field("b_event_absolute"),
                "b_change_from_baseline": mean_field("b_change_from_baseline"),
                "difference_in_change_a_minus_b": mean_field("difference_in_change_a_minus_b"),
                "positive_cell_count": int(
                    sum(float(row["difference_in_change_a_minus_b"]) > 1e-12 for row in cell_records)
                ),
                "negative_cell_count": int(
                    sum(float(row["difference_in_change_a_minus_b"]) < -1e-12 for row in cell_records)
                ),
                "zero_cell_count": int(
                    sum(abs(float(row["difference_in_change_a_minus_b"])) <= 1e-12 for row in cell_records)
                ),
            }
            output_rows.append(overall)
            report[window][metric] = overall
    return output_rows, report


def measurement_coverage() -> list[dict[str, str]]:
    source_session = "E4 session_pairs.csv; frozen 50 Hz physical and 0.5 s decision traces"
    source_event = "E4 event_pairs.csv; 14 common gaze onsets"
    return [
        {"domain": "patient", "measurement": "task-direction active support and impulse", "status": "reported", "scope": "full/pre/post and gaze-event windows", "source": source_session, "note": "simulator ground truth; not a clinical measurement"},
        {"domain": "patient", "measurement": "positive active mechanical power and work", "status": "reported", "scope": "work in full/pre/post; power in all event windows", "source": source_session, "note": "integral of positive F_patient dot endpoint velocity; force is not used as a substitute"},
        {"domain": "robot", "measurement": "task-direction support and impulse", "status": "reported", "scope": "full/pre/post and gaze-event windows", "source": source_session, "note": "interpreted jointly with patient contribution and task performance"},
        {"domain": "robot", "measurement": "positive mechanical power and work", "status": "reported", "scope": "work in full/pre/post; power in all event windows", "source": source_session, "note": "integral of positive F_robot dot endpoint velocity"},
        {"domain": "allocation", "measurement": "patient share of total positive task-support impulse", "status": "reported", "scope": "full/pre/post and gaze-event windows", "source": source_session, "note": "simulator mechanism metric"},
        {"domain": "task", "measurement": "E50, E90, maximum error, Q20, AUC20, longest continuous excess", "status": "reported", "scope": "full/pre/post and gaze-event windows where defined", "source": source_session, "note": "20 mm defines task qualification, not a standalone pass/fail gate"},
        {"domain": "kinematics", "measurement": "endpoint speed and acceleration", "status": "reported", "scope": "full/pre/post and gaze-event windows", "source": source_session, "note": "mean/P95/max speed and P95 acceleration as available"},
        {"domain": "controller", "measurement": "executed delta-K, actual K/D/M, action variation, reversals and boundary occupancy", "status": "reported", "scope": "full/pre/post and gaze-event windows where defined", "source": source_session, "note": "secondary execution evidence, not the rehabilitation objective"},
        {"domain": "integrity", "measurement": "force limits and safety-event samples", "status": "reported", "scope": "full/pre/post and gaze-event windows where defined", "source": source_session, "note": "descriptive integrity evidence"},
        {"domain": "gaze", "measurement": "common-onset baseline, fixed post-onset windows and A-minus-B difference in change", "status": "reported", "scope": "0-0.5, 0.5-1.0, 1.0-2.0 and 0-1.5 s", "source": source_event, "note": "natural simulated events; not the planned real-robot G/S difference-in-differences"},
        {"domain": "task", "measurement": "mean/RMS/SD/P95 error, time and area above 50 mm, path-length ratio, normalized jerk", "status": "raw_trace_derivable_not_in_e4_contract", "scope": "available for a broader later final-controller comparison", "source": "frozen 50 Hz physical traces", "note": "not needed to answer this narrow frozen A/B gaze-mechanism comparison"},
        {"domain": "patient", "measurement": "EMG, voluntary joint torque or clinically measured muscle effort", "status": "not_available_in_simulation", "scope": "real-robot participant protocol only", "source": "none in E4", "note": "simulated active force/work must not be presented as clinical evidence"},
        {"domain": "real_robot", "measurement": "questionnaires, adverse events, eye-tracker calibration quality, participant-level contrasts", "status": "real_robot_only", "scope": "planned human-participant experiment", "source": "V10 real-robot experiment plan", "note": "cannot be inferred from frozen simulation traces"},
    ]


def findings_text(session: Mapping[str, Any], event: Mapping[str, Any]) -> str:
    full = session["full"]
    pre = session["pre"]
    post = session["post"]
    primary = event["primary_0_1p5"]

    def values(block: Mapping[str, Any], metric: str) -> tuple[float, float, float]:
        item = block[metric]
        return (
            float(item["a_absolute_mean"]),
            float(item["b_absolute_mean"]),
            float(item["a_minus_b_mean"]),
        )

    def event_values(metric: str) -> tuple[float, float, float, float, float]:
        item = primary[metric]
        return (
            float(item["a_event_absolute"]),
            float(item["b_event_absolute"]),
            float(item["a_change_from_baseline"]),
            float(item["b_change_from_baseline"]),
            float(item["difference_in_change_a_minus_b"]),
        )

    p_work = values(full, "patient_positive_work_j")
    r_work = values(full, "robot_positive_work_j")
    p_impulse = values(full, "patient_support_impulse_n_s")
    r_impulse = values(full, "robot_support_impulse_n_s")
    share = values(full, "patient_support_share_by_impulse")
    q20 = values(full, "qualified_fraction")
    e50 = values(full, "tracking_error_median_mm")
    e90 = values(full, "tracking_error_p90_mm")
    p_work_pre = values(pre, "patient_positive_work_j")
    p_work_post = values(post, "patient_positive_work_j")
    r_work_pre = values(pre, "robot_positive_work_j")
    r_work_post = values(post, "robot_positive_work_j")
    speed = values(full, "endpoint_speed_p95_mps")
    accel = values(full, "endpoint_acceleration_p95_mps2")
    event_patient_power = event_values("patient_positive_power_mean_w")
    event_robot_power = event_values("robot_positive_power_mean_w")
    event_patient_support = event_values("patient_support_mean_n")
    event_robot_support = event_values("robot_support_mean_n")
    event_error = event_values("tracking_error_mean_mm")

    return f"""# V10 冻结 A/B 完整实验测量分析

这份纠正版严格按既定实验测量计划解释同一批冻结数据。它只读取 E4 的 18 对 25 s 会话和 14 个共同眼动事件，仿真步、模型加载和网络更新均为 0。患者做功定义为 $\\int \\max(F_{{patient}}\\cdot v,0)dt$，机器人正功同理；它们反映沿实际末端运动产生的正机械能，不能由力均值替代。九个患者组合先各自汇总两个相位，再等权汇总。

完整 25 s 会话里，患者正向做功 A/B 分别为 **{p_work[0]:.6f}/{p_work[1]:.6f} J**，A-B 为 **{p_work[2]:+.6f} J**；机器人正向做功分别为 **{r_work[0]:.6f}/{r_work[1]:.6f} J**，A-B 为 **{r_work[2]:+.6f} J**。患者任务方向支撑冲量分别为 **{p_impulse[0]:.6f}/{p_impulse[1]:.6f} N s**，机器人支撑冲量分别为 **{r_impulse[0]:.6f}/{r_impulse[1]:.6f} N s**。患者承担份额分别为 **{share[0]:.6f}/{share[1]:.6f}**，差为 **{share[2]:+.6f}**。因此，A 的患者做功确实略高，但机器人做功和支撑也同时略高，患者承担份额反而略低；这不是“眼动策略全面减少机器人代劳”的证据，只能说两套冻结策略的整段分配非常接近、方向混合。

分阶段看，首次连续 2 s 进入 20 mm 以前，患者正功 A/B 为 **{p_work_pre[0]:.6f}/{p_work_pre[1]:.6f} J**、机器人正功为 **{r_work_pre[0]:.6f}/{r_work_pre[1]:.6f} J**，两边几乎相同，这是因为配对轨迹在首个决策前相同且很快完成初始建立。进入合格维持以后，患者正功 A/B 为 **{p_work_post[0]:.6f}/{p_work_post[1]:.6f} J**，机器人正功为 **{r_work_post[0]:.6f}/{r_work_post[1]:.6f} J**；完整会话的做功差主要来自这一长期闭环阶段，而不是初始拉回阶段。

任务没有因上述小幅做功差而明显改变：Q20 为 **{q20[0]:.6f}/{q20[1]:.6f}**，E50 为 **{e50[0]:.3f}/{e50[1]:.3f} mm**，E90 为 **{e90[0]:.3f}/{e90[1]:.3f} mm**。P95 末端速度为 **{speed[0]:.6f}/{speed[1]:.6f} m/s**，P95 加速度为 **{accel[0]:.6f}/{accel[1]:.6f} m/s^2**。也就是说，A 增加的患者和机器人正功没有换来明显不同的任务合格度或异常运动学。

共同眼动起始后的 0-1.5 s 中，患者正功率 A/B 的窗口绝对值为 **{event_patient_power[0]:.6f}/{event_patient_power[1]:.6f} W**，各自相对 1 s 基线变化为 **{event_patient_power[2]:+.6f}/{event_patient_power[3]:+.6f} W**，变化差为 **{event_patient_power[4]:+.6f} W**。机器人正功率的变化差为 **{event_robot_power[4]:+.6f} W**；患者/机器人任务支撑变化差分别为 **{event_patient_support[4]:+.6f}/{event_robot_support[4]:+.6f} N**，平均误差变化差为 **{event_error[4]:+.3f} mm**。这说明 A 在眼动事件后确实更早改变辅助分配，但六个事件患者组合方向并不完全一致，且整段会话收益很小，结论仍限定为内部仿真机制证据。

`session_condition_summary.csv` 给出每个阶段所有指标的 A、B 绝对值与配对差；`patient_cell_summary.csv` 保留九个患者组合；`event_condition_summary.csv` 保留四个固定眼动窗口的基线、事件绝对值、各自变化和变化差；`measurement_coverage.csv` 明确哪些计划指标已报告、哪些只能从原始轨迹另行推导、哪些属于实机专有。仿真能力和参与标签只用于事后等权分层，不进入策略，也不冒充真实参与者统计单位。
"""


def inventory(output: Path) -> dict[str, Any]:
    files = []
    for path in sorted(output.iterdir()):
        if not path.is_file() or path.name == "inventory.json":
            continue
        item: dict[str, Any] = {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                item["data_rows"] = max(sum(1 for _ in handle) - 1, 0)
        files.append(item)
    return {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "files": files,
        "inventory_self": {
            "path": str((output / "inventory.json").resolve()),
            "sha256": None,
            "reason": "self-hash intentionally omitted to avoid a circular artifact",
        },
    }


def verify_source() -> dict[str, Any]:
    source_inventory = json.loads((SOURCE / "inventory.json").read_text(encoding="utf-8"))
    registered = {Path(item["path"]).name: item for item in source_inventory["files"]}
    required = ("session_pairs.csv", "event_pairs.csv", "report.json", "manifest.json")
    hash_matches = {}
    for name in required:
        path = SOURCE / name
        hash_matches[name] = path.exists() and sha256_file(path) == registered[name]["sha256"]
    if not all(hash_matches.values()):
        raise ValueError(f"E4 source hash mismatch: {hash_matches}")
    return hash_matches


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite corrective report: {OUTPUT}")
    source_hash_gates = verify_source()
    session_rows = read_csv(SOURCE / "session_pairs.csv")
    event_rows = read_csv(SOURCE / "event_pairs.csv")
    if len(session_rows) != EXPECTED_SESSION_ROWS or len(event_rows) != EXPECTED_EVENT_ROWS:
        raise ValueError("unexpected E4 source row counts")

    session_table, cell_table, session_report = build_session_tables(session_rows)
    event_table, event_report = build_event_table(event_rows)
    coverage = measurement_coverage()
    created_at = datetime.now().astimezone().isoformat()
    report = {
        "project": "V10",
        "created_at": created_at,
        "status": "completed_read_only_complete_measurement_correction",
        "artifact_role": "corrective descriptive post-processing; not training, model selection, or deployment approval",
        "decision_ledger": {
            "end_objective": "one shared deployable closed-loop assist-as-needed policy that preserves task qualification while promoting useful patient contribution and avoiding robot substitution",
            "approved_mechanisms_unchanged": ["frozen A and B checkpoints", "patient and gaze processes", "20 mm qualification definition", "0.5 s action interval", "reward and controller execution"],
            "forbidden_substitutions": ["force standing in for work", "tracking-only interpretation", "patient labels entering the policy", "diagnostic result becoming a retention gate"],
            "approved_step": "re-analyse the existing frozen paired traces according to the approved measurement plan without rerunning simulation or learning",
        },
        "source_report": str(SOURCE.resolve()),
        "source_hash_gates": source_hash_gates,
        "data_counts": {
            "paired_sessions": len(session_rows),
            "patient_cells": EXPECTED_PATIENT_CELLS,
            "common_gaze_events": len(event_rows),
            "event_cells": EXPECTED_EVENT_CELLS,
        },
        "simulation_steps": 0,
        "learner_updates": 0,
        "models_loaded": False,
        "metric_definitions": {
            "patient_positive_work": "integral of max(patient active force dot endpoint velocity, 0) over physical time",
            "robot_positive_work": "integral of max(robot applied force dot endpoint velocity, 0) over physical time",
            "support_impulse": "integral of non-negative task-direction support over physical time",
            "patient_support_share": "patient support impulse divided by patient plus robot support impulse",
            "event_change": "event-window value minus the same condition's one-second pre-onset baseline",
            "event_difference_in_change": "A event change minus B event change",
        },
        "measurement_coverage": coverage,
        "session_equal_patient_cell_summary": session_report,
        "event_equal_patient_cell_summary": event_report,
        "interpretation_order": ["patient contribution and work", "robot substitution and work", "task performance", "kinematics and integrity"],
        "conclusion_boundary": "internal simulation mechanism evidence only; no clinical or real-robot participant claim",
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT / "measurement_coverage.csv", coverage)
    write_json(OUTPUT / "measurement_coverage.json", coverage)
    write_csv(OUTPUT / "session_condition_summary.csv", session_table)
    write_csv(OUTPUT / "patient_cell_summary.csv", cell_table)
    write_csv(OUTPUT / "event_condition_summary.csv", event_table)
    write_json(OUTPUT / "report.json", report)
    (OUTPUT / "findings.md").write_text(
        findings_text(session_report, event_report), encoding="utf-8"
    )
    manifest = {
        "project": "V10",
        "created_at": created_at,
        "status": report["status"],
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "action_contract": "0.5-upper-range-calibrated",
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__)),
        "source_report": str(SOURCE.resolve()),
        "source_hashes": {name: sha256_file(SOURCE / name) for name in source_hash_gates},
        "simulation_steps": 0,
        "learner_updates": 0,
        "models_loaded": False,
    }
    write_json(OUTPUT / "manifest.json", manifest)
    write_json(OUTPUT / "inventory.json", inventory(OUTPUT))
    return report


if __name__ == "__main__":
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "data_counts": result["data_counts"],
                "simulation_steps": result["simulation_steps"],
                "learner_updates": result["learner_updates"],
                "output": str(OUTPUT.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
