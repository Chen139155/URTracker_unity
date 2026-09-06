"""Participant-level analysis of the complete P01--P08 formal records."""

from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(r"D:\RL")
DATA = ROOT / "data_records"
REPORTS = ROOT / "v10_independent" / "reports"
DOCS = ROOT / "v10_independent" / "docs"

RUNS = {
    "P01": {
        "A": "20260818_120535_228043",
        "B": "20260818_122844_284897",
        "C": "20260818_124054_234843",
        "D": "20260818_123452_192366",
    },
    "P02": {
        "A": "20260815_191438_946516",
        "B": "20260815_185603_876468",
        "C": "20260815_190733_951412",
        "D": "20260815_192111_440259",
    },
    "P03": {
        "A": "20260816_152512_986374",
        "B": "20260816_151710_497012",
        "C": "20260816_150127_307010",
        "D": "20260816_151007_367644",
    },
    "P04": {
        "A": "20260816_164100_699798",
        "B": "20260816_165351_405233",
        "C": "20260816_164736_991011",
        "D": "20260816_163446_327573",
    },
    "P05": {
        "A": "20260816_155801_160355",
        "B": "20260816_160602_094178",
        "C": "20260816_162008_377379",
        "D": "20260816_161320_036996",
    },
    "P06": {
        "A": "20260818_105612_032425",
        "B": "20260818_103725_694072",
        "C": "20260818_104847_409125",
        "D": "20260818_110250_836626",
    },
    "P07": {
        "A": "20260827_170628_511141",
        "B": "20260827_170017_086162",
        "C": "20260827_164436_345763",
        "D": "20260827_165416_466545",
    },
    "P08": {
        "A": "20260828_105829_530977",
        "B": "20260828_110940_341948",
        "C": "20260828_110426_483714",
        "D": "20260828_102012_687053",
    },
}

SUMMARY_METRICS = {
    "participant_impulse_n_s": "participant_interaction_motion_proxy_impulse_n_s",
    "participant_positive_work_j": "interaction_positive_work_proxy_j",
    "robot_support_impulse_n_s": "robot_motion_support_impulse_n_s",
    "robot_positive_work_j": "robot_positive_work_j",
    "participant_support_share": "participant_share_of_positive_motion_support",
    "E50_mm": "E50_m",
    "E90_mm": "E90_m",
    "Q20": "Q20",
    "AUC20_s": "normalized_auc20_s",
    "longest_excess_s": "longest_continuous_excess_20mm_s",
}

EXPECTED_HIGHER = {
    "participant_impulse_n_s": True,
    "participant_positive_work_j": True,
    "participant_support_share": True,
    "Q20": True,
    "robot_support_impulse_n_s": False,
    "robot_positive_work_j": False,
    "E50_mm": False,
    "E90_mm": False,
    "AUC20_s": False,
    "longest_excess_s": False,
}


def expected_higher(metric: str) -> bool:
    if metric in EXPECTED_HIGHER:
        return EXPECTED_HIGHER[metric]
    return metric in {
        "participant_useful_force_n",
        "participant_positive_power_w",
        "participant_support_share",
        "Q20",
    }

TRACE_COLUMNS = [
    "python_monotonic_time_s",
    "paper_sample_dt_s",
    "paper_timing_valid",
    "tracking_error_m",
    "tracking_within_20mm",
    "endpoint_speed_mps",
    "endpoint_acceleration_norm_mps2",
    "endpoint_jerk_norm_mps3",
    "interaction_force_motion_n",
    "robot_command_force_motion_n",
    "interaction_motion_positive_impulse_increment_n_s",
    "robot_motion_positive_impulse_increment_n_s",
    "interaction_positive_work_increment_j",
    "robot_positive_work_increment_j",
    "interaction_share_of_positive_motion_support",
    "experiment_phase",
    "experiment_event_code",
    "experiment_event_position",
    "experiment_marker_visible",
    "gaze_sample_valid",
    "gaze_target_relative_error",
    "gaze_policy_relative_error",
    "outer_processed_gaze_present",
    "outer_B_fallback_used",
    "outer_base_B_residual_target",
    "outer_policy_selected_residual_target",
    "outer_requested_delta_k",
    "outer_task_mode",
    "outer_selection_branch",
]

WINDOWS = {
    "0_0p5": (0.0, 0.5),
    "0p5_1": (0.5, 1.0),
    "1_2": (1.0, 2.0),
    "2_3": (2.0, 3.0),
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def exact_sign_flip_p(differences: np.ndarray) -> float:
    differences = differences[np.isfinite(differences)]
    if not len(differences):
        return math.nan
    observed = abs(float(np.mean(differences)))
    values = [
        abs(float(np.mean(differences * np.asarray(signs, dtype=float))))
        for signs in product((-1.0, 1.0), repeat=len(differences))
    ]
    return float(np.mean(np.asarray(values) >= observed - 1e-12))


def hodges_lehmann(differences: np.ndarray) -> float:
    walsh = [
        (float(differences[left]) + float(differences[right])) / 2.0
        for left in range(len(differences))
        for right in range(left, len(differences))
    ]
    return float(np.median(np.asarray(walsh, dtype=float)))


def paired_summary(left: np.ndarray, right: np.ndarray, higher_is_better: bool) -> dict[str, Any]:
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    valid = np.isfinite(differences) & np.isfinite(right)
    differences = differences[valid]
    denominator = np.asarray(right, dtype=float)[valid]
    percent = np.divide(
        differences,
        np.abs(denominator),
        out=np.full_like(differences, np.nan),
        where=np.abs(denominator) > 1e-12,
    ) * 100.0
    n = len(differences)
    mean = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1)) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else math.nan
    ci = [mean - critical * se, mean + critical * se] if n > 1 else [math.nan, math.nan]
    dz = mean / sd if n > 1 and sd > 0 else math.nan
    shapiro = stats.shapiro(differences) if 3 <= n <= 5000 else None
    favorable = differences > 0 if higher_is_better else differences < 0
    finite_percent = percent[np.isfinite(percent)]
    return {
        "n": n,
        "differences": differences.tolist(),
        "mean_difference": mean,
        "median_difference": float(np.median(differences)),
        "hodges_lehmann_difference": hodges_lehmann(differences),
        "sd_difference": sd,
        "parametric_95ci_mean_difference": ci,
        "mean_paired_percent_change": float(np.mean(finite_percent)) if len(finite_percent) else math.nan,
        "median_paired_percent_change": float(np.median(finite_percent)) if len(finite_percent) else math.nan,
        "paired_cohens_dz": dz,
        "shapiro_w": float(shapiro.statistic) if shapiro is not None else math.nan,
        "shapiro_p": float(shapiro.pvalue) if shapiro is not None else math.nan,
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(differences),
        "favorable_count": int(np.sum(favorable)),
        "direction_count": int(np.sum(differences > 0)),
        "zero_count": int(np.sum(np.isclose(differences, 0.0))),
        "observed_difference_range": [float(np.min(differences)), float(np.max(differences))],
    }


def read_trigger_events(base: Path) -> list[dict[str, Any]]:
    events = pd.read_csv(Path(f"{base}_events.csv"), low_memory=False)
    triggers: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for raw in events["event_detail_json"].dropna():
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if item.get("visual_trigger_occurred") is not True:
            continue
        code = str(item.get("event_code") or "").upper()
        position = int(item.get("event_position"))
        key = (code, position)
        if code not in {"G", "S"} or key in seen:
            continue
        seen.add(key)
        eligibility = item.get("visual_trigger_eligibility") or {}
        triggers.append(
            {
                "event_code": code,
                "event_position": position,
                "trigger_type": item.get("visual_trigger_type"),
                "eligible": bool(item.get("visual_trigger_eligible")),
                "speed_phase_from_minimum_s": finite(item.get("actual_speed_phase_from_minimum_s")),
                "target_angular_speed_deg_s": finite(item.get("actual_target_angular_speed_degrees_s")),
                "target_speed_increasing": item.get("actual_target_speed_increasing"),
                "eligibility_snapshot": eligibility,
            }
        )
    return triggers


def interval_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    dt = pd.to_numeric(frame["paper_sample_dt_s"], errors="coerce").fillna(0.0).clip(lower=0.0)
    duration = float(dt.sum())
    tracking = pd.to_numeric(frame["tracking_error_m"], errors="coerce")
    within = frame["tracking_within_20mm"].astype("boolean")
    patient_impulse = float(pd.to_numeric(frame["interaction_motion_positive_impulse_increment_n_s"], errors="coerce").fillna(0.0).sum())
    robot_impulse = float(pd.to_numeric(frame["robot_motion_positive_impulse_increment_n_s"], errors="coerce").fillna(0.0).sum())
    patient_work = float(pd.to_numeric(frame["interaction_positive_work_increment_j"], errors="coerce").fillna(0.0).sum())
    robot_work = float(pd.to_numeric(frame["robot_positive_work_increment_j"], errors="coerce").fillna(0.0).sum())
    return {
        "sample_count": int(len(frame)),
        "duration_s": duration,
        "participant_impulse_n_s": patient_impulse,
        "participant_useful_force_n": patient_impulse / duration if duration > 0 else math.nan,
        "participant_positive_work_j": patient_work,
        "participant_positive_power_w": patient_work / duration if duration > 0 else math.nan,
        "robot_support_impulse_n_s": robot_impulse,
        "robot_support_force_n": robot_impulse / duration if duration > 0 else math.nan,
        "robot_positive_work_j": robot_work,
        "robot_positive_power_w": robot_work / duration if duration > 0 else math.nan,
        "participant_support_share": patient_impulse / (patient_impulse + robot_impulse) if patient_impulse + robot_impulse > 0 else math.nan,
        "E50_mm": float(tracking.median() * 1000.0),
        "E90_mm": float(tracking.quantile(0.9) * 1000.0),
        "Q20": float(within.mean()),
        "endpoint_speed_mean_m_s": float(pd.to_numeric(frame["endpoint_speed_mps"], errors="coerce").mean()),
        "endpoint_speed_p95_m_s": float(pd.to_numeric(frame["endpoint_speed_mps"], errors="coerce").quantile(0.95)),
        "endpoint_acceleration_p95_m_s2": float(pd.to_numeric(frame["endpoint_acceleration_norm_mps2"], errors="coerce").quantile(0.95)),
        "endpoint_jerk_p95_m_s3": float(pd.to_numeric(frame["endpoint_jerk_norm_mps3"], errors="coerce").quantile(0.95)),
    }


def metric_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(after[key] - before[key])
        for key in (
            "participant_useful_force_n",
            "participant_positive_power_w",
            "robot_support_force_n",
            "robot_positive_power_w",
            "participant_support_share",
            "E50_mm",
            "E90_mm",
            "Q20",
            "endpoint_speed_mean_m_s",
        )
        if math.isfinite(float(after[key])) and math.isfinite(float(before[key]))
    }


def event_onsets(frame: pd.DataFrame) -> list[dict[str, Any]]:
    visible = frame["experiment_marker_visible"].astype("boolean").fillna(False)
    rise = visible & ~visible.shift(fill_value=False)
    results = []
    for index, row in frame[rise].iterrows():
        code = str(row["experiment_event_code"] or "").upper()
        if code not in {"G", "S"}:
            continue
        results.append(
            {
                "event_code": code,
                "event_position": int(float(row["experiment_event_position"])),
                "onset_s": float(row["python_monotonic_time_s"]),
                "row_index": int(index),
            }
        )
    m_rows = frame[frame["experiment_phase"].eq("event_M_mechanical_demand")]
    if len(m_rows):
        row = m_rows.iloc[0]
        results.append(
            {
                "event_code": "M",
                "event_position": int(float(row["experiment_event_position"])),
                "onset_s": float(row["python_monotonic_time_s"]),
                "row_index": int(m_rows.index[0]),
            }
        )
    return results


def analyze_trace(base: Path, protocol: str) -> dict[str, Any]:
    frame = pd.read_csv(Path(f"{base}_physical_trace.csv"), usecols=TRACE_COLUMNS, low_memory=False)
    decision_columns = [
        "python_monotonic_time_s",
        "outer_processed_gaze_present",
        "outer_B_fallback_used",
        "outer_base_B_residual_target",
        "outer_policy_selected_residual_target",
        "outer_requested_delta_k",
    ]
    decisions = pd.read_csv(
        Path(f"{base}_decision_trace.csv"),
        usecols=decision_columns,
        low_memory=False,
    )
    frame = frame.sort_values("python_monotonic_time_s").reset_index(drop=True)
    frame["trial_time_s"] = frame["python_monotonic_time_s"] - float(frame["python_monotonic_time_s"].iloc[0])
    frame["experiment_marker_visible"] = frame["experiment_marker_visible"].astype("boolean").fillna(False)
    triggers = read_trigger_events(base)
    trigger_map = {(item["event_code"], item["event_position"]): item for item in triggers}
    onsets = event_onsets(frame)
    visual_events = []
    mechanical_events = []
    for event in onsets:
        onset = event["onset_s"]
        if event["event_code"] == "M":
            before = interval_metrics(frame[(frame.python_monotonic_time_s >= onset - 5.0) & (frame.python_monotonic_time_s < onset)])
            during = interval_metrics(frame[(frame.python_monotonic_time_s >= onset) & (frame.python_monotonic_time_s < onset + 6.0)])
            after = interval_metrics(frame[(frame.python_monotonic_time_s >= onset + 6.0) & (frame.python_monotonic_time_s < onset + 11.0)])
            mechanical_events.append({**event, "before_5s": before, "during_6s": during, "after_5s": after, "during_minus_before": metric_delta(during, before), "after_minus_before": metric_delta(after, before)})
            continue
        before = interval_metrics(frame[(frame.python_monotonic_time_s >= onset - 0.5) & (frame.python_monotonic_time_s < onset)])
        windows = {}
        for name, (start, end) in WINDOWS.items():
            current = interval_metrics(frame[(frame.python_monotonic_time_s >= onset + start) & (frame.python_monotonic_time_s < onset + end)])
            windows[name] = {"absolute": current, "change_from_pre_0p5s": metric_delta(current, before)}
        valid_event = frame[(frame.python_monotonic_time_s >= onset) & (frame.python_monotonic_time_s < onset + 3.0) & frame.gaze_sample_valid.astype("boolean").fillna(False)]
        trigger = trigger_map.get((event["event_code"], event["event_position"]), {})
        event_decisions = decisions[
            (decisions.python_monotonic_time_s >= onset)
            & (decisions.python_monotonic_time_s < onset + 3.0)
        ]
        selected_reduction = (
            event_decisions.outer_processed_gaze_present.astype("boolean").fillna(False)
            & ~event_decisions.outer_B_fallback_used.astype("boolean").fillna(True)
            & (
                pd.to_numeric(event_decisions.outer_policy_selected_residual_target, errors="coerce")
                < pd.to_numeric(event_decisions.outer_base_B_residual_target, errors="coerce") - 1e-12
            )
        )
        executed_reduction = selected_reduction & (
            pd.to_numeric(event_decisions.outer_requested_delta_k, errors="coerce")
            < pd.to_numeric(event_decisions.outer_base_B_residual_target, errors="coerce") - 1e-12
        )
        selected_rows = event_decisions[selected_reduction]
        visual_events.append(
            {
                **event,
                "protocol": protocol,
                "trigger": trigger,
                "pre_0p5s": before,
                "windows": windows,
                "gaze_valid_fraction_0_3s": float(frame[(frame.python_monotonic_time_s >= onset) & (frame.python_monotonic_time_s < onset + 3.0)].gaze_sample_valid.astype("boolean").mean()),
                "gaze_relative_error_median_0_3s": float(pd.to_numeric(valid_event.gaze_target_relative_error, errors="coerce").median()),
                "gaze_relative_error_max_0_3s": float(pd.to_numeric(valid_event.gaze_target_relative_error, errors="coerce").max()),
                "decision_count_0_3s": int(len(event_decisions)),
                "gaze_selected_reduction_count_0_3s": int(selected_reduction.sum()),
                "gaze_executed_reduction_count_0_3s": int(executed_reduction.sum()),
                "first_gaze_selected_reduction_delay_s": (
                    float(selected_rows.python_monotonic_time_s.min() - onset)
                    if len(selected_rows)
                    else None
                ),
            }
        )
    qualified = frame[(frame.trial_time_s >= 15.0) & frame.tracking_within_20mm.astype("boolean").fillna(False)]
    return {
        "integrity": {
            "physical_rows": int(len(frame)),
            "duration_s": float(pd.to_numeric(frame.paper_sample_dt_s, errors="coerce").fillna(0.0).clip(lower=0.0).sum()),
            "timing_valid_fraction": float(frame.paper_timing_valid.astype("boolean").mean()),
            "finite_tracking_rows": int(pd.to_numeric(frame.tracking_error_m, errors="coerce").notna().sum()),
            "visual_event_count": len(visual_events),
            "mechanical_event_count": len(mechanical_events),
        },
        "qualified_after_15s": interval_metrics(qualified),
        "visual_events": visual_events,
        "mechanical_events": mechanical_events,
    }


def aggregate_visual_events(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    metrics = [
        "participant_useful_force_n",
        "participant_positive_power_w",
        "robot_support_force_n",
        "robot_positive_power_w",
        "participant_support_share",
        "E50_mm",
        "Q20",
    ]
    for code in ("G", "S"):
        selected = [row for row in rows if row["event_code"] == code]
        result[code] = {"event_count": len(selected), "windows": {}}
        for window in WINDOWS:
            result[code]["windows"][window] = {}
            for metric in metrics:
                values = [row["windows"][window]["change_from_pre_0p5s"].get(metric, math.nan) for row in selected]
                finite_values = [value for value in values if math.isfinite(float(value))]
                result[code]["windows"][window][metric] = float(np.mean(finite_values)) if finite_values else math.nan
        result[code]["gaze_relative_error_median_0_3s"] = float(np.nanmedian([row["gaze_relative_error_median_0_3s"] for row in selected]))
        result[code]["gaze_relative_error_max_0_3s"] = float(np.nanmax([row["gaze_relative_error_max_0_3s"] for row in selected]))
        result[code]["gaze_valid_fraction_0_3s"] = float(np.nanmean([row["gaze_valid_fraction_0_3s"] for row in selected]))
    result["G_minus_S"] = {"windows": {}}
    for window in WINDOWS:
        result["G_minus_S"]["windows"][window] = {
            metric: result["G"]["windows"][window][metric] - result["S"]["windows"][window][metric]
            for metric in metrics
        }
    return result


def main() -> None:
    whole_rows = []
    selected_records = []
    traces: dict[str, dict[str, Any]] = {}
    gaze_audits = []
    for participant, conditions in RUNS.items():
        traces[participant] = {}
        for condition, run_id in conditions.items():
            base = DATA / f"experiment_data_{run_id}"
            manifest = load_json(Path(f"{base}_manifest.json"))
            summary = load_json(Path(f"{base}_trial_summary.json"))
            status = load_json(Path(f"{base}_run_status.json"))
            protocol = manifest["mgs_protocol"]["protocol_id"]
            integrity_files = {
                suffix: Path(f"{base}_{suffix}").is_file()
                for suffix in (
                    "manifest.json",
                    "trial_summary.json",
                    "physical_trace.csv",
                    "decision_trace.csv",
                    "events.csv",
                    "gaze_input_audit.json",
                    "inventory.json",
                )
            }
            assert manifest["participant_id"] == participant
            assert manifest["outer_condition"] == condition
            assert manifest["run_purpose"] == "formal"
            assert manifest["runtime_stop_reason"] == "mgs_trial_complete"
            assert status["status"] == "complete"
            assert all(integrity_files.values())
            selected_records.append(
                {
                    "participant": participant,
                    "condition": condition,
                    "run_id": run_id,
                    "protocol": protocol,
                    "attempt": manifest["attempt_number"],
                    "status": status["status"],
                    "record_count": manifest["record_count"],
                    "required_files": integrity_files,
                }
            )
            row = {"participant": participant, "condition": condition, "run_id": run_id, "protocol": protocol}
            for target, source in SUMMARY_METRICS.items():
                value = float(summary[source])
                if target in {"E50_mm", "E90_mm"}:
                    value *= 1000.0
                row[target] = value
            whole_rows.append(row)
            traces[participant][condition] = analyze_trace(base, protocol)
            gaze = load_json(Path(f"{base}_gaze_input_audit.json"))
            decision = pd.read_csv(
                Path(f"{base}_decision_trace.csv"),
                usecols=[
                    "outer_processed_gaze_present",
                    "outer_B_fallback_used",
                    "outer_base_B_residual_target",
                    "outer_policy_selected_residual_target",
                    "outer_requested_delta_k",
                ],
                low_memory=False,
            )
            recorded_processed = decision.outer_processed_gaze_present.astype("boolean").fillna(False)
            fallback = decision.outer_B_fallback_used.astype("boolean")
            base_residual = pd.to_numeric(decision.outer_base_B_residual_target, errors="coerce")
            selected_residual = pd.to_numeric(decision.outer_policy_selected_residual_target, errors="coerce")
            executed_residual = pd.to_numeric(decision.outer_requested_delta_k, errors="coerce")
            actual_selected = fallback.eq(False) & (selected_residual < base_residual - 1e-12)
            actual_executed = actual_selected & (executed_residual < base_residual - 1e-12)
            gaze_audits.append(
                {
                    "participant": participant,
                    "condition": condition,
                    "valid_gaze_fraction": gaze["physical_input"]["valid_gaze_fraction"],
                    "longest_invalid_interval_s": gaze["physical_input"]["longest_invalid_interval_s"],
                    "invalid_sample_nonzero_policy_input_rows": gaze["physical_input"]["invalid_sample_nonzero_policy_input_rows"],
                    "recorded_processed_gaze_decisions": int(recorded_processed.sum()),
                    "actual_B_fallback_decisions": int(fallback.eq(True).sum()),
                    "actual_gaze_selected_reduction_decisions": int(actual_selected.sum()),
                    "actual_gaze_executed_reduction_decisions": int(actual_executed.sum()),
                    "actual_gaze_reduction_bouts": int((actual_selected & ~actual_selected.shift(fill_value=False)).sum()),
                    "actual_reductions_without_recorded_processed_gaze": int((actual_selected & ~recorded_processed).sum()),
                    "posthoc_reconstruction_mismatch_count": gaze["decision_input"]["recorded_vs_reconstructed_mismatches"],
                    "posthoc_reconstructed_gaze_selected_reductions": gaze["condition_a_action_path"]["gaze_selected_reduction_decisions"],
                }
            )

    whole = pd.DataFrame(whole_rows).sort_values(["participant", "condition"])
    comparisons: dict[str, Any] = {}
    for comparator in ("B", "C", "D"):
        name = f"A_minus_{comparator}"
        comparisons[name] = {}
        left = whole[whole.condition == "A"].set_index("participant")
        right = whole[whole.condition == comparator].set_index("participant")
        for metric in SUMMARY_METRICS:
            comparisons[name][metric] = paired_summary(
                left.loc[RUNS.keys(), metric].to_numpy(),
                right.loc[RUNS.keys(), metric].to_numpy(),
                EXPECTED_HIGHER[metric],
            )

    qualified_rows = []
    m_rows = []
    visual_participant = {}
    for participant in RUNS:
        visual_participant[participant] = {}
        for condition in RUNS[participant]:
            q = traces[participant][condition]["qualified_after_15s"]
            qualified_rows.append({"participant": participant, "condition": condition, **q})
            mechanical = traces[participant][condition]["mechanical_events"]
            assert len(mechanical) == 1
            m_rows.append({"participant": participant, "condition": condition, **mechanical[0]["during_minus_before"]})
            visual_participant[participant][condition] = aggregate_visual_events(traces[participant][condition]["visual_events"])

    qualified = pd.DataFrame(qualified_rows)
    mechanical = pd.DataFrame(m_rows)
    qualified_comparisons = {}
    for comparator in ("B", "C", "D"):
        qualified_comparisons[f"A_minus_{comparator}"] = {}
        left = qualified[qualified.condition == "A"].set_index("participant")
        right = qualified[qualified.condition == comparator].set_index("participant")
        for metric in ("participant_useful_force_n", "participant_positive_power_w", "robot_support_force_n", "robot_positive_power_w", "participant_support_share", "E50_mm", "E90_mm"):
            qualified_comparisons[f"A_minus_{comparator}"][metric] = paired_summary(
                left.loc[RUNS.keys(), metric].to_numpy(), right.loc[RUNS.keys(), metric].to_numpy(), expected_higher(metric)
            )

    mechanical_comparisons = {}
    for comparator in ("B", "C", "D"):
        mechanical_comparisons[f"A_minus_{comparator}"] = {}
        left = mechanical[mechanical.condition == "A"].set_index("participant")
        right = mechanical[mechanical.condition == comparator].set_index("participant")
        for metric in ("participant_useful_force_n", "participant_positive_power_w", "robot_support_force_n", "robot_positive_power_w", "participant_support_share", "E50_mm", "Q20"):
            mechanical_comparisons[f"A_minus_{comparator}"][metric] = paired_summary(
                left.loc[RUNS.keys(), metric].to_numpy(), right.loc[RUNS.keys(), metric].to_numpy(), expected_higher(metric)
            )

    gaze_did = {window: {} for window in WINDOWS}
    for window in WINDOWS:
        for metric in ("participant_useful_force_n", "participant_positive_power_w", "robot_support_force_n", "robot_positive_power_w", "participant_support_share", "E50_mm", "Q20"):
            a = np.asarray([visual_participant[p]["A"]["G_minus_S"]["windows"][window][metric] for p in RUNS], dtype=float)
            b = np.asarray([visual_participant[p]["B"]["G_minus_S"]["windows"][window][metric] for p in RUNS], dtype=float)
            gaze_did[window][metric] = paired_summary(a, b, expected_higher(metric))

    gaze_did_quality_sensitivity = {window: {} for window in WINDOWS}
    quality_aggregates: dict[str, dict[str, Any]] = {}
    for participant in RUNS:
        quality_aggregates[participant] = {}
        for condition in ("A", "B"):
            retained = [
                event
                for event in traces[participant][condition]["visual_events"]
                if event["gaze_valid_fraction_0_3s"] >= 0.80
            ]
            if any(event["event_code"] == "G" for event in retained) and any(
                event["event_code"] == "S" for event in retained
            ):
                quality_aggregates[participant][condition] = aggregate_visual_events(retained)
    for window in WINDOWS:
        for metric in ("participant_useful_force_n", "participant_positive_power_w", "robot_support_force_n", "robot_positive_power_w", "participant_support_share", "E50_mm", "Q20"):
            included = [
                participant
                for participant in RUNS
                if {"A", "B"}.issubset(quality_aggregates[participant])
            ]
            a = np.asarray(
                [quality_aggregates[p]["A"]["G_minus_S"]["windows"][window][metric] for p in included],
                dtype=float,
            )
            b = np.asarray(
                [quality_aggregates[p]["B"]["G_minus_S"]["windows"][window][metric] for p in included],
                dtype=float,
            )
            summary = paired_summary(a, b, expected_higher(metric))
            summary["participants"] = included
            gaze_did_quality_sensitivity[window][metric] = summary

    trigger_inventory = []
    for participant in RUNS:
        for condition in RUNS[participant]:
            for event in traces[participant][condition]["visual_events"]:
                trigger_inventory.append(
                    {
                        "participant": participant,
                        "condition": condition,
                        "event_code": event["event_code"],
                        "event_position": event["event_position"],
                        "protocol": event["protocol"],
                        "trigger_type": event["trigger"].get("trigger_type"),
                        "eligible": event["trigger"].get("eligible"),
                        "gaze_valid_fraction_0_3s": event["gaze_valid_fraction_0_3s"],
                        "gaze_relative_error_median_0_3s": event["gaze_relative_error_median_0_3s"],
                        "gaze_relative_error_max_0_3s": event["gaze_relative_error_max_0_3s"],
                        "gaze_selected_reduction_count_0_3s": event["gaze_selected_reduction_count_0_3s"],
                        "gaze_executed_reduction_count_0_3s": event["gaze_executed_reduction_count_0_3s"],
                        "first_gaze_selected_reduction_delay_s": event["first_gaze_selected_reduction_delay_s"],
                    }
                )
    trigger_frame = pd.DataFrame(trigger_inventory)
    gaze_manipulation_rows = []
    for participant in RUNS:
        condition_differences = []
        for condition in RUNS[participant]:
            aggregate = visual_participant[participant][condition]
            condition_differences.append(
                aggregate["G"]["gaze_relative_error_median_0_3s"]
                - aggregate["S"]["gaze_relative_error_median_0_3s"]
            )
        gaze_manipulation_rows.append(
            {
                "participant": participant,
                "mean_G_minus_S_median_relative_gaze_error": float(np.mean(condition_differences)),
                "condition_differences": condition_differences,
            }
        )
    gaze_manipulation_values = np.asarray(
        [row["mean_G_minus_S_median_relative_gaze_error"] for row in gaze_manipulation_rows],
        dtype=float,
    )
    gaze_manipulation_summary = paired_summary(
        gaze_manipulation_values,
        np.zeros_like(gaze_manipulation_values),
        True,
    )

    result = {
        "analysis_id": "V10_FORMAL_P01_P08_N8_20260828",
        "independent_unit": "participant",
        "n_participants": 8,
        "participants": list(RUNS),
        "selection_rule": "latest_complete_attempt_unless_excluded",
        "selected_records": selected_records,
        "measurement_boundary": "interaction force and work are participant-interface contribution proxies, not voluntary muscle-force or EMG ground truth",
        "whole_session_rows": whole.to_dict(orient="records"),
        "whole_session_comparisons": comparisons,
        "qualified_after_15s_rows": qualified.to_dict(orient="records"),
        "qualified_after_15s_comparisons": qualified_comparisons,
        "mechanical_event_change_rows": mechanical.to_dict(orient="records"),
        "mechanical_event_comparisons": mechanical_comparisons,
        "gaze_audits": gaze_audits,
        "visual_trigger_inventory": trigger_inventory,
        "visual_manipulation_G_minus_S": {
            "participant_rows": gaze_manipulation_rows,
            "participant_level_summary": gaze_manipulation_summary,
            "suggested_80pct_event_validity_sensitivity_count": int(
                trigger_frame.gaze_valid_fraction_0_3s.ge(0.80).sum()
            ),
            "total_event_count": int(len(trigger_frame)),
        },
        "participant_visual_event_aggregates": visual_participant,
        "gaze_difference_in_differences": gaze_did,
        "gaze_difference_in_differences_80pct_validity_sensitivity": gaze_did_quality_sensitivity,
        "protocol_note": {
            "P02": "0815 accel-onset protocol; retained under its collected condition and excluded from 0816 eligible-trigger mechanism pooling",
            "P01_P03_P04_P05_P06_P07_P08": "0816 acceleration-window protocol",
            "primary_eligible_A_B_event_count_0816": int(trigger_frame[(trigger_frame.participant != "P02") & trigger_frame.condition.isin(["A", "B"]) & trigger_frame.eligible.eq(True)].shape[0]),
        },
        "statistical_note": "All paired statistics use eight participant-level values. Exact two-sided sign-flip p has minimum attainable value 0.0078125 at N=8; parametric t intervals are descriptive uncertainty intervals.",
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS / "V10_FORMAL_P01_P08_N8_ANALYSIS_0828.json"
    csv_path = REPORTS / "V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
    trigger_path = REPORTS / "V10_FORMAL_P01_P08_N8_VISUAL_EVENTS_0828.csv"
    json_path.write_text(json.dumps(json_safe(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    whole.to_csv(csv_path, index=False, encoding="utf-8-sig")
    trigger_frame.to_csv(trigger_path, index=False, encoding="utf-8-sig")
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "visual_events_csv": str(trigger_path), "selected_records": len(selected_records), "visual_events": len(trigger_inventory)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
