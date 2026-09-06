"""Analyze P01--P08 normal-task data after removing all G/S windows."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
REPORTS = ROOT / "reports"
INDEX_PATH = REPORTS / "V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
TRACE_DIR = WORKSPACE / "data_records"
CURRENT_STATE_PATH = ROOT / "docs" / "V10_CURRENT_STATE.md"
ACTIVE_GAZE_CONTRACT_PATH = (
    ROOT / "docs" / "V10_POST_RUN_GAZE_AUDIT_AND_TASK_DEMAND_DECISION_0815.md"
)

GAZE_NORMAL_THRESHOLD = 0.35
EXCLUDE_PRE_S = 0.5
EXCLUDE_POST_S = 6.0
CONDITIONS = ("A", "B", "C", "D")

TRACE_COLUMNS = [
    "python_monotonic_time_s",
    "paper_sample_dt_s",
    "paper_timing_valid",
    "tracking_error_m",
    "tracking_within_20mm",
    "normalized_auc20_increment_s",
    "interaction_motion_positive_impulse_increment_n_s",
    "interaction_force_motion_n",
    "robot_motion_positive_impulse_increment_n_s",
    "interaction_positive_work_increment_j",
    "experiment_event_code",
    "experiment_event_position",
    "experiment_marker_visible",
    "gaze_sample_valid",
    "gaze_target_relative_error",
]

METRICS: dict[str, dict[str, Any]] = {
    "tracking_error_median_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_error_mean_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_error_p75_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_error_p90_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_error_p95_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_error_std_mm": {"domain": "position", "higher_is_better": False, "unit": "mm"},
    "tracking_within_10mm_pct": {"domain": "position", "higher_is_better": True, "unit": "%"},
    "tracking_within_15mm_pct": {"domain": "position", "higher_is_better": True, "unit": "%"},
    "tracking_within_20mm_pct": {"domain": "position", "higher_is_better": True, "unit": "%"},
    "normalized_auc20_s": {"domain": "position", "higher_is_better": False, "unit": "s"},
    "participant_useful_impulse_n_s": {"domain": "force", "higher_is_better": True, "unit": "N s"},
    "participant_useful_force_n": {"domain": "force", "higher_is_better": True, "unit": "N"},
    "participant_support_share": {"domain": "force", "higher_is_better": True, "unit": "%"},
    "robot_support_impulse_n_s": {"domain": "force", "higher_is_better": False, "unit": "N s"},
    "robot_support_force_n": {"domain": "force", "higher_is_better": False, "unit": "N"},
    "participant_positive_work_j": {"domain": "force", "higher_is_better": True, "unit": "J"},
    "participant_positive_power_w": {"domain": "force", "higher_is_better": True, "unit": "W"},
    "participant_positive_impulse_per_qualified_s_n": {"domain": "force", "higher_is_better": True, "unit": "N s/s"},
    "participant_positive_work_per_qualified_s_w": {"domain": "force", "higher_is_better": True, "unit": "J/s"},
    "participant_positive_force_median_n": {"domain": "force", "higher_is_better": True, "unit": "N"},
    "gaze_valid_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "normal_fixation_all_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "normal_fixation_valid_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "gaze_within_0p50_valid_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "gaze_within_0p75_valid_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "gaze_within_1p00_valid_time_pct": {"domain": "eye", "higher_is_better": True, "unit": "%"},
    "gaze_error_median": {"domain": "eye", "higher_is_better": False, "unit": "trajectory radius"},
    "gaze_error_p90": {"domain": "eye", "higher_is_better": False, "unit": "trajectory radius"},
}


def _as_bool(series: pd.Series) -> pd.Series:
    if str(series.dtype) == "boolean":
        return series.fillna(False)
    return series.astype("boolean").fillna(False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_gaze_threshold_contract() -> None:
    current_state = CURRENT_STATE_PATH.read_text(encoding="utf-8")
    active_contract = ACTIVE_GAZE_CONTRACT_PATH.read_text(encoding="utf-8")
    if "five-decision/0.35 processed-gaze reconstruction" not in current_state:
        raise RuntimeError("Current-state decision does not confirm the 0.35 gaze boundary")
    if "五决策/0.35" not in active_contract or "不改 A/B 模型、眼动五决策窗口或 0.35 边界" not in active_contract:
        raise RuntimeError("Active gaze contract does not confirm the unchanged 0.35 boundary")

    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from v10_candidates.gaze_processor_task_first_sac import (  # noqa: PLC0415
        DEFAULT_MILD_GAZE_THRESHOLD,
    )

    if not math.isclose(float(DEFAULT_MILD_GAZE_THRESHOLD), GAZE_NORMAL_THRESHOLD):
        raise RuntimeError("Runtime gaze threshold disagrees with analysis threshold")


def detect_visual_onsets(frame: pd.DataFrame) -> list[dict[str, Any]]:
    visible = _as_bool(frame["experiment_marker_visible"])
    rise = visible & ~visible.shift(fill_value=False)
    onsets: list[dict[str, Any]] = []
    for _, row in frame[rise].iterrows():
        code = str(row["experiment_event_code"] or "").upper()
        if code not in {"G", "S"}:
            continue
        position = pd.to_numeric(pd.Series([row["experiment_event_position"]]), errors="coerce").iloc[0]
        onsets.append(
            {
                "event_code": code,
                "event_position": int(position) if pd.notna(position) else None,
                "onset_s": float(row["python_monotonic_time_s"]),
            }
        )
    return onsets


def retained_normal_task(
    frame: pd.DataFrame,
    onsets: list[dict[str, Any]],
    excluded_event_codes: set[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    timestamps = pd.to_numeric(frame["python_monotonic_time_s"], errors="coerce").to_numpy(dtype=float)
    excluded = np.zeros(len(frame), dtype=bool)
    for event in onsets:
        if event["event_code"] not in excluded_event_codes:
            continue
        onset = float(event["onset_s"])
        excluded |= (timestamps >= onset - EXCLUDE_PRE_S) & (timestamps < onset + EXCLUDE_POST_S)
    timing_valid = _as_bool(frame["paper_timing_valid"]).to_numpy(dtype=bool)
    retained = frame.loc[(~excluded) & timing_valid].copy()
    return retained, excluded


def summarize_trace(frame: pd.DataFrame) -> dict[str, float | int]:
    dt = pd.to_numeric(frame["paper_sample_dt_s"], errors="coerce").fillna(0.0).clip(lower=0.0)
    duration = float(dt.sum())
    tracking = pd.to_numeric(frame["tracking_error_m"], errors="coerce")
    within = _as_bool(frame["tracking_within_20mm"])
    participant_impulse = float(
        pd.to_numeric(frame["interaction_motion_positive_impulse_increment_n_s"], errors="coerce")
        .fillna(0.0)
        .sum()
    )
    participant_work = float(
        pd.to_numeric(frame["interaction_positive_work_increment_j"], errors="coerce")
        .fillna(0.0)
        .sum()
    )
    robot_impulse = float(
        pd.to_numeric(frame["robot_motion_positive_impulse_increment_n_s"], errors="coerce")
        .fillna(0.0)
        .sum()
    )
    gaze_valid = _as_bool(frame["gaze_sample_valid"])
    gaze_error = pd.to_numeric(frame["gaze_target_relative_error"], errors="coerce")
    gaze_valid = gaze_valid & gaze_error.notna()
    normal_gaze = gaze_valid & gaze_error.lt(GAZE_NORMAL_THRESHOLD)
    valid_time = float(dt[gaze_valid].sum())
    normal_time = float(dt[normal_gaze].sum())
    positive_force = pd.to_numeric(frame["interaction_force_motion_n"], errors="coerce")
    positive_force = positive_force[positive_force.gt(0.0)]
    qualified = within
    qualified_duration = float(dt[qualified].sum())
    qualified_impulse = float(
        pd.to_numeric(frame["interaction_motion_positive_impulse_increment_n_s"], errors="coerce")
        .fillna(0.0)
        .where(qualified, 0.0)
        .sum()
    )
    qualified_work = float(
        pd.to_numeric(frame["interaction_positive_work_increment_j"], errors="coerce")
        .fillna(0.0)
        .where(qualified, 0.0)
        .sum()
    )

    return {
        "retained_samples": int(len(frame)),
        "retained_duration_s": duration,
        "tracking_error_median_mm": float(tracking.median() * 1000.0),
        "tracking_error_mean_mm": float(tracking.mean() * 1000.0),
        "tracking_error_p75_mm": float(tracking.quantile(0.75) * 1000.0),
        "tracking_error_p90_mm": float(tracking.quantile(0.90) * 1000.0),
        "tracking_error_p95_mm": float(tracking.quantile(0.95) * 1000.0),
        "tracking_error_std_mm": float(tracking.std(ddof=1) * 1000.0),
        "tracking_within_10mm_pct": float((tracking.lt(0.010)).mean() * 100.0),
        "tracking_within_15mm_pct": float((tracking.lt(0.015)).mean() * 100.0),
        "tracking_within_20mm_pct": float(within.mean() * 100.0),
        "normalized_auc20_s": float(
            pd.to_numeric(frame["normalized_auc20_increment_s"], errors="coerce").fillna(0.0).sum()
        ),
        "participant_useful_impulse_n_s": participant_impulse,
        "participant_useful_force_n": participant_impulse / duration,
        "participant_support_share": 100.0 * participant_impulse / (participant_impulse + robot_impulse) if participant_impulse + robot_impulse > 0 else math.nan,
        "robot_support_impulse_n_s": robot_impulse,
        "robot_support_force_n": robot_impulse / duration,
        "participant_positive_work_j": participant_work,
        "participant_positive_power_w": participant_work / duration,
        "participant_positive_impulse_per_qualified_s_n": qualified_impulse / qualified_duration if qualified_duration > 0 else math.nan,
        "participant_positive_work_per_qualified_s_w": qualified_work / qualified_duration if qualified_duration > 0 else math.nan,
        "participant_positive_force_median_n": float(positive_force.median()) if not positive_force.empty else math.nan,
        "gaze_valid_time_pct": 100.0 * valid_time / duration,
        "normal_fixation_all_time_pct": 100.0 * normal_time / duration,
        "normal_fixation_valid_time_pct": 100.0 * normal_time / valid_time if valid_time > 0 else math.nan,
        "gaze_within_0p50_valid_time_pct": 100.0 * float(dt[gaze_valid & gaze_error.lt(0.50)].sum()) / valid_time if valid_time > 0 else math.nan,
        "gaze_within_0p75_valid_time_pct": 100.0 * float(dt[gaze_valid & gaze_error.lt(0.75)].sum()) / valid_time if valid_time > 0 else math.nan,
        "gaze_within_1p00_valid_time_pct": 100.0 * float(dt[gaze_valid & gaze_error.lt(1.00)].sum()) / valid_time if valid_time > 0 else math.nan,
        "gaze_error_median": float(gaze_error[gaze_valid].median()),
        "gaze_error_p90": float(gaze_error[gaze_valid].quantile(0.90)),
    }


def exact_sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    observed = abs(float(values.mean()))
    means = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        means.append(abs(float(np.mean(values * np.asarray(signs)))))
    return float(np.mean(np.asarray(means) >= observed - 1e-12))


def paired_stats(
    scope: str, metric: str, a: np.ndarray, comparator: np.ndarray
) -> dict[str, Any]:
    higher = bool(METRICS[metric]["higher_is_better"])
    raw_delta = a - comparator
    advantage = raw_delta if higher else -raw_delta
    sd = float(np.std(raw_delta, ddof=1))
    return {
        "analysis_scope": scope,
        "metric": metric,
        "comparator": "A-vs-" + str(comparator.name),
        "higher_is_better": higher,
        "A_mean": float(np.mean(a)),
        "comparator_mean": float(np.mean(comparator)),
        "raw_mean_A_minus_comparator": float(np.mean(raw_delta)),
        "A_better_count": int(np.sum(advantage > 1e-12)),
        "A_equal_count": int(np.sum(np.abs(advantage) <= 1e-12)),
        "A_worse_count": int(np.sum(advantage < -1e-12)),
        "cohens_dz": float(np.mean(raw_delta) / sd) if sd > 0 else math.nan,
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(raw_delta),
    }


def main() -> None:
    verify_gaze_threshold_contract()
    selected = pd.read_csv(INDEX_PATH, usecols=["participant", "condition", "run_id"])
    if len(selected) != 32 or set(selected["condition"]) != set(CONDITIONS):
        raise RuntimeError("Expected the accepted 8 x 4 formal-record index")

    metric_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    source_files: list[dict[str, str]] = []
    for record in selected.itertuples(index=False):
        trace_path = TRACE_DIR / f"experiment_data_{record.run_id}_physical_trace.csv"
        frame = pd.read_csv(trace_path, usecols=TRACE_COLUMNS, low_memory=False)
        frame = frame.sort_values("python_monotonic_time_s").reset_index(drop=True)
        onsets = detect_visual_onsets(frame)
        if len(onsets) != 4:
            raise RuntimeError(f"{record.run_id}: expected four G/S marker onsets, found {len(onsets)}")
        retained_gs, excluded_gs = retained_normal_task(frame, onsets, {"G", "S"})
        retained_g, excluded_g = retained_normal_task(frame, onsets, {"G"})
        whole = frame.loc[_as_bool(frame["paper_timing_valid"])].copy()
        for scope, scoped_frame, excluded in (
            ("normal_task_excluding_G_only", retained_g, excluded_g),
            ("normal_task_excluding_GS", retained_gs, excluded_gs),
            ("whole_trial_including_GS", whole, np.zeros(len(frame), dtype=bool)),
        ):
            metric_rows.append(
                {
                    "analysis_scope": scope,
                    "participant": record.participant,
                    "condition": record.condition,
                    "run_id": record.run_id,
                    "visual_event_count": len(onsets),
                    "excluded_samples": int(excluded.sum()),
                    **summarize_trace(scoped_frame),
                }
            )
        for event in onsets:
            exclusion_rows.append(
                {
                    "participant": record.participant,
                    "condition": record.condition,
                    "run_id": record.run_id,
                    **event,
                    "excluded_from_s": event["onset_s"] - EXCLUDE_PRE_S,
                    "excluded_to_s": event["onset_s"] + EXCLUDE_POST_S,
                }
            )
        source_files.append({"path": str(trace_path), "sha256": _sha256(trace_path)})

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["analysis_scope", "participant", "condition"]
    ).reset_index(drop=True)
    exclusions = pd.DataFrame(exclusion_rows).sort_values(
        ["participant", "condition", "onset_s"]
    ).reset_index(drop=True)

    candidate_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for scope in metrics["analysis_scope"].unique():
        scoped_metrics = metrics[metrics["analysis_scope"].eq(scope)]
        for metric, specification in METRICS.items():
            pivot = scoped_metrics.pivot(index="participant", columns="condition", values=metric).loc[:, CONDITIONS]
            higher = bool(specification["higher_is_better"])
            strict = (
                pivot["A"].gt(pivot[["B", "C", "D"]].max(axis=1))
                if higher
                else pivot["A"].lt(pivot[["B", "C", "D"]].min(axis=1))
            )
            pairwise_total = 0
            for condition in ("B", "C", "D"):
                stats = paired_stats(
                    scope, metric, pivot["A"].to_numpy(dtype=float), pivot[condition]
                )
                paired_rows.append(stats)
                pairwise_total += int(stats["A_better_count"])
            candidate_rows.append(
                {
                    "analysis_scope": scope,
                    "domain": specification["domain"],
                    "metric": metric,
                    "unit": specification["unit"],
                    "higher_is_better": higher,
                    "A_strict_best_of_four_count": int(strict.sum()),
                    "A_strict_best_participants": ",".join(pivot.index[strict].tolist()),
                    "A_pairwise_wins_out_of_24": pairwise_total,
                    **{f"{condition}_mean": float(pivot[condition].mean()) for condition in CONDITIONS},
                }
            )

    candidates = pd.DataFrame(candidate_rows).sort_values(
        ["analysis_scope", "domain", "A_strict_best_of_four_count", "A_pairwise_wins_out_of_24"],
        ascending=[True, True, False, False],
    )
    paired = pd.DataFrame(paired_rows)

    metrics_path = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_METRICS_0828.csv"
    candidates_path = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_CANDIDATES_0828.csv"
    paired_path = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_PAIRED_STATS_0828.csv"
    exclusions_path = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_EXCLUSIONS_0828.csv"
    manifest_path = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_ANALYSIS_0828.json"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    paired.to_csv(paired_path, index=False, encoding="utf-8-sig")
    exclusions.to_csv(exclusions_path, index=False, encoding="utf-8-sig")
    manifest = {
        "analysis_id": "V10_FORMAL_N8_NORMAL_TASK_20260828",
        "independent_unit": "participant",
        "participants": sorted(metrics["participant"].unique().tolist()),
        "conditions": list(CONDITIONS),
        "source_index": str(INDEX_PATH),
        "exclusion": {
            "compared_scopes": {
                "normal_task_excluding_G_only": ["G"],
                "normal_task_excluding_GS": ["G", "S"],
                "whole_trial_including_GS": [],
            },
            "window_relative_to_actual_marker_onset_s": [-EXCLUDE_PRE_S, EXCLUDE_POST_S],
            "onset_detection": "rising edge of experiment_marker_visible with event code G or S",
        },
        "gaze_normal_threshold": GAZE_NORMAL_THRESHOLD,
        "gaze_threshold_authorities": [
            str(CURRENT_STATE_PATH),
            str(ACTIVE_GAZE_CONTRACT_PATH),
            str(ROOT / "src" / "v10_candidates" / "gaze_processor_task_first_sac.py"),
            str(ROOT / "src" / "v10_policy" / "real_robot_gaze_input_audit_0815.py"),
        ],
        "gaze_denominators": {
            "normal_fixation_all_time_pct": "valid normal-gaze time / all retained normal-task time",
            "normal_fixation_valid_time_pct": "valid normal-gaze time / valid retained gaze time",
        },
        "outputs": [str(metrics_path), str(candidates_path), str(paired_path), str(exclusions_path)],
        "source_files": source_files,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(candidates.to_string(index=False))
    print(json.dumps({"metrics": str(metrics_path), "candidates": str(candidates_path), "paired": str(paired_path), "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
