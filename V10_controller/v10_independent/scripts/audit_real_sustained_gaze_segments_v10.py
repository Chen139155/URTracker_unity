"""Describe sustained gaze-deviation intervals in V9 and 64 real trials."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data_records"
sys.path.insert(0, str(ROOT / "scripts"))

from audit_gaze_motor_causal_structure_v10 import (  # noqa: E402
    build_trial_frame,
    control_stratum,
    resolve_source,
)


GAZE_THRESHOLD_UNITS = 2.3
TASK_RADIUS_UNITS = 4.0
GAZE_THRESHOLD_RELATIVE = GAZE_THRESHOLD_UNITS / TASK_RADIUS_UNITS
MINIMUM_SEGMENT_SECONDS = 2.0
SUSTAINED_OFFSET_SECONDS = 0.5
DT_SECONDS = 0.1
METRICS = (
    "error_norm",
    "error_motion",
    "error_normal",
    "force_norm",
    "force_motion",
    "force_correction",
)


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True]) + 1
    minimum_rows = int(round(MINIMUM_SEGMENT_SECONDS / DT_SECONDS))
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start >= minimum_rows
    ]


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "q25": None, "q75": None, "minimum": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _trial_summary(
    frame: pd.DataFrame,
    *,
    source: str,
    stratum: str,
    high_mask: np.ndarray,
    stage: np.ndarray | None = None,
) -> dict:
    segments = _segments(high_mask)
    sustained = np.zeros(len(frame), dtype=bool)
    segment_rows = []
    offset_rows = int(round(SUSTAINED_OFFSET_SECONDS / DT_SECONDS))
    for start, end in segments:
        sustained[min(start + offset_rows, end):end] = True
        row = {
            "start_time": float(frame["time"].iloc[start]),
            "duration_seconds": float((end - start) * DT_SECONDS),
            "sustained_duration_seconds": float(
                max(0, end - start - offset_rows) * DT_SECONDS
            ),
            "mean_gaze_error_relative": float(
                frame["gaze_norm"].iloc[start:end].mean()
            ),
            "maximum_gaze_error_relative": float(
                frame["gaze_norm"].iloc[start:end].max()
            ),
        }
        if stage is not None:
            values, counts = np.unique(stage[start:end], return_counts=True)
            row["dominant_stage_id"] = int(values[np.argmax(counts)])
        segment_rows.append(row)

    normal = ~high_mask
    comparisons = {}
    if np.any(sustained) and np.sum(normal) >= 20:
        for metric in METRICS:
            high = frame.loc[sustained, metric].to_numpy(dtype=np.float64)
            low = frame.loc[normal, metric].to_numpy(dtype=np.float64)
            comparisons[metric] = {
                "normal_mean": float(np.mean(low)),
                "sustained_mean": float(np.mean(high)),
                "sustained_minus_normal_mean": float(np.mean(high) - np.mean(low)),
                "normal_variance": float(np.var(low)),
                "sustained_variance": float(np.var(high)),
                "variance_ratio": (
                    float(np.var(high) / np.var(low))
                    if np.var(low) > 1e-12
                    else None
                ),
            }
    return {
        "source": source,
        "stratum": stratum,
        "rows_at_10hz": int(len(frame)),
        "segment_count": len(segments),
        "total_segment_duration_seconds": float(
            sum((end - start) * DT_SECONDS for start, end in segments)
        ),
        "longest_segment_seconds": float(
            max((end - start) * DT_SECONDS for start, end in segments)
            if segments
            else 0.0
        ),
        "sustained_sample_seconds": float(np.sum(sustained) * DT_SECONDS),
        "segments": segment_rows,
        "within_trial_descriptive_comparison": comparisons,
    }


def _aggregate(trials: list[dict]) -> dict:
    eligible = [
        trial
        for trial in trials
        if trial["within_trial_descriptive_comparison"]
    ]
    metrics = {}
    for metric in METRICS:
        differences = [
            trial["within_trial_descriptive_comparison"][metric][
                "sustained_minus_normal_mean"
            ]
            for trial in eligible
        ]
        ratios = [
            trial["within_trial_descriptive_comparison"][metric]["variance_ratio"]
            for trial in eligible
            if trial["within_trial_descriptive_comparison"][metric]["variance_ratio"]
            is not None
        ]
        metrics[metric] = {
            "trial_mean_difference": _distribution(differences),
            "positive_mean_difference_trial_fraction": (
                float(np.mean(np.asarray(differences) > 0.0)) if differences else None
            ),
            "trial_variance_ratio": _distribution(ratios),
            "variance_increase_trial_fraction": (
                float(np.mean(np.asarray(ratios) > 1.0)) if ratios else None
            ),
        }
    return {
        "trial_count": len(trials),
        "trials_with_sustained_segments": int(
            sum(trial["segment_count"] > 0 for trial in trials)
        ),
        "total_segment_count": int(sum(trial["segment_count"] for trial in trials)),
        "total_segment_duration_seconds": float(
            sum(trial["total_segment_duration_seconds"] for trial in trials)
        ),
        "longest_segment_seconds": float(
            max((trial["longest_segment_seconds"] for trial in trials), default=0.0)
        ),
        "eligible_within_trial_comparison_count": len(eligible),
        "metrics": metrics,
    }


def _source_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)
    return index


def _v9_trials() -> list[dict]:
    rows = []
    for number, path in enumerate(sorted((PROJECT_ROOT / "v9_test_data").glob("experiment_data_*.xlsx")), start=1):
        frame = build_trial_frame(path, f"V9-{number}", path.name)
        raw = pd.read_excel(path, usecols=["time", "e_c", "stage_id"])
        raw = raw.apply(pd.to_numeric, errors="coerce").dropna(subset=["time", "e_c"])
        source_time = raw["time"].to_numpy(dtype=np.float64)
        ec = np.interp(frame["time"], source_time, raw["e_c"])
        nearest = np.searchsorted(source_time, frame["time"], side="right") - 1
        nearest = np.clip(nearest, 0, len(raw) - 1)
        stage = raw["stage_id"].to_numpy(dtype=np.float64)[nearest]
        rows.append(
            _trial_summary(
                frame,
                source=path.name,
                stratum="v9_last_four_real_runs",
                high_mask=ec >= GAZE_THRESHOLD_UNITS,
                stage=stage,
            )
        )
    return rows


def _sixty_four_trials() -> list[dict]:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index = _source_index()
    rows = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            rows.append(
                {
                    "source": source,
                    "stratum": control_stratum(source),
                    "resolved": False,
                    "segment_count": 0,
                    "total_segment_duration_seconds": 0.0,
                    "longest_segment_seconds": 0.0,
                    "within_trial_descriptive_comparison": {},
                }
            )
            continue
        frame = build_trial_frame(path, f"R64-{number}", source)
        row = _trial_summary(
            frame,
            source=source,
            stratum=control_stratum(source),
            high_mask=(
                frame["gaze_norm"].to_numpy(dtype=np.float64)
                >= GAZE_THRESHOLD_RELATIVE
            ),
        )
        row["resolved"] = True
        rows.append(row)
    return rows


def main() -> None:
    v9 = _v9_trials()
    sixty_four = _sixty_four_trials()
    fixed = [trial for trial in sixty_four if trial["stratum"] == "fixed"]
    report = {
        "scope": "real_record_sustained_gaze_deviation_descriptive_audit",
        "project": "V10",
        "simulator_used": False,
        "training_started": False,
        "threshold_contract": {
            "gaze_distance_unity_units": GAZE_THRESHOLD_UNITS,
            "relative_to_four_unit_task_radius": GAZE_THRESHOLD_RELATIVE,
            "source": "V9 acquisition threshold tau_cog=2.3",
            "minimum_contiguous_duration_seconds": MINIMUM_SEGMENT_SECONDS,
            "sustained_statistics_start_after_seconds": SUSTAINED_OFFSET_SECONDS,
        },
        "metric_units": {
            "error_norm_error_motion_error_normal": "fraction_of_4_unit_task_radius",
            "force_norm_force_motion_force_correction": "N from planar Hex_x/Hex_y",
        },
        "v9_last_four": {
            "aggregate": _aggregate(v9),
            "trials": v9,
        },
        "sixty_four_synchronized_records": {
            "aggregate_all": _aggregate(sixty_four),
            "aggregate_fixed_control": _aggregate(fixed),
            "trials": sixty_four,
        },
        "interpretation_boundary": (
            "These are within-record descriptive contrasts. Sustained gaze "
            "segments were not randomized, and controller/task stage may differ "
            "between high- and low-gaze samples. The audit establishes presence "
            "and candidate distributional patterns, not a causal attention effect."
        ),
    }
    output = ROOT / "reports" / "E0_REAL_SUSTAINED_GAZE_SEGMENT_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compact = {
        "output": str(output),
        "v9": report["v9_last_four"]["aggregate"],
        "records_64_all": report["sixty_four_synchronized_records"]["aggregate_all"],
        "records_64_fixed": report["sixty_four_synchronized_records"]["aggregate_fixed_control"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
