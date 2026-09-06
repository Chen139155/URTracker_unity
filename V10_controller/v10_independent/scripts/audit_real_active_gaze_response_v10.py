"""Audit sustained off-target gaze during active motion in 64 real records."""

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
    control_stratum,
    resolve_source,
    safe_unit,
)


DT = 0.1
TASK_RADIUS_UNITS = 4.0
TASK_RADIUS_MM = 80.0
GAZE_THRESHOLD = 2.3 / TASK_RADIUS_UNITS
PRE_SECONDS = 0.5
EVENT_SECONDS = 2.0
MIN_EVENT_SEPARATION_SECONDS = 4.0
CONTROL_EXCLUSION_SECONDS = 5.0
TARGET_SPEED_FLOOR = 0.1
MIN_VALID_FRACTION = 0.8
MIN_ACTIVE_FRACTION = 0.9
BOOTSTRAP_REPETITIONS = 5000
SEED = 20260803

METRICS = (
    "error_norm",
    "error_motion",
    "error_normal",
    "force_norm",
    "force_motion",
    "force_correction",
)
WINDOWS = {
    "early_0p5_1p0s": (0.5, 1.0),
    "sustained_1p0_2p0s": (1.0, 2.0),
}


def source_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)
    return index


def load_trial(path: Path, source: str, trial_id: str) -> pd.DataFrame:
    wanted = (
        "time", "target_x", "target_y", "cursor_x", "cursor_y",
        "Hex_x", "Hex_y", "Gaze_x", "Gaze_y",
        "left_pupil_diameter", "right_pupil_diameter", "stage_id",
    )
    raw = pd.read_excel(path, usecols=lambda column: column in wanted)
    raw = raw.reindex(columns=wanted).apply(pd.to_numeric, errors="coerce")
    raw = raw.dropna(subset=list(wanted[:9])).sort_values("time")
    raw = raw.drop_duplicates("time", keep="last")
    if len(raw) < 50:
        return pd.DataFrame()

    source_time = raw["time"].to_numpy(dtype=np.float64)
    grid = np.arange(source_time[0], source_time[-1], DT)
    if len(grid) < 30:
        return pd.DataFrame()

    def interp(name: str) -> np.ndarray:
        return np.interp(grid, source_time, raw[name].to_numpy(dtype=np.float64))

    def pair(first: str, second: str) -> np.ndarray:
        return np.column_stack((interp(first), interp(second)))

    target = pair("target_x", "target_y")
    cursor = pair("cursor_x", "cursor_y")
    force = pair("Hex_x", "Hex_y")
    gaze = pair("Gaze_x", "Gaze_y")

    nearest = np.searchsorted(source_time, grid, side="right") - 1
    nearest = np.clip(nearest, 0, len(raw) - 1)
    left = raw["left_pupil_diameter"].fillna(0.0).to_numpy()[nearest]
    right = raw["right_pupil_diameter"].fillna(0.0).to_numpy()[nearest]
    gaze_source = raw[["Gaze_x", "Gaze_y"]].to_numpy(dtype=np.float64)[nearest]
    gaze_valid = (
        ((left > 0.0) | (right > 0.0))
        & np.isfinite(gaze_source).all(axis=1)
        & ~np.all(np.isclose(gaze_source, 0.0), axis=1)
    )
    stage = raw["stage_id"].fillna(-1).to_numpy()[nearest].astype(int)

    target_velocity = np.gradient(target, DT, axis=0)
    target_speed = np.linalg.norm(target_velocity, axis=1)
    tangent = safe_unit(target_velocity)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    correction = safe_unit(target - cursor)
    cursor_offset = cursor - target
    gaze_offset = gaze - target

    data = pd.DataFrame(
        {
            "trial_id": trial_id,
            "source": source,
            "stratum": control_stratum(source),
            "time": grid,
            "time_relative": grid - grid[0],
            "stage_id": stage,
            "target_x": target[:, 0],
            "target_y": target[:, 1],
            "target_speed": target_speed,
            "target_active": target_speed > TARGET_SPEED_FLOOR,
            "gaze_valid": gaze_valid,
            "gaze_norm": np.linalg.norm(gaze_offset, axis=1) / TASK_RADIUS_UNITS,
            "error_norm": np.linalg.norm(cursor_offset, axis=1) / TASK_RADIUS_UNITS,
            "error_motion": np.sum(cursor_offset * tangent, axis=1) / TASK_RADIUS_UNITS,
            "error_normal": np.sum(cursor_offset * normal, axis=1) / TASK_RADIUS_UNITS,
            "force_norm": np.linalg.norm(force, axis=1),
            "force_motion": np.sum(force * tangent, axis=1),
            "force_correction": np.sum(force * correction, axis=1),
            "force_nonzero": np.linalg.norm(force, axis=1) > 1e-8,
        }
    )
    return data.replace([np.inf, -np.inf], np.nan)


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True]) + 1
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def slice_rows(index: int, start_seconds: float, end_seconds: float) -> slice:
    return slice(
        index + int(round(start_seconds / DT)),
        index + int(round(end_seconds / DT)),
    )


def quality(frame: pd.DataFrame, index: int) -> dict[str, float | bool]:
    block = frame.iloc[slice_rows(index, -PRE_SECONDS, EVENT_SECONDS)]
    stage_constant = block["stage_id"].nunique() == 1
    return {
        "gaze_valid_fraction": float(block["gaze_valid"].mean()),
        "target_active_fraction": float(block["target_active"].mean()),
        "force_nonzero_fraction": float(block["force_nonzero"].mean()),
        "stage_constant": bool(stage_constant),
    }


def baseline_features(frame: pd.DataFrame, index: int) -> np.ndarray:
    base = frame.iloc[slice_rows(index, -PRE_SECONDS, 0.0)]
    return np.asarray(
        [
            base["error_norm"].mean(),
            base["force_norm"].mean(),
            base["target_speed"].mean(),
            frame["target_x"].iloc[index] / TASK_RADIUS_UNITS,
            frame["target_y"].iloc[index] / TASK_RADIUS_UNITS,
        ],
        dtype=np.float64,
    )


def candidate_events(frame: pd.DataFrame) -> list[int]:
    pre_rows = int(round(PRE_SECONDS / DT))
    event_rows = int(round(EVENT_SECONDS / DT))
    high = (
        (frame["gaze_norm"].to_numpy() >= GAZE_THRESHOLD)
        & frame["gaze_valid"].to_numpy(dtype=bool)
    )
    eligible: list[int] = []
    last = -10**9
    for start, end in contiguous_runs(high):
        if end - start < event_rows or start < pre_rows or end > len(frame):
            continue
        if start - last < int(round(MIN_EVENT_SEPARATION_SECONDS / DT)):
            continue
        pre = frame.iloc[start - pre_rows:start]
        if not (
            pre["gaze_valid"].mean() >= MIN_VALID_FRACTION
            and np.all(pre["gaze_norm"] < GAZE_THRESHOLD)
        ):
            continue
        q = quality(frame, start)
        if not (
            q["gaze_valid_fraction"] >= MIN_VALID_FRACTION
            and q["target_active_fraction"] >= MIN_ACTIVE_FRACTION
            and q["stage_constant"]
        ):
            continue
        eligible.append(start)
        last = start
    return eligible


def candidate_controls(frame: pd.DataFrame, events: list[int]) -> list[int]:
    pre_rows = int(round(PRE_SECONDS / DT))
    event_rows = int(round(EVENT_SECONDS / DT))
    exclusion_rows = int(round(CONTROL_EXCLUSION_SECONDS / DT))
    controls: list[int] = []
    for index in range(pre_rows, len(frame) - event_rows, int(round(1.0 / DT))):
        block = frame.iloc[index - pre_rows:index + event_rows]
        if not (
            block["gaze_valid"].mean() >= MIN_VALID_FRACTION
            and np.all(block["gaze_norm"] < GAZE_THRESHOLD)
            and block["target_active"].mean() >= MIN_ACTIVE_FRACTION
            and block["stage_id"].nunique() == 1
        ):
            continue
        if any(abs(index - event) < exclusion_rows for event in events):
            continue
        controls.append(index)
    return controls


def robust_scale(values: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    scale = q75 - q25
    fallback = np.std(values, axis=0)
    return np.where(scale > 1e-9, scale, np.where(fallback > 1e-9, fallback, 1.0))


def match_events(frame: pd.DataFrame, events: list[int], controls: list[int]) -> list[tuple[int, int, float]]:
    if not events or not controls:
        return []
    available = set(controls)
    all_features = np.vstack([baseline_features(frame, i) for i in events + controls])
    scale = robust_scale(all_features)
    matches = []
    for event in events:
        same_stage = [
            control for control in available
            if frame["stage_id"].iloc[control] == frame["stage_id"].iloc[event]
        ]
        if not same_stage:
            continue
        event_features = baseline_features(frame, event)
        distances = [
            float(np.linalg.norm((baseline_features(frame, control) - event_features) / scale))
            for control in same_stage
        ]
        best = same_stage[int(np.argmin(distances))]
        matches.append((event, best, float(np.min(distances))))
        available.remove(best)
    return matches


def response(frame: pd.DataFrame, index: int, metric: str, window: tuple[float, float]) -> tuple[float, float]:
    baseline = frame.iloc[slice_rows(index, -PRE_SECONDS, 0.0)][metric].to_numpy(dtype=float)
    outcome = frame.iloc[slice_rows(index, window[0], window[1])][metric].to_numpy(dtype=float)
    return float(np.mean(outcome) - np.mean(baseline)), float(np.var(outcome) - np.var(baseline))


def trial_rows(frame: pd.DataFrame) -> tuple[list[dict], dict]:
    events = candidate_events(frame)
    controls = candidate_controls(frame, events)
    matches = match_events(frame, events, controls)
    rows = []
    for event, control, distance in matches:
        event_q = quality(frame, event)
        control_q = quality(frame, control)
        row: dict[str, object] = {
            "trial_id": str(frame["trial_id"].iloc[0]),
            "source": str(frame["source"].iloc[0]),
            "stratum": str(frame["stratum"].iloc[0]),
            "stage_id": int(frame["stage_id"].iloc[event]),
            "event_time_relative_s": float(frame["time_relative"].iloc[event]),
            "control_time_relative_s": float(frame["time_relative"].iloc[control]),
            "event_duration_available_s": EVENT_SECONDS,
            "matching_distance": distance,
            "event_force_channel_usable": event_q["force_nonzero_fraction"] >= MIN_VALID_FRACTION,
            "control_force_channel_usable": control_q["force_nonzero_fraction"] >= MIN_VALID_FRACTION,
            "event_quality": event_q,
            "control_quality": control_q,
        }
        row["baseline_feature_event"] = baseline_features(frame, event).tolist()
        row["baseline_feature_control"] = baseline_features(frame, control).tolist()
        for window_name, window in WINDOWS.items():
            for metric in METRICS:
                event_delta, event_variance_delta = response(frame, event, metric, window)
                control_delta, control_variance_delta = response(frame, control, metric, window)
                row[f"{window_name}__{metric}__did"] = event_delta - control_delta
                row[f"{window_name}__{metric}__variance_did"] = event_variance_delta - control_variance_delta
        rows.append(row)
    summary = {
        "eligible_event_count": len(events),
        "normal_control_candidate_count": len(controls),
        "matched_event_count": len(matches),
    }
    return rows, summary


def bootstrap_trial_means(values: pd.DataFrame, column: str) -> dict:
    per_trial = values.groupby("trial_id", sort=False)[column].mean().dropna()
    array = per_trial.to_numpy(dtype=np.float64)
    if len(array) == 0:
        return {"trial_count": 0, "mean": None, "median": None, "interval_95": [None, None], "positive_trial_fraction": None}
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_REPETITIONS)
    for index in range(BOOTSTRAP_REPETITIONS):
        means[index] = np.mean(rng.choice(array, size=len(array), replace=True))
    return {
        "trial_count": int(len(array)),
        "event_count": int(values[column].notna().sum()),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "interval_95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "positive_trial_fraction": float(np.mean(array > 0.0)),
    }


def summarize(rows: list[dict], stratum: str) -> dict:
    frame = pd.DataFrame([row for row in rows if row["stratum"] == stratum])
    if frame.empty:
        return {"matched_event_count": 0, "trial_count": 0, "outcomes": {}}
    outcomes = {}
    for window_name in WINDOWS:
        for metric in METRICS:
            column = f"{window_name}__{metric}__did"
            eligible = frame
            if metric.startswith("force_"):
                eligible = frame[
                    frame["event_force_channel_usable"]
                    & frame["control_force_channel_usable"]
                ]
            result = bootstrap_trial_means(eligible, column)
            if metric == "error_norm" and result["mean"] is not None:
                result["mean_mm"] = result["mean"] * TASK_RADIUS_MM
                result["interval_95_mm"] = [x * TASK_RADIUS_MM for x in result["interval_95"]]
            outcomes[column] = result
    return {
        "matched_event_count": int(len(frame)),
        "trial_count": int(frame["trial_id"].nunique()),
        "force_usable_matched_event_count": int(np.sum(frame["event_force_channel_usable"] & frame["control_force_channel_usable"])),
        "matching_distance": {
            "median": float(frame["matching_distance"].median()),
            "q95": float(frame["matching_distance"].quantile(0.95)),
        },
        "outcomes": outcomes,
    }


def evidence_gates(summaries: dict[str, dict]) -> dict:
    fixed = summaries.get("fixed", {})
    adaptive = summaries.get("adaptive", {})
    gates = {}
    for window_name in WINDOWS:
        for metric in METRICS:
            key = f"{window_name}__{metric}__did"
            fixed_result = fixed.get("outcomes", {}).get(key, {})
            adaptive_result = adaptive.get("outcomes", {}).get(key, {})
            interval = fixed_result.get("interval_95", [None, None])
            fixed_mean = fixed_result.get("mean")
            adaptive_mean = adaptive_result.get("mean")
            enough = (
                fixed_result.get("trial_count", 0) >= 8
                and fixed_result.get("event_count", 0) >= 20
            )
            excludes_zero = (
                interval[0] is not None
                and (interval[0] > 0.0 or interval[1] < 0.0)
            )
            same_sign = (
                fixed_mean is not None
                and adaptive_mean is not None
                and np.sign(fixed_mean) == np.sign(adaptive_mean)
                and np.sign(fixed_mean) != 0
            )
            gates[key] = {
                "enough_fixed_evidence": bool(enough),
                "fixed_interval_excludes_zero": bool(excludes_zero),
                "adaptive_mean_same_sign": bool(same_sign),
                "supported": bool(enough and excludes_zero and same_sign),
            }
    return gates


def main() -> None:
    table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index = source_index()
    all_rows: list[dict] = []
    trial_summaries = []
    unresolved = []
    for number, source in enumerate(table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            unresolved.append(source)
            continue
        frame = load_trial(path, source, f"R64-{number:02d}")
        if frame.empty:
            trial_summaries.append({"source": source, "stratum": control_stratum(source), "loadable": False})
            continue
        rows, summary = trial_rows(frame)
        all_rows.extend(rows)
        trial_summaries.append(
            {
                "source": source,
                "stratum": control_stratum(source),
                "loadable": True,
                "duration_seconds": float(frame["time_relative"].iloc[-1]),
                **summary,
            }
        )

    summaries = {
        stratum: summarize(all_rows, stratum)
        for stratum in ("fixed", "adaptive", "unlabelled")
    }
    gates = evidence_gates(summaries)
    report = {
        "scope": "64_record_active_task_sustained_gaze_response_audit",
        "registration": "docs/V10_REAL_ACTIVE_GAZE_RESPONSE_REGISTRATION.md",
        "project": "V10",
        "simulator_changed": False,
        "training_started": False,
        "source_trial_count": int(len(table)),
        "resolved_trial_count": int(len(table) - len(unresolved)),
        "unresolved_sources": unresolved,
        "contract": {
            "sample_interval_seconds": DT,
            "gaze_threshold_task_radii": GAZE_THRESHOLD,
            "minimum_sustained_seconds": EVENT_SECONDS,
            "pre_event_normal_seconds": PRE_SECONDS,
            "target_speed_floor_unity_units_per_second": TARGET_SPEED_FLOOR,
            "minimum_gaze_valid_fraction": MIN_VALID_FRACTION,
            "minimum_target_active_fraction": MIN_ACTIVE_FRACTION,
            "force_nonzero_fraction_for_force_outcomes": MIN_VALID_FRACTION,
            "windows": WINDOWS,
        },
        "trial_summaries": trial_summaries,
        "matched_pairs": all_rows,
        "stratum_summaries": summaries,
        "evidence_gates": gates,
        "interpretation_boundary": (
            "Within-trial matching, active-target filtering, fixed-control stratification, "
            "and trial bootstrap reduce confounding but do not create randomized attention labels. "
            "Supported outcomes are observational time-ordered associations only."
        ),
    }
    output = ROOT / "reports" / "E0_REAL_ACTIVE_GAZE_RESPONSE_AUDIT.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pair_table = pd.DataFrame(all_rows)
    pair_output = ROOT / "reports" / "E0_REAL_ACTIVE_GAZE_RESPONSE_PAIRS.csv"
    pair_table.to_csv(pair_output, index=False)
    compact = {
        "output": str(output),
        "pair_output": str(pair_output),
        "stratum_summaries": summaries,
        "supported_gates": [key for key, value in gates.items() if value["supported"]],
        "trial_event_totals": {
            stratum: {
                "trials_with_events": sum(
                    row.get("matched_event_count", 0) > 0 and row.get("stratum") == stratum
                    for row in trial_summaries
                ),
                "matched_events": sum(
                    row.get("matched_event_count", 0)
                    for row in trial_summaries
                    if row.get("stratum") == stratum
                ),
            }
            for stratum in ("fixed", "adaptive", "unlabelled")
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
