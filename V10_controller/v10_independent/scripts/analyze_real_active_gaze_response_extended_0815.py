"""Extend the retained 64-record gaze audit through 3 s after event onset."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
DATA_ROOT = WORKSPACE_ROOT / "data_records"
sys.path.insert(0, str(ROOT / "scripts"))

from audit_gaze_motor_causal_structure_v10 import (  # noqa: E402
    control_stratum,
    resolve_source,
    safe_unit,
)


DT = 0.1
UNITY_UNIT_METRES = 0.02
TASK_RADIUS_UNITS = 4.0
TASK_RADIUS_MM = 80.0
GAZE_THRESHOLD = 2.3 / TASK_RADIUS_UNITS
PRE_SECONDS = 0.5
MIN_GAZE_EVENT_SECONDS = 2.0
ANALYSIS_END_SECONDS = 3.0
MIN_EVENT_SEPARATION_SECONDS = 4.0
CONTROL_EXCLUSION_SECONDS = 5.0
TARGET_SPEED_FLOOR = 0.1
MIN_VALID_FRACTION = 0.8
MIN_ACTIVE_FRACTION = 0.9
BOOTSTRAP_REPETITIONS = 5000
SEED = 20260815

WINDOWS = {
    "instant_0p0_0p5s": (0.0, 0.5),
    "early_0p5_1p0s": (0.5, 1.0),
    "primary_1p0_2p0s": (1.0, 2.0),
    "delayed_2p0_3p0s": (2.0, 3.0),
}

MEAN_METRICS = (
    "participant_task_support_n",
    "participant_opposing_force_n",
    "participant_positive_power_w",
    "participant_negative_power_w",
    "tracking_error_mm",
)
INTEGRAL_METRICS = {
    "participant_task_support_impulse_n_s": "participant_task_support_n",
    "participant_opposing_impulse_n_s": "participant_opposing_force_n",
    "participant_positive_work_j": "participant_positive_power_w",
    "participant_negative_work_j": "participant_negative_power_w",
}


def source_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in (WORKSPACE_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)
    return index


def load_trial(path: Path, source: str, trial_id: str) -> pd.DataFrame:
    wanted = (
        "time",
        "target_x",
        "target_y",
        "cursor_x",
        "cursor_y",
        "Hex_x",
        "Hex_y",
        "Gaze_x",
        "Gaze_y",
        "left_pupil_diameter",
        "right_pupil_diameter",
        "stage_id",
    )
    raw = pd.read_excel(path, usecols=lambda column: column in wanted)
    raw = raw.reindex(columns=wanted).apply(pd.to_numeric, errors="coerce")
    raw = raw.dropna(subset=list(wanted[:9])).sort_values("time")
    raw = raw.drop_duplicates("time", keep="last")
    if len(raw) < 50:
        return pd.DataFrame()

    source_time = raw["time"].to_numpy(dtype=np.float64)
    grid = np.arange(source_time[0], source_time[-1], DT)
    if len(grid) < 40:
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
    cursor_velocity_mps = np.gradient(cursor, DT, axis=0) * UNITY_UNIT_METRES
    tangent = safe_unit(target_velocity)
    force_motion = np.sum(force * tangent, axis=1)
    interaction_power = np.sum(force * cursor_velocity_mps, axis=1)
    error_mm = np.linalg.norm(cursor - target, axis=1) * (
        TASK_RADIUS_MM / TASK_RADIUS_UNITS
    )
    gaze_norm = np.linalg.norm(gaze - target, axis=1) / TASK_RADIUS_UNITS

    frame = pd.DataFrame(
        {
            "trial_id": trial_id,
            "source": source,
            "stratum": control_stratum(source),
            "time_relative_s": grid - grid[0],
            "stage_id": stage,
            "target_x": target[:, 0],
            "target_y": target[:, 1],
            "target_speed": np.linalg.norm(target_velocity, axis=1),
            "target_active": np.linalg.norm(target_velocity, axis=1)
            > TARGET_SPEED_FLOOR,
            "gaze_valid": gaze_valid,
            "gaze_norm": gaze_norm,
            "force_nonzero": np.linalg.norm(force, axis=1) > 1e-8,
            "force_norm": np.linalg.norm(force, axis=1),
            "participant_task_support_n": np.maximum(force_motion, 0.0),
            "participant_opposing_force_n": np.maximum(-force_motion, 0.0),
            "participant_positive_power_w": np.maximum(interaction_power, 0.0),
            "participant_negative_power_w": np.maximum(-interaction_power, 0.0),
            "tracking_error_mm": error_mm,
        }
    )
    return frame.replace([np.inf, -np.inf], np.nan)


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True]) + 1
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def row_slice(index: int, start_s: float, end_s: float) -> slice:
    return slice(
        index + int(round(start_s / DT)), index + int(round(end_s / DT))
    )


def analysis_quality(frame: pd.DataFrame, index: int) -> dict[str, float | bool]:
    block = frame.iloc[row_slice(index, -PRE_SECONDS, ANALYSIS_END_SECONDS)]
    return {
        "gaze_valid_fraction": float(block["gaze_valid"].mean()),
        "target_active_fraction": float(block["target_active"].mean()),
        "force_nonzero_fraction": float(block["force_nonzero"].mean()),
        "stage_constant": bool(block["stage_id"].nunique() == 1),
    }


def baseline_features(frame: pd.DataFrame, index: int) -> np.ndarray:
    base = frame.iloc[row_slice(index, -PRE_SECONDS, 0.0)]
    return np.asarray(
        [
            base["tracking_error_mm"].mean() / TASK_RADIUS_MM,
            base["force_norm"].mean(),
            base["target_speed"].mean(),
            frame["target_x"].iloc[index] / TASK_RADIUS_UNITS,
            frame["target_y"].iloc[index] / TASK_RADIUS_UNITS,
        ],
        dtype=np.float64,
    )


def candidate_events(frame: pd.DataFrame) -> list[int]:
    pre_rows = int(round(PRE_SECONDS / DT))
    gaze_rows = int(round(MIN_GAZE_EVENT_SECONDS / DT))
    analysis_rows = int(round(ANALYSIS_END_SECONDS / DT))
    high = (
        (frame["gaze_norm"].to_numpy() >= GAZE_THRESHOLD)
        & frame["gaze_valid"].to_numpy(dtype=bool)
    )
    eligible: list[int] = []
    last = -10**9
    for start, end in contiguous_runs(high):
        if end - start < gaze_rows or start < pre_rows:
            continue
        if start + analysis_rows > len(frame):
            continue
        if start - last < int(round(MIN_EVENT_SEPARATION_SECONDS / DT)):
            continue
        pre = frame.iloc[start - pre_rows : start]
        if not (
            pre["gaze_valid"].mean() >= MIN_VALID_FRACTION
            and np.all(pre["gaze_norm"] < GAZE_THRESHOLD)
        ):
            continue
        quality = analysis_quality(frame, start)
        if not (
            quality["gaze_valid_fraction"] >= MIN_VALID_FRACTION
            and quality["target_active_fraction"] >= MIN_ACTIVE_FRACTION
            and quality["stage_constant"]
        ):
            continue
        eligible.append(start)
        last = start
    return eligible


def candidate_controls(frame: pd.DataFrame, events: list[int]) -> list[int]:
    pre_rows = int(round(PRE_SECONDS / DT))
    analysis_rows = int(round(ANALYSIS_END_SECONDS / DT))
    exclusion_rows = int(round(CONTROL_EXCLUSION_SECONDS / DT))
    controls: list[int] = []
    for index in range(pre_rows, len(frame) - analysis_rows, int(round(1.0 / DT))):
        block = frame.iloc[index - pre_rows : index + analysis_rows]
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


def match_events(
    frame: pd.DataFrame, events: list[int], controls: list[int]
) -> list[tuple[int, int, float]]:
    if not events or not controls:
        return []
    available = set(controls)
    features = np.vstack([baseline_features(frame, index) for index in events + controls])
    scale = robust_scale(features)
    matches: list[tuple[int, int, float]] = []
    for event in events:
        same_stage = [
            control
            for control in available
            if frame["stage_id"].iloc[control] == frame["stage_id"].iloc[event]
        ]
        if not same_stage:
            continue
        event_features = baseline_features(frame, event)
        distances = [
            float(
                np.linalg.norm(
                    (baseline_features(frame, control) - event_features) / scale
                )
            )
            for control in same_stage
        ]
        best_offset = int(np.argmin(distances))
        best = same_stage[best_offset]
        matches.append((event, best, distances[best_offset]))
        available.remove(best)
    return matches


def baseline_adjusted_mean(
    frame: pd.DataFrame, index: int, metric: str, window: tuple[float, float]
) -> float:
    baseline = frame.iloc[row_slice(index, -PRE_SECONDS, 0.0)][metric]
    outcome = frame.iloc[row_slice(index, *window)][metric]
    return float(outcome.mean() - baseline.mean())


def baseline_adjusted_integral(
    frame: pd.DataFrame, index: int, metric: str, window: tuple[float, float]
) -> float:
    return baseline_adjusted_mean(frame, index, metric, window) * (
        window[1] - window[0]
    )


def trial_rows(frame: pd.DataFrame) -> tuple[list[dict], dict]:
    events = candidate_events(frame)
    controls = candidate_controls(frame, events)
    matches = match_events(frame, events, controls)
    rows: list[dict] = []
    for event, control, distance in matches:
        event_quality = analysis_quality(frame, event)
        control_quality = analysis_quality(frame, control)
        row: dict[str, object] = {
            "trial_id": str(frame["trial_id"].iloc[0]),
            "source": str(frame["source"].iloc[0]),
            "stratum": str(frame["stratum"].iloc[0]),
            "stage_id": int(frame["stage_id"].iloc[event]),
            "event_time_relative_s": float(frame["time_relative_s"].iloc[event]),
            "control_time_relative_s": float(frame["time_relative_s"].iloc[control]),
            "matching_distance": distance,
            "event_force_channel_usable": event_quality["force_nonzero_fraction"]
            >= MIN_VALID_FRACTION,
            "control_force_channel_usable": control_quality["force_nonzero_fraction"]
            >= MIN_VALID_FRACTION,
        }
        for window_name, window in WINDOWS.items():
            for metric in MEAN_METRICS:
                event_delta = baseline_adjusted_mean(frame, event, metric, window)
                control_delta = baseline_adjusted_mean(frame, control, metric, window)
                row[f"{window_name}__{metric}__did"] = event_delta - control_delta
            for output_metric, source_metric in INTEGRAL_METRICS.items():
                event_delta = baseline_adjusted_integral(
                    frame, event, source_metric, window
                )
                control_delta = baseline_adjusted_integral(
                    frame, control, source_metric, window
                )
                row[f"{window_name}__{output_metric}__did"] = (
                    event_delta - control_delta
                )
        rows.append(row)
    return rows, {
        "eligible_event_count": len(events),
        "normal_control_candidate_count": len(controls),
        "matched_event_count": len(matches),
    }


def bootstrap_trial_means(frame: pd.DataFrame, column: str) -> dict:
    values = frame.groupby("trial_id", sort=False)[column].mean().dropna().to_numpy(float)
    if len(values) == 0:
        return {
            "trial_count": 0,
            "event_count": 0,
            "mean": None,
            "median": None,
            "interval_95": [None, None],
        }
    rng = np.random.default_rng(SEED)
    bootstrap = np.asarray(
        [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(BOOTSTRAP_REPETITIONS)]
    )
    return {
        "trial_count": int(len(values)),
        "event_count": int(frame[column].notna().sum()),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "interval_95": [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])],
        "positive_trial_fraction": float(np.mean(values > 0.0)),
    }


def summarize(rows: list[dict], stratum: str) -> dict:
    frame = pd.DataFrame([row for row in rows if row["stratum"] == stratum])
    if frame.empty:
        return {"matched_event_count": 0, "trial_count": 0, "outcomes": {}}
    outcomes: dict[str, dict] = {}
    metrics = (*MEAN_METRICS, *INTEGRAL_METRICS.keys())
    for window_name in WINDOWS:
        for metric in metrics:
            column = f"{window_name}__{metric}__did"
            eligible = frame
            if metric.startswith("participant_"):
                eligible = frame[
                    frame["event_force_channel_usable"]
                    & frame["control_force_channel_usable"]
                ]
            outcomes[column] = bootstrap_trial_means(eligible, column)
    return {
        "matched_event_count": int(len(frame)),
        "trial_count": int(frame["trial_id"].nunique()),
        "force_usable_matched_event_count": int(
            np.sum(
                frame["event_force_channel_usable"]
                & frame["control_force_channel_usable"]
            )
        ),
        "matching_distance": {
            "median": float(frame["matching_distance"].median()),
            "q95": float(frame["matching_distance"].quantile(0.95)),
        },
        "outcomes": outcomes,
    }


def fmt(result: dict, digits: int = 3) -> str:
    if result.get("mean") is None:
        return "not available"
    low, high = result["interval_95"]
    return f"{result['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def findings_markdown(report: dict) -> str:
    fixed = report["stratum_summaries"]["fixed"]["outcomes"]
    adaptive = report["stratum_summaries"]["adaptive"]["outcomes"]
    lines = [
        "# Extended findings from the retained real-task gaze events",
        "",
        "Date: 2026-08-15",
        "",
        "## Scope and estimand",
        "",
        "This extension reuses the same 64 synchronized records and within-trial matched-event design as the registered E0 audit. It adds the immediate 0-0.5 s and delayed 2-3 s windows and reports participant-interface task-direction contribution proxies before tracking error. No real-robot run was repeated.",
        "",
        "Each estimate is a baseline-adjusted gaze-event minus matched normal-gaze difference. Confidence intervals bootstrap trial-level means; high-frequency samples are not treated as independent participants.",
        "",
        "## Fixed-impedance pilot evidence",
        "",
        "| Window | Useful task force proxy (N) | Useful impulse (N s) | Positive power (W) | Positive work (J) | Tracking error (mm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for window in WINDOWS:
        lines.append(
            "| "
            + window.replace("_", " ")
            + " | "
            + " | ".join(
                [
                    fmt(fixed[f"{window}__participant_task_support_n__did"]),
                    fmt(fixed[f"{window}__participant_task_support_impulse_n_s__did"]),
                    fmt(fixed[f"{window}__participant_positive_power_w__did"], 4),
                    fmt(fixed[f"{window}__participant_positive_work_j__did"], 4),
                    fmt(fixed[f"{window}__tracking_error_mm__did"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The fixed-impedance records support a delayed movement consequence more clearly than a consistent force-direction response. Participant contribution estimates must therefore remain reported as directional interface-force proxies, not voluntary muscle-force ground truth.",
            "",
            "## Adaptive historical stratum",
            "",
            "The adaptive/MCTS records are retained as a separate descriptive stratum because their controller behavior differs from fixed impedance. They are not pooled with the fixed condition to set the new G duration.",
            "",
            "| Window | Useful task force proxy (N) | Positive power (W) | Tracking error (mm) |",
            "|---|---:|---:|---:|",
        ]
    )
    for window in WINDOWS:
        lines.append(
            f"| {window.replace('_', ' ')} | "
            f"{fmt(adaptive[f'{window}__participant_task_support_n__did'])} | "
            f"{fmt(adaptive[f'{window}__participant_positive_power_w__did'], 4)} | "
            f"{fmt(adaptive[f'{window}__tracking_error_mm__did'])} |"
        )
    lines.extend(
        [
            "",
            "## Protocol implication",
            "",
            "The one-second G marker is an instruction pulse, not a forced eight-second gaze deviation. Its immediate influence is evaluated over 0-0.5 s, and its downstream participant/mechanical consequences are evaluated through 3 s. G and S use the same orange-red 120 px hollow square for one second and differ only in screen position. No in-trial text is displayed; the gaze instruction is given once before the trial.",
            "",
            "The retained files do not contain an independent robot-command support channel. Consequently, these 64 records cannot estimate participant share of total support or robot substitution. Those quantities remain required in the formal A/B/C/D records.",
            "",
            "## Evidence boundary",
            "",
            "These records are observational pilot evidence from a limited historical collection. They justify window selection and the removal of the eight-second forced-deviation idea; they do not establish population-level A superiority or a rehabilitation effect.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index = source_index()
    rows: list[dict] = []
    trial_summaries: list[dict] = []
    unresolved: list[str] = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            unresolved.append(source)
            continue
        frame = load_trial(path, source, f"R64-{number:02d}")
        if frame.empty:
            trial_summaries.append(
                {"source": source, "stratum": control_stratum(source), "loadable": False}
            )
            continue
        trial_rows_value, summary = trial_rows(frame)
        rows.extend(trial_rows_value)
        trial_summaries.append(
            {
                "source": source,
                "stratum": control_stratum(source),
                "loadable": True,
                "duration_seconds": float(frame["time_relative_s"].iloc[-1]),
                **summary,
            }
        )

    report = {
        "scope": "retained_64_record_gaze_response_extended_to_3s",
        "parent_registration": "docs/V10_REAL_ACTIVE_GAZE_RESPONSE_REGISTRATION.md",
        "parent_report": "reports/E0_REAL_ACTIVE_GAZE_RESPONSE_AUDIT.json",
        "project": "V10",
        "simulator_changed": False,
        "training_started": False,
        "real_robot_rerun": False,
        "source_trial_count": int(len(source_table)),
        "resolved_trial_count": int(len(source_table) - len(unresolved)),
        "unresolved_sources": unresolved,
        "contract": {
            "sample_interval_seconds": DT,
            "minimum_sustained_gaze_seconds": MIN_GAZE_EVENT_SECONDS,
            "analysis_windows_seconds": WINDOWS,
            "participant_force_interpretation": "task-direction interface-force proxy, not voluntary muscle force",
            "robot_support_available": False,
        },
        "trial_summaries": trial_summaries,
        "matched_pairs": rows,
        "stratum_summaries": {
            stratum: summarize(rows, stratum)
            for stratum in ("fixed", "adaptive", "unlabelled")
        },
        "interpretation_boundary": (
            "Within-trial matching and trial-level bootstrap support observational "
            "time-ordered associations only. The historical files do not independently "
            "measure robot support, participant share, or voluntary muscle force."
        ),
    }

    report_path = ROOT / "reports" / "E0_REAL_ACTIVE_GAZE_RESPONSE_EXTENDED_0815.json"
    pairs_path = ROOT / "reports" / "E0_REAL_ACTIVE_GAZE_RESPONSE_EXTENDED_0815_PAIRS.csv"
    findings_path = ROOT / "docs" / "V10_REAL_ACTIVE_GAZE_RESPONSE_EXTENDED_FINDINGS_0815.md"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(pairs_path, index=False)
    findings_path.write_text(findings_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "pairs": str(pairs_path),
                "findings": str(findings_path),
                "matched_events": {
                    stratum: report["stratum_summaries"][stratum]["matched_event_count"]
                    for stratum in ("fixed", "adaptive", "unlabelled")
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
