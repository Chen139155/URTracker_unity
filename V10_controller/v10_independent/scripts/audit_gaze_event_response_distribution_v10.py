"""Audit the time course and dose-response of measured gaze-event motor effects.

This is a real-record analysis only.  It does not modify the simulator, reward,
or policy.  Complete fixed-control trials are the uncertainty units.
"""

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
    resolve_source,
)


DT_SECONDS = 0.10
HISTORY_ROWS = 5
MAX_HORIZON_ROWS = 10
PRIMARY_HORIZON_ROWS = 5
NEGATIVE_CONTROL_SHIFT_ROWS = 20
EVENT_ONSET_INCREMENT = 0.10312053719971924
BOOTSTRAP_REPETITIONS = 5_000
HORIZON_ROWS = tuple(range(1, MAX_HORIZON_ROWS + 1))


def select_events(increment: np.ndarray) -> np.ndarray:
    """Select non-overlapping event onsets with a complete response horizon."""
    candidates = np.flatnonzero(increment >= EVENT_ONSET_INCREMENT)
    selected: list[int] = []
    previous = -MAX_HORIZON_ROWS
    for index in candidates:
        if index - previous < MAX_HORIZON_ROWS:
            continue
        if index + MAX_HORIZON_ROWS >= len(increment):
            continue
        selected.append(int(index))
        previous = int(index)
    return np.asarray(selected, dtype=np.int64)


def vector_dispersion(x: np.ndarray, y: np.ndarray) -> float:
    """Root mean squared distance from the two-dimensional sample mean."""
    vectors = np.column_stack((x, y))
    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(np.square(centered), axis=1))))


def slope_per_0_10(increment: np.ndarray, values: np.ndarray) -> float:
    centered_increment = increment - np.mean(increment)
    denominator = float(np.sum(np.square(centered_increment)))
    if denominator <= 1e-12:
        return 0.0
    centered_values = values - np.mean(values)
    return float(
        0.10 * np.sum(centered_increment * centered_values) / denominator
    )


def responses(
    frame: pd.DataFrame,
    indices: np.ndarray,
    horizon_rows: int,
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for name in (
        "error_motion",
        "error_normal",
        "force_norm",
        "force_motion",
        "force_correction",
    ):
        values = frame[name].to_numpy(dtype=np.float64)
        result[name] = values[indices + horizon_rows] - values[indices]
    result["error_change_norm"] = np.hypot(
        result["error_motion"], result["error_normal"]
    )
    return result


def trial_metrics(frame: pd.DataFrame) -> tuple[dict[str, float], dict[str, object]] | None:
    gaze = frame["gaze_norm"].to_numpy(dtype=np.float64)
    baseline = (
        pd.Series(gaze)
        .shift(1)
        .rolling(HISTORY_ROWS, min_periods=HISTORY_ROWS)
        .median()
        .to_numpy(dtype=np.float64)
    )
    increment = np.maximum(gaze - baseline, 0.0)
    increment[~np.isfinite(increment)] = 0.0
    shifted_increment = np.zeros_like(increment)
    shifted_increment[NEGATIVE_CONTROL_SHIFT_ROWS:] = increment[
        :-NEGATIVE_CONTROL_SHIFT_ROWS
    ]

    events = select_events(increment)
    controls = select_events(shifted_increment)
    if len(events) < 3 or len(controls) < 3:
        return None

    metrics: dict[str, float] = {
        "event_count": float(len(events)),
        "negative_control_count": float(len(controls)),
        "event_increment_mean": float(np.mean(increment[events])),
    }
    distributions: dict[str, object] = {
        "event_increment": increment[events].tolist(),
    }

    for horizon_rows in HORIZON_ROWS:
        label = f"{horizon_rows * DT_SECONDS:.1f}s"
        event = responses(frame, events, horizon_rows)
        control = responses(frame, controls, horizon_rows)
        for name in (
            "error_motion",
            "error_normal",
            "error_change_norm",
            "force_norm",
            "force_motion",
            "force_correction",
        ):
            metrics[f"event_minus_control_{name}_{label}"] = float(
                np.mean(event[name]) - np.mean(control[name])
            )
        metrics[f"event_minus_control_vector_dispersion_{label}"] = float(
            vector_dispersion(event["error_motion"], event["error_normal"])
            - vector_dispersion(control["error_motion"], control["error_normal"])
        )
        if horizon_rows == PRIMARY_HORIZON_ROWS:
            event_increment = increment[events]
            low, high = np.quantile(event_increment, [0.25, 0.75])
            low_mask = event_increment <= low
            high_mask = event_increment >= high
            for name in (
                "error_motion",
                "error_normal",
                "error_change_norm",
                "force_norm",
                "force_motion",
                "force_correction",
            ):
                metrics[f"dose_slope_{name}_{label}_per_0.10"] = slope_per_0_10(
                    event_increment, event[name]
                )
                metrics[f"dose_high_minus_low_{name}_{label}"] = float(
                    np.mean(event[name][high_mask])
                    - np.mean(event[name][low_mask])
                )
            metrics[f"event_normal_positive_fraction_{label}"] = float(
                np.mean(event["error_normal"] > 0.0)
            )
            distributions.update(
                {
                    "event_error_motion_0.5s": event["error_motion"].tolist(),
                    "event_error_normal_0.5s": event["error_normal"].tolist(),
                    "event_error_change_norm_0.5s": event[
                        "error_change_norm"
                    ].tolist(),
                    "control_error_change_norm_0.5s": control[
                        "error_change_norm"
                    ].tolist(),
                }
            )
    return metrics, distributions


def bootstrap_summary(values: np.ndarray, *, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "trial_bootstrap_95_interval": [
            float(value) for value in np.quantile(draws, [0.025, 0.975])
        ],
        "positive_trial_fraction": float(np.mean(values > 0.0)),
        "trials": int(len(values)),
    }


def pooled_quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    names = ("p05", "p25", "p50", "p75", "p95")
    return {
        name: float(value)
        for name, value in zip(names, np.quantile(array, [0.05, 0.25, 0.5, 0.75, 0.95]))
    }


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    fixed = source_table[
        source_table["file"].astype(str).str.lower().str.contains(
            "noadjust|noadj|nadj", regex=True
        )
    ]
    source_index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        source_index.setdefault(path.name.lower(), []).append(path)

    rows: list[dict[str, object]] = []
    event_distributions: list[dict[str, object]] = []
    unresolved: list[str] = []
    for number, source in enumerate(fixed["file"].astype(str), start=1):
        path = resolve_source(source, source_index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(fixed):02d}] {source}", flush=True)
        frame = build_trial_frame(path, f"F{number:03d}", source)
        if frame.empty:
            continue
        result = trial_metrics(frame)
        if result is None:
            continue
        metrics, distributions = result
        rows.append({"source": source, **metrics})
        event_distributions.append({"source": source, **distributions})
    if not rows:
        raise RuntimeError("No fixed-control trial supplied enough gaze events")

    metric_names = [name for name in rows[0] if name != "source"]
    summaries = {
        name: bootstrap_summary(
            np.asarray([float(row[name]) for row in rows], dtype=np.float64),
            seed=20263001 + index,
        )
        for index, name in enumerate(metric_names)
    }

    pooled: dict[str, list[float]] = {
        "event_increment": [],
        "event_error_motion_0.5s": [],
        "event_error_normal_0.5s": [],
        "event_error_change_norm_0.5s": [],
        "control_error_change_norm_0.5s": [],
    }
    for trial in event_distributions:
        for name in pooled:
            pooled[name].extend(trial[name])

    dispersion = summaries["event_minus_control_vector_dispersion_0.5s"]
    response_norm = summaries["event_minus_control_error_change_norm_0.5s"]
    dose_slope = summaries["dose_slope_error_change_norm_0.5s_per_0.10"]
    dose_quartiles = summaries["dose_high_minus_low_error_change_norm_0.5s"]
    normal_signed = summaries["event_minus_control_error_normal_0.5s"]

    dispersion_pass = dispersion["trial_bootstrap_95_interval"][0] > 0.0
    response_norm_pass = response_norm["trial_bootstrap_95_interval"][0] > 0.0
    slope_pass = (
        dose_slope["trial_bootstrap_95_interval"][0] > 0.0
        and dose_slope["positive_trial_fraction"] >= 0.60
    )
    quartile_pass = (
        dose_quartiles["trial_bootstrap_95_interval"][0] > 0.0
        and dose_quartiles["positive_trial_fraction"] >= 0.60
    )
    normal_bias_not_required = (
        normal_signed["trial_bootstrap_95_interval"][0] <= 0.0
        <= normal_signed["trial_bootstrap_95_interval"][1]
    )
    gates = {
        "event_vector_dispersion_exceeds_shifted_control": dispersion_pass,
        "event_change_norm_exceeds_shifted_control": response_norm_pass,
        "positive_increment_dose_response": slope_pass or quartile_pass,
        "no_fixed_task_normal_bias_required": normal_bias_not_required,
    }
    eligible = bool(all(gates.values()))

    report = {
        "scope": "fixed_control_gaze_event_response_timecourse_and_distribution",
        "registration": "docs/V10_GAZE_EVENT_RESPONSE_DISTRIBUTION_REGISTRATION.md",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "simulator_changed": False,
        "training_started": False,
        "fixed_trials_requested": int(len(fixed)),
        "usable_trials": int(len(rows)),
        "unresolved_sources": unresolved,
        "event_contract": {
            "sample_interval_seconds": DT_SECONDS,
            "pre_event_baseline_seconds": HISTORY_ROWS * DT_SECONDS,
            "onset_increment_relative_error": EVENT_ONSET_INCREMENT,
            "refractory_seconds": MAX_HORIZON_ROWS * DT_SECONDS,
            "response_horizons_seconds": [
                rows * DT_SECONDS for rows in HORIZON_ROWS
            ],
            "primary_horizon_seconds": PRIMARY_HORIZON_ROWS * DT_SECONDS,
            "negative_control_shift_seconds": (
                NEGATIVE_CONTROL_SHIFT_ROWS * DT_SECONDS
            ),
        },
        "summaries": summaries,
        "pooled_event_quantiles_descriptive_only": {
            name: pooled_quantiles(values) for name, values in pooled.items()
        },
        "gates": gates,
        "eligible_for_new_zero_mean_patient_motor_disturbance": eligible,
        "decision": (
            "eligible_for_component_design_audit"
            if eligible
            else "retain_existing_delay_and_stop_without_new_disturbance"
        ),
        "trial_results": rows,
        "causal_boundary": (
            "Fixed-control time ordering and a shifted within-trial negative "
            "control reduce confounding but do not establish a randomized "
            "clinical attention effect."
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_EVENT_RESPONSE_DISTRIBUTION_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output, flush=True)
    print(json.dumps({"gates": gates, "eligible": eligible}, indent=2), flush=True)


if __name__ == "__main__":
    main()

