"""Estimate motor response to causal gaze-increment events in fixed trials."""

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
HORIZON_ROWS = 5
NEGATIVE_CONTROL_SHIFT_ROWS = 20
EVENT_ONSET_INCREMENT = 0.10312053719971924
BOOTSTRAP_REPETITIONS = 5_000


def select_events(increment: np.ndarray) -> np.ndarray:
    candidates = np.flatnonzero(increment >= EVENT_ONSET_INCREMENT)
    selected = []
    previous = -HORIZON_ROWS
    for index in candidates:
        if index - previous < HORIZON_ROWS:
            continue
        if index + HORIZON_ROWS >= len(increment):
            continue
        selected.append(int(index))
        previous = int(index)
    return np.asarray(selected, dtype=np.int64)


def event_metrics(frame: pd.DataFrame) -> dict[str, float] | None:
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

    def responses(indices: np.ndarray) -> dict[str, np.ndarray]:
        result = {}
        for name in (
            "error_motion",
            "error_normal",
            "force_norm",
            "force_motion",
            "force_correction",
        ):
            values = frame[name].to_numpy(dtype=np.float64)
            result[f"{name}_0_5s"] = values[indices + HORIZON_ROWS] - values[indices]
            result[f"{name}_0_1s"] = values[indices + 1] - values[indices]
        result["position_change_norm_0_5s"] = np.hypot(
            result["error_motion_0_5s"],
            result["error_normal_0_5s"],
        )
        return result

    event = responses(events)
    control = responses(controls)
    event_increment = increment[events]

    def slope_per_0_10(values: np.ndarray) -> float:
        centered_increment = event_increment - np.mean(event_increment)
        denominator = float(np.sum(np.square(centered_increment)))
        if denominator <= 1e-12:
            return 0.0
        centered_values = values - np.mean(values)
        return float(
            0.10
            * np.sum(centered_increment * centered_values)
            / denominator
        )

    low_increment, high_increment = np.quantile(event_increment, [0.25, 0.75])
    low_event = event_increment <= low_increment
    high_event = event_increment >= high_increment
    metrics = {
        "event_count": float(len(events)),
        "negative_control_count": float(len(controls)),
        "event_increment_mean": float(np.mean(event_increment)),
        "position_dispersion_ratio_change_0_5s": float(
            np.mean(event["position_change_norm_0_5s"])
            / max(float(np.mean(control["position_change_norm_0_5s"])), 1e-9)
            - 1.0
        ),
    }
    for name in (
        "error_motion_0_5s",
        "error_normal_0_5s",
        "force_norm_0_1s",
        "force_motion_0_1s",
        "force_correction_0_1s",
        "force_norm_0_5s",
        "force_motion_0_5s",
        "force_correction_0_5s",
    ):
        metrics[f"event_minus_shifted_{name}"] = float(
            np.mean(event[name]) - np.mean(control[name])
        )
    metrics["event_normal_positive_fraction_0_5s"] = float(
        np.mean(event["error_normal_0_5s"] > 0.0)
    )
    for name in (
        "error_motion_0_5s",
        "error_normal_0_5s",
        "position_change_norm_0_5s",
        "force_norm_0_1s",
        "force_motion_0_1s",
        "force_correction_0_1s",
    ):
        metrics[f"event_{name}_slope_per_0_10_increment"] = slope_per_0_10(
            event[name]
        )
        metrics[f"event_{name}_high_minus_low_increment"] = float(
            np.mean(event[name][high_event])
            - np.mean(event[name][low_event])
        )
    return metrics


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


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    fixed = source_table[
        source_table["file"].astype(str).str.lower().str.contains(
            "noadjust|noadj|nadj",
            regex=True,
        )
    ]
    source_index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        source_index.setdefault(path.name.lower(), []).append(path)

    rows = []
    unresolved = []
    for number, source in enumerate(fixed["file"].astype(str), start=1):
        path = resolve_source(source, source_index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(fixed):02d}] {source}", flush=True)
        frame = build_trial_frame(path, f"F{number:03d}", source)
        if frame.empty:
            continue
        metrics = event_metrics(frame)
        if metrics is not None:
            rows.append({"source": source, **metrics})
    if not rows:
        raise RuntimeError("No fixed-control trial supplied enough gaze events")

    names = [name for name in rows[0] if name != "source"]
    summaries = {
        name: bootstrap_summary(
            np.asarray([row[name] for row in rows], dtype=np.float64),
            seed=20262001 + index,
        )
        for index, name in enumerate(names)
    }
    report = {
        "scope": "fixed_control_causal_gaze_increment_event_response",
        "event_scale_evidence": "reports/E0_GAZE_EVENT_SCALE_AUDIT.json",
        "fixed_trials_requested": int(len(fixed)),
        "usable_trials": int(len(rows)),
        "unresolved_sources": unresolved,
        "event_definition": {
            "sample_interval_seconds": DT_SECONDS,
            "pre_event_baseline_seconds": HISTORY_ROWS * DT_SECONDS,
            "onset_increment_relative_error": EVENT_ONSET_INCREMENT,
            "event_refractory_seconds": HORIZON_ROWS * DT_SECONDS,
            "response_horizon_seconds": HORIZON_ROWS * DT_SECONDS,
            "negative_control": (
                "same event detector applied after shifting gaze increments "
                "2.0 s backward within each trial"
            ),
        },
        "summaries": summaries,
        "trial_results": rows,
        "causal_boundary": (
            "Event-minus-shifted contrasts reduce slow-trend confounding but "
            "do not establish a randomized causal effect."
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_EVENT_MOTOR_RESPONSE_AUDIT.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
