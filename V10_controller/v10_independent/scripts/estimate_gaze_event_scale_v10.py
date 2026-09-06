"""Estimate causal gaze-deviation event scales from synchronized records."""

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


PRE_EVENT_HISTORY_SECONDS = 0.50
SAMPLE_INTERVAL_SECONDS = 0.10
HISTORY_ROWS = int(round(PRE_EVENT_HISTORY_SECONDS / SAMPLE_INTERVAL_SECONDS))
BOOTSTRAP_REPETITIONS = 5_000


def bootstrap_trial_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    source_index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        source_index.setdefault(path.name.lower(), []).append(path)

    trials = []
    pooled_increment = []
    unresolved = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, source_index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(source_table):02d}] {source}", flush=True)
        frame = build_trial_frame(path, f"T{number:03d}", source)
        if frame.empty:
            continue
        gaze = frame["gaze_norm"].astype(float)
        pre_event_baseline = (
            gaze.shift(1)
            .rolling(HISTORY_ROWS, min_periods=HISTORY_ROWS)
            .median()
        )
        increment = (gaze - pre_event_baseline).dropna().to_numpy(dtype=np.float64)
        positive = increment[increment > 0.0]
        if len(positive) == 0:
            continue
        pooled_increment.append(positive)
        trials.append(
            {
                "trial_id": f"T{number:03d}",
                "source": source,
                "samples": int(len(increment)),
                "positive_samples": int(len(positive)),
                "positive_fraction": float(np.mean(increment > 0.0)),
                "positive_increment_quantiles": {
                    name: float(value)
                    for name, value in zip(
                        ("p25", "p50", "p75", "p90", "p95", "p99"),
                        np.quantile(positive, [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]),
                    )
                },
            }
        )

    if not pooled_increment:
        raise RuntimeError("No synchronized gaze increments were available")
    pooled = np.concatenate(pooled_increment)
    quantile_probabilities = (0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    quantile_names = ("p25", "p50", "p75", "p90", "p95", "p99")
    pooled_quantiles = {
        name: float(value)
        for name, value in zip(
            quantile_names,
            np.quantile(pooled, quantile_probabilities),
        )
    }
    trial_p75 = np.asarray(
        [row["positive_increment_quantiles"]["p75"] for row in trials],
        dtype=np.float64,
    )
    trial_p95 = np.asarray(
        [row["positive_increment_quantiles"]["p95"] for row in trials],
        dtype=np.float64,
    )
    report = {
        "scope": "causal_gaze_deviation_increment_scale",
        "source_trials_requested": int(len(source_table)),
        "usable_trials": int(len(trials)),
        "unresolved_sources": unresolved,
        "time_contract": {
            "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
            "pre_event_history_seconds": PRE_EVENT_HISTORY_SECONDS,
            "baseline": (
                "median of the preceding five registered samples; current "
                "sample excluded"
            ),
            "event_increment": "max(current relative gaze error - baseline, 0)",
        },
        "pooled_positive_samples": int(len(pooled)),
        "pooled_positive_increment_quantiles": pooled_quantiles,
        "trial_level_scale_summary": {
            "p75_mean": float(np.mean(trial_p75)),
            "p75_trial_bootstrap_95_interval": bootstrap_trial_mean_interval(
                trial_p75,
                seed=20260821,
            ),
            "p95_mean": float(np.mean(trial_p95)),
            "p95_trial_bootstrap_95_interval": bootstrap_trial_mean_interval(
                trial_p95,
                seed=20260822,
            ),
        },
        "proposed_mapping": {
            "onset_increment_relative_error": pooled_quantiles["p75"],
            "saturation_increment_relative_error": pooled_quantiles["p95"],
            "reason": (
                "The upper quartile identifies a substantial positive event; "
                "the 95th percentile bounds the measured healthy-record range."
            ),
        },
        "causal_boundary": (
            "Healthy-participant records define gaze-event magnitude only; "
            "they do not identify disease-related motor impairment."
        ),
        "trials": trials,
    }
    output = ROOT / "reports" / "E0_GAZE_EVENT_SCALE_AUDIT.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
