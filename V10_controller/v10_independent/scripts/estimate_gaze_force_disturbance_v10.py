"""Estimate gaze-conditioned motor disturbance from fixed-control records."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data_records"
sys.path.insert(0, str(ROOT / "scripts"))

from audit_gaze_motor_causal_structure_v10 import (  # noqa: E402
    GAZE_FEATURES,
    MECHANICAL_FEATURES,
    build_trial_frame,
    new_model,
    resolve_source,
)


BOOTSTRAP_REPETITIONS = 5_000
HORIZON = "0.50s"
OUTCOME_BASES = (
    "force_norm",
    "force_motion",
    "force_correction",
    "error_norm",
    "error_motion",
    "error_normal",
)


def bootstrap_interval(values: np.ndarray, *, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def cross_fitted_mechanical_residual(
    frame: pd.DataFrame,
    *,
    target: str,
    seed: int,
) -> np.ndarray:
    groups = frame["trial_id"].to_numpy()
    x = frame[list(MECHANICAL_FEATURES)].to_numpy(dtype=np.float64)
    y = frame[target].to_numpy(dtype=np.float64)
    prediction = np.full(len(frame), np.nan, dtype=np.float64)
    splitter = GroupKFold(n_splits=5)
    for fold, (train, test) in enumerate(splitter.split(x, y, groups)):
        model = new_model(seed + fold)
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test])
    return y - prediction


def trial_effects(
    frame: pd.DataFrame,
    *,
    residual: np.ndarray,
    gaze_column: str,
) -> pd.DataFrame:
    local = frame[["trial_id", gaze_column]].copy()
    local["residual"] = residual
    local["absolute_residual"] = np.abs(residual)
    rows = []
    for trial_id, trial in local.groupby("trial_id", sort=False):
        gaze = trial[gaze_column].to_numpy(dtype=np.float64)
        signed = trial["residual"].to_numpy(dtype=np.float64)
        absolute = trial["absolute_residual"].to_numpy(dtype=np.float64)
        low, high = np.quantile(gaze, [0.25, 0.75])
        low_mask = gaze <= low
        high_mask = gaze >= high
        centered_gaze = gaze - np.mean(gaze)
        denominator = float(np.sum(centered_gaze**2))
        absolute_centered = absolute - np.mean(absolute)
        signed_centered = signed - np.mean(signed)
        rows.append(
            {
                "trial_id": str(trial_id),
                "samples": int(len(trial)),
                "gaze_low_quartile": float(low),
                "gaze_high_quartile": float(high),
                "signed_high_minus_low": float(
                    np.mean(signed[high_mask]) - np.mean(signed[low_mask])
                ),
                "absolute_high_minus_low": float(
                    np.mean(absolute[high_mask]) - np.mean(absolute[low_mask])
                ),
                "signed_slope_per_0_10": float(
                    0.10 * np.sum(centered_gaze * signed_centered) / denominator
                ),
                "absolute_slope_per_0_10": float(
                    0.10 * np.sum(centered_gaze * absolute_centered) / denominator
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_effects(effects: pd.DataFrame, *, seed: int) -> dict[str, object]:
    result: dict[str, object] = {"trials": int(len(effects))}
    for index, column in enumerate(
        (
            "signed_high_minus_low",
            "absolute_high_minus_low",
            "signed_slope_per_0_10",
            "absolute_slope_per_0_10",
        )
    ):
        values = effects[column].to_numpy(dtype=np.float64)
        result[column] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "trial_bootstrap_95_interval": bootstrap_interval(
                values,
                seed=seed + index,
            ),
            "positive_trial_fraction": float(np.mean(values > 0.0)),
        }
    return result


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    fixed_sources = source_table[
        source_table["file"].astype(str).str.lower().str.contains(
            "noadjust|noadj|nadj",
            regex=True,
        )
    ]
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    frames = []
    for number, source in enumerate(fixed_sources["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            continue
        print(f"[{number:02d}/{len(fixed_sources):02d}] {source}", flush=True)
        trial = build_trial_frame(path, f"F{number:03d}", source)
        if not trial.empty:
            frames.append(trial)
    frame = pd.concat(frames, ignore_index=True)
    report: dict[str, object] = {
        "scope": "fixed_control_gaze_conditioned_motor_disturbance",
        "registration": "docs/V10_GAZE_FORCE_DISTURBANCE_REGISTRATION.md",
        "trials": int(frame["trial_id"].nunique()),
        "samples": int(len(frame)),
        "horizon_seconds": 0.50,
        "results": {},
    }

    for outcome_index, base in enumerate(OUTCOME_BASES):
        target = f"future_{base}_change_{HORIZON}"
        print(f"Estimating {target}", flush=True)
        residual = cross_fitted_mechanical_residual(
            frame,
            target=target,
            seed=20260801 + outcome_index * 100,
        )
        aligned_effects = trial_effects(
            frame,
            residual=residual,
            gaze_column="gaze_norm_mean",
        )
        shifted_effects = trial_effects(
            frame,
            residual=residual,
            gaze_column="shifted_gaze_norm_mean",
        )
        aligned = summarize_effects(
            aligned_effects,
            seed=20261801 + outcome_index * 10,
        )
        shifted = summarize_effects(
            shifted_effects,
            seed=20262801 + outcome_index * 10,
        )
        aligned_absolute = aligned["absolute_high_minus_low"]
        shifted_absolute = shifted["absolute_high_minus_low"]
        aligned_interval = aligned_absolute["trial_bootstrap_95_interval"]
        shifted_interval = shifted_absolute["trial_bootstrap_95_interval"]
        eligible = bool(
            aligned_interval[0] > 0.0
            and aligned_absolute["mean"] > shifted_absolute["mean"]
            and aligned_absolute["positive_trial_fraction"] >= 0.60
            and shifted_interval[0] <= 0.0
        )
        report["results"][base] = {
            "target": target,
            "aligned_gaze": aligned,
            "shifted_gaze_negative_control": shifted,
            "eligible_for_zero_mean_disturbance": eligible,
        }

    primary = report["results"]["force_norm"]
    report["primary_decision"] = (
        "eligible_zero_mean_force_magnitude_disturbance"
        if primary["eligible_for_zero_mean_disturbance"]
        else "stop_without_patient_model_change"
    )
    output = ROOT / "reports" / "E0_GAZE_FORCE_DISTURBANCE_ESTIMATE.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
