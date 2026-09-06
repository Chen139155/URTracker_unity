"""Test whether aligned gaze predicts future interaction force.

Complete trials are cross-validation groups and uncertainty units. Mechanical,
aligned multimodal, and temporally shifted multimodal models use identical
rows, folds, model classes, and outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data_records"
PROJECT_ROOT = ROOT.parent
TASK_RADIUS_UNITS = 4.0
SAMPLE_INTERVAL_SECONDS = 0.10
HISTORY_SECONDS = 0.50
NEGATIVE_CONTROL_LAG_SECONDS = 2.0
HORIZONS_SECONDS = (0.25, 0.50, 1.00)
MINIMUM_GAZE_VALID_FRACTION = 0.60
BOOTSTRAP_REPETITIONS = 2_000

MECHANICAL_FEATURES = (
    "motion_error_relative",
    "motion_error_rate_relative_per_s",
    "motion_error_mean_relative",
    "cursor_speed_relative_per_s",
    "target_speed_relative_per_s",
    "force_motion_n",
    "force_motion_rate_n_per_s",
    "force_motion_mean_n",
    "force_motion_std_n",
    "force_correction_n",
    "force_correction_rate_n_per_s",
    "force_correction_mean_n",
    "force_correction_std_n",
    "force_norm_n",
    "force_norm_rate_n_per_s",
    "force_norm_mean_n",
    "force_norm_std_n",
)
GAZE_FEATURES = (
    "gaze_error_relative",
    "gaze_error_mean_relative",
    "gaze_error_std_relative",
    "gaze_error_rate_relative_per_s",
    "gaze_offset_x_relative",
    "gaze_offset_y_relative",
    "gaze_valid_fraction",
)


def resolve_source(name: str, index: dict[str, list[Path]]) -> Path | None:
    candidates = index.get(Path(name).name.lower(), [])
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda path: (
            "reprocess/raw" not in path.as_posix().lower(),
            len(path.parts),
        ),
    )[0]


def safe_unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(
        vectors,
        norms,
        out=np.zeros_like(vectors, dtype=np.float64),
        where=norms > 1e-9,
    )


def _rolling_features(
    series: pd.Series,
    *,
    prefix: str,
    history_rows: int,
) -> dict[str, pd.Series]:
    return {
        f"{prefix}_rate_n_per_s": series.diff()
        / SAMPLE_INTERVAL_SECONDS,
        f"{prefix}_mean_n": series.rolling(
            history_rows,
            min_periods=history_rows,
        ).mean(),
        f"{prefix}_std_n": series.rolling(
            history_rows,
            min_periods=history_rows,
        ).std(),
    }


def build_trial_frame(path: Path, trial_id: str) -> pd.DataFrame:
    columns = (
        "time",
        "target_x",
        "target_y",
        "cursor_x",
        "cursor_y",
        "Hex_x",
        "Hex_y",
        "Gaze_x",
        "Gaze_y",
    )
    frame = pd.read_excel(path, usecols=lambda column: column in columns)
    frame = frame.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    required = [
        "time",
        "target_x",
        "target_y",
        "cursor_x",
        "cursor_y",
        "Hex_x",
        "Hex_y",
    ]
    frame = (
        frame.dropna(subset=required)
        .sort_values("time")
        .drop_duplicates("time", keep="last")
    )
    if len(frame) < 50:
        return pd.DataFrame()

    source_time = frame["time"].to_numpy(dtype=np.float64)
    target = frame[["target_x", "target_y"]].to_numpy(dtype=np.float64)
    cursor = frame[["cursor_x", "cursor_y"]].to_numpy(dtype=np.float64)
    sensed_force = frame[["Hex_x", "Hex_y"]].to_numpy(dtype=np.float64)
    gaze = frame[["Gaze_x", "Gaze_y"]].to_numpy(dtype=np.float64)

    grid_time = np.arange(
        source_time[0],
        source_time[-1],
        SAMPLE_INTERVAL_SECONDS,
        dtype=np.float64,
    )
    source_index = np.searchsorted(source_time, grid_time, side="right") - 1
    source_index = np.clip(source_index, 0, len(source_time) - 1)
    sampled_target = target[source_index]
    sampled_cursor = cursor[source_index]
    sampled_force = sensed_force[source_index]
    sampled_gaze = gaze[source_index]

    target_delta = np.vstack([np.zeros(2), np.diff(sampled_target, axis=0)])
    cursor_delta = np.vstack([np.zeros(2), np.diff(sampled_cursor, axis=0)])
    motion_direction = safe_unit(target_delta)
    correction_direction = safe_unit(sampled_target - sampled_cursor)
    force_motion = np.sum(sampled_force * motion_direction, axis=1)
    force_correction = np.sum(sampled_force * correction_direction, axis=1)
    force_norm = np.linalg.norm(sampled_force, axis=1)
    motion_error = (
        np.linalg.norm(sampled_cursor - sampled_target, axis=1)
        / TASK_RADIUS_UNITS
    )

    gaze_valid = (
        np.isfinite(sampled_gaze).all(axis=1)
        & ~np.all(np.isclose(sampled_gaze, 0.0), axis=1)
    )
    gaze_offset = sampled_gaze - sampled_target
    gaze_offset[~gaze_valid] = np.nan
    gaze_error = np.linalg.norm(gaze_offset, axis=1) / TASK_RADIUS_UNITS

    history_rows = max(2, int(round(HISTORY_SECONDS / SAMPLE_INTERVAL_SECONDS)))
    lag_rows = int(round(NEGATIVE_CONTROL_LAG_SECONDS / SAMPLE_INTERVAL_SECONDS))
    motion_series = pd.Series(motion_error)
    force_motion_series = pd.Series(force_motion)
    force_correction_series = pd.Series(force_correction)
    force_norm_series = pd.Series(force_norm)
    gaze_series = pd.Series(gaze_error)
    gaze_valid_series = pd.Series(gaze_valid.astype(float))
    data: dict[str, object] = {
        "trial_id": trial_id,
        "time_seconds": grid_time,
        "motion_error_relative": motion_error,
        "motion_error_rate_relative_per_s": (
            motion_series.diff() / SAMPLE_INTERVAL_SECONDS
        ),
        "motion_error_mean_relative": motion_series.rolling(
            history_rows,
            min_periods=history_rows,
        ).mean(),
        "cursor_speed_relative_per_s": (
            np.linalg.norm(cursor_delta, axis=1)
            / SAMPLE_INTERVAL_SECONDS
            / TASK_RADIUS_UNITS
        ),
        "target_speed_relative_per_s": (
            np.linalg.norm(target_delta, axis=1)
            / SAMPLE_INTERVAL_SECONDS
            / TASK_RADIUS_UNITS
        ),
        "force_motion_n": force_motion,
        "force_correction_n": force_correction,
        "force_norm_n": force_norm,
        "gaze_error_relative": gaze_error,
        "gaze_error_mean_relative": gaze_series.rolling(
            history_rows,
            min_periods=1,
        ).mean(),
        "gaze_error_std_relative": gaze_series.rolling(
            history_rows,
            min_periods=2,
        ).std(),
        "gaze_error_rate_relative_per_s": (
            gaze_series.diff() / SAMPLE_INTERVAL_SECONDS
        ),
        "gaze_offset_x_relative": gaze_offset[:, 0] / TASK_RADIUS_UNITS,
        "gaze_offset_y_relative": gaze_offset[:, 1] / TASK_RADIUS_UNITS,
        "gaze_valid_fraction": gaze_valid_series.rolling(
            history_rows,
            min_periods=history_rows,
        ).mean(),
    }
    data.update(
        _rolling_features(
            force_motion_series,
            prefix="force_motion",
            history_rows=history_rows,
        )
    )
    data.update(
        _rolling_features(
            force_correction_series,
            prefix="force_correction",
            history_rows=history_rows,
        )
    )
    data.update(
        _rolling_features(
            force_norm_series,
            prefix="force_norm",
            history_rows=history_rows,
        )
    )
    result = pd.DataFrame(data)
    for feature in GAZE_FEATURES:
        result[f"lagged_{feature}"] = result[feature].shift(lag_rows)

    for horizon in HORIZONS_SECONDS:
        label = f"{horizon:.2f}"
        future_time = grid_time + horizon
        future_motion = np.interp(future_time, grid_time, force_motion)
        future_correction = np.interp(
            future_time,
            grid_time,
            force_correction,
        )
        future_norm = np.interp(future_time, grid_time, force_norm)
        for name, future, current in (
            ("force_motion", future_motion, force_motion),
            ("force_correction", future_correction, force_correction),
            ("force_norm", future_norm, force_norm),
        ):
            result[f"future_{name}_{label}s"] = future
            result[f"future_{name}_change_{label}s"] = future - current

    latest_outcome_time = grid_time + max(HORIZONS_SECONDS)
    result = result[latest_outcome_time <= grid_time[-1]]
    required_features = (
        list(MECHANICAL_FEATURES)
        + list(GAZE_FEATURES)
        + [f"lagged_{feature}" for feature in GAZE_FEATURES]
    )
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=required_features)
    result = result[
        (result["gaze_valid_fraction"] >= MINIMUM_GAZE_VALID_FRACTION)
        & (
            result["lagged_gaze_valid_fraction"]
            >= MINIMUM_GAZE_VALID_FRACTION
        )
    ]
    return result.reset_index(drop=True)


def new_model(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.10,
        random_state=seed,
    )


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, size=len(values), replace=True))
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return float(lower), float(upper)


def evaluate_target(
    frame: pd.DataFrame,
    *,
    target_column: str,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    groups = frame["trial_id"].to_numpy()
    y = frame[target_column].to_numpy(dtype=np.float64)
    mechanical = frame[list(MECHANICAL_FEATURES)].to_numpy(dtype=np.float64)
    aligned = frame[
        list(MECHANICAL_FEATURES) + list(GAZE_FEATURES)
    ].to_numpy(dtype=np.float64)
    shifted = frame[
        list(MECHANICAL_FEATURES)
        + [f"lagged_{feature}" for feature in GAZE_FEATURES]
    ].to_numpy(dtype=np.float64)
    splitter = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    predictions = {
        name: np.full(len(frame), np.nan)
        for name in ("mechanical", "aligned", "shifted")
    }

    for fold, (train_index, test_index) in enumerate(
        splitter.split(mechanical, y, groups)
    ):
        for model_index, (name, features) in enumerate(
            (
                ("mechanical", mechanical),
                ("aligned", aligned),
                ("shifted", shifted),
            )
        ):
            model = new_model(seed + fold * 10 + model_index)
            model.fit(features[train_index], y[train_index])
            predictions[name][test_index] = model.predict(features[test_index])

    trial_rows: list[dict[str, object]] = []
    for trial_id in np.unique(groups):
        selected = groups == trial_id
        maes = {
            name: mean_absolute_error(y[selected], values[selected])
            for name, values in predictions.items()
        }
        trial_rows.append(
            {
                "target": target_column,
                "trial_id": str(trial_id),
                "samples": int(np.sum(selected)),
                "mechanical_mae": float(maes["mechanical"]),
                "aligned_multimodal_mae": float(maes["aligned"]),
                "shifted_multimodal_mae": float(maes["shifted"]),
                "mae_reduction_mechanical_minus_aligned": float(
                    maes["mechanical"] - maes["aligned"]
                ),
                "mae_reduction_shifted_minus_aligned": float(
                    maes["shifted"] - maes["aligned"]
                ),
            }
        )

    mechanical_reduction = np.asarray(
        [row["mae_reduction_mechanical_minus_aligned"] for row in trial_rows],
        dtype=np.float64,
    )
    shifted_reduction = np.asarray(
        [row["mae_reduction_shifted_minus_aligned"] for row in trial_rows],
        dtype=np.float64,
    )
    mechanical_interval = bootstrap_mean_interval(
        mechanical_reduction,
        seed=seed + 100,
    )
    shifted_interval = bootstrap_mean_interval(
        shifted_reduction,
        seed=seed + 200,
    )
    aligned_supported = (
        mechanical_interval[0] > 0.0 and shifted_interval[0] > 0.0
    )
    aligned_worse = mechanical_interval[1] < 0.0
    result = {
        "target": target_column,
        "samples": int(len(frame)),
        "trials": int(len(np.unique(groups))),
        "model": "HistGradientBoostingRegressor",
        "grouped_cross_validation_folds": min(5, len(np.unique(groups))),
        "mechanical_mae": float(mean_absolute_error(y, predictions["mechanical"])),
        "aligned_multimodal_mae": float(
            mean_absolute_error(y, predictions["aligned"])
        ),
        "shifted_multimodal_mae": float(
            mean_absolute_error(y, predictions["shifted"])
        ),
        "mechanical_rmse": float(
            np.sqrt(mean_squared_error(y, predictions["mechanical"]))
        ),
        "aligned_multimodal_rmse": float(
            np.sqrt(mean_squared_error(y, predictions["aligned"]))
        ),
        "shifted_multimodal_rmse": float(
            np.sqrt(mean_squared_error(y, predictions["shifted"]))
        ),
        "mean_trial_mae_reduction_mechanical_minus_aligned": float(
            np.mean(mechanical_reduction)
        ),
        "trial_bootstrap_95_interval_mechanical_minus_aligned": list(
            mechanical_interval
        ),
        "trials_favoring_aligned_over_mechanical_fraction": float(
            np.mean(mechanical_reduction > 0.0)
        ),
        "mean_trial_mae_reduction_shifted_minus_aligned": float(
            np.mean(shifted_reduction)
        ),
        "trial_bootstrap_95_interval_shifted_minus_aligned": list(
            shifted_interval
        ),
        "trials_favoring_aligned_over_shifted_fraction": float(
            np.mean(shifted_reduction > 0.0)
        ),
        "interpretation": (
            "supported_aligned_incremental_prediction"
            if aligned_supported
            else (
                "aligned_prediction_worse_than_mechanical"
                if aligned_worse
                else "inconclusive_aligned_incremental_prediction"
            )
        ),
    }
    return result, trial_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_GAZE_FORCE_INCREMENTAL_VALUE_AUDIT.json",
    )
    parser.add_argument(
        "--trial-output",
        type=Path,
        default=ROOT / "reports" / "E0_GAZE_FORCE_INCREMENTAL_VALUE_BY_TRIAL.csv",
    )
    args = parser.parse_args()

    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    source_index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        source_index.setdefault(path.name.lower(), []).append(path)

    frames: list[pd.DataFrame] = []
    unresolved: list[str] = []
    for row_index, source_name in enumerate(source_table["file"].astype(str)):
        path = resolve_source(source_name, source_index)
        if path is None:
            unresolved.append(source_name)
            continue
        trial_frame = build_trial_frame(path, f"T{row_index + 1:03d}")
        if not trial_frame.empty:
            frames.append(trial_frame)
    if len(frames) < 5:
        raise RuntimeError("fewer than five usable trials")
    frame = pd.concat(frames, ignore_index=True)

    results: list[dict[str, object]] = []
    trial_rows: list[dict[str, object]] = []
    for horizon_index, horizon in enumerate(HORIZONS_SECONDS):
        label = f"{horizon:.2f}"
        for outcome_index, component in enumerate(
            ("force_motion", "force_correction", "force_norm")
        ):
            for change_index, suffix in enumerate(("", "_change")):
                target = f"future_{component}{suffix}_{label}s"
                result, rows = evaluate_target(
                    frame,
                    target_column=target,
                    seed=(
                        5200
                        + horizon_index * 100
                        + outcome_index * 10
                        + change_index
                    ),
                )
                results.append(result)
                trial_rows.extend(rows)

    primary_targets = (
        "future_force_motion_change_0.50s",
        "future_force_correction_change_0.50s",
    )
    result_by_target = {item["target"]: item for item in results}
    primary_supported = all(
        result_by_target[target]["interpretation"]
        == "supported_aligned_incremental_prediction"
        for target in primary_targets
    )
    report = {
        "scope": "gaze_prediction_of_future_measured_interaction_force_not_attention_or_policy_validation",
        "registration": "docs/V10_GAZE_FORCE_INCREMENTAL_VALUE_REGISTRATION.md",
        "coordinate_contract": {
            "motion_and_correction_force": (
                "measured interaction force projected onto target-motion and "
                "cursor-to-target correction directions"
            ),
            "gaze_and_motion_error_normalization": (
                "divide Unity position errors by 4-unit task radius"
            ),
            "force_unit": "N",
        },
        "causal_feature_contract": (
            "Features at t use source rows at or before t and a 0.50 s "
            "backward history; outcomes occur after t."
        ),
        "negative_control_contract": (
            "The shifted model replaces aligned gaze features with gaze "
            "features from 2.0 s earlier in the same trial."
        ),
        "comparison_contract": (
            "All three models use identical rows, grouped folds, outcomes, "
            "model class, and hyperparameters."
        ),
        "source_trial_count": int(len(source_table)),
        "usable_trial_count": int(frame["trial_id"].nunique()),
        "usable_sample_count": int(len(frame)),
        "unresolved_sources": unresolved,
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "history_seconds": HISTORY_SECONDS,
        "negative_control_lag_seconds": NEGATIVE_CONTROL_LAG_SECONDS,
        "horizons_seconds": list(HORIZONS_SECONDS),
        "mechanical_feature_names": list(MECHANICAL_FEATURES),
        "additional_gaze_feature_names": list(GAZE_FEATURES),
        "primary_targets": list(primary_targets),
        "results": results,
        "registered_decision": (
            "register_mechanically_matched_predictive_state_experiment"
            if primary_supported
            else "move_gaze_to_monitoring_and_continue_mechanical_control"
        ),
        "evidence_boundary": (
            "A positive result would show predictive information about future "
            "measured interaction force beyond the included histories. It "
            "would not identify attention, voluntary effort, clinical "
            "engagement, or a mechanical policy benefit."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.trial_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(trial_rows).to_csv(
        args.trial_output,
        index=False,
        encoding="utf-8-sig",
    )
    print(args.output)
    print(args.trial_output)


if __name__ == "__main__":
    main()
