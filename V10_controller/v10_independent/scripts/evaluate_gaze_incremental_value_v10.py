"""Evaluate whether gaze adds prediction beyond current mechanics.

The analysis uses complete trials as cross-validation groups.  The mechanical
and multimodal models use the same rows, model class, folds, and outcomes; the
only additional inputs are causal gaze-history features.  This is a predictive
value audit, not validation of a latent attention label.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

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
HORIZONS_SECONDS = (0.25, 0.50, 1.00)
MINIMUM_GAZE_VALID_FRACTION = 0.60
BOOTSTRAP_REPETITIONS = 2000

MECHANICAL_FEATURES = (
    "motion_error_relative",
    "motion_error_rate_relative_per_s",
    "motion_error_mean_relative",
    "cursor_speed_relative_per_s",
    "target_speed_relative_per_s",
    "force_motion_n",
    "force_correction_n",
    "force_norm_n",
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
    frame = pd.read_excel(
        path,
        usecols=lambda column: column in columns,
    )
    frame = frame.reindex(columns=columns).apply(
        pd.to_numeric,
        errors="coerce",
    )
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

    time = frame["time"].to_numpy(dtype=np.float64)
    target = frame[["target_x", "target_y"]].to_numpy(dtype=np.float64)
    cursor = frame[["cursor_x", "cursor_y"]].to_numpy(dtype=np.float64)
    sensed_force = frame[["Hex_x", "Hex_y"]].to_numpy(dtype=np.float64)
    gaze = frame[["Gaze_x", "Gaze_y"]].to_numpy(dtype=np.float64)
    motion_error = np.linalg.norm(cursor - target, axis=1)

    start = time[0] + max(1.0, HISTORY_SECONDS)
    stop = time[-1] - max(HORIZONS_SECONDS)
    if stop <= start:
        return pd.DataFrame()
    sample_time = np.arange(
        start,
        stop,
        SAMPLE_INTERVAL_SECONDS,
        dtype=np.float64,
    )
    source_index = np.searchsorted(time, sample_time, side="right") - 1
    source_index = np.clip(source_index, 0, len(time) - 1)

    sampled_target = target[source_index]
    sampled_cursor = cursor[source_index]
    sampled_force = sensed_force[source_index]
    sampled_gaze = gaze[source_index]
    sampled_motion_error = motion_error[source_index] / TASK_RADIUS_UNITS

    target_delta = np.vstack(
        [np.zeros(2), np.diff(sampled_target, axis=0)]
    )
    cursor_delta = np.vstack(
        [np.zeros(2), np.diff(sampled_cursor, axis=0)]
    )
    motion_direction = safe_unit(target_delta)
    correction_direction = safe_unit(sampled_target - sampled_cursor)
    force_motion = np.sum(sampled_force * motion_direction, axis=1)
    force_correction = np.sum(
        sampled_force * correction_direction,
        axis=1,
    )

    gaze_valid = (
        np.isfinite(sampled_gaze).all(axis=1)
        & ~np.all(np.isclose(sampled_gaze, 0.0), axis=1)
    )
    gaze_offset = sampled_gaze - sampled_target
    gaze_offset[~gaze_valid] = np.nan
    gaze_error = np.linalg.norm(gaze_offset, axis=1) / TASK_RADIUS_UNITS

    history_rows = max(
        2,
        int(round(HISTORY_SECONDS / SAMPLE_INTERVAL_SECONDS)),
    )
    motion_series = pd.Series(sampled_motion_error)
    gaze_series = pd.Series(gaze_error)
    gaze_valid_series = pd.Series(gaze_valid.astype(float))
    result = pd.DataFrame(
        {
            "trial_id": trial_id,
            "time_seconds": sample_time,
            "motion_error_relative": sampled_motion_error,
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
            "force_norm_n": np.linalg.norm(sampled_force, axis=1),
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
    )
    for horizon in HORIZONS_SECONDS:
        future_error = (
            np.interp(sample_time + horizon, time, motion_error)
            / TASK_RADIUS_UNITS
        )
        label = f"{horizon:.2f}"
        result[f"future_error_{label}s"] = future_error
        result[f"future_error_change_{label}s"] = (
            future_error - sampled_motion_error
        )

    required_features = list(MECHANICAL_FEATURES) + list(GAZE_FEATURES)
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=required_features)
    result = result[
        result["gaze_valid_fraction"] >= MINIMUM_GAZE_VALID_FRACTION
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
        draws[index] = np.mean(
            rng.choice(values, size=len(values), replace=True)
        )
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
    multimodal = frame[
        list(MECHANICAL_FEATURES) + list(GAZE_FEATURES)
    ].to_numpy(dtype=np.float64)
    folds = min(5, len(np.unique(groups)))
    splitter = GroupKFold(n_splits=folds)
    mechanical_prediction = np.full(len(frame), np.nan)
    multimodal_prediction = np.full(len(frame), np.nan)

    for fold, (train_index, test_index) in enumerate(
        splitter.split(mechanical, y, groups)
    ):
        mechanical_model = new_model(seed + fold)
        multimodal_model = new_model(seed + fold)
        mechanical_model.fit(mechanical[train_index], y[train_index])
        multimodal_model.fit(multimodal[train_index], y[train_index])
        mechanical_prediction[test_index] = mechanical_model.predict(
            mechanical[test_index]
        )
        multimodal_prediction[test_index] = multimodal_model.predict(
            multimodal[test_index]
        )

    trial_rows: list[dict[str, object]] = []
    for trial_id in np.unique(groups):
        selected = groups == trial_id
        mechanical_mae = mean_absolute_error(
            y[selected],
            mechanical_prediction[selected],
        )
        multimodal_mae = mean_absolute_error(
            y[selected],
            multimodal_prediction[selected],
        )
        trial_rows.append(
            {
                "target": target_column,
                "trial_id": str(trial_id),
                "samples": int(np.sum(selected)),
                "mechanical_mae": float(mechanical_mae),
                "multimodal_mae": float(multimodal_mae),
                "mae_reduction_mechanical_minus_multimodal": float(
                    mechanical_mae - multimodal_mae
                ),
            }
        )

    paired_differences = np.asarray(
        [
            row["mae_reduction_mechanical_minus_multimodal"]
            for row in trial_rows
        ],
        dtype=np.float64,
    )
    lower, upper = bootstrap_mean_interval(
        paired_differences,
        seed=seed + 100,
    )
    mechanical_mae = mean_absolute_error(y, mechanical_prediction)
    multimodal_mae = mean_absolute_error(y, multimodal_prediction)
    result = {
        "target": target_column,
        "samples": int(len(frame)),
        "trials": int(len(np.unique(groups))),
        "model": "HistGradientBoostingRegressor",
        "grouped_cross_validation_folds": folds,
        "mechanical_mae": float(mechanical_mae),
        "multimodal_mae": float(multimodal_mae),
        "relative_mae_reduction": float(
            (mechanical_mae - multimodal_mae) / mechanical_mae
        ),
        "mechanical_rmse": float(
            np.sqrt(mean_squared_error(y, mechanical_prediction))
        ),
        "multimodal_rmse": float(
            np.sqrt(mean_squared_error(y, multimodal_prediction))
        ),
        "mean_trial_mae_reduction": float(np.mean(paired_differences)),
        "median_trial_mae_reduction": float(np.median(paired_differences)),
        "trial_bootstrap_95_interval": [lower, upper],
        "trials_favoring_multimodal_fraction": float(
            np.mean(paired_differences > 0.0)
        ),
        "interpretation": (
            "consistent_incremental_prediction"
            if lower > 0.0
            else (
                "consistent_worse_prediction"
                if upper < 0.0
                else "inconclusive_across_trials"
            )
        ),
    }
    return result, trial_rows


def main() -> None:
    source_table = pd.read_csv(
        DATA_ROOT / "gaze_noise_sources_dedup_used.csv"
    )
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    trial_frames: list[pd.DataFrame] = []
    unresolved: list[str] = []
    for row_index, source_name in enumerate(
        source_table["file"].astype(str)
    ):
        path = resolve_source(source_name, index)
        if path is None:
            unresolved.append(source_name)
            continue
        trial_frame = build_trial_frame(path, f"T{row_index + 1:03d}")
        if not trial_frame.empty:
            trial_frames.append(trial_frame)
    if len(trial_frames) < 5:
        raise RuntimeError("fewer than five usable trials")
    frame = pd.concat(trial_frames, ignore_index=True)

    results: list[dict[str, object]] = []
    trial_results: list[dict[str, object]] = []
    for horizon_index, horizon in enumerate(HORIZONS_SECONDS):
        label = f"{horizon:.2f}"
        for outcome_index, outcome in enumerate(
            ("future_error", "future_error_change")
        ):
            result, rows = evaluate_target(
                frame,
                target_column=f"{outcome}_{label}s",
                seed=4200 + horizon_index * 10 + outcome_index,
            )
            results.append(result)
            trial_results.extend(rows)

    report = {
        "scope": (
            "incremental_gaze_prediction_audit_not_attention_label_validation"
        ),
        "coordinate_contract": {
            "source": "Unity visual-task coordinates",
            "normalization": "divide position errors by 4-unit task radius",
            "metre_conversion": False,
        },
        "causal_feature_contract": (
            "Features at time t use the most recent source row at or before t "
            "and a 0.50 s backward-looking history. Outcomes occur after t."
        ),
        "comparison_contract": (
            "Mechanical and multimodal models use identical rows, grouped "
            "folds, outcomes, and model class. Multimodal adds gaze features."
        ),
        "mechanical_feature_names": list(MECHANICAL_FEATURES),
        "additional_gaze_feature_names": list(GAZE_FEATURES),
        "source_trial_count": int(len(source_table)),
        "usable_trial_count": int(frame["trial_id"].nunique()),
        "usable_sample_count": int(len(frame)),
        "unresolved_sources": unresolved,
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "history_seconds": HISTORY_SECONDS,
        "minimum_gaze_valid_fraction": MINIMUM_GAZE_VALID_FRACTION,
        "horizons_seconds": list(HORIZONS_SECONDS),
        "results": results,
        "evidence_boundary": (
            "Positive incremental prediction means gaze contains information "
            "about later cursor tracking beyond the included mechanical "
            "features. It does not prove a latent attention state, clinical "
            "benefit, or policy benefit. These older records do not contain "
            "independently measured robot contribution."
        ),
    }
    report_path = (
        ROOT / "reports" / "E0_GAZE_INCREMENTAL_PREDICTION_AUDIT.json"
    )
    trial_path = (
        ROOT / "reports" / "E0_GAZE_INCREMENTAL_PREDICTION_BY_TRIAL.csv"
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(trial_results).to_csv(
        trial_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(report_path)
    print(trial_path)


if __name__ == "__main__":
    sys.exit(main())
