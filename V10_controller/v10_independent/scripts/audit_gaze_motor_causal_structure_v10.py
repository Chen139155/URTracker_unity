"""Audit task-relative gaze-to-motor temporal relationships in real records."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data_records"
TASK_RADIUS_UNITS = 4.0
DT_SECONDS = 0.10
HISTORY_SECONDS = 0.50
SHIFT_SECONDS = 2.0
HORIZONS_SECONDS = (0.25, 0.50, 1.00)
BOOTSTRAP_REPETITIONS = 2_000

MECHANICAL_FEATURES = (
    "error_motion",
    "error_normal",
    "error_norm",
    "error_motion_rate",
    "error_normal_rate",
    "error_norm_rate",
    "error_motion_mean",
    "error_normal_mean",
    "error_norm_mean",
    "force_motion",
    "force_correction",
    "force_norm",
    "force_motion_rate",
    "force_correction_rate",
    "force_norm_rate",
    "force_motion_mean",
    "force_correction_mean",
    "force_norm_mean",
    "force_motion_std",
    "force_correction_std",
    "force_norm_std",
)

GAZE_FEATURES = (
    "gaze_motion",
    "gaze_normal",
    "gaze_norm",
    "gaze_motion_rate",
    "gaze_normal_rate",
    "gaze_norm_rate",
    "gaze_motion_mean",
    "gaze_normal_mean",
    "gaze_norm_mean",
    "gaze_motion_std",
    "gaze_normal_std",
    "gaze_norm_std",
    "gaze_valid_fraction",
)

OUTCOME_BASES = (
    "error_motion",
    "error_normal",
    "error_norm",
    "force_motion",
    "force_correction",
    "force_norm",
)


def safe_unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(
        vectors,
        norms,
        out=np.zeros_like(vectors, dtype=np.float64),
        where=norms > 1e-9,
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


def control_stratum(name: str) -> str:
    lower = Path(name).name.lower()
    if "noadjust" in lower or "noadj" in lower or "nadj" in lower:
        return "fixed"
    if "mcts" in lower or "mct" in lower:
        return "adaptive"
    return "unlabelled"


def rolling_features(
    series: pd.Series,
    *,
    prefix: str,
    rows: int,
) -> dict[str, pd.Series]:
    return {
        f"{prefix}_rate": series.diff() / DT_SECONDS,
        f"{prefix}_mean": series.rolling(rows, min_periods=rows).mean(),
        f"{prefix}_std": series.rolling(rows, min_periods=rows).std(),
    }


def build_trial_frame(path: Path, trial_id: str, source_name: str) -> pd.DataFrame:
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
    required = columns[:8]
    frame = (
        frame.dropna(subset=list(required))
        .sort_values("time")
        .drop_duplicates("time", keep="last")
    )
    if len(frame) < 50:
        return pd.DataFrame()

    source_time = frame["time"].to_numpy(dtype=np.float64)
    grid_time = np.arange(source_time[0], source_time[-1], DT_SECONDS)
    if len(grid_time) < 30:
        return pd.DataFrame()

    def interp_pair(first: str, second: str) -> np.ndarray:
        return np.column_stack(
            [
                np.interp(grid_time, source_time, frame[first].to_numpy()),
                np.interp(grid_time, source_time, frame[second].to_numpy()),
            ]
        )

    target = interp_pair("target_x", "target_y")
    cursor = interp_pair("cursor_x", "cursor_y")
    force = interp_pair("Hex_x", "Hex_y")

    source_gaze = frame[["Gaze_x", "Gaze_y"]].to_numpy(dtype=np.float64)
    source_gaze_valid = np.isfinite(source_gaze).all(axis=1) & ~np.all(
        np.isclose(source_gaze, 0.0), axis=1
    )
    valid_times = source_time[source_gaze_valid]
    valid_gaze = source_gaze[source_gaze_valid]
    if len(valid_times) < 20:
        return pd.DataFrame()
    gaze = np.column_stack(
        [
            np.interp(grid_time, valid_times, valid_gaze[:, 0]),
            np.interp(grid_time, valid_times, valid_gaze[:, 1]),
        ]
    )
    nearest = np.searchsorted(source_time, grid_time, side="right") - 1
    nearest = np.clip(nearest, 0, len(source_time) - 1)
    gaze_valid = source_gaze_valid[nearest]

    target_delta = np.gradient(target, DT_SECONDS, axis=0)
    tangent = safe_unit(target_delta)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    correction = safe_unit(target - cursor)

    cursor_offset = cursor - target
    gaze_offset = gaze - target
    gaze_offset[~gaze_valid] = np.nan

    values: dict[str, np.ndarray] = {
        "error_motion": np.sum(cursor_offset * tangent, axis=1)
        / TASK_RADIUS_UNITS,
        "error_normal": np.sum(cursor_offset * normal, axis=1)
        / TASK_RADIUS_UNITS,
        "error_norm": np.linalg.norm(cursor_offset, axis=1)
        / TASK_RADIUS_UNITS,
        "force_motion": np.sum(force * tangent, axis=1),
        "force_correction": np.sum(force * correction, axis=1),
        "force_norm": np.linalg.norm(force, axis=1),
        "gaze_motion": np.sum(gaze_offset * tangent, axis=1)
        / TASK_RADIUS_UNITS,
        "gaze_normal": np.sum(gaze_offset * normal, axis=1)
        / TASK_RADIUS_UNITS,
        "gaze_norm": np.linalg.norm(gaze_offset, axis=1)
        / TASK_RADIUS_UNITS,
    }

    history_rows = int(round(HISTORY_SECONDS / DT_SECONDS))
    shift_rows = int(round(SHIFT_SECONDS / DT_SECONDS))
    data: dict[str, object] = {
        "trial_id": trial_id,
        "source": source_name,
        "stratum": control_stratum(source_name),
        "time": grid_time,
        "gaze_valid_fraction": pd.Series(gaze_valid.astype(float)).rolling(
            history_rows,
            min_periods=history_rows,
        ).mean(),
    }
    data.update(values)
    for name, array in values.items():
        data.update(
            rolling_features(
                pd.Series(array),
                prefix=name,
                rows=history_rows,
            )
        )

    result = pd.DataFrame(data)
    for name in GAZE_FEATURES:
        result[f"shifted_{name}"] = result[name].shift(shift_rows)

    for horizon in HORIZONS_SECONDS:
        label = f"{horizon:.2f}s"
        future_time = grid_time + horizon
        for name in OUTCOME_BASES:
            current = values[name]
            future = np.interp(future_time, grid_time, current)
            result[f"future_{name}_{label}"] = future
            result[f"future_{name}_change_{label}"] = future - current

    latest = grid_time + max(HORIZONS_SECONDS)
    result = result[latest <= grid_time[-1]]
    required_features = list(MECHANICAL_FEATURES) + list(GAZE_FEATURES) + [
        f"shifted_{name}" for name in GAZE_FEATURES
    ]
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=required_features)
    result = result[
        (result["gaze_valid_fraction"] >= 0.60)
        & (result["shifted_gaze_valid_fraction"] >= 0.60)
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


def bootstrap_interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        means[index] = np.mean(rng.choice(values, len(values), replace=True))
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def evaluate(
    frame: pd.DataFrame,
    *,
    target: str,
    seed: int,
) -> dict[str, object]:
    groups = frame["trial_id"].to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 5:
        return {"target": target, "status": "insufficient_trials"}

    feature_sets = {
        "mechanical": list(MECHANICAL_FEATURES),
        "aligned": list(MECHANICAL_FEATURES) + list(GAZE_FEATURES),
        "shifted": list(MECHANICAL_FEATURES)
        + [f"shifted_{name}" for name in GAZE_FEATURES],
    }
    y = frame[target].to_numpy(dtype=np.float64)
    predictions = {
        name: np.full(len(frame), np.nan, dtype=np.float64)
        for name in feature_sets
    }
    splitter = GroupKFold(n_splits=min(5, len(unique_groups)))
    mechanical = frame[list(MECHANICAL_FEATURES)].to_numpy(dtype=np.float64)
    for fold, (train, test) in enumerate(splitter.split(mechanical, y, groups)):
        for model_index, (name, columns) in enumerate(feature_sets.items()):
            model = new_model(seed + fold * 10 + model_index)
            x = frame[columns].to_numpy(dtype=np.float64)
            model.fit(x[train], y[train])
            predictions[name][test] = model.predict(x[test])

    trial_rows = []
    for trial_id in unique_groups:
        mask = groups == trial_id
        maes = {
            name: mean_absolute_error(y[mask], prediction[mask])
            for name, prediction in predictions.items()
        }
        trial_rows.append(
            {
                "trial_id": str(trial_id),
                **maes,
                "mechanical_minus_aligned": maes["mechanical"]
                - maes["aligned"],
                "shifted_minus_aligned": maes["shifted"] - maes["aligned"],
            }
        )
    trial_frame = pd.DataFrame(trial_rows)
    mech = trial_frame["mechanical_minus_aligned"].to_numpy()
    shifted = trial_frame["shifted_minus_aligned"].to_numpy()
    mech_ci = bootstrap_interval(mech, seed + 1001)
    shifted_ci = bootstrap_interval(shifted, seed + 2001)
    supported = mech_ci[0] > 0.0 and shifted_ci[0] > 0.0
    return {
        "target": target,
        "samples": int(len(frame)),
        "trials": int(len(unique_groups)),
        "mechanical_mae": float(mean_absolute_error(y, predictions["mechanical"])),
        "aligned_mae": float(mean_absolute_error(y, predictions["aligned"])),
        "shifted_mae": float(mean_absolute_error(y, predictions["shifted"])),
        "mean_trial_mechanical_minus_aligned": float(np.mean(mech)),
        "mechanical_minus_aligned_95_interval": mech_ci,
        "mean_trial_shifted_minus_aligned": float(np.mean(shifted)),
        "shifted_minus_aligned_95_interval": shifted_ci,
        "supported": bool(supported),
    }


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    frames = []
    unresolved = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(source_table):02d}] {source}", flush=True)
        trial = build_trial_frame(path, f"T{number:03d}", source)
        if not trial.empty:
            frames.append(trial)
    if not frames:
        raise RuntimeError("No usable synchronized trials were found.")
    combined = pd.concat(frames, ignore_index=True)

    targets = [
        f"future_{base}_change_{horizon:.2f}s"
        for base in OUTCOME_BASES
        for horizon in HORIZONS_SECONDS
    ]
    analyses = {}
    for stratum in ("all", "fixed", "adaptive"):
        subset = combined if stratum == "all" else combined[combined["stratum"] == stratum]
        if subset["trial_id"].nunique() < 5:
            analyses[stratum] = {"status": "insufficient_trials"}
            continue
        print(
            f"Evaluating {stratum}: {subset['trial_id'].nunique()} trials, "
            f"{len(subset)} samples",
            flush=True,
        )
        analyses[stratum] = [
            evaluate(subset, target=target, seed=20260801 + index)
            for index, target in enumerate(targets)
        ]

    report = {
        "scope": "task_relative_gaze_to_future_motor_structure",
        "registration": "docs/V10_GAZE_MOTOR_CAUSAL_STRUCTURE_REGISTRATION.md",
        "source_trials": int(len(source_table)),
        "usable_trials": int(combined["trial_id"].nunique()),
        "usable_samples": int(len(combined)),
        "stratum_trial_counts": {
            stratum: int(combined.loc[combined["stratum"] == stratum, "trial_id"].nunique())
            for stratum in ("fixed", "adaptive", "unlabelled")
        },
        "unresolved_sources": unresolved,
        "task_frame": {
            "position": "signed tangent, signed normal, radial magnitude",
            "force": "motion direction, cursor-to-target correction direction, magnitude",
            "gaze": "signed tangent, signed normal, radial magnitude",
        },
        "analyses": analyses,
        "simulator_change_authorized": False,
    }
    output = ROOT / "reports" / "E0_GAZE_MOTOR_CAUSAL_STRUCTURE_AUDIT.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
