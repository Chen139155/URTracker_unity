"""Audit whether existing records support time-aligned gaze modelling."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data_records"
PROJECT_ROOT = ROOT.parent


def resolve_source(name: str, index: dict[str, list[Path]]) -> Path | None:
    basename = Path(name).name.lower()
    candidates = index.get(basename, [])
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda path: (
            "reprocess/raw" not in path.as_posix().lower(),
            len(path.parts),
        ),
    )[0]


def finite_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    valid = np.isfinite(first) & np.isfinite(second)
    if np.sum(valid) < 50:
        return None
    x = first[valid]
    y = second[valid]
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    source_table = pd.read_csv(
        DATA_ROOT / "gaze_noise_sources_dedup_used.csv"
    )
    search_root = PROJECT_ROOT / "URTracker_unity"
    index: dict[str, list[Path]] = {}
    for path in search_root.rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    trial_rows: list[dict[str, object]] = []
    lag_seconds = [0.0, 0.10, 0.25, 0.50]
    required = {
        "time",
        "target_x",
        "target_y",
        "cursor_x",
        "cursor_y",
        "Gaze_x",
        "Gaze_y",
    }
    for source_name in source_table["file"].astype(str):
        path = resolve_source(source_name, index)
        if path is None:
            trial_rows.append(
                {"source": source_name, "resolved": False}
            )
            continue
        audit_columns = required | {
            "Hex_x",
            "Hex_y",
            "state_flag",
            "congnitive_flag",
        }
        frame = pd.read_excel(
            path,
            usecols=lambda column: column in audit_columns,
        )
        missing = sorted(required - set(frame.columns))
        if missing:
            trial_rows.append(
                {
                    "source": source_name,
                    "resolved": True,
                    "path": str(path),
                    "missing_required_columns": missing,
                }
            )
            continue

        selected = frame[
            [
                "time",
                "target_x",
                "target_y",
                "cursor_x",
                "cursor_y",
                "Gaze_x",
                "Gaze_y",
            ]
        ].apply(pd.to_numeric, errors="coerce")
        valid = selected.notna().all(axis=1)
        selected = selected.loc[valid]
        if len(selected) < 2:
            continue
        time = selected["time"].to_numpy(dtype=float)
        dt = np.diff(time)
        positive_dt = dt[np.isfinite(dt) & (dt > 0.0)]
        median_dt = (
            float(np.median(positive_dt)) if positive_dt.size else np.nan
        )
        gaze_error = np.hypot(
            selected["Gaze_x"].to_numpy()
            - selected["target_x"].to_numpy(),
            selected["Gaze_y"].to_numpy()
            - selected["target_y"].to_numpy(),
        )
        motion_error = np.hypot(
            selected["cursor_x"].to_numpy()
            - selected["target_x"].to_numpy(),
            selected["cursor_y"].to_numpy()
            - selected["target_y"].to_numpy(),
        )
        gaze_xy = selected[["Gaze_x", "Gaze_y"]].to_numpy()
        repeated = (
            np.all(np.diff(gaze_xy, axis=0) == 0.0, axis=1)
            if len(gaze_xy) > 1
            else np.asarray([], dtype=bool)
        )
        correlations: dict[str, float | None] = {}
        for lag in lag_seconds:
            shift = (
                int(round(lag / median_dt))
                if np.isfinite(median_dt) and median_dt > 0.0
                else 0
            )
            if shift == 0:
                first = gaze_error
                second = motion_error
            elif shift < len(gaze_error):
                first = gaze_error[:-shift]
                second = motion_error[shift:]
            else:
                first = np.asarray([])
                second = np.asarray([])
            correlations[f"{lag:.2f}s"] = finite_correlation(first, second)

        trial_rows.append(
            {
                "source": source_name,
                "resolved": True,
                "path": str(path),
                "valid_rows": int(len(selected)),
                "median_row_interval_seconds": median_dt,
                "effective_row_rate_hz": (
                    1.0 / median_dt
                    if np.isfinite(median_dt) and median_dt > 0.0
                    else None
                ),
                "repeated_gaze_fraction": (
                    float(np.mean(repeated)) if repeated.size else None
                ),
                "has_force_columns": bool(
                    {"Hex_x", "Hex_y"}.issubset(frame.columns)
                ),
                "has_state_flag": "state_flag" in frame.columns,
                "gaze_to_future_motion_error_correlation": correlations,
            }
        )

    resolved_rows = [row for row in trial_rows if row.get("resolved")]
    median_trial_correlation_by_lag: dict[str, float | None] = {}
    for lag in lag_seconds:
        label = f"{lag:.2f}s"
        values = [
            row.get("gaze_to_future_motion_error_correlation", {}).get(label)
            for row in resolved_rows
        ]
        finite_values = [
            float(value)
            for value in values
            if value is not None and np.isfinite(value)
        ]
        median_trial_correlation_by_lag[label] = (
            float(np.median(finite_values)) if finite_values else None
        )
    report = {
        "scope": "data_capability_audit_not_attention_effect_claim",
        "source_trial_count": int(len(source_table)),
        "resolved_trial_count": int(len(resolved_rows)),
        "synchronization": {
            "shared_row_timestamp": True,
            "median_effective_row_rate_hz": float(
                np.nanmedian(
                    [
                        row.get("effective_row_rate_hz", np.nan)
                        for row in resolved_rows
                    ]
                )
            ),
            "median_repeated_gaze_fraction": float(
                np.nanmedian(
                    [
                        row.get("repeated_gaze_fraction", np.nan)
                        for row in resolved_rows
                    ]
                )
            ),
            "causal_use": (
                "At decision time t, use only samples with timestamp <= t; "
                "apply action over [t,t+dt), then construct the next result."
            ),
        },
        "independent_attention_label": {
            "available": False,
            "reason": (
                "state_flag and congnitive_flag are computed from e_c/e_m "
                "thresholds in the acquisition code, so they cannot serve as "
                "independent attention ground truth."
            ),
            "permitted_interpretation": (
                "trial-level quartiles define gaze-quality endpoints; the "
                "latent attention interpretation remains a development model "
                "until independently labelled data are collected."
            ),
        },
        "temporal_association": {
            "meaning": (
                "Correlations are descriptive checks of time alignment and "
                "do not establish causality because controller and task "
                "conditions also vary."
            ),
            "lags_seconds": lag_seconds,
            "median_trial_correlation_by_lag": (
                median_trial_correlation_by_lag
            ),
        },
        "trials": trial_rows,
    }
    output = ROOT / "reports" / "E0_SYNCHRONIZED_GAZE_DATA_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    sys.exit(main())
