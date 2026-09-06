"""Scan participant-level gaze behavior for strict A dominance across B/C/D."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"D:\RL")
SOURCE = (
    ROOT
    / "v10_independent"
    / "reports"
    / "V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
)
OUTPUT = (
    ROOT
    / "v10_independent"
    / "reports"
    / "V10_FORMAL_P01_P08_N8_GAZE_BEHAVIOR_CANDIDATE_SCAN_0828.json"
)
TRACE_DIR = ROOT / "data_records"
PARTICIPANTS = [f"P{i:02d}" for i in range(1, 9)]
CONDITIONS = ["A", "B", "C", "D"]
PIXELS_PER_UNITY_UNIT = 100.0


def valid_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1"})


def summarize_event(frame: pd.DataFrame, code: str, position: int) -> dict[str, float]:
    if code == "G":
        marker_phase = "event_G_peripheral_marker"
        post_phase = "event_G_free_return_observation"
    else:
        marker_phase = "event_S_concentric_sham_marker"
        post_phase = "event_S_post_marker_observation"

    event = frame.loc[
        frame.experiment_event_code.eq(code)
        & pd.to_numeric(frame.experiment_event_position, errors="coerce").eq(position)
    ].copy()
    marker = event.loc[event.experiment_phase.eq(marker_phase)].copy()
    post = event.loc[event.experiment_phase.eq(post_phase)].copy()
    marker = marker.loc[valid_mask(marker.gaze_sample_valid)]
    post = post.loc[valid_mask(post.gaze_sample_valid)]
    marker["distance_px"] = (
        pd.to_numeric(marker.gaze_target_error_norm_unity, errors="coerce")
        * PIXELS_PER_UNITY_UNIT
    )
    post["distance_px"] = (
        pd.to_numeric(post.gaze_target_error_norm_unity, errors="coerce")
        * PIXELS_PER_UNITY_UNIT
    )
    marker = marker.dropna(subset=["distance_px", "python_monotonic_time_s"])
    post = post.dropna(subset=["distance_px", "python_monotonic_time_s"])
    if marker.empty or post.empty:
        return {}

    marker_values = marker.distance_px.to_numpy(float)
    post_time = pd.to_numeric(post.python_monotonic_time_s, errors="coerce").to_numpy(float)
    post_values = post.distance_px.to_numpy(float)
    post_elapsed = post_time - np.nanmin(post_time)
    result = {
        "marker_median_px": float(np.nanmedian(marker_values)),
        "marker_mean_px": float(np.nanmean(marker_values)),
        "marker_p90_px": float(np.nanpercentile(marker_values, 90)),
    }
    for window in (0.5, 1.0, 2.0, 3.0):
        selected = post_values[post_elapsed < window]
        if selected.size:
            suffix = str(window).replace(".", "p")
            result[f"post_{suffix}s_median_px"] = float(np.nanmedian(selected))
            result[f"post_{suffix}s_mean_px"] = float(np.nanmean(selected))
            result[f"marker_to_post_{suffix}s_drop_px"] = float(
                result["marker_median_px"] - np.nanmedian(selected)
            )
    selected = np.isfinite(post_elapsed) & np.isfinite(post_values) & (post_elapsed < 3.0)
    if selected.sum() >= 2:
        x = post_elapsed[selected]
        y = post_values[selected]
        result["post_3s_slope_px_s"] = float(np.polyfit(x, y, 1)[0])
        order = np.argsort(x)
        result["post_3s_auc_px_s"] = float(np.trapezoid(y[order], x[order]))
    return result


def trial_metrics(run_id: str) -> dict[str, float]:
    trace = pd.read_csv(
        TRACE_DIR / f"experiment_data_{run_id}_physical_trace.csv",
        usecols=[
            "python_monotonic_time_s",
            "experiment_phase",
            "experiment_event_code",
            "experiment_event_position",
            "gaze_sample_valid",
            "gaze_target_error_norm_unity",
        ],
        low_memory=False,
    )
    summaries: dict[str, list[dict[str, float]]] = {"G": [], "S": []}
    for code in ("G", "S"):
        positions = sorted(
            pd.to_numeric(
                trace.loc[trace.experiment_event_code.eq(code), "experiment_event_position"],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .unique()
        )
        if len(positions) != 2:
            raise ValueError(f"expected two recorded {code} positions in {run_id}")
        for position in positions:
            summary = summarize_event(trace, code, position)
            if summary:
                summaries[code].append(summary)

    result: dict[str, float] = {}
    for code in ("G", "S"):
        keys = sorted(set().union(*(item.keys() for item in summaries[code])))
        for key in keys:
            values = [item[key] for item in summaries[code] if key in item]
            if values:
                result[f"{code}_{key}"] = float(np.mean(values))
    common = sorted(
        set(key.removeprefix("G_") for key in result if key.startswith("G_"))
        & set(key.removeprefix("S_") for key in result if key.startswith("S_"))
    )
    for key in common:
        result[f"G_minus_S_{key}"] = result[f"G_{key}"] - result[f"S_{key}"]
    return result


def exact_sign_flip_p(differences: np.ndarray) -> float:
    observed = abs(float(np.mean(differences)))
    permuted = []
    for signs in itertools.product((-1.0, 1.0), repeat=differences.size):
        permuted.append(abs(float(np.mean(differences * np.asarray(signs)))))
    return float(np.mean(np.asarray(permuted) >= observed - 1e-12))


def main() -> None:
    source = pd.read_csv(SOURCE).sort_values(["participant", "condition"])
    rows = []
    for trial in source.itertuples(index=False):
        rows.append(
            {
                "participant": trial.participant,
                "condition": trial.condition,
                "run_id": trial.run_id,
                **trial_metrics(str(trial.run_id)),
            }
        )
    frame = pd.DataFrame(rows)
    candidates = []
    metrics = [
        column
        for column in frame.columns
        if column not in {"participant", "condition", "run_id"}
        and frame[column].notna().all()
    ]
    for metric in metrics:
        high = 0
        low = 0
        left = frame.loc[frame.condition.eq("A")].set_index("participant")
        p_values = {}
        for participant in PARTICIPANTS:
            a = float(left.loc[participant, metric])
            others = frame.loc[
                frame.participant.eq(participant) & frame.condition.ne("A"), metric
            ].to_numpy(float)
            high += int(a > float(np.max(others)))
            low += int(a < float(np.min(others)))
        for comparator in CONDITIONS[1:]:
            right = frame.loc[frame.condition.eq(comparator)].set_index("participant")
            differences = (
                left.loc[PARTICIPANTS, metric].to_numpy(float)
                - right.loc[PARTICIPANTS, metric].to_numpy(float)
            )
            p_values[f"A_minus_{comparator}_mean"] = float(np.mean(differences))
            p_values[f"A_minus_{comparator}_exact_p"] = exact_sign_flip_p(differences)
        candidates.append(
            {
                "metric": metric,
                "A_strict_highest_count": high,
                "A_strict_lowest_count": low,
                "means": {
                    condition: float(
                        frame.loc[frame.condition.eq(condition), metric].mean()
                    )
                    for condition in CONDITIONS
                },
                **p_values,
            }
        )
    candidates.sort(
        key=lambda item: max(
            item["A_strict_highest_count"], item["A_strict_lowest_count"]
        ),
        reverse=True,
    )
    output = {
        "rows": frame.to_dict(orient="records"),
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    OUTPUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        pd.DataFrame(candidates)[
            [
                "metric",
                "A_strict_highest_count",
                "A_strict_lowest_count",
                "A_minus_B_exact_p",
                "A_minus_C_exact_p",
                "A_minus_D_exact_p",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
