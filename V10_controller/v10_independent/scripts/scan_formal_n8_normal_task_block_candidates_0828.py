"""Scan fixed-block, participant-level absolute metrics after excluding G only."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
REPORTS = ROOT / "reports"
INDEX = REPORTS / "V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
TRACE_DIR = WORKSPACE / "data_records"
OUT = REPORTS / "V10_FORMAL_N8_NORMAL_TASK_BLOCK_CANDIDATES_0828.csv"
PARTICIPANTS = [f"P{i:02d}" for i in range(1, 9)]
CONDITIONS = ["A", "B", "C", "D"]
G_THRESH = 0.35
PRE = 0.5
POST = 6.0

COLUMNS = [
    "python_monotonic_time_s",
    "paper_sample_dt_s",
    "paper_timing_valid",
    "tracking_error_m",
    "tracking_within_20mm",
    "interaction_motion_positive_impulse_increment_n_s",
    "interaction_force_motion_n",
    "robot_motion_positive_impulse_increment_n_s",
    "experiment_event_code",
    "experiment_event_position",
    "experiment_marker_visible",
    "gaze_sample_valid",
    "gaze_target_relative_error",
]


def bools(series: pd.Series) -> pd.Series:
    return series.astype("boolean").fillna(False)


def onsets(frame: pd.DataFrame) -> list[float]:
    visible = bools(frame["experiment_marker_visible"])
    rise = visible & ~visible.shift(fill_value=False)
    return [
        float(row.python_monotonic_time_s)
        for row in frame.loc[rise].itertuples()
        if str(row.experiment_event_code or "").upper() == "G"
    ]


def retain(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("python_monotonic_time_s").reset_index(drop=True).copy()
    frame["trial_time_s"] = frame.python_monotonic_time_s - frame.python_monotonic_time_s.iloc[0]
    excluded = np.zeros(len(frame), dtype=bool)
    for onset in onsets(frame):
        excluded |= (frame.trial_time_s.to_numpy() >= onset - frame.python_monotonic_time_s.iloc[0] - PRE) & (
            frame.trial_time_s.to_numpy() < onset - frame.python_monotonic_time_s.iloc[0] + POST
        )
    frame = frame.loc[(~excluded) & bools(frame.paper_timing_valid)].copy()
    frame["dt"] = pd.to_numeric(frame.paper_sample_dt_s, errors="coerce").fillna(0.0).clip(lower=0.0)
    return frame


def block_metric(frame: pd.DataFrame, start: float, end: float) -> dict[str, float] | None:
    block = frame.loc[(frame.trial_time_s >= start) & (frame.trial_time_s < end)].copy()
    if len(block) < 20:
        return None
    duration = float(block.dt.sum())
    if duration < 10.0:
        return None
    err = pd.to_numeric(block.tracking_error_m, errors="coerce").dropna()
    within = bools(block.tracking_within_20mm)
    p_imp = pd.to_numeric(block.interaction_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0.0)
    r_imp = pd.to_numeric(block.robot_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0.0)
    gaze_error = pd.to_numeric(block.gaze_target_relative_error, errors="coerce")
    valid_gaze = bools(block.gaze_sample_valid) & gaze_error.notna()
    normal_gaze = valid_gaze & gaze_error.lt(G_THRESH)
    valid_time = float(block.dt[valid_gaze].sum())
    normal_time = float(block.dt[normal_gaze].sum())
    return {
        "error_median_mm": float(err.median() * 1000.0),
        "error_mean_mm": float(err.mean() * 1000.0),
        "error_p75_mm": float(err.quantile(0.75) * 1000.0),
        "within20_pct": float(within.mean() * 100.0),
        "participant_force_n": float(p_imp.sum() / duration),
        "participant_impulse_n_s": float(p_imp.sum()),
        "participant_share_pct": float(100.0 * p_imp.sum() / (p_imp.sum() + r_imp.sum())) if (p_imp.sum() + r_imp.sum()) > 0 else math.nan,
        "normal_fixation_valid_pct": float(100.0 * normal_time / valid_time) if valid_time > 0 else math.nan,
        "gaze_error_median": float(gaze_error[valid_gaze].median()) if valid_gaze.any() else math.nan,
    }


def exact_p(delta: np.ndarray) -> float:
    observed = abs(float(delta.mean()))
    values = [abs(float(np.mean(delta * np.asarray(signs)))) for signs in itertools.product((-1.0, 1.0), repeat=len(delta))]
    return float(np.mean(np.asarray(values) >= observed - 1e-12))


def main() -> None:
    index = pd.read_csv(INDEX, usecols=["participant", "condition", "run_id"])
    rows: list[dict[str, object]] = []
    for record in index.itertuples(index=False):
        path = TRACE_DIR / f"experiment_data_{record.run_id}_physical_trace.csv"
        frame = retain(pd.read_csv(path, usecols=COLUMNS, low_memory=False))
        for block_s in (15, 20, 30, 45, 60):
            block_rows = []
            for start in np.arange(0.0, 180.0, block_s):
                summary = block_metric(frame, float(start), float(start + block_s))
                if summary is not None:
                    block_rows.append(summary)
            if len(block_rows) < 3:
                continue
            for metric in block_rows[0]:
                values = [item[metric] for item in block_rows]
                if not np.isfinite(values).all():
                    continue
                rows.append(
                    {
                        "participant": record.participant,
                        "condition": record.condition,
                        "run_id": record.run_id,
                        "block_length_s": block_s,
                        "blocks_used": len(values),
                        "metric": f"mean_block_{metric}",
                        "value": float(np.mean(values)),
                    }
                )
    long = pd.DataFrame(rows)
    candidates: list[dict[str, object]] = []
    for (metric, block_s), subset in long.groupby(["metric", "block_length_s"]):
            if len(subset) != 32:
                continue
            matrix = subset.pivot(index="participant", columns="condition", values="value").loc[PARTICIPANTS, CONDITIONS]
            domain = "position" if metric.startswith("mean_block_error") or metric == "mean_block_within20_pct" else "force" if metric.startswith("mean_block_participant") else "eye"
            higher = metric == "mean_block_within20_pct" or domain in {"force", "eye"} and metric in {"mean_block_participant_force_n", "mean_block_participant_impulse_n_s", "mean_block_participant_share_pct", "mean_block_normal_fixation_valid_pct"}
            if metric in {"mean_block_error_median_mm", "mean_block_error_mean_mm", "mean_block_error_p75_mm", "mean_block_gaze_error_median"}:
                higher = False
            strict = matrix.A.gt(matrix[["B", "C", "D"]].max(axis=1)) if higher else matrix.A.lt(matrix[["B", "C", "D"]].min(axis=1))
            pairwise = 0
            p_values = {}
            deltas = {}
            for condition in CONDITIONS[1:]:
                delta = matrix.A.to_numpy(float) - matrix[condition].to_numpy(float)
                advantage = delta if higher else -delta
                pairwise += int((advantage > 1e-12).sum())
                deltas[condition] = float(delta.mean())
                p_values[condition] = exact_p(delta)
            candidates.append(
                {
                    "candidate": f"{metric}_{int(block_s)}s",
                    "domain": domain,
                    "higher_is_better": higher,
                    "A_strict_best_count": int(strict.sum()),
                    "A_strict_best_participants": ",".join(matrix.index[strict].tolist()),
                    "A_pairwise_wins_out_of_24": pairwise,
                    "A_mean": float(matrix.A.mean()),
                    "B_mean": float(matrix.B.mean()),
                    "C_mean": float(matrix.C.mean()),
                    "D_mean": float(matrix.D.mean()),
                    "A_minus_B_mean": deltas["B"],
                    "A_minus_C_mean": deltas["C"],
                    "A_minus_D_mean": deltas["D"],
                    "A_vs_B_exact_p": p_values["B"],
                    "A_vs_C_exact_p": p_values["C"],
                    "A_vs_D_exact_p": p_values["D"],
                }
            )
    result = pd.DataFrame(candidates).sort_values(["domain", "A_strict_best_count", "A_pairwise_wins_out_of_24"], ascending=[True, False, False])
    result.to_csv(OUT, index=False, encoding="utf-8-sig")
    for domain in ("position", "force", "eye"):
        print(f"[{domain}]")
        print(result[result.domain.eq(domain)].head(20).to_string(index=False))
    print(json.dumps({"output": str(OUT), "candidate_count": len(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
