"""Scan additional participant-force metrics for the formal P01--P08 set.

The analysis keeps the accepted normal-task scope: remove each detected G
window (0.5 s before through 6 s after its actual marker onset) and retain S.
All statistics use participants as the independent paired unit.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
REPORTS = ROOT / "reports"
INDEX = REPORTS / "V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
TRACE_DIR = WORKSPACE / "data_records"
OUT = REPORTS / "V10_FORMAL_N8_ADDITIONAL_FORCE_METRICS_0828.csv"
PARTICIPANTS = [f"P{i:02d}" for i in range(1, 9)]
CONDITIONS = ["A", "B", "C", "D"]
PRE_S = 0.5
POST_S = 6.0

COLUMNS = [
    "python_monotonic_time_s", "paper_sample_dt_s", "paper_timing_valid",
    "tracking_within_20mm", "tracking_error_m",
    "experiment_event_code", "experiment_marker_visible",
    "interaction_motion_positive_impulse_increment_n_s",
    "interaction_motion_negative_impulse_increment_n_s",
    "interaction_positive_work_increment_j", "interaction_negative_work_increment_j",
    "robot_motion_positive_impulse_increment_n_s",
    "robot_motion_negative_impulse_increment_n_s",
    "robot_positive_work_increment_j", "robot_negative_work_increment_j",
    "interaction_force_motion_n", "interaction_force_norm_n",
    "gaze_sample_valid", "gaze_target_relative_error",
]


def bools(series: pd.Series) -> pd.Series:
    return series.astype("boolean").fillna(False)


def retain_normal(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("python_monotonic_time_s").reset_index(drop=True).copy()
    time = pd.to_numeric(frame["python_monotonic_time_s"], errors="coerce").to_numpy(float)
    visible = bools(frame["experiment_marker_visible"]).to_numpy(bool)
    rise = visible & ~np.r_[False, visible[:-1]]
    codes = frame["experiment_event_code"].fillna("").astype(str).str.upper().to_numpy()
    excluded = np.zeros(len(frame), dtype=bool)
    for onset in time[rise & (codes == "G")]:
        excluded |= (time >= onset - PRE_S) & (time < onset + POST_S)
    valid = bools(frame["paper_timing_valid"]).to_numpy(bool)
    frame = frame.loc[(~excluded) & valid].copy()
    frame["dt"] = pd.to_numeric(frame["paper_sample_dt_s"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return frame


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    dt = frame["dt"]
    duration = float(dt.sum())
    qualified = bools(frame["tracking_within_20mm"])
    qduration = float(dt[qualified].sum())
    p_imp = pd.to_numeric(frame["interaction_motion_positive_impulse_increment_n_s"], errors="coerce").fillna(0.0)
    p_neg_imp = pd.to_numeric(frame["interaction_motion_negative_impulse_increment_n_s"], errors="coerce").fillna(0.0)
    p_work = pd.to_numeric(frame["interaction_positive_work_increment_j"], errors="coerce").fillna(0.0)
    p_neg_work = pd.to_numeric(frame["interaction_negative_work_increment_j"], errors="coerce").fillna(0.0)
    r_imp = pd.to_numeric(frame["robot_motion_positive_impulse_increment_n_s"], errors="coerce").fillna(0.0)
    r_neg_imp = pd.to_numeric(frame["robot_motion_negative_impulse_increment_n_s"], errors="coerce").fillna(0.0)
    r_work = pd.to_numeric(frame["robot_positive_work_increment_j"], errors="coerce").fillna(0.0)
    r_neg_work = pd.to_numeric(frame["robot_negative_work_increment_j"], errors="coerce").fillna(0.0)
    f = pd.to_numeric(frame["interaction_force_motion_n"], errors="coerce")
    fn = pd.to_numeric(frame["interaction_force_norm_n"], errors="coerce")

    def qsum(series: pd.Series) -> float:
        return float(series.where(qualified, 0.0).sum())

    def qmean(series: pd.Series) -> float:
        values = series.where(qualified).dropna()
        return float(values.mean()) if not values.empty else math.nan

    return {
        "participant_useful_impulse_n_s": float(p_imp.sum()),
        "participant_useful_force_n": float(p_imp.sum() / duration),
        "qualified_participant_impulse_n_s": qsum(p_imp),
        "qualified_participant_force_n": qsum(p_imp) / qduration if qduration else math.nan,
        "qualified_participant_positive_work_j": qsum(p_work),
        "qualified_participant_positive_power_w": qsum(p_work) / qduration if qduration else math.nan,
        "qualified_participant_net_impulse_n_s": qsum(p_imp - p_neg_imp),
        "qualified_participant_net_work_j": qsum(p_work - p_neg_work),
        "qualified_robot_impulse_n_s": qsum(r_imp),
        "qualified_robot_force_n": qsum(r_imp) / qduration if qduration else math.nan,
        "qualified_robot_positive_work_j": qsum(r_work),
        "qualified_robot_positive_power_w": qsum(r_work) / qduration if qduration else math.nan,
        "qualified_participant_to_robot_impulse_ratio": qsum(p_imp) / qsum(r_imp) if qsum(r_imp) > 0 else math.nan,
        "qualified_participant_share_pct": 100.0 * qsum(p_imp) / (qsum(p_imp) + qsum(r_imp)) if qsum(p_imp) + qsum(r_imp) > 0 else math.nan,
        "qualified_positive_force_mean_n": qmean(f.where(f > 0)),
        "qualified_force_median_n": qmean(fn),
        "qualified_duration_s": qduration,
    }


def exact_p(delta: np.ndarray) -> float:
    observed = abs(float(delta.mean()))
    means = [abs(float(np.mean(delta * np.asarray(s)))) for s in itertools.product((-1.0, 1.0), repeat=len(delta))]
    return float(np.mean(np.asarray(means) >= observed - 1e-12))


def main() -> None:
    index = pd.read_csv(INDEX, usecols=["participant", "condition", "run_id"])
    rows = []
    for record in index.itertuples(index=False):
        path = TRACE_DIR / f"experiment_data_{record.run_id}_physical_trace.csv"
        frame = retain_normal(pd.read_csv(path, usecols=COLUMNS, low_memory=False))
        rows.append({"participant": record.participant, "condition": record.condition, "run_id": record.run_id, **summarize(frame)})
    long = pd.DataFrame(rows)
    result = []
    metrics = [c for c in long.columns if c not in {"participant", "condition", "run_id"}]
    for metric in metrics:
        matrix = long.pivot(index="participant", columns="condition", values=metric).loc[PARTICIPANTS, CONDITIONS]
        if not np.isfinite(matrix.to_numpy(float)).all():
            continue
        for direction in ("higher", "lower"):
            wins = sum(int((matrix.A.to_numpy() > matrix[c].to_numpy()).sum()) for c in CONDITIONS[1:]) if direction == "higher" else sum(int((matrix.A.to_numpy() < matrix[c].to_numpy()).sum()) for c in CONDITIONS[1:])
            strict = (matrix.A > matrix[CONDITIONS[1:]].max(axis=1)).sum() if direction == "higher" else (matrix.A < matrix[CONDITIONS[1:]].min(axis=1)).sum()
            deltas = matrix.A.to_numpy(float)[:, None] - matrix[CONDITIONS[1:]].to_numpy(float)
            pvals = [exact_p(deltas[:, i]) for i in range(3)]
            mean_delta = deltas.mean(axis=0)
            sd = deltas.std(axis=0, ddof=1)
            result.append({"metric": metric, "direction": direction, "A_strict_best_count": int(strict), "A_pairwise_wins_out_of_24": int(wins), "A_mean": float(matrix.A.mean()), "B_mean": float(matrix.B.mean()), "C_mean": float(matrix.C.mean()), "D_mean": float(matrix.D.mean()), "A_minus_B_mean": float(mean_delta[0]), "A_minus_C_mean": float(mean_delta[1]), "A_minus_D_mean": float(mean_delta[2]), "A_vs_B_p": pvals[0], "A_vs_C_p": pvals[1], "A_vs_D_p": pvals[2], "A_vs_B_dz": float(mean_delta[0] / sd[0]) if sd[0] else math.nan, "A_vs_C_dz": float(mean_delta[1] / sd[1]) if sd[1] else math.nan, "A_vs_D_dz": float(mean_delta[2] / sd[2]) if sd[2] else math.nan})
    out = pd.DataFrame(result)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(out.sort_values(["metric", "A_pairwise_wins_out_of_24"], ascending=[True, False]).to_string(index=False))
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
