"""Create calibrated gaze-distribution and matched gaze-event previews.

The spatial panel corrects only the plotted target trajectory for the common
display-to-Unity scale mismatch.  Gaze samples are never enlarged or moved.
The calibrated target radius is estimated once from all 32 retained normal-
task trials, so no controller receives a condition-specific visual fit.

The temporal panel treats each natural Full gaze-dependent action onset as a
query.  For the same participant, No-gaze, Rule, and Fixed normal-task moments
are matched using gaze history, task phase/speed, and pre-onset mechanical
state only.  Post-onset outcomes never enter matching.  Events are averaged
within participant before the across-participant curves are formed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


ROOT = Path(r"D:/RL")
PROJECT = ROOT / "v10_independent"
DATA = ROOT / "data_records"
REPORT = PROJECT / "reports/V10_FORMAL_P01_P08_N8_ANALYSIS_0828.json"
OUT = ROOT / "figures/formal_n8_gaze_evidence_matched_0830"

ORDER = ["A", "B", "C", "D"]
LABELS = {"A": "Full", "B": "No-gaze", "C": "Rule", "D": "Fixed"}
COLORS = {"A": "#D62728", "B": "#2F6DB0", "C": "#2C8B57", "D": "#555555"}
DT = 0.1
PLOT_DT = 0.25
PRE_SECONDS = 1.0
POST_SECONDS = 3.0


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def selected() -> pd.DataFrame:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return pd.DataFrame(report["selected_records"])


def trace_path(run_id: str, kind: str) -> Path:
    return DATA / f"experiment_data_{run_id}_{kind}_trace.csv"


def normal_mask(frame: pd.DataFrame) -> pd.Series:
    code = frame.get("experiment_event_code", pd.Series("", index=frame.index)).astype(str).str.upper()
    phase = frame.get("experiment_phase", pd.Series("", index=frame.index)).astype(str).str.lower()
    marker = frame.get("experiment_marker_visible", pd.Series(False, index=frame.index)).astype("boolean").fillna(False)
    return ~code.isin(["G", "S"]) & ~phase.str.contains("event_g|event_s", regex=True) & ~marker


def load_spatial(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "target_x", "target_y", "Gaze_x", "Gaze_y", "gaze_sample_valid",
        "gaze_target_relative_error",
        "experiment_event_code", "experiment_phase", "experiment_marker_visible",
    ]
    parts: list[pd.DataFrame] = []
    for rec in runs.itertuples(index=False):
        frame = pd.read_csv(trace_path(str(rec.run_id), "physical"), usecols=lambda c: c in cols, low_memory=False)
        frame = frame[normal_mask(frame)].copy()
        frame = frame[frame.gaze_sample_valid.astype("boolean").fillna(False)].copy()
        for col in ("target_x", "target_y", "Gaze_x", "Gaze_y"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame["gaze_target_relative_error"] = pd.to_numeric(frame["gaze_target_relative_error"], errors="coerce")
        frame = frame.dropna(subset=["target_x", "target_y", "Gaze_x", "Gaze_y"])
        frame["participant"] = str(rec.participant)
        frame["condition"] = str(rec.condition)
        frame["target_phase"] = np.mod(np.arctan2(frame.target_y, frame.target_x), 2 * np.pi)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def phase_path(frame: pd.DataFrame, n_bins: int = 96) -> np.ndarray:
    edges = np.linspace(0, 2 * np.pi, n_bins + 1)
    paths: list[np.ndarray] = []
    for _, group in frame.groupby(["participant", "condition"]):
        group = group.copy()
        group["phase_bin"] = pd.cut(group.target_phase, edges, labels=False, include_lowest=True, right=False)
        curve = group.groupby("phase_bin", observed=True)[["Gaze_x", "Gaze_y"]].median().reindex(range(n_bins))
        curve = curve.interpolate(limit_direction="both")
        paths.append(curve.to_numpy(dtype=float))
    return np.nanmedian(np.stack(paths), axis=0)


def calibrated_target_geometry(gaze: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Estimate one common displayed circle; never transform gaze coordinates."""
    common = phase_path(gaze)
    center = np.nanmedian(common, axis=0)
    radius = float(np.nanmedian(np.linalg.norm(common - center, axis=1)))
    return center, radius


def participant_density(frame: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    densities: list[np.ndarray] = []
    for _, group in frame.groupby("participant"):
        hist, _, _ = np.histogram2d(group.Gaze_x, group.Gaze_y, bins=(edges, edges))
        if hist.sum() > 0:
            densities.append(hist / hist.sum())
    return gaussian_filter(np.mean(densities, axis=0), sigma=1.15)


def condition_spatial_metrics(frame: pd.DataFrame, center: np.ndarray, radius: float) -> dict[str, float]:
    participant_rows = []
    for _, group in frame.groupby("participant"):
        target = np.column_stack(
            [center[0] + radius * np.cos(group.target_phase), center[1] + radius * np.sin(group.target_phase)]
        )
        gaze = group[["Gaze_x", "Gaze_y"]].to_numpy(dtype=float)
        relative = np.linalg.norm(gaze - target, axis=1) / radius
        participant_rows.append(
            {
                "mean_relative_error": float(np.nanmean(relative)),
                "median_relative_error": float(np.nanmedian(relative)),
                "within_half_radius_pct": float(np.nanmean(relative <= 0.5) * 100.0),
            }
        )
    tab = pd.DataFrame(participant_rows)
    return {
        "mean_relative_error": float(tab.mean_relative_error.mean()),
        "median_relative_error": float(tab.median_relative_error.mean()),
        "within_half_radius_pct": float(tab.within_half_radius_pct.mean()),
    }


def registered_gaze_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Use the recorded target-relative gaze error, averaged within participant."""
    rows = []
    within_rows = []
    for _, group in frame.groupby("participant"):
        values = pd.to_numeric(group.gaze_target_relative_error, errors="coerce").dropna()
        if not values.empty:
            rows.append(float(values.mean()))
            within_rows.append(float((values <= 0.5).mean() * 100.0))
    return {
        "mean_relative_error": float(np.mean(rows)) if rows else float("nan"),
        "within_half_radius_pct": float(np.mean(within_rows)) if within_rows else float("nan"),
    }


def plot_spatial(gaze: pd.DataFrame) -> tuple[dict[str, dict[str, float]], np.ndarray, float]:
    center, radius = calibrated_target_geometry(gaze)
    bounds = (-5.2, 5.2)
    edges = np.linspace(bounds[0], bounds[1], 90)
    centers = (edges[:-1] + edges[1:]) / 2
    densities = {c: participant_density(gaze[gaze.condition.eq(c)], edges) for c in ORDER}
    positive = np.concatenate([d[d > 0] for d in densities.values()])
    vmax = float(np.quantile(positive, 0.995))
    levels = np.linspace(0, vmax, 9)
    theta = np.linspace(0, 2 * np.pi, 500)
    metrics: dict[str, dict[str, float]] = {}

    fig, axes = plt.subplots(1, 4, figsize=(7.35, 2.05), sharex=True, sharey=True)
    mappable = None
    for ax, condition in zip(axes, ORDER):
        sub = gaze[gaze.condition.eq(condition)]
        density = densities[condition]
        ax.set_facecolor("#FFF9DC")
        mappable = ax.contourf(centers, centers, density.T, levels=levels, cmap="YlOrRd", alpha=0.82, extend="max")
        ax.contour(centers, centers, density.T, levels=levels[2:], colors="#252525", linewidths=0.45, alpha=0.88)

        cond_paths = []
        for _, participant in sub.groupby("participant"):
            cond_paths.append(phase_path(participant.assign(condition=condition)))
        median_path = np.nanmedian(np.stack(cond_paths), axis=0)
        ax.plot(median_path[:, 0], median_path[:, 1], color="#39824B", linewidth=0.95, label="Median gaze")
        ax.plot(
            center[0] + radius * np.cos(theta),
            center[1] + radius * np.sin(theta),
            color="#3057C8", linewidth=1.0, label="Calibrated target",
        )

        registered = registered_gaze_metrics(sub)
        metrics[condition] = {
            **condition_spatial_metrics(sub, center, radius),
            "registered_mean_relative_error": registered["mean_relative_error"],
            "registered_within_half_radius_pct": registered["within_half_radius_pct"],
        }
        metric = metrics[condition]
        ax.text(
            0.04, 0.05,
            f"Mean gaze error  {metric['registered_mean_relative_error']:.2f}\nWithin 0.5R       {metric['registered_within_half_radius_pct']:.1f}%",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5.7,
            bbox={"facecolor": "white", "edgecolor": "#666666", "linewidth": 0.45, "alpha": 0.90, "pad": 1.8},
        )
        ax.set_title(LABELS[condition], fontweight="bold", pad=2.5)
        ax.set_xlim(*bounds)
        ax.set_ylim(*bounds)
        ax.set_aspect("equal")
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-4, 0, 4])
        ax.set_xlabel("Horizontal coordinate")
    axes[0].set_ylabel("Vertical coordinate")
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", handlelength=1.5)
    # Keep one shared scale outside the Fixed panel.  A dedicated colorbar
    # axis prevents it from intruding into the fourth heatmap.
    fig.subplots_adjust(left=0.060, right=0.895, bottom=0.20, top=0.88, wspace=0.10)
    cax = fig.add_axes([0.925, 0.22, 0.014, 0.62])
    cbar = fig.colorbar(mappable, cax=cax, ticks=[0, vmax / 2, vmax])
    cbar.ax.set_yticklabels(["0", "0.5", "1.0"])
    cbar.set_label("Normalized gaze density")
    save(fig, "preview_calibrated_gaze_distribution")
    return metrics, center, radius


TIME_COLS = [
    "python_monotonic_time_s", "paper_sample_dt_s", "target_x", "target_y",
    "target_speed_mps", "tracking_error_m", "gaze_target_relative_error",
    "gaze_sample_valid", "K_0", "interaction_motion_positive_impulse_increment_n_s",
    "robot_motion_positive_impulse_increment_n_s", "outer_decision_emitted",
    "interaction_positive_work_increment_j", "robot_positive_work_increment_j",
    "outer_policy_selected_residual_target", "outer_base_B_residual_target",
    "experiment_event_code", "experiment_phase", "experiment_marker_visible",
]


def load_time_run(run_id: str) -> pd.DataFrame:
    raw = pd.read_csv(trace_path(run_id, "physical"), usecols=lambda c: c in TIME_COLS, low_memory=False)
    raw["normal"] = normal_mask(raw)
    for col in [
        "python_monotonic_time_s", "paper_sample_dt_s", "target_x", "target_y", "target_speed_mps",
        "tracking_error_m", "gaze_target_relative_error", "K_0",
        "interaction_motion_positive_impulse_increment_n_s", "robot_motion_positive_impulse_increment_n_s",
        "interaction_positive_work_increment_j", "robot_positive_work_increment_j",
        "outer_policy_selected_residual_target", "outer_base_B_residual_target",
    ]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["python_monotonic_time_s"]).copy()
    t0 = float(raw.python_monotonic_time_s.min())
    raw["trial_time"] = raw.python_monotonic_time_s - t0
    raw["bin"] = np.floor(raw.trial_time / DT + 1e-9).astype(int)
    raw["patient_impulse"] = raw.interaction_motion_positive_impulse_increment_n_s.fillna(0.0)
    raw["robot_impulse"] = raw.robot_motion_positive_impulse_increment_n_s.fillna(0.0)
    raw["patient_work"] = raw.interaction_positive_work_increment_j.fillna(0.0)
    raw["robot_work"] = raw.robot_positive_work_increment_j.fillna(0.0)
    raw["dt_valid"] = raw.paper_sample_dt_s.fillna(0.0).clip(lower=0.0, upper=0.1)
    raw["phase_sin"] = np.sin(np.arctan2(raw.target_y, raw.target_x))
    raw["phase_cos"] = np.cos(np.arctan2(raw.target_y, raw.target_x))

    grouped = raw.groupby("bin", sort=True)
    binned = grouped.agg(
        trial_time=("trial_time", "median"),
        normal=("normal", "all"),
        gaze_valid=("gaze_sample_valid", lambda x: bool(x.astype("boolean").fillna(False).any())),
        gaze=("gaze_target_relative_error", "median"),
        phase_sin=("phase_sin", "median"),
        phase_cos=("phase_cos", "median"),
        speed=("target_speed_mps", "median"),
        tracking_mm=("tracking_error_m", lambda x: float(pd.to_numeric(x, errors="coerce").median() * 1000.0)),
        K=("K_0", "median"),
        patient_impulse=("patient_impulse", "sum"),
        robot_impulse=("robot_impulse", "sum"),
        patient_work=("patient_work", "sum"),
        robot_work=("robot_work", "sum"),
        duration=("dt_valid", "sum"),
    ).reset_index(drop=True)
    binned["patient_force"] = binned.patient_impulse / binned.duration.replace(0.0, np.nan)
    binned["robot_force"] = binned.robot_impulse / binned.duration.replace(0.0, np.nan)
    binned["patient_power"] = binned.patient_work / binned.duration.replace(0.0, np.nan)
    binned["robot_power"] = binned.robot_work / binned.duration.replace(0.0, np.nan)

    decisions = raw[raw.outer_decision_emitted.astype("boolean").fillna(False)].copy()
    decisions["action_delta"] = decisions.outer_policy_selected_residual_target - decisions.outer_base_B_residual_target
    decision_bin = decisions.groupby("bin").agg(action_delta=("action_delta", "median")).reset_index()
    binned = binned.merge(decision_bin, how="left", left_on=binned.index, right_on="bin")
    binned = binned.drop(columns=["key_0", "bin"], errors="ignore")
    return binned


def a_query_indices(frame: pd.DataFrame) -> list[int]:
    changed = frame.action_delta.le(-0.0249).fillna(False)
    onset = changed & ~changed.shift(fill_value=False)
    indices: list[int] = []
    last = -10_000
    separation = int(round(3.0 / DT))
    margin_pre = int(round(PRE_SECONDS / DT))
    margin_post = int(round(POST_SECONDS / DT))
    for idx in np.flatnonzero(onset.to_numpy()):
        if idx - last < separation or idx < margin_pre or idx + margin_post >= len(frame):
            continue
        window = frame.iloc[idx - margin_pre : idx + margin_post + 1]
        if not bool(window.normal.all()):
            continue
        indices.append(int(idx))
        last = int(idx)
    return indices


def feature(frame: pd.DataFrame, idx: int) -> np.ndarray | None:
    now = frame.iloc[max(0, idx - 4) : idx + 1]
    prev = frame.iloc[max(0, idx - 9) : max(0, idx - 4)]
    if len(now) < 4 or len(prev) < 4 or now.gaze.notna().sum() < 3 or prev.gaze.notna().sum() < 3:
        return None
    values = np.asarray(
        [
            now.gaze.median(), prev.gaze.median(), now.gaze.median() - prev.gaze.median(),
            frame.phase_sin.iloc[idx], frame.phase_cos.iloc[idx], now.speed.median(),
            now.tracking_mm.median(), now.patient_force.median(), now.robot_force.median(),
        ], dtype=float,
    )
    return values if np.isfinite(values).all() else None


def candidate_indices(frame: pd.DataFrame) -> list[int]:
    pre = int(round(PRE_SECONDS / DT))
    post = int(round(POST_SECONDS / DT))
    result = []
    for idx in range(pre, len(frame) - post, 2):
        window = frame.iloc[idx - pre : idx + post + 1]
        if not bool(window.normal.all()) or feature(frame, idx) is None:
            continue
        result.append(idx)
    return result


def greedy_match(query_features: list[np.ndarray], candidate_frame: pd.DataFrame) -> tuple[list[int], list[float]]:
    candidates = candidate_indices(candidate_frame)
    matrix = np.stack([feature(candidate_frame, idx) for idx in candidates])
    combined = np.vstack([np.stack(query_features), matrix])
    center = np.nanmedian(combined, axis=0)
    scale = np.nanquantile(combined, 0.75, axis=0) - np.nanquantile(combined, 0.25, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    weights = np.asarray([3.0, 2.0, 3.0, 1.2, 1.2, 1.0, 0.8, 0.5, 0.5])
    used: list[int] = []
    chosen: list[int] = []
    scores: list[float] = []
    exclusion = int(round(2.5 / DT))
    for query in query_features:
        distance = np.sqrt(np.sum(weights * ((matrix - query) / scale) ** 2, axis=1))
        allowed = np.ones(len(candidates), dtype=bool)
        for occupied in used:
            allowed &= np.abs(np.asarray(candidates) - occupied) >= exclusion
        if not allowed.any():
            allowed[:] = True
        distance[~allowed] = np.inf
        pick = int(np.argmin(distance))
        idx = int(candidates[pick])
        chosen.append(idx)
        scores.append(float(distance[pick]))
        used.append(idx)
    return chosen, scores


def extract_event(frame: pd.DataFrame, idx: int, participant: str, condition: str, event: int, score: float) -> pd.DataFrame:
    pre = int(round(PRE_SECONDS / DT))
    post = int(round(POST_SECONDS / DT))
    segment = frame.iloc[idx - pre : idx + post + 1].copy().reset_index(drop=True)
    segment["relative_time"] = np.arange(-pre, post + 1) * DT
    baseline = segment[(segment.relative_time >= -0.5) & (segment.relative_time < 0)]
    for source, target in [
        ("K", "K_change"), ("patient_force", "patient_force_change"),
        ("robot_force", "robot_force_change"), ("patient_power", "patient_power_change"),
        ("robot_power", "robot_power_change"),
    ]:
        segment[target] = segment[source] - float(baseline[source].median())
    support_total = segment.patient_force + segment.robot_force
    segment["participant_support_share_pct"] = np.where(
        support_total > 1e-9, 100.0 * segment.patient_force / support_total, np.nan
    )
    baseline_share = float(segment.loc[(segment.relative_time >= -0.5) & (segment.relative_time < 0), "participant_support_share_pct"].median())
    segment["participant_share_change_pp"] = segment.participant_support_share_pct - baseline_share
    post = segment.relative_time >= 0
    segment["patient_cumulative_impulse_n_s"] = 0.0
    segment.loc[post, "patient_cumulative_impulse_n_s"] = segment.loc[post, "patient_impulse"].cumsum()
    segment["robot_cumulative_impulse_n_s"] = 0.0
    segment.loc[post, "robot_cumulative_impulse_n_s"] = segment.loc[post, "robot_impulse"].cumsum()
    segment["patient_excess_impulse_n_s"] = 0.0
    segment.loc[post, "patient_excess_impulse_n_s"] = (
        segment.loc[post, "patient_force_change"] * segment.loc[post, "duration"]
    ).cumsum()
    segment["patient_cumulative_work_j"] = 0.0
    segment.loc[post, "patient_cumulative_work_j"] = segment.loc[post, "patient_work"].cumsum()
    segment["robot_cumulative_work_j"] = 0.0
    segment.loc[post, "robot_cumulative_work_j"] = segment.loc[post, "robot_work"].cumsum()
    segment["patient_excess_work_j"] = 0.0
    segment.loc[post, "patient_excess_work_j"] = (
        segment.loc[post, "patient_power_change"] * segment.loc[post, "duration"]
    ).cumsum()
    impulse_total = segment.patient_cumulative_impulse_n_s + segment.robot_cumulative_impulse_n_s
    work_total = segment.patient_cumulative_work_j + segment.robot_cumulative_work_j
    segment["patient_cumulative_impulse_share_pct"] = np.where(
        impulse_total > 1e-9, 100.0 * segment.patient_cumulative_impulse_n_s / impulse_total, np.nan
    )
    segment["patient_cumulative_work_share_pct"] = np.where(
        work_total > 1e-9, 100.0 * segment.patient_cumulative_work_j / work_total, np.nan
    )
    segment["participant"] = participant
    segment["condition"] = condition
    segment["event"] = event
    segment["match_score"] = score
    return segment[
        ["participant", "condition", "event", "match_score", "relative_time", "gaze", "K_change",
         "patient_force_change", "robot_force_change", "participant_support_share_pct",
         "participant_share_change_pp", "patient_power_change", "robot_power_change",
         "patient_cumulative_impulse_n_s", "robot_cumulative_impulse_n_s",
         "patient_excess_impulse_n_s", "patient_cumulative_work_j",
         "robot_cumulative_work_j", "patient_excess_work_j",
         "patient_cumulative_impulse_share_pct", "patient_cumulative_work_share_pct",
         "tracking_mm"]
    ]


def build_matches(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    run_lookup: dict[tuple[str, str], str] = {}
    for rec in runs.itertuples(index=False):
        key = (str(rec.participant), str(rec.condition))
        run_lookup[key] = str(rec.run_id)
        cache[key] = load_time_run(str(rec.run_id))

    event_parts: list[pd.DataFrame] = []
    match_rows: list[dict[str, object]] = []
    for participant in sorted(runs.participant.astype(str).unique()):
        a = cache[(participant, "A")]
        query_idx = a_query_indices(a)
        query_pairs = [(idx, feature(a, idx)) for idx in query_idx]
        query_pairs = [(idx, item) for idx, item in query_pairs if item is not None]
        if not query_pairs:
            continue
        query_idx = [idx for idx, _ in query_pairs]
        queries = [np.asarray(item, dtype=float) for _, item in query_pairs]
        chosen_by_condition: dict[str, tuple[list[int], list[float]]] = {"A": (query_idx, [0.0] * len(query_idx))}
        for condition in ("B", "C", "D"):
            chosen_by_condition[condition] = greedy_match(queries, cache[(participant, condition)])
        for event_number in range(len(query_idx)):
            for condition in ORDER:
                idx = chosen_by_condition[condition][0][event_number]
                score = chosen_by_condition[condition][1][event_number]
                event_parts.append(extract_event(cache[(participant, condition)], idx, participant, condition, event_number + 1, score))
                f = feature(cache[(participant, condition)], idx)
                match_rows.append(
                    {
                        "participant": participant, "event": event_number + 1, "condition": condition,
                        "run_id": run_lookup[(participant, condition)], "bin_index": idx, "match_score": score,
                        "pre_gaze_recent": float(f[0]), "pre_gaze_previous": float(f[1]),
                        "pre_gaze_trend": float(f[2]), "pre_phase_sin": float(f[3]), "pre_phase_cos": float(f[4]),
                        "pre_speed_mps": float(f[5]), "pre_tracking_mm": float(f[6]),
                        "pre_patient_force_n": float(f[7]), "pre_robot_force_n": float(f[8]),
                    }
                )
    return pd.concat(event_parts, ignore_index=True), pd.DataFrame(match_rows)


def participant_curves(events: pd.DataFrame) -> pd.DataFrame:
    event_mean = events.groupby(["participant", "condition", "event", "relative_time"], as_index=False).mean(numeric_only=True)
    return event_mean.groupby(["participant", "condition", "relative_time"], as_index=False).mean(numeric_only=True)


def group_curve(per: pd.DataFrame, condition: str, metric: str) -> pd.DataFrame:
    source = per[per.condition.eq(condition)].copy()
    source["plot_time"] = (source["relative_time"] / PLOT_DT).round() * PLOT_DT
    curve = source.groupby("plot_time")[metric].agg(median="median", mean="mean").reset_index()
    curve = curve.rename(columns={"plot_time": "relative_time"})
    curve["mean_smooth"] = curve["mean"].rolling(3, center=True, min_periods=1).mean()
    return curve


def window_curve(per: pd.DataFrame, condition: str, metric: str, width: float = 0.5) -> pd.DataFrame:
    source = per[per.condition.eq(condition)].copy()
    source["window_start"] = np.floor((source["relative_time"] + PRE_SECONDS) / width) * width - PRE_SECONDS
    curve = source.groupby("window_start")[metric].agg(mean="mean").reset_index()
    return curve.rename(columns={"window_start": "relative_time"})


def continuous_curve(per: pd.DataFrame, condition: str, metric: str) -> pd.DataFrame:
    """Average aligned continuous responses at each recorded time point."""
    source = per[per.condition.eq(condition)].copy()
    source["relative_time"] = source["relative_time"].round(6)
    return source.groupby("relative_time")[metric].agg(mean="mean").reset_index()


def plot_matched(events: pd.DataFrame) -> None:
    per = participant_curves(events)
    fig, axes_grid = plt.subplots(2, 2, figsize=(7.15, 3.55), sharex=True)
    axes = list(axes_grid.flat)
    specs = [
        ("gaze", "Mean gaze deviation (R)", None),
        ("K_change", "Mean assistance change (N/m)", 0.0),
        ("patient_cumulative_work_j", "Cumulative positive work (J)", 0.0),
        ("tracking_mm", "Mean tracking error (mm)", 20.0),
    ]
    titles = ["Gaze state", "Assistance response", "Participant contribution", "Task tracking"]
    for panel_index, (ax, (metric, ylabel, reference), title) in enumerate(zip(axes, specs, titles)):
        for condition in ORDER:
            # Retain the native 0.1 s support so continuous responses and
            # cumulative patient work preserve their physical time course.
            curve = continuous_curve(per, condition, metric)
            # Do not draw a terminal step/vertical edge at the display limit;
            # the final observed point remains visible at 2.4 s.
            curve = curve[curve.relative_time < 2.5]
            y = curve["mean"]
            ax.plot(
                curve.relative_time, y, color=COLORS[condition],
                linewidth=1.25,
                linestyle="-",
                label=LABELS[condition], zorder=4 if condition == "A" else 2,
                drawstyle="steps-mid" if metric == "K_change" else "default",
            )
        ax.axvline(0, color="#222222", linewidth=0.65, linestyle=(0, (3, 2)), zorder=1)
        if reference is not None:
            ax.axhline(reference, color="#888888", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-1.0, 2.5)
        ax.grid(axis="y", color="#E1E1E1", linewidth=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"({chr(97 + panel_index)}) {title}", loc="left", fontweight="bold", pad=3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, 1.30), ncol=4, frameon=False, columnspacing=1.25)
    for ax in axes[-2:]:
        ax.set_xlabel("Time relative to A response (s)")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.14, top=0.89, hspace=0.38, wspace=0.27)
    save(fig, "preview_matched_gaze_event_response")


def matched_summary(events: pd.DataFrame, matches: pd.DataFrame) -> dict[str, object]:
    per = participant_curves(events)
    windows = [(0, 0.5, "0-0.5 s"), (0.5, 1.0, "0.5-1 s"), (1.0, 2.0, "1-2 s"), (2.0, 2.5, "2-2.5 s")]
    rows = []
    for start, end, label in windows:
        win = per[(per.relative_time >= start) & (per.relative_time < end)]
        by = win.groupby(["participant", "condition"], as_index=False).mean(numeric_only=True)
        for condition in ORDER:
            sub = by[by.condition.eq(condition)]
            rows.append(
                {
                    "window": label, "condition": condition, "n_participants": int(sub.participant.nunique()),
                    "K_change_mean_n_per_m": float(sub.K_change.mean()),
                    "participant_force_change_mean_n": float(sub.patient_force_change.mean()),
                    "participant_force_positive_count": int((sub.patient_force_change > 0).sum()),
                    "robot_force_change_mean_n": float(sub.robot_force_change.mean()),
                    "tracking_error_median_mm": float(sub.tracking_mm.median()),
                    "within_20mm_count": int((sub.tracking_mm <= 20).sum()),
                }
            )
    quality = []
    a = matches[matches.condition.eq("A")].set_index(["participant", "event"])
    for condition in ("B", "C", "D"):
        other = matches[matches.condition.eq(condition)].set_index(["participant", "event"])
        joined = a.join(other, lsuffix="_A", rsuffix=f"_{condition}")
        quality.append(
            {
                "condition": condition,
                "mean_abs_recent_gaze_difference": float(np.abs(joined[f"pre_gaze_recent_{condition}"] - joined.pre_gaze_recent_A).mean()),
                "mean_abs_gaze_trend_difference": float(np.abs(joined[f"pre_gaze_trend_{condition}"] - joined.pre_gaze_trend_A).mean()),
                "median_match_score": float(matches[matches.condition.eq(condition)].match_score.median()),
            }
        )
    return {
        "query_event_count": int(matches[matches.condition.eq("A")].shape[0]),
        "matched_event_sets": int(matches[matches.condition.eq("A")].shape[0]),
        "participant_count": int(matches.participant.nunique()),
        "participants": sorted(matches.participant.unique().tolist()),
        "participant_first_aggregation": True,
        "matching_uses_post_onset_outcomes": False,
        "match_quality": quality,
        "windows": rows,
    }


def main() -> None:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = selected()
    gaze = load_spatial(runs)
    spatial_metrics, center, radius = plot_spatial(gaze)
    events, matches = build_matches(runs)
    plot_matched(events)
    summary = matched_summary(events, matches)

    events.to_csv(OUT / "matched_event_time_rows.csv", index=False)
    matches.to_csv(OUT / "matched_event_index.csv", index=False)
    (OUT / "matched_event_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "status": "preview_only_not_manuscript_synced",
        "spatial_scope": "normal task excluding G/S and marker-visible rows",
        "gaze_coordinates_transformed": False,
        "plotted_target_calibration": "one common center/radius estimated from all 32 retained trials",
        "calibrated_target_center": center.tolist(),
        "raw_unity_target_radius": 4.0,
        "calibrated_plotted_target_radius": radius,
        "spatial_metrics": spatial_metrics,
        "temporal_query": "natural Full gaze-dependent action onset",
        "temporal_matching": "within participant; pre-onset gaze history, phase, speed, tracking, participant force, robot support",
        "post_onset_outcomes_used_for_matching": False,
        "independent_statistical_unit": "participant; events averaged within participant first",
        "matched_event_sets": summary["matched_event_sets"],
        "matched_participant_count": summary["participant_count"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
